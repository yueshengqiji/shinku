"""轮次代码查看与人工编辑。以真实工作台路由、文件工具和版本冲突覆盖主链路。"""
from pathlib import Path

import pytest

from shinku.angelos_cli import code_view
from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.display import format_execution_trace
from test_angelos_workspace_tools import call, conversation, final, send, wait, workbench


def test_view_retained_read_and_save_current_version(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    path = root / 'sample.py'
    path.write_bytes(b'first\nold = 2\n')
    def responder(kw, count, service):
        if count % 2 == 0:
            return final()
        return call('read_lines', path=path.name, start_line=2, line_count=1)

    with workbench(tmp_path, responder, level='aleph') as (http, service, host, calls):
        cid = conversation(http, root)
        send(http, cid)
        turn = wait(http, cid)['turns'][-1]
        api = f"/conversations/{cid}/code/{turn['id']}"

        class Client:
            def get(self, route, **params):
                data = http.get('/angelos/api' + route, params=params).json()
                assert data['ok'], data
                return data

            def post(self, route, body):
                data = http.post('/angelos/api' + route, json=body).json()
                if not data['ok']:
                    raise CLIError(data['reason'])
                return data

        client = Client()
        listing = client.get(api)['code']
        row, = listing['rows']
        params = {'step': row['step'], 'attempt': listing['attempt']}
        first = client.get(api, **params)['code']
        assert first['text'] == 'old = 2\n' and first['line'] == 2
        value = {'conversation_id': cid, 'turn_id': turn['id'], 'attempt': listing['attempt']}
        path.write_text('extra\nfirst\nold = 2\n')
        def editor(args):
            assert '+3' in args
            draft = Path(args[-1])
            assert draft != path
            draft.write_text('first\nmine = 3\n')
        monkeypatch.setattr(code_view, '_vim', editor)
        code_view.show_code(client, value, str(row['step']), edit=True)
        assert path.read_text() == 'first\nmine = 3\n'
        assert client.get(api, **params)['code']['text'] == first['text']
        send(http, cid, key='next')
        wait(http, cid)
        assert any('由用户在工作台编辑器保存' in kw['user_prompt'] for kw in calls)
        assert not http.get('/angelos/api'+api, params={**params, 'attempt': 99}).json()['ok']
        other = conversation(http)
        assert not http.get('/angelos/api'+api.replace(cid, other), params=params).json()['ok']


def test_save_conflict_keeps_draft(tmp_path, monkeypatch):
    directory = tmp_path / 'draft'
    directory.mkdir()
    monkeypatch.setattr(code_view.tempfile, 'mkdtemp', lambda **kwargs: str(directory))
    monkeypatch.setattr(code_view, '_vim', lambda args: Path(args[-1]).write_text('modified'))
    class Client:
        def post(self, *args):
            raise CLIError('file_version_conflict')
    detail = {'step': 1, 'attempt': 1, 'id': 'read', 'kind': 'read', 'path': 'a.py',
              'version': 'old', 'line': 1, 'file': {'editable': True, 'content': 'before', 'version': 'old'}}
    with pytest.raises(CLIError, match='file_version_conflict'):
        code_view._edit(Client(), '/unused', detail)
    assert (directory/'a.py').read_text() == 'modified'


def test_trace_numbers_follow_full_attempt():
    rows = format_execution_trace({'progress': {'totalEvents': 31, 'events': [{'text': 'one'}, {'text': 'two'}]}})
    assert '[30]' in rows[1][0] and '[31]' in rows[2][0]


@pytest.mark.parametrize('plain', [True, False])
def test_real_terminal_views_edits_and_returns(tmp_path, plain):
    import shutil
    from test_angelos_cli import server_at
    from test_angelos_cli_terminal import terminal
    if not shutil.which('vim'):
        pytest.skip('需要本机 Vim')
    path = tmp_path / 'example.py'
    path.write_text('first\nexample_before\n')
    with server_at(tmp_path, decisions=[call('read_lines', path='example.py', start_line=2, line_count=1),
                                        final()]) as (url, *_):
        enter = '\n' if plain else '\r'
        with terminal(url, tmp_path, plain_input=plain, extra_env={'TERM': 'xterm', 'VIMINIT': 'set nocompatible'}) as (process, send_key, until):
            until('你> ' if plain else '你>')
            send_key('查看 example.py 第二行' + enter)
            until('你> ' if plain else '实际结果。')
            send_key('/code' + enter)
            until('q 返回')
            send_key('\n')
            until('example_before')
            send_key('q')
            until('你> ' if plain else '你>')
            send_key('/edit 1' + enter)
            until('example_before')
            send_key('ccchanged_in_vim\x1b:wq\r')
            until('已登记人工修改')
            until('你> ' if plain else '你>')
            send_key('/quit' + enter)
            assert process.wait(5) == 0
    assert path.read_text() == 'first\nchanged_in_vim\n'


def test_patch_view_matches_applied_preview(tmp_path, monkeypatch):
    import hashlib
    root = tmp_path / 'project'
    root.mkdir()
    path = root / 'example.py'
    path.write_text('before = 1\n')
    version = hashlib.sha256(path.read_bytes()).hexdigest()

    def responder(kw, count, service):
        if count == 1:
            return call('preview_patch', path=path.name, expected_sha256=version,
                        edits=[{'old': 'before', 'new': 'after'}])
        if count == 2:
            task = next(reversed(service._sessions.values())).context['agent_task_state']
            preview = task['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', path=path.name, expected_sha256=version, preview_id=preview)
        return final()

    with workbench(tmp_path, responder, level='aleph') as (http, *_):
        cid = conversation(http, root)
        from test_angelos import post
        post(http, '/conversations/'+cid+'/messages', {'request_key': 'patch',
             'text': '修改 example.py，把 before 改为 after 并保存。'})
        turn = wait(http, cid)['turns'][-1]
        api = f"/angelos/api/conversations/{cid}/code/{turn['id']}"
        listing = http.get(api).json()['code']
        assert [r['kind'] for r in listing['rows']] == ['preview', 'patch']
        full = {'attempt': listing['attempt'], 'step': 2, 'full': True}
        with monkeypatch.context() as expired:
            # 与材料库过期相同：只剩账本中的应用凭据和对应预览参数。
            expired.setattr('shinku.angelos.code_receipts.original_receipt', lambda *args: None)
            path.write_text('header\nafter = 1\nfooter\n')
            view = http.get(api, params=full).json()['code']
            assert view['text'] is None and view['file']['content'] == path.read_text()
            assert view['location']['ranges'] == [[2, 2, 'change']]
            path.write_text('after = 1\nafter = 2\n')
            view = http.get(api, params=full).json()['code']
            assert view['location']['ranges'] == [] and view['file']['content'] == path.read_text()
        path.write_text('changed again\n')
        patch = http.get(api, params={'attempt': listing['attempt'], 'step': 2, 'edit': True}).json()['code']
        assert '-before = 1\n+after = 1' in patch['text']
        assert not patch['partial'] and patch['file']['content'] == 'changed again\n'
        path.write_text('concurrent edit\n')
        data = {'attempt': listing['attempt'], 'step': 2, 'id': patch['id'],
                'version': patch['file']['version'], 'content': 'my draft\n'}
        assert http.post(api, json=data).json()['reason'] == 'file_version_conflict'
        assert path.read_text() == 'concurrent edit\n'


def test_live_view_resumes_without_resubmitting_or_replaying(tmp_path):
    import shutil
    import signal
    import threading
    from test_angelos_cli import server_at
    from test_angelos_cli_terminal import terminal
    if not shutil.which('vim'):
        pytest.skip('需要本机 Vim')
    (tmp_path/'live.py').write_text('LIVE_SNIPPET\n')
    release = threading.Event()
    calls = []
    def responder(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return call('read_lines', path='live.py', start_line=1, line_count=1)
        release.wait(15)
        return final()

    with server_at(tmp_path, responder=responder) as (url, *_):
        try:
            with terminal(url, tmp_path, extra_env={'TERM': 'xterm'}) as (process, send_key, until):
                until('你> ')
                send_key('读取 live.py 的第一行\n')
                until('工具回执  id=')
                process.send_signal(signal.SIGINT)
                until('已断开观察')
                until('你> ')
                send_key('/code 1\n')
                until('LIVE_SNIPPET')
                send_key('q')
                release.set()
                output = until(final()['text'])
                # 最终任务概览只在结束时出现；中间不能再启动一轮观察回放。
                assert output.count('工具回执  id=') <= 1
                until('你> ')
                send_key('/quit\n')
                assert process.wait(4) == 0 and len(calls) == 2
        finally:
            release.set()


def test_final_and_history_group_actual_patch_steps_and_open_original_turn(tmp_path, monkeypatch, capsys):
    """真实文件写两次。实时观察、重新进入及历史命令均使用 /code 的原步骤号。"""
    from hashlib import sha256
    from shinku.angelos_cli.display import emit
    from shinku.angelos_cli.live_input import LiveInput
    from shinku.angelos_cli.session import Session
    from shinku.angelos_cli.state import State
    from test_angelos import post

    root = tmp_path / 'project'
    root.mkdir()
    path = root / 'example.py'
    path.write_text('first\n')
    (root / 'readme.txt').write_text('read only\n')

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='readme.txt', start_line=1, line_count=1)
        if count in (2, 4):
            old, new = ('first', 'second') if count == 2 else ('second', 'third')
            return call('preview_patch', path=path.name, expected_sha256=sha256(path.read_bytes()).hexdigest(),
                        edits=[{'old': old, 'new': new}])
        if count in (3, 5):
            task = next(reversed(service._sessions.values())).context['agent_task_state']
            preview = task['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', path=path.name, expected_sha256=sha256(path.read_bytes()).hexdigest(),
                        preview_id=preview)
        return final()

    with workbench(tmp_path, respond, level='aleph') as (http, *_):
        cid = conversation(http, root)
        baseline = http.get(f'/angelos/api/conversations/{cid}/history').json()['sync_cursor']
        post(http, '/conversations/'+cid+'/messages', {'request_key': 'multi-patch',
             'text': '读取 readme.txt，修改 example.py，两次保存。'})
        turn = wait(http, cid)['turns'][-1]

        class Client:
            endpoint = 'fixture'

            def get(self, route, **params):
                data = http.get('/angelos/api' + route, params=params).json()
                assert data['ok'], data
                return data

            def bootstrap(self):
                return self.get('/bootstrap')

        client = Client()
        session = Session(client, State(tmp_path/'state'), directory=root)
        value = session.observe(cid, turn['id'])
        assert value['patch_steps'] == {path.name: [3, 5]}
        output = []
        live = LiveInput()
        live.record(session, value, output)
        live.record(session, value, output)
        for fn, args in output:
            fn(*args)
        text = capsys.readouterr().out
        assert text.count('已改文件') == 1
        assert 'example.py  /code 3  /code 5' in text and 'readme.txt' not in text.split('已改文件')[1]
        emit(session.observe(cid, turn['id']))
        assert 'example.py  /code 3  /code 5' in capsys.readouterr().out

        post(http, '/conversations/'+cid+'/messages', {'request_key': 'later', 'text': '另一轮'})
        later = wait(http, cid)['turns'][-1]
        selected = session.observe(cid, later['id'])
        changes, current, _, _, _ = LiveInput().snapshot(session, cid, selected, baseline, True, {})
        assert current['turn_id'] == later['id'] and current['patch_steps'] == {}
        archived, = [row for row in changes if row['turn_id'] == turn['id']]
        assert archived['historical_steps'] and archived['patch_steps'] == {path.name: [3, 5]}
        emit(archived)
        arg = f"{turn['id']}:{value['attempt']}:3"
        assert '/code ' + arg in capsys.readouterr().out
        details = []
        monkeypatch.setattr(code_view, '_view', details.append)
        code_view.show_code(client, selected, arg, edit=False)
        assert '-first\n+second' in details[0]['text'] and path.read_text() == 'third\n'


def test_patch_listing_failure_preserves_reply_and_artifact_numbers(capsys):
    from shinku.angelos_cli.display import emit
    class Offline:
        def get(self, *args, **kwargs):
            raise CLIError('read_failed')
    value = {'conversation_id': 'cid', 'turn_id': 'tid', 'reference': 'cid/tid', 'task_id': 'task',
             'attempt': 1, 'status': 'partial', 'reply': '已保存现有修改', 'artifacts': [{'path': 'a.py'}]}
    emit(code_view.with_patch_steps(Offline(), value))
    text = capsys.readouterr().out
    assert '已保存现有修改' in text and '产物 [0] a.py' in text and '改动步骤暂不可读' in text
    assert 'patch_steps_error' not in code_view.with_patch_steps(Offline(), {**value, 'active': True})


def test_view_expired_edits_in_full_file_with_real_vim(tmp_path, monkeypatch):
    """即使没有 diff，Vim 也须打开全文、定位真实改动并明确标出消失的行。"""
    import json
    import shutil
    import subprocess
    from shinku.angelos.code_locations import current_location

    if not shutil.which('vim'):
        pytest.skip('需要本机 Vim')
    content = 'header\ncontext\nchanged\nalso_changed\nuntouched\nlast\n'
    current = {'content': content, 'version': 'later'}
    detail = {'kind': 'patch', 'step': 3, 'path': 'file.py', 'version': 'applied', 'line': 1, 'text': None}
    edits = [{'old': 'context\noriginal\n', 'new': 'context\nchanged\nalso_changed\n'},
             {'old': 'last\n\n', 'new': 'last\n'}]
    location = current_location(detail, {'edits': edits}, {}, current)
    assert location['ranges'] == [(3, 4, 'change'), (6, 6, 'boundary')]
    result = tmp_path/'inspection'
    def inspect(args):
        file = Path(args[-1])
        assert file.name == 'file.py' and file.read_bytes() == content.encode()
        probe = tmp_path/'probe.vim'
        probe.write_text("call writefile([json_encode([line('.'), line('$'), &modifiable, &number, "
                         "getmatches(), sign_getplaced(bufnr(), {'group': 'angelos'}), sign_getdefined('Angelosboundary'), &signcolumn])], "
                         "$ANGELOS_VIEW_TEST)\nqa!\n")
        subprocess.run(['vim', '-es', *args[:-2], '-S', str(probe), *args[-2:]], check=True)
    monkeypatch.setattr(code_view, '_vim', inspect)
    monkeypatch.setenv('ANGELOS_VIEW_TEST', str(result))
    code_view._view({**detail, 'file': current, 'location': location})
    cursor, total, modifiable, numbered, matches, signs, definitions, column = json.loads(result.read_text())
    assert (cursor, total, modifiable, numbered) == (3, 6, 0, 1)
    assert matches == [] and column == 'yes'
    assert definitions[0]['text'].strip() == '-' and not definitions[0].get('linehl')
    assert [(s['lnum'], s['name']) for s in signs[0]['signs']] == [
        (3, 'Angeloschange'), (4, 'Angeloschange'), (6, 'Angelosboundary')]


def test_multiple_hunks_and_ambiguous_locations():
    from difflib import unified_diff
    from shinku.angelos.code_locations import current_location
    old = 'top\nbefore\n' + 'middle\n' * 12 + 'gone\nbottom\n'
    new = old.replace('before', 'after').replace('gone\n', '')
    diff = ''.join(unified_diff(old.splitlines(True), new.splitlines(True)))
    detail = {'kind': 'patch', 'line': 1, 'text': diff, 'version': 'new'}
    current = {'content': 'shift\n' + new, 'version': 'later'}
    assert current_location(detail, {}, {}, current)['ranges'] == [(3, 3, 'change'), (16, 16, 'boundary')]
    assert current_location({**detail, 'kind': 'preview', 'version': 'old'}, {}, {},
                            {'content': old, 'version': 'old'})['ranges'] == [(2, 2, 'change'), (15, 15, 'change')]
    repeated = {'content': new + new, 'version': 'later'}
    assert current_location(detail, {'edits': [{'old': 'before', 'new': 'after'}]}, {}, repeated)['ranges'] == []


def test_full_read_only_view_and_archived_fallback(tmp_path):
    from test_angelos import post
    root = tmp_path / 'project'
    root.mkdir()
    path = root / 'sample.py'
    path.write_text('first\nseen\nlast\n')
    def respond(kw, count, service):
        return call('read_lines', path=path.name, start_line=2, line_count=1) if count == 1 else final()
    with workbench(tmp_path, respond) as (http, *_):
        wid = post(http, '/workspaces', {'name': 'ro', 'path': str(root), 'access': 'read_only'})['workspace']['id']
        cid = post(http, '/conversations', {'workspaceId': wid})['conversation']['id']
        send(http, cid)
        turn = wait(http, cid)['turns'][-1]
        api = f"/angelos/api/conversations/{cid}/code/{turn['id']}"
        params = {'step': 1, 'attempt': 1, 'full': True}
        code = http.get(api, params=params).json()['code']
        assert code['file']['content'] == path.read_text() and not code['file']['editable']
        assert code['location']['ranges'] == [[2, 2, 'read']]
        assert http.get(api, params={**params, 'edit': True}).json()['reason'] == 'code_workspace_not_editable'
        path.unlink()
        outside = tmp_path/'outside'
        outside.write_text('elsewhere')
        path.symlink_to(outside)
        archived = http.get(api, params=params).json()['code']
        assert 'file' not in archived and archived['text'] == 'seen\n'
