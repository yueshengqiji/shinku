"""用真实工作台、文件工具与隔离模型响应复现长任务的执行和查询分流。"""

import json
import os
from threading import Event
from types import SimpleNamespace

import pytest

from shinku.agent_runtime.information import safe_text
from shinku.angelos.workspace_tools import WorkbenchTools
from shinku.tools import workspace_search
from shinku.tools.workspace import WorkspaceAccess, WorkspaceTool
from test_angelos import post, wait
from test_angelos_workspace_tools import call, conversation, final, workbench
from work_state_fixture import plan


def test_progress_request_reads_active_turn_without_new_model_or_task(tmp_path):
    entered, release = Event(), Event()

    def respond(kw, count, service):
        entered.set()
        assert release.wait(5)
        return final()

    with workbench(tmp_path, respond) as (client, service, _, calls):
        assert client.get('/angelos/api/bootstrap').json()['agent']['taskProgressQuery'] is True
        cid = conversation(client, tmp_path)
        url = '/conversations/' + cid + '/messages'
        try:
            post(client, url, {'request_key': 'work', 'text': '分析启动路径。'})
            assert entered.wait(5)
            query = {'request_key': 'status', 'text': '跟我说一下这么长时间你在干什么？'}
            result = post(client, url, query)['conversation']['turns']
            assert result[-1]['stage'] == 'replied' and not result[-1].get('task_id')
            assert '`work`' in result[-1]['reply'] and result[-1]['progress_target'] == 'work'
            assert '0%' not in result[-1]['reply']
            assert len(calls) == len(service._sessions) == 1
            assert len(post(client, url, query)['conversation']['turns']) == 2
            compound = {'request_key': 'not-status', 'text': '告诉我进行多少了，并修复剩余项目'}
            refused = client.post('/angelos/api' + url, json=compound).json()
            assert refused['reason'] == 'conversation_busy'
        finally:
            release.set()
        wait(client, cid)


@pytest.mark.parametrize('followup', ['继续执行吧', '那就接着处理没做完的部分', 'Pick up where we left off.'])
def test_direct_continuation_supplies_file_locations_and_checks_current_version(tmp_path, followup, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'stable.py').write_text('CURRENT_VERSION_SENTINEL\n', encoding='utf-8')
    changed = root / 'changed.py'
    changed.write_text('OUTDATED_VERSION_SENTINEL\n', encoding='utf-8')

    from shinku.agent_runtime.work_context import WorkContextTool
    reads = []
    execute = WorkContextTool.execute
    def capture(self, **kwargs):
        result = execute(self, **kwargs)
        reads.append(result['state_updates'])
        return result
    monkeypatch.setattr(WorkContextTool, 'execute', capture)

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='stable.py')
        if count == 2:
            return call('read_lines', path='changed.py')
        if count == 3:
            proposal = plan()
            proposal['next_action'] = '根据已核对入口应用修改，再验证启动。'
            return {'tool_call': {'type': 'update_work_plan', 'expected_revision': 0, 'plan': proposal}}
        if count == 4:
            return {'kind': 'final', 'text': '已核对两个入口，待修改。', 'task_outcome': 'partial'}
        if count == 5:
            # 首次请求提供上次的版本和位置，旧正文仍不得作为当前文件内容注入。
            candidate = json.loads(kw['user_prompt'].splitlines()[1])['work_items']['candidates'][0]
            assert candidate['turn_id'] == 'implementation'
            assert 'changed.py' in str(candidate['observations']) and not candidate['observations'].get('current')
            assert 'OUTDATED_VERSION_SENTINEL' not in kw['user_prompt'] + str(kw['history_turns'])
            return {'tool_call': {'type': 'read_work_context', 'view': 'handoff'}}
        if count == 6:
            assert 'changed.py' in kw['user_prompt']
            return call('read_lines', path='changed.py', start_line=1, line_count=1)
        assert 'new version' in kw['user_prompt']
        assert 'OUTDATED_VERSION_SENTINEL' not in kw['user_prompt']
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, root)
        url = '/conversations/' + cid + '/messages'
        request = '核对启动代码后，调整两个入口。'
        post(client, url, {'request_key': 'implementation', 'text': request})
        wait(client, cid)
        changed.write_text('new version\n', encoding='utf-8')
        post(client, url, {'request_key': 'status', 'text': '跟我说一下进行多少了'})
        post(client, url, {'request_key': 'continue', 'text': followup})
        turn = wait(client, cid)['turns'][-1]
        assert turn['view']['status'] == 'completed', turn['view']['blocker']
        assert len(calls) == 7
        [navigation] = reads
        assert not navigation['grants_permissions'] and not navigation['is_execution_evidence']
        assert navigation['coverage'] == {'scope': 'same_conversation_and_workspace',
            'purpose': 'execution_handoff_candidates', 'history_window_limit': 16,
            'candidate_limit': 2, 'provides_task_total': False, 'lookup': 'available'}
        [handoff] = navigation['candidates']
        assert handoff['turn_id'] == 'implementation' and handoff['original_request'] == safe_text(request)
        assert handoff['status'] == 'partial'
        assert handoff['next_action'] == '根据已核对入口应用修改，再验证启动。'
        files = {row['path']: row for row in handoff['files']}
        assert files['stable.py']['prior_sha256'] and files['changed.py']['prior_sha256']
        assert all(row['start_line'] == 1 for row in files.values())
        assert 'CURRENT_VERSION_SENTINEL' not in json.dumps(navigation)
        assert 'OUTDATED_VERSION_SENTINEL' not in json.dumps(navigation)


@pytest.mark.parametrize('read_before_failure', [True, False])
def test_continue_after_failure_points_self_lookup_back_to_previous_task(tmp_path, read_before_failure):
    from shinku.agent_runtime.contracts import canonical_hash
    from shinku.llm.native_messages import NativeProtocolError

    (tmp_path / 'older.py').write_text('older fixture')
    (tmp_path / 'entry.py').write_text('current fixture')
    ids = {}

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='older.py')
        if count == 2:
            return {**final(), 'task_outcome': 'partial'}
        if count == 3 and read_before_failure:
            return call('read_lines', path='entry.py')
        step = count - int(read_before_failure)
        if step == 3:
            raise NativeProtocolError('context_summary_failed')
        if step == 4:
            return {'tool_call': {'type': 'read_work_context', 'view': 'handoff'}}
        if step == 5:
            return {'tool_call': {'type': 'read_task_records', 'mode': 'detail', 'task_id': ids['current']}}
        if step == 6:
            # 从模型实际拿到的提示里执行宿主给的重试，避免测试自己填对旧 ID。
            tail = kw['user_prompt'].partition('"next_call":')[2]
            retry, _ = json.JSONDecoder().raw_decode(tail.lstrip())
            return {'tool_call': retry}
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        url = f'/conversations/{cid}/messages'
        post(client, url, {'request_key': 'older', 'text': 'Review the older module.'})
        assert wait(client, cid)['turns'][-1]['view']['status'] == 'partial'
        post(client, url, {'request_key': 'prior', 'text': 'Review the current entrypoint.'})
        prior = wait(client, cid)['turns'][-1]
        assert prior['view']['status'] == 'failed'
        session = 'angelos:' + cid
        ids.update(prior=prior['task_id'], current='agent:' + canonical_hash([host.requester, session, 'followup'])[:32])
        post(client, url, {'request_key': 'followup', 'text': 'continue'})
        current = wait(client, cid)['turns'][-1]
        assert current['task_id'] == ids['current'] and current['view']['status'] == 'completed'
        task = service.task_store.get(current['task_id'], requester=host.requester, session=session)
        handoff, mistaken, recovered = task['tool_calls']
        assert handoff['data']['state_updates']['previous_task'] == {'turn_id': 'prior', 'task_id': ids['prior']}
        assert mistaken['status'] == 'error'
        prompt = calls[-2]['user_prompt']
        assert 'task_record_current_task_excluded' in prompt
        retry = {'type': 'read_task_records', 'mode': 'detail', 'task_id': ids['prior']}
        assert json.dumps(retry) in prompt
        assert recovered['status'] == 'ok' and recovered['arguments']['task_id'] == ids['prior']


def test_completed_previous_task_does_not_promote_older_candidate(tmp_path):
    from shinku.agent_runtime.contracts import canonical_hash

    (tmp_path / 'old.py').write_text('old fixture')

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='old.py')
        if count == 2:
            return {**final(), 'task_outcome': 'partial'}
        if count == 4:
            return {'tool_call': {'type': 'read_work_context', 'view': 'handoff'}}
        if count == 5:
            return {'tool_call': {'type': 'read_task_records', 'mode': 'detail', 'task_id': current_id}}
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        current_id = 'agent:' + canonical_hash([host.requester, 'angelos:' + cid, 'followup'])[:32]
        for key in ('older', 'finished', 'followup'):
            post(client, f'/conversations/{cid}/messages', {'request_key': key, 'text': key})
            current = wait(client, cid)['turns'][-1]
        task = service.task_store.get(current['task_id'], requester=host.requester, session='angelos:' + cid)
        handoff, mistaken = task['tool_calls']
        assert handoff['data']['state_updates']['previous_task'] is None
        assert 'old.py' in calls[-2]['user_prompt']
        assert mistaken['status'] == 'error'
        tail = calls[-1]['user_prompt'].partition('"next_call":')[2]
        retry, _ = json.JSONDecoder().raw_decode(tail.lstrip())
        assert retry == {'type': 'read_task_records', 'mode': 'list'}


def test_new_topic_keeps_dialogue_without_replaying_tools_or_selecting_a_goal(tmp_path, monkeypatch):
    (tmp_path / 'entry.py').write_text('OLD_FILE_BODY\n', encoding='utf-8')
    prompts = []

    def respond(kw, count, service):
        if count <= 8:
            if count % 2:
                return call('read_lines', path='entry.py')
            return final() if count == 6 else {**final(), 'task_outcome': 'partial'}
        prompts.append(kw)
        return {**final(), 'text': 'Seattle'}

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        url = '/conversations/' + cid + '/messages'
        for key, status in (('oldest', 'partial'), ('older', 'partial'), ('finished', 'completed'), ('newest', 'partial')):
            post(client, url, {'request_key': key, 'text': f'核对 {key} 的入口。'})
            assert wait(client, cid)['turns'][-1]['view']['status'] == status

        def unexpected_read(*args, **kwargs):
            pytest.fail('构造接续候选不应打开历史工作文件')

        monkeypatch.setattr(WorkspaceAccess, 'read', unexpected_read)
        before = service.task_store.read_scoped_page(requester=host.requester, session='angelos:' + cid)['items']
        post(client, url, {'request_key': 'new-topic', 'text': '海鹰队在哪座城市？'})
        turn = wait(client, cid)['turns'][-1]
        assert turn['result']['execution_report']['text'] == 'Seattle' and len(calls) == 9
        [request] = prompts
        history = [m['content'] for m in request['history_turns'] if m['role'] == 'user']
        assert '核对 finished 的入口' in str(history) and 'OLD_FILE_BODY' not in str(history)
        navigation = json.loads(request['user_prompt'].splitlines()[1])['work_items']
        assert not navigation['automatic_resume'] and not navigation['grants_permissions']
        assert navigation['candidates'][0]['turn_id'] == 'newest'
        current = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        assert current['work_item']['previous_task_id'] == '' and not current['tool_calls']
        assert all(c['id'] != current['work_item']['id'] for c in navigation['candidates'])
        for old_content in ('OLD_FILE_BODY', 'execution_candidates', '核对 finished 的入口'):
            assert old_content not in request['user_prompt']
        after = service.task_store.read_scoped_page(requester=host.requester, session='angelos:' + cid,
                                                   exclude=turn['task_id'])['items']
        assert before == after


@pytest.mark.parametrize('boundary', ['another_conversation', 'workspace_change', 'permission'])
def test_execution_candidates_respect_current_boundary(tmp_path, boundary):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'entry.py').write_text('synthetic code\n', encoding='utf-8')
    prompts = []

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='entry.py')
        if count == 2:
            return {**final(), 'task_outcome': 'partial'}
        if count == 3:
            return {'tool_call': {'type': 'read_work_context', 'view': 'handoff'}}
        prompts.append(kw['user_prompt'])
        return final()

    with workbench(tmp_path, respond) as (client, _, host, calls):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'source', 'text': '读入口然后修改。'})
        assert wait(client, cid)['turns'][-1]['view']['status'] == 'partial'
        if boundary == 'another_conversation':
            workspace_id = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['workspaceId']
            cid = post(client, '/conversations', {'workspaceId': workspace_id})['conversation']['id']
        elif boundary == 'workspace_change':
            # 即使实际目录相同，换了工作区快照也不能携带旧执行任务。
            workspace = post(client, '/workspaces', {'name': 'another', 'path': str(root)})['workspace']
            post(client, f'/conversations/{cid}', {'workspaceId': workspace['id']})
        else:
            host.permissions.select('zayin', host.permissions.revision)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'followup', 'text': '继续执行吧'})
        assert wait(client, cid)['turns'][-1]['view']['status'] == 'completed'
        assert len(calls) == 4 and 'entry.py' not in prompts[0]
        assert '读入口然后修改' not in str(calls[-1]['history_turns'])
        task = host.service.task_store.get(wait(client, cid)['turns'][-1]['task_id'], requester=host.requester, session='angelos:' + cid)
        [receipt] = task['tool_calls']
        if boundary == 'permission':
            assert receipt['status'] == 'error'
            assert not receipt['executed'] or 'work_context_not_authorized' in str(receipt)
        else:
            assert receipt['status'] == 'ok' and 'candidates' in prompts[0]
            assert 'provides_task_total' in prompts[0]


def test_routed_path_search_returns_bounded_results_and_keeps_complete_lookup(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    for index in range(10):
        (root / f'docs-{index}').mkdir()
    monkeypatch.setattr(workspace_search, 'QUICK_ENTRIES', 3)
    observed = []
    actual_search = workspace_search.search

    def capture_search(*args, **kwargs):
        result = actual_search(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(workspace_search, 'search', capture_search)

    def respond(kw, count, service):
        if count == 1:
            return call('search', query='docs', mode='path', limit=8)
        if count == 2:
            return call('search', query='docs', mode='path', limit=3, complete=True)
        if count == 3:
            return call('search', query='不存在的合成目标', mode='path', complete=True)
        return final()

    with workbench(tmp_path, respond) as (client, _, _, _):
        cid = conversation(client, root)
        post(client, '/conversations/' + cid + '/messages', {'request_key': 'search', 'text': '找出目录位置。'})
        wait(client, cid)
        fast, complete, empty = observed
        assert fast['scan_bounded'] and not fast['scan_complete'] and fast['scanned_entries'] == 3
        assert len(fast['matches']) == 3 and fast['total_matches'] is None and fast['next_offset'] is None
        assert complete['scan_complete'] and not complete['scan_bounded']
        assert complete['total_matches'] == 10 and complete['next_offset'] == 3 and complete['snapshot']
        assert empty['scan_complete'] and empty['total_matches'] == 0
        turn = client.get('/angelos/api/conversations/' + cid + '/turns/search').json()['turn']
        events = [event['text'] for event in turn['live_progress']['events'] if '搜索项目文件' in event['text']]
        assert events == ['搜索项目文件：快速定位未扫完', '搜索项目文件：已取得回执', '搜索项目文件：当前范围无命中']


@pytest.mark.parametrize('command,expected', [('/resume', 'work'), ('/resume older', 'older')])
def test_cli_keeps_original_control_target_after_status_reply(tmp_path, monkeypatch, command, expected):
    from shinku.angelos_cli import interactive
    from shinku.angelos_cli.display import snapshot

    from shinku.angelos_cli.state import State

    monkeypatch.setattr(interactive.sys.stdin, 'isatty', lambda: True)
    inputs = iter([('跟我说一下进行多少了', False), (command, False), ('/quit', False)])
    monkeypatch.setattr(interactive, 'read_message', lambda _box: next(inputs))
    output = []
    monkeypatch.setattr(interactive, 'emit', output.append)
    task = {'conversation_id': 'session', 'turn_id': 'work', 'active': False, 'question': None}
    status = snapshot('session', {'id': 'status', 'stage': 'replied', 'reply': '任务已停止。',
        'progress_query': True, 'progress_target': 'work'})

    older = {**task, 'turn_id': 'older'}
    def observe(cid, tid):
        assert cid == 'session'
        return {'status': status, 'work': task, 'older': older}[tid]

    def control(value, action, argument):
        assert value['turn_id'] == expected and action == 'resume'
        return value

    session = SimpleNamespace(
        state=State(tmp_path),
        client=SimpleNamespace(endpoint='fixture', get=lambda _: {'permissions': {}}),
        boot={'agent': {}}, directory='.', workspace_id=None,
        check_session=lambda _: ({'conversation': {'id': 'session'}, 'items': [{'turn': {'id': 'status'}}]}, {'name': 'fixture'}),
        submit=lambda *_: status, observe=observe, control=control, watch=lambda cid, tid, **_kwargs: observe(cid, tid),
    )
    assert interactive.chat(session, cid='session') == 0
    assert output == [task, status, older if expected == 'older' else task]


@pytest.mark.parametrize('mode', ['path', 'content'])
def test_full_lookup_reuses_binding_within_one_scan(tmp_path, monkeypatch, mode):
    root = tmp_path / 'project'
    root.mkdir()
    for index in range(512):
        (root / f'entry-{index}').write_text('entry\n')
    original = WorkbenchTools.current
    search = workspace_search.search
    checks, receipts = [], []

    def current(self, context, name):
        checks.append(name)
        return original(self, context, name)

    def capture(*args, **kwargs):
        count = len(checks)
        data = search(*args, **kwargs)
        receipts.append((len(checks) - count, data))
        return data

    # 稳定窗口内完整鉴权只在首尾发生；保持底层真实工作台和协调器检查。
    monkeypatch.setattr(workspace_search, 'SEARCH_REVALIDATE_SECONDS', float('inf'))
    monkeypatch.setattr(WorkbenchTools, 'current', current)
    monkeypatch.setattr(workspace_search, 'search', capture)
    def respond(kw, count, service):
        return call('search', mode=mode, query='entry', complete=True) if count == 1 else final()

    with workbench(tmp_path, respond) as (client, _, _, _):
        cid = conversation(client, root)
        post(client, '/conversations/' + cid + '/messages', {'request_key': 'search', 'text': '找匹配文件。'})
        wait(client, cid)
    [(count, result)] = receipts
    assert count == 2 and result['total_matches'] == 512 and result['scan_complete']


@pytest.mark.parametrize('stop', ['cancel', 'revoke'])
def test_path_lookup_checks_inflight_cancel_and_revocation_even_with_cached_binding(tmp_path, monkeypatch, stop):
    root = tmp_path / 'project'
    root.mkdir()
    for index in range(12):
        (root / f'docs-{index}').mkdir()
    original_entries = WorkspaceAccess.iter_entries
    scanned = []
    monkeypatch.setattr(workspace_search, 'SEARCH_REVALIDATE_SECONDS', float('inf'))

    def respond(kw, count, service):
        return call('search', mode='path', query='docs') if count == 1 else final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, root)

        def entries(access, parts, **kwargs):
            for entry in original_entries(access, parts, **kwargs):
                scanned.append(entry)
                yield entry
                if len(scanned) == 1:
                    if stop == 'revoke':
                        host.permissions.select('zayin', host.permissions.revision)
                    else:
                        task_id = next(iter(service._sessions))
                        assert service.coordinator.cancel(task_id, profile_user_id=host.requester,
                                                          session_id='angelos:' + cid)['ok']

        monkeypatch.setattr(WorkspaceAccess, 'iter_entries', entries)
        post(client, '/conversations/' + cid + '/messages', {'request_key': 'search', 'text': '定位目录。'})
        final_turn = wait(client, cid)['turns'][-1]
        assert final_turn['view']['status'] == ('canceled' if stop == 'cancel' else 'blocked')
        assert len(scanned) <= 2 and len(calls) == 1


@pytest.mark.parametrize('stop', ['cancel', 'revoke', 'rebind'])
def test_content_search_discards_matches_on_authority_loss_mid_file(tmp_path, monkeypatch, stop):
    root = tmp_path / 'project'
    root.mkdir()
    target = root / 'example.txt'
    target.write_bytes(b'match\n' * 50000)
    inode = target.stat().st_ino
    clock, reads, receipts = [0.0], [], []
    monkeypatch.setattr(workspace_search, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    original_read, original_execute = os.read, WorkspaceTool.execute

    def capture(tool, **kwargs):
        result = original_execute(tool, **kwargs)
        if tool.operation == 'search':
            receipts.append(result['state_updates'])
        return result

    def respond(kw, count, service):
        return call('search', query='match', path=target.name) if count == 1 else final()

    with workbench(tmp_path, respond) as (client, service, host, _):
        cid = conversation(client, root)
        def read(fd, size):
            data = original_read(fd, size)
            if size == workspace_search.CHUNK and os.fstat(fd).st_ino == inode:
                reads.append(len(data))
                if len(reads) == 1:
                    if stop == 'cancel':
                        task_id = next(iter(service._sessions))
                        assert service.coordinator.cancel(task_id, profile_user_id=host.requester,
                                                          session_id='angelos:' + cid)['ok']
                    elif stop == 'revoke':
                        host.permissions.select('zayin', host.permissions.revision)
                    else:
                        store = host.workspace_tools.store
                        with store.transaction() as db:
                            wid = store.conversation_meta(cid, db=db)['workspaceId']
                            workspace = store.get(db, 'workspace', wid)
                            store.put(db, 'workspace', {**workspace, 'path': str(tmp_path)})
                        clock[0] += workspace_search.SEARCH_REVALIDATE_SECONDS
            return data

        monkeypatch.setattr(os, 'read', read)
        monkeypatch.setattr(WorkspaceTool, 'execute', capture)
        post(client, '/conversations/' + cid + '/messages', {'request_key': 'search', 'text': '搜索文件正文。'})
        wait(client, cid)
    assert reads == [workspace_search.CHUNK]
    assert len(receipts) == 1 and receipts[0]['code'] == 'workspace_not_authorized'
    assert 'matches' not in receipts[0]


def test_quick_path_lookup_excludes_nested_venv_but_explicit_scope_still_works(tmp_path):
    env = tmp_path / '_isolated_env'
    env.mkdir()
    (env / 'pyvenv.cfg').touch()
    (env / 'hidden_target.py').touch()
    (tmp_path / 'visible_target.py').touch()
    access = WorkspaceAccess(tmp_path, authorize=lambda *_: True)
    scope = SimpleNamespace(requester='fixture', session='fixture', primary_message_id='fixture')
    context = {'agent_request_scope': scope}
    args = {'query': 'target', 'mode': 'path'}
    quick = workspace_search.search(access, args, context, quick=True)
    assert quick['matches'] == [{'path': 'visible_target.py', 'kind': 'file'}]
    assert quick['search_scope']['exclude_nested_virtualenvs'] is True
    scoped = workspace_search.search(access, {**args, 'path': '_isolated_env'}, context, quick=True)
    assert scoped['matches'] == [{'path': '_isolated_env/hidden_target.py', 'kind': 'file'}]
    complete = workspace_search.search(access, args, context)
    assert complete['scan_complete'] and complete['total_matches'] == 2


@pytest.mark.parametrize('named_plan', [False, True])
def test_progress_sources_in_model_request(tmp_path, named_plan):
    """重放两种相近问法，核对工具真实返回的统计范围和计划原文是否送达模型。"""
    captured = []
    plan_text = 'A 已部署；B 已实现待验收；C 未实施。'
    (tmp_path/'PLAN.md').write_text(plan_text)
    def respond(kw, count, service):
        if count == 1:
            if named_plan:
                return call('read_lines', path='PLAN.md')
            return {'tool_call': {'type': 'read_work_context', 'view': 'handoff'}}
        captured.append(kw['user_prompt'])
        return final()

    with workbench(tmp_path, respond) as (client, _, _, calls):
        cid = conversation(client, tmp_path)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'remaining',
             'text': '按 PLAN.md 统计还有几项待完成。' if named_plan else '我们还剩多少没有完成'})
        turn = wait(client, cid)['turns'][-1]
        assert turn['view']['status'] == 'completed' and len(calls) == 2
        [prompt] = captured
        if named_plan:
            assert plan_text in prompt
        else:
            assert 'execution_handoff_candidates' in prompt and 'provides_task_total' in prompt
            assert '"candidates": []' in prompt and plan_text not in prompt
