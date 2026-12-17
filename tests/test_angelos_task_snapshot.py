"""同轮任务快照从持久账本到两个观察界面的回归。"""
import json
import subprocess
from types import SimpleNamespace

from shinku.angelos.progress_view import project, read_progress
from shinku.angelos_cli import blocking_watch, interactive
from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.display import snapshot_lines

from test_angelos_cli import FINAL, server_at, session_for, write
from test_angelos_progress import sample, receipt
from work_state_fixture import plan, record


def test_successful_read_in_stalled_task():
    task, view = sample()
    task.update(status='blocked', stop_reason='no_progress', progress={'stalled': 8, 'last_event': {
        'tool': 'workspace_read_lines', 'status': 'ok', 'progress': False, 'new_evidence': False}})
    read = receipt('workspace_read_lines', data={'state_updates': {
        'start_line': 2, 'end_line': 4, 'reused_read': True, 'text': 'private contents'}})
    task['tool_calls'] = [receipt('workspace_apply_patch', attempt=1, data={'state_updates': {'changed': True}}), read]
    view.update(status='blocked', worker_active=False)
    s = project(task, view, turn={'id': 'turn', 'stage': 'finished', 'question': None})['snapshot']
    assert (s['workbench_stage'], s['ledger_status'], s['stop_reason']) == ('finished', 'blocked', 'no_progress')
    assert s['last_receipt'] == {'id': 'call1', 'name': 'workspace_read_lines', 'status': 'ok',
        'executed': True, 'path': '/workspace/sample.py', 'start_line': 2, 'end_line': 4, 'reused_read': True}
    assert s['patch_receipts'] == 0 and s['progress_ledger']['stalled'] == 8
    assert s['progress_ledger']['last_event']['new_evidence'] is False
    assert s['awaiting_answer'] is False and s['model_plan'] is None and 'private contents' not in str(s)
    assert 'no_progress' in snapshot_lines(s)['状态']


def test_retry_uses_task_attempt_and_resolves_persisted_plan():
    from threading import RLock
    task, view = sample()
    sealed = {**record(task, plan()), 'sha256': 'digest'}
    task['work_state'] = {'revision': 1, 'sha256': 'digest'}
    def fetch(task_id, *, requester, session, revision):
        assert (task_id, requester, session, revision) == ('a', 'owner', 'angelos:c', 1)
        return sealed
    host = SimpleNamespace(requester='owner', service=SimpleNamespace(_lock=RLock(), _get=lambda *_: task,
        _grant=lambda *_: None, task_store=SimpleNamespace(get_work_state=fetch)), port=lambda _: SimpleNamespace(status=lambda _: view),
        reasoning_view=SimpleNamespace(activity=lambda _: {'started': 100, 'recovery': {
            'attempt': 1, 'maximum': 3, 'status': 'waiting'}}))
    turn = {'id': 'turn', 'task_id': 'a'}
    p = read_progress(host, 'c', turn)
    assert p['attempt'] == 2 and p['phase'] == 'model_recovery'
    assert p['snapshot']['model_plan']['current_step'] == 'inspect'
    sealed['sha256'] = 'wrong'
    assert read_progress(host, 'c', turn)['snapshot']['model_plan'] is None
    assert read_progress(host, 'c', {**turn, 'task_binding': {'revision': 4}})['available'] is False


def test_terminal_history_exact_activity_and_slash_json_agree(tmp_path, monkeypatch, capsys):
    with server_at(tmp_path, decisions=lambda tool: [write(tool), FINAL]) as (url, _, _, tool, runtime):
        session = session_for(url, tmp_path)
        cid = session.new_conversation()
        tid = session.submit(cid, '合成验收。')['turn_id']
        done = session.watch(cid, tid, timeout=8, interval=.02)
        s = done['progress']['snapshot']
        assert s['worker_active'] is False and s['ledger_status'] == 'completed'
        activity = session.client.get(f'/conversations/{cid}/tools/{tid}')['activity']
        assert activity['progress']['snapshot'] == s
        monkeypatch.setattr(interactive.sys.stdin, 'isatty', lambda: True)
        call_id = s['last_receipt']['id']
        commands = iter([('/status', False), ('/status --json', False), ('/tools ' + call_id, False), ('/quit', False)])
        monkeypatch.setattr(interactive, 'read_message', lambda _box: next(commands))
        interactive.chat(session, cid=cid)
        printed = capsys.readouterr().out
        assert printed.count('登记补读') == 1 and s['checkpoint']['used'] == 1
        raw = [json.loads(line) for line in printed.splitlines() if line.startswith('{')]
        assert raw == [s, activity['tools']['rows'][-1]]
        assert tool.calls == 1

        def inputs_after_disconnect():
            def offline(*args, **kwargs):
                raise CLIError('connection_failed')
            monkeypatch.setattr(session, 'observe', offline)
            yield '/status --json', False
            yield '/quit', False
        commands = inputs_after_disconnect()
        interactive.chat(session, cid=cid)
        offline, = (json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{'))
        assert offline['available'] is False and offline['observation_error'] == 'connection_failed'
        assert offline['last_snapshot'] == s and offline['last_confirmed_at']


def test_interactive_disconnect_identifies_last_confirmed_revision(tmp_path, monkeypatch, capsys):
    from shinku.angelos_cli.state import State

    seen = []
    value = {'reference': 'cid/tid', 'conversation_id': 'cid', 'turn_id': 'tid', 'active': True, 'status': 'running'}
    def watch(*args, **kwargs):
        seen.append(kwargs['cursor'])
        if len(seen) == 1:
            raise CLIError('read_timeout')
        return {**value, 'active': False}
    session = SimpleNamespace(state=State(tmp_path), client=SimpleNamespace(endpoint='local', get=lambda _: {'permissions': {}}),
        boot={'agent': {}}, directory='.', workspace_id=None, check_session=lambda _: ({'conversation': {'id': 'cid'}, 'items': [{'turn': {'id': 'tid'}}]}, {'name': 'w'}),
        observe=lambda *_: value, watch=watch, last_confirmation=('cid', 'tid', '10:10:10', {
            'ledger_status': 'running', 'attempt': 1, 'revision': 7}))
    monkeypatch.setattr(interactive, 'read_message', lambda _box: ('/quit', False))
    monkeypatch.setattr(interactive.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(blocking_watch, 'WATCH_RETRY_DELAY', 0)
    interactive.chat(session, cid='cid')
    assert len(seen) == 2 and seen[0] is seen[1]
    assert '上次确认 10:10:10 · running · attempt=1 rev=7' in capsys.readouterr().err


def test_web_snapshot_is_visible_and_escapes_raw_values():
    from pathlib import Path
    result = subprocess.run(['node', '-e', """
const fs=require('fs'),assert=require('assert');global.window={};
eval(fs.readFileSync('frontend/angelos/turn-view.js','utf8'));
const t={id:'t',task_id:'a',stage:'finished',live_progress:{snapshot:{turn_id:'t',task_id:'a',
    revision:4,ledger_status:'blocked',stop_reason:'no_progress',request:'<unsafe>',last_receipt:{status:'ok'}}}};
const esc=v=>String(v??'').replaceAll('<','&lt;');
const page=window.AngelosTurnView.create({state:{current:{turns:[t]}},esc,time:()=>'',states:{},active:()=>false,
    usageDisplay:{turnHTML:()=>''},messageError:esc}).html();
assert(page.includes('任务快照') && page.includes('no_progress') && page.includes('status="ok"'));
assert(page.includes('&lt;unsafe>') && !page.includes('<unsafe>'));
"""], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_workspace_read_receipt_and_stored_plan_through_http(tmp_path):
    from test_angelos import wait
    from test_angelos_workspace_tools import call, conversation, final, send, workbench

    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'notes.txt').write_text('one\ntwo\nthree\n')
    def respond(_request, index, _service):
        if index == 1:
            return {'tool_call': {'type': 'update_work_plan', 'expected_revision': 0, 'plan': plan()}}
        if index == 2:
            return call('read_lines', path='notes.txt', start_line=2, line_count=1)
        return final()
    with workbench(tmp_path, respond) as (client, _, _, calls):
        cid = conversation(client, root)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        api = f'/angelos/api/conversations/{cid}'
        saved = client.get(api + '/turns/' + turn['id']).json()['turn']['live_progress']['snapshot']
        activity = client.get(api + '/tools/' + turn['id']).json()['activity']
        assert saved == activity['progress']['snapshot']
        assert saved['model_plan']['current_step'] == 'inspect'
        row = saved['last_receipt']
        assert row['id'] == activity['tools']['rows'][-1]['id']
        assert (row['path'], row['start_line'], row['end_line']) == ('notes.txt', 2, 2)
        assert saved['patch_receipts'] == 0 and len(calls) == 3

def test_real_terminal_reopens_snapshot(tmp_path):
    from test_angelos_cli_terminal import terminal
    with server_at(tmp_path) as (url, _, _, _, runtime):
        session = session_for(url, tmp_path)
        cid = session.new_conversation()
        tid = session.submit(cid, '合成状态。')['turn_id']
        assert session.watch(cid, tid, timeout=8, interval=.02)['status'] == 'completed'
        with terminal(url, tmp_path, 'chat', '--session', cid) as (process, send, until):
            until('任务快照')
            until('你> ')
            send('/status --json\n')
            until('"ledger_status": "completed"')
            until('你> ')
            send('/quit\n')
            assert process.wait(4) == 0
        assert len(runtime.calls) == 1


def test_watch_waits_for_worker_release_before_returning_work_item(monkeypatch):
    from shinku.angelos_cli import session
    values = iter([{'status': 'completed', 'active': True, 'result_pending': False},
                   {'status': 'completed', 'active': False, 'result_pending': False}])
    client = SimpleNamespace(observe=lambda *a, **kw: next(values), approvals=lambda _: [])
    monkeypatch.setattr(session, 'render_progress', lambda *a: None)
    observed = session.Session.watch(client, 'cid', 'tid', interval=0)
    assert not observed['active']
