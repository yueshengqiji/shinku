"""在真实工作台、文件适配器和原生循环里耗尽首段，复现写入及进程验收。"""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace

import pytest

from shinku.angelos import task_closeout as closeout
from shinku.tools.invocation import ToolInvocation
from shinku.tools.workspace import WorkspaceTool
from test_angelos import post, wait
from test_angelos_task_checkpoint import assert_client_rendering, checkpoint_sdk, latest_receipt
from test_angelos_tool_batches import native_batch, native_final, native_read
from test_angelos_workbench_permissions import pending
from test_angelos_workspace_tools import conversation, workbench


class ProcessShell:
    """测试进程使用真实 argv 和工作目录，夹具提供执行器的所有者及原始游标校验。"""
    tool_type = closeout.SHELL
    agent_permission_class = 'change'
    agent_observation_receipt_fields = ('execution_session',)
    agent_auto_confirm_in_full_access = True

    def __init__(self):
        self.commands = []
        self.sessions = {}
        self.polls = []

    def tool_metadata(self):
        return SimpleNamespace(input_schema={'type': 'object', 'additionalProperties': False, 'properties': {
            'action': {'type': 'string'}, 'cwd': {'type': 'string'}, 'command': {'type': 'string'},
            'timeout_seconds': {'type': 'number'}, 'session_id': {'type': 'string'},
            'cursor': {'type': 'integer'}, 'confirm': {'type': 'boolean'}}})

    def normalize_call(self, call):
        return call

    def execute(self, *, call, context):
        assert call['confirm'] is True
        task_id = context['agent_task_state']['task_id']
        if call['action'] == 'start':
            self.commands.append(call['command'])
            process = subprocess.run(shlex.split(call['command']), cwd=call['cwd'],
                                     capture_output=True, timeout=call['timeout_seconds'])
            session_id = f'check-{len(self.commands)}'
            session = {'session_id': session_id, 'command_sha256': sha256(call['command'].encode()).hexdigest(),
                       'cwd': call['cwd'], 'returncode': None, 'cursor': 0, 'status': 'running'}
            self.sessions[session_id] = (task_id, session, process)
        else:
            session_id = call['session_id']
            owner, started, process = self.sessions[session_id]
            assert owner == task_id and call['cursor'] == 0
            self.polls.append(session_id)
            session = {**started, 'cursor': 1, 'status': 'completed' if process.returncode == 0 else 'failed',
                       'returncode': process.returncode}
        return {'tool_type': self.tool_type, 'status': 'error' if session['status'] == 'failed' else 'ok',
                'followup_context': process.stdout.decode(errors='replace') + process.stderr.decode(errors='replace'),
                'state_updates': {'execution_session': session}}

    def agent_execution_event(self, *, receipt, context):
        session = receipt['execution_session']
        owner, started, process = self.sessions[session['session_id']]
        if owner != context['agent_task_state']['task_id'] or session['command_sha256'] != started['command_sha256']:
            return None
        if session['status'] == 'running':
            kind = 'waiting'
        elif session['returncode'] != process.returncode or session['cursor'] != 1:
            return None
        else:
            kind = 'command_completed' if process.returncode == 0 else 'execution_error'
        return {**session, 'kind': kind}

    def agent_resume_session(self, *, receipt, context):
        session = receipt['execution_session']
        return ToolInvocation(self.tool_type, {'action': 'poll', 'session_id': session['session_id'],
                                              'cursor': session['cursor']}, source='host_session_resume')


def install_shell(monkeypatch, shell, max_tools):
    import test_angelos_workspace_tools as fixtures
    actual = fixtures.demo_service

    def demo(root):
        service, tool, base = actual(root)
        service.executor.tool_host.registry.register(shell)
        authorize = service.authorize
        def allow_shell(*args):
            grant = authorize(*args)
            return replace(grant, allowed_tools=grant.allowed_tools | {shell.tool_type})
        service.authorize = allow_shell
        final_grant = service._grant
        def allocate(*args):
            grant = final_grant(*args)
            return replace(grant, budget_limits={**grant.budget_limits, 'max_tools': max_tools})
        monkeypatch.setattr(service, '_grant', allocate)
        return service, tool, base

    monkeypatch.setattr(fixtures, 'demo_service', demo)


def tool(ident, name, args):
    message, finish = native_batch((ident, name, args))
    message['tool_calls'][0]['function']['name'] = name
    return message, finish


def receipt(payload):
    return json.loads(latest_receipt(payload).rsplit('[host receipt]\n', 1)[1])['data']['state_updates']


def preview(root, path, old, new):
    return {'path': path, 'expected_sha256': sha256((root / path).read_bytes()).hexdigest(),
            'edits': [{'old': old, 'new': new}]}


def make_workspace(root):
    # 外层 pytest 持有正式批处理槽。这个夹具只替换资源启动器，仍运行真实子进程与实际参数。
    for path in closeout.WATCHED:
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('')
    source = Path(__file__).resolve().parents[1] / 'src/shinku/angelos_cli'
    for path in source.glob('*.py'):
        shutil.copyfile(path, root / 'src/shinku/angelos_cli' / path.name)
    (root / closeout.RUNNER).write_text('import os, sys\nos.execv(sys.argv[2], sys.argv[2:])\n')
    (root / closeout.TESTS[0]).write_text(
        f'from pathlib import Path\n\ndef test_source_patch():\n'
        f'    assert "# verified-stage" in Path({closeout.TARGETS[0]!r}).read_text()\n')
    with (root / closeout.TARGETS[0]).open('a') as f:
        f.write('\n# source draft\n')
    (root / closeout.TARGETS[1]).write_text('# test draft\n')
    (root / 'other.py').write_text('untouched\n')
    for index in range(32):
        (root / f'explore-{index}.txt').write_text('fixture\n')


@pytest.mark.parametrize('case', [
    'success', 'retry', 'stale', 'foreign', 'hard_budget', 'waw', 'waw_changed', 'initial_reads', 'named_recovery', 'named_blocked',
])
def test_registered_closeout_after_32_tools(tmp_path, monkeypatch, case):
    root = tmp_path / 'project'
    make_workspace(root)
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 37 if case == 'hard_budget' else 60)
    waiting, release = Event(), Event()
    original = WorkspaceTool._preview_patch

    def pause_first(tool, args, context):
        if tool.access.root == root and args['path'] == closeout.TARGETS[0] and not waiting.is_set():
            waiting.set()
            assert release.wait(5)
        return original(tool, args, context)

    monkeypatch.setattr(WorkspaceTool, '_preview_patch', pause_first)
    sequence = []

    def step(handler):
        sequence.append(handler)

    initial = '# needs correction' if case == 'retry' else '# verified-stage'
    source_path, test_path = closeout.TARGETS

    if case == 'initial_reads':
        # 复现只有登记回执的开局，并用足够长的合成目标验证分页与额度。
        with (root / source_path).open('a') as f:
            f.write('# fixture page\n' * 900)
    else:
        for index in range(8):
            step(lambda payload, index=index: native_batch(*(
                (f'discover-{index}-{n}', 'info', {'path': f'explore-{index * 4 + n}.txt'}) for n in range(4))))
    step(lambda payload: tool('prepare', closeout.NAME, {'reason': '路径已确认，可以落盘。',
              'stop_when': '两个登记文件已应用，五组测试和标准库检查均有回执。'}))
    if case == 'initial_reads':
        def read(ident, path, start=1, count=400):
            return (ident, 'read_lines', {'path': path, 'start_line': start, 'line_count': count})

        step(lambda payload: native_batch(
            ('mixed-search', 'search', {'path': '.', 'query': 'CLI6-A2'}),
            read('mixed-source', source_path), read('mixed-next', source_path, 401), read('mixed-test', test_path)))
        # 一个越界路径和两个登记目标被一同拒绝；下一次 SDK 决策必须能按调用 ID 拆开原因。
        step(lambda payload: native_batch(read('scope-source', source_path), read('scope-test', test_path),
                                          read('scope-other', 'other.py')))

        def retry_targets(payload):
            receipts = [row for row in payload['messages'] if row['role'] == 'tool'
                        and row.get('tool_call_id', '').startswith('scope-')]
            assert [row['tool_call_id'] for row in receipts] == ['scope-source', 'scope-test', 'scope-other']
            for row in receipts:
                text, encoded = row['content'].split('\n[host receipt]\n')
                data = json.loads(encoded)['data']
                assert data['blocking_positions'] == [3] and data['code'] == 'task_checkpoint_required'
                if row['tool_call_id'] == 'scope-other':
                    assert 'other.py' in text and data['batch_disposition'] == 'rejected'
                else:
                    assert '第 3 项' in text and '可重新提交' in text and data['batch_disposition'] == 'skipped'
            return native_batch(read('first-page', source_path), read('terminal-tests', test_path))
        step(retry_targets)
        step(lambda payload: native_batch(read('second-page', source_path, 401)))
        step(lambda payload: native_batch(read('third-page', source_path, 801)))
        step(lambda payload: native_batch(read('over-read-limit', source_path, 1201)))
        step(lambda payload: native_batch(read('foreign-read', 'other.py')))
        step(lambda payload: native_batch(read('reuse-page', source_path, 2, 5)))
    if case == 'foreign':
        step(lambda payload: tool('foreign', closeout.PREVIEW, preview(root, 'other.py', 'untouched', 'wrong')))

    def patch(prefix, path, old, new):
        step(lambda payload: tool(prefix + '-preview', closeout.PREVIEW, preview(root, path, old, new)))
        step(lambda payload: tool(prefix + '-apply', closeout.APPLY, {
            'path': path, 'expected_sha256': receipt(payload)['sha256'], 'preview_id': receipt(payload)['preview_id']}))

    patch('source', closeout.TARGETS[0], '# source draft', initial)
    patch('test', closeout.TARGETS[1], '# test draft', '# test updated')

    def check(ident, name, *, change=None):
        def respond(payload):
            if ident == 'test-run' and case in {'foreign', 'named_recovery'}:
                assert '{"check":"cli-tests"}' in latest_receipt(payload)
            if case in {'named_recovery', 'waw', 'waw_changed', 'retry'} and not change:
                return tool(ident, closeout.SHELL, {'check': name})
            args = closeout.checks(str(root))[name]
            return tool(ident, closeout.SHELL, {**args, **(change or {})})
        step(respond)

    if case == 'foreign':
        check('drift', 'cli-tests', change={'cwd': str(root.parent)})
    if case in {'named_recovery', 'named_blocked'}:
        check('wrong-command', 'cli-tests', change={'wait_seconds': 10, 'timeout_seconds': 180})
        step(lambda _: tool('reregister', closeout.NAME, {'reason': '找回命令', 'stop_when': '已验收'}))
        if case == 'named_blocked':
            step(lambda _: tool('record-detail', 'read_task_records', {'mode': 'detail'}))
    check('test-run', 'cli-tests')
    if case == 'retry':
        check('too-soon', 'cli-tests')
        patch('corrected', closeout.TARGETS[0], initial, '# verified-stage')
        check('retry-run', 'cli-tests')
    if not case.startswith('waw'):
        check('stdlib-run', 'stdlib')
    if case == 'foreign':
        step(lambda payload: tool('alien-session', closeout.SHELL, {'action': 'poll', 'session_id': 'not-owned'}))
        check('duplicate', 'cli-tests')

    def respond(payload, count):
        if count == 1:
            specs = {row['function']['name']: row['function'] for row in payload['tools']}
            assert closeout.NAME in specs
            assert specs[closeout.SHELL]['parameters']['properties']['check']['enum'] == list(closeout.ALL_CHECK_NAMES)
        if count <= len(sequence):
            return sequence[count - 1](payload)
        if case == 'stale':
            with (root / closeout.TARGETS[1]).open('a') as f:
                f.write('# external change\n')
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime,
                                                               level='waw' if case.startswith('waw') else 'aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'closeout', 'text': '执行 CLI6-A2'})
        uri = f'/angelos/api/conversations/{cid}/turns/closeout'
        try:
            if case.startswith('waw'):
                approval = pending(host.permissions)
                assert approval['tool'] == closeout.NAME
                post(client, '/approvals/' + approval['id'], {'revision': approval['revision'], 'decision': 'approve'})
            assert waiting.wait(7), client.get(uri).json()['turn'].get('result')
            turn = client.get(uri).json()['turn']
            notes = [row['text'] for row in turn['live_progress']['updates']['rows']
                     if row['id'].startswith('closeout:')]
            assert len(notes) == 1 and '可以落盘' in notes[0] and '停止条件' in notes[0]
            assert_client_rendering(turn, notes[0])
            saved = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
            plan = next(row for row in saved['tool_calls'] if row['id'] == 'prepare')['data']['state_updates']['task_closeout']
            if case.startswith('waw'):
                assert plan['approval_id'] == approval['id'] and plan['registration_mode'] == 'user'
            else:
                assert plan['approval_id'] is None and plan['registration_mode'] == 'aleph'
                assert 'ALEPH 自动登记' in notes[0] and not host.permissions.snapshot()['pending']
            assert saved['budget']['tools'] == (7 if case == 'initial_reads' else 34)
            assert '# source draft' in (root / closeout.TARGETS[0]).read_text()
        finally:
            release.set()
        if case.startswith('waw'):
            for path in closeout.TARGETS:
                approval = pending(host.permissions)
                assert approval['tool'] == closeout.APPLY and approval['arguments']['path'] == path
                host.permissions.decide(approval['id'], approval['revision'], 'approve')
                deadline = time.monotonic() + 3
                while any(row['id'] == approval['id'] for row in host.permissions.snapshot()['pending']):
                    assert time.monotonic() < deadline
                    time.sleep(.01)
            approval = pending(host.permissions)
            assert approval['tool'] == closeout.SHELL and approval['arguments']['command'] == closeout.checks(str(root))['cli-tests']['command']
            assert not shell.commands
            if case == 'waw_changed':
                with (root / closeout.TESTS[0]).open('a') as f:
                    f.write('# changed while waiting for approval\n')
            host.permissions.decide(approval['id'], approval['revision'], 'approve' if case == 'waw_changed' else 'deny')
        deadline = time.monotonic() + 25
        result = None
        while time.monotonic() < deadline:
            public = client.get(uri).json()['turn']
            if public['stage'] in {'replied', 'finished', 'failed', 'canceled'}:
                result = public['result']
                break
            time.sleep(.05)
        assert result is not None
        saved = service.task_store.read_current(result['task_id'], requester=host.requester, session='angelos:' + cid)
        calls = {row['id']: row for row in saved['tool_calls']}
        if case.startswith('waw'):
            assert shell.commands == []
            assert result['execution']['status'] == 'partial'
            assert saved['completion']['layers']['registered_checks'] == {'cli-tests': 'pending', 'stdlib': 'pending'}
            return
        if case == 'named_blocked':
            assert not shell.commands and saved['stop_reason'] == 'task_checkpoint_required'
            assert '已写入 2/2' in saved['last_report'] and 'cli-tests 未启动，stdlib 未启动' in saved['last_report']
            return
        if case == 'named_recovery':
            assert all(calls[key]['executed'] is False for key in ('wrong-command', 'reregister'))
            assert shell.commands == [closeout.checks(str(root))[name]['command'] for name in closeout.CHECK_NAMES]
        if case == 'hard_budget':
            assert saved['budget']['tools'] == 37 and shell.commands == []
            assert 'budget' in result['execution']['reason']
            return
        assert (root / 'other.py').read_text() == 'untouched\n'
        assert '# verified-stage' in (root / closeout.TARGETS[0]).read_text()
        assert calls['source-apply']['status'] == calls['test-apply']['status'] == 'ok'
        if case == 'initial_reads':
            for ident in ('mixed-search', 'mixed-source', 'mixed-next', 'mixed-test', 'over-read-limit', 'foreign-read'):
                assert calls[ident]['executed'] is False and calls[ident]['data']['code'] == 'task_checkpoint_required'
            for ident in ('scope-source', 'scope-test', 'scope-other'):
                assert calls[ident]['executed'] is False
                data = calls[ident]['data']
                assert data['batch_disposition'] == ('rejected' if ident == 'scope-other' else 'skipped')
                assert data['blocking_positions'] == [3]
            assert 'batch_disposition' not in calls['over-read-limit']['data']
            reads = ['first-page', 'terminal-tests', 'second-page', 'third-page']
            assert all(calls[ident]['status'] == 'ok' and calls[ident]['executed'] for ident in reads)
            updates = {ident: calls[ident]['data']['state_updates'] for ident in reads}
            assert [updates[ident]['start_line'] for ident in reads] == [1, 1, 401, 801]
            assert updates['first-page']['sha256'] == calls['source-apply']['data']['state_updates']['previous_sha256']
            assert updates['terminal-tests']['sha256'] == calls['test-apply']['data']['state_updates']['previous_sha256']
            assert calls['reuse-page']['data']['state_updates']['reused_read'] is True
        assert len(shell.commands) == (3 if case == 'retry' else 2)
        assert saved['completion']['layers']['registered_checks'] == (
            {'cli-tests': 'stale', 'stdlib': 'stale'} if case == 'stale'
            else {'cli-tests': 'passed', 'stdlib': 'passed'})
        assert result['execution']['status'] == ('partial' if case == 'stale' else 'completed')
        if case == 'retry':
            assert calls['too-soon']['executed'] is False
            assert calls['corrected-apply']['status'] == 'ok'
        if case == 'foreign':
            assert calls['duplicate']['status'] == 'ok'
            assert closeout._updates(calls['duplicate'])['reused_check']['session_id'] == shell.polls[0]
            assert all(calls[name]['executed'] is False for name in ('foreign', 'drift', 'alien-session'))


@pytest.mark.parametrize(('text', 'decision', 'mixed'), [
    ('继续执行吧', 'approve', True),
    ('好的，执行 CLI6-A2', 'approve', False),
    ('不要执行 CLI6-A2', 'deny', False),
    ('Pick up where we left off.', 'revoke', False),
])
def test_closeout_uses_scope_approval_in_same_attempt(tmp_path, monkeypatch, text, decision, mixed):
    root = tmp_path / 'project'
    make_workspace(root)
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 60)
    args = {'reason': '接续已定位的输入器', 'stop_when': '按登记范围验收'}
    path = closeout.TARGETS[0]

    def respond(payload, count):
        if count == 1:
            return native_batch(('preserved-read', 'read_lines', {'path': path, 'line_count': 2}))
        if mixed and count == 2:
            response, finish = tool('mixed-prepare', closeout.NAME, args)
            shell_call, _ = tool('must-not-run', closeout.SHELL, closeout.checks(str(root))['stdlib'])
            response['tool_calls'].extend(shell_call['tool_calls'])
            return response, finish
        if count == (3 if mixed else 2):
            return tool('register', closeout.NAME, args)
        if count == (4 if mixed else 3):
            assert '收尾说明' in latest_receipt(payload)
            return tool('new-preview', closeout.PREVIEW, preview(root, path, '# source draft', '# current'))
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime, level='waw') as (
            client, service, host, _):
        cid = conversation(client, root)
        base = f'/conversations/{cid}'
        post(client, base + '/messages', {'request_key': 'continue', 'text': text})
        approval = pending(host.permissions)
        assert approval['tool'] == closeout.NAME and approval['attempt'] == 1
        assert approval['arguments']['paths'] == list(closeout.TARGETS)
        assert approval['arguments']['checks'] == closeout.checks(str(root))
        assert '# source draft' in (root / path).read_text() and not shell.commands
        assert len(requests) == (3 if mixed else 2)
        uri = '/approvals/' + approval['id']
        if decision == 'revoke':
            host.permissions.select('he', approval['revision'])
        else:
            post(client, uri, {'revision': approval['revision'], 'decision': decision})
        replay = client.post('/angelos/api' + uri, json={'revision': approval['revision'], 'decision': 'approve'})
        assert replay.json()['reason'] == 'approval_expired'
        final = wait(client, cid)['turns'][0]
        assert final['task_id'] == approval['taskId'] and final['view']['attempt'] == 1
        saved = service.task_store.read_current(final['task_id'], requester=host.requester, session='angelos:' + cid)
        assert saved['requests'][-1]['text'] == text and not shell.commands
        rows = {row['id']: row for row in saved['tool_calls']}
        assert rows['preserved-read']['status'] == 'ok'
        if mixed:
            assert rows['mixed-prepare']['executed'] is False and rows['must-not-run']['executed'] is False
        if decision == 'approve':
            assert rows['register']['data']['state_updates']['task_closeout']['approval_id'] == approval['id']
            assert rows['new-preview']['status'] == 'ok'
            assert final['result']['execution']['status'] == 'partial'
        else:
            assert 'new-preview' not in rows and not rows['register']['data']['state_updates'].get('task_closeout')
            assert final['result']['execution']['status'] == 'blocked'

def test_read_only_workspace_keeps_reads_and_blocks_closeout_and_shell(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    make_workspace(root)
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 60)
    path = closeout.TARGETS[0]

    def respond(payload, count):
        names = {row['function']['name'] for row in payload['tools']}
        assert not names & {closeout.SHELL, closeout.APPLY, closeout.NAME}
        if count == 1:
            assert closeout.READ in names
            return native_batch(('read', 'read_lines', {'path': path, 'line_count': 2}))
        if count == 2:
            return tool('attempt-shell', closeout.SHELL, closeout.checks(str(root))['stdlib'])
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        workspace = post(client, '/workspaces', {'name': '分析', 'path': str(root), 'access': 'read_only',
            'description': '普通项目说明。'})['workspace']
        cid = post(client, '/conversations', {'workspaceId': workspace['id']})['conversation']['id']
        post(client, f'/conversations/{cid}/messages', {'request_key': 'scope', 'text': '核对输入器。'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        assert rows['read']['status'] == 'ok' and rows['attempt-shell']['executed'] is False
        assert not host.permissions.snapshot()['pending'] and not shell.commands
        assert turn['workspace_snapshot']['access'] == 'read_only'


def test_closeout_read_rejection_identifies_every_offending_position(tmp_path):
    context = {'angelos_workspace_binding': {'root': str(tmp_path)}}
    task = {'requests': [{'text': f'不要读取 {closeout.TARGETS[1]}'}]}
    paths = ['other.md', closeout.TARGETS[0], closeout.TARGETS[1], '../outside.md']
    calls = [ToolInvocation(closeout.READ, {'path': path}) for path in paths]
    decision = closeout.target_read_admission(task, None, context, calls)
    assert not decision.kind
    assert list(decision.read_issues) == [1, 3, 4]
    assert 'other.md' in decision.read_issues[1] and '排除' in decision.read_issues[3]
    assert '../outside.md' not in decision.reason
    text, data = decision.rejection_receipt(2, 'task_checkpoint_required')
    assert '1、3、4' in text and data['batch_disposition'] == 'skipped'


def test_approved_batch_rechecks_checkpoint_before_recovery_dispatch(monkeypatch):
    from shinku.agent.loop import AgentLoop
    from shinku.angelos import task_checkpoint, tool_batches

    # 直接走主循环的已批准调用入口，检查恢复时仍按当前额度判断。
    monkeypatch.setattr(tool_batches, 'tool_batch_enabled', lambda context: True)
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda context: 1)
    calls = [ToolInvocation(closeout.READ, {'path': path}) for path in closeout.TARGETS]
    loop = AgentLoop(planner=lambda **_: pytest.fail('恢复被拒后不应再调用模型'), handlers={})
    result = loop.run(task_id='fixture', context={'agent_task_state': {}}, approved_invocations=calls)
    assert result.status == 'blocked' and result.reason == 'task_checkpoint_required'
    assert '拆分提交' in result.final_text and not result.tool_envelopes


@pytest.mark.parametrize("reply_delivery", [True, False])
def test_ordinary_shell_uses_current_workspace_only_for_default_start(tmp_path, reply_delivery):
    from shinku.agent_runtime.conversation import ConversationHandler
    workspace = str(tmp_path)
    fresh = SimpleNamespace(allowed_tools={'private_shell'}, policy=SimpleNamespace(accepts=lambda name: True),
                            tool_context={'angelos_workspace_binding':{'root':workspace}})
    turn = SimpleNamespace(current=lambda ctx: ({'contract':{}}, fresh), reply_delivery=reply_delivery,
                           scope=SimpleNamespace(session='angelos:test'))
    wrapped = ConversationHandler(SimpleNamespace(tool_type='private_shell', execute=lambda *, call, context: call), turn)
    context = {'angelos_workspace_binding': {'root': '/stale'}}
    call = {'command':'pwd'}
    assert wrapped.execute(call=call, context=context) == {**call, 'cwd':workspace}
    assert 'cwd' not in call
    for explicit in ({**call, 'cwd':str(tmp_path/'sub')}, {'action':'poll', 'session_id':'fixture'},
                     {'action':'cancel', 'session_id':'fixture'}):
        assert wrapped.execute(call=explicit, context=context) == explicit
    fresh.tool_context.clear()
    assert wrapped.execute(call=call, context=context) == call


@pytest.mark.parametrize('case', ['pytest', 'custom', 'custom_denied', 'changed_command', 'downgrade', 'failed_command', 'write_only', 'missing_patch', 'foreign_test', 'discovered', 'discovered_custom', 'superseded', 'expanded_denied'])
def test_project_closeout_at_checkpoint(tmp_path, monkeypatch, case):
    """用独立临时项目重放第八步交接，验证已写入、未写入和越界三条路径。"""
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'parser.py').write_text('VALUE = 1\n')
    (root / 'test_parser.py').write_text('from parser import VALUE\n\ndef test_value():\n    assert VALUE == 2\n')
    custom = case in {'custom', 'custom_denied', 'superseded', 'discovered_custom', 'changed_command', 'downgrade', 'failed_command'}
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 48)
    # 无路径请求的首段为 32 步；最后两步分别取得实现与跨模块验收的读取回执。
    discovered = case in {'discovered', 'custom_denied', 'superseded', 'discovered_custom'}
    info_count = 30 if discovered else 6
    for i in range(info_count + 2):
        (root / f'note{i}.txt').write_text('fixture')
    sequence = []
    for offset in range(0, info_count, 3):
        sequence.append(lambda _, offset=offset: native_batch(*(
            (f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(offset, offset + 3))))
    def apply(payload):
        row = receipt(payload)
        return tool('apply', closeout.APPLY, {'path': 'parser.py', 'expected_sha256': row['sha256'],
                                               'preview_id': row['preview_id']})
    patch_steps = [lambda _: tool('preview', closeout.PREVIEW, preview(root, 'parser.py', '1', '2')), apply]
    if discovered or case == 'expanded_denied':
        # 模型通过本次读取定位源码与跨模块测试，再提议登记收尾目标。
        (root / 'test_integration.py').write_text((root / 'test_parser.py').read_text())
        sequence.append(lambda _: native_batch(native_read('parser.py'), native_read('test_integration.py')))
    elif custom or case in {'pytest', 'foreign_test'}:
        sequence.extend(patch_steps)
    else:
        sequence.append(lambda _: native_batch(*(
            (f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in (6, 7))))
    registration = {'reason': '目标已定位，核验本轮写入。', 'stop_when': '取得验收回执', 'paths': ['parser.py']}
    if case == 'discovered':
        registration['test_paths'] = ['test_integration.py']
    elif case == 'pytest':
        registration['test_paths'] = ['test_parser.py']
    elif custom:
        registration['check_argv'] = [sys.executable, '-c', 'from parser import VALUE; assert VALUE == 2']
    elif case == 'foreign_test':
        (root / 'test_other.py').write_text('raise AssertionError()')
        registration['test_paths'] = ['test_other.py']
    if case == 'failed_command':
        registration['check_argv'] = [sys.executable, '-c', 'raise SystemExit(3)']
    sequence.append(lambda _: tool('register', closeout.NAME, registration))
    if case in {'write_only', 'discovered', 'discovered_custom'}:
        sequence.extend(patch_steps)
    if case == 'changed_command':
        sequence.append(lambda _: tool('changed', closeout.SHELL, {
            'action': 'start', 'command': 'echo other', 'cwd': str(root), 'timeout_seconds': 120}))
    elif case == 'downgrade':
        def downgraded_check(_):
            # 在登记回执已返回、进程尚未启动时切换权限。
            host.permissions.select('he', host.permissions.snapshot()['revision'])
            return tool('check', closeout.SHELL, {'check': 'verify'})
        sequence.append(downgraded_check)
    elif case in {'pytest', 'custom', 'discovered', 'discovered_custom', 'failed_command'}:
        sequence.append(lambda _: tool('check', closeout.SHELL, {'check': 'verify'}))
    def respond(payload, count):
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime,
            level='waw' if case in {'custom_denied', 'superseded'} else 'aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        request = '修改已定位的实现，并核验结果' if discovered else '修改 parser.py 并核验结果'
        if case == 'expanded_denied':
            request = '只修改 original.py 并核验结果'
        post(client, f'/conversations/{cid}/messages', {'request_key': 'project', 'text': request})
        if case in {'custom_denied', 'superseded', 'expanded_denied'}:
            approval = pending(host.permissions)
            assert approval['tool'] == closeout.NAME and approval['arguments']['confirm_paths'] == ['parser.py']
            if 'check_argv' in registration:
                assert approval['arguments']['checks']['verify']['command'] == shlex.join(registration['check_argv'])
            assert not shell.commands
            if case != 'superseded':
                host.permissions.decide(approval['id'], approval['revision'], 'deny')
            else:
                post(client, f'/conversations/{cid}/inbox', {'mode': 'steer', 'key': 'redirect',
                     'text': '停止改动，仅回答。', 'attempt': approval['attempt'], 'target': 'project'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        if case == 'superseded':
            assert turn['view']['reason'] != closeout.APPROVAL_STOPPED
            assert host.permissions.audit[-1]['decision'] == 'superseded'
            assert client.get(f'/angelos/api/conversations/{cid}/inbox').json()['rows'][0]['state'] == 'provided'
        if case in {'custom_denied', 'expanded_denied'}:
            assert turn['view']['reason'] == closeout.APPROVAL_STOPPED
        if case in {'foreign_test', 'custom_denied', 'expanded_denied', 'superseded'}:
            assert not shell.commands and 'task_closeout' not in closeout._updates(rows['register'])
            return
        assert rows['register']['status'] == 'ok'
        plan = closeout._updates(rows['register'])['task_closeout']
        assert plan['scope']['paths'] == ['parser.py'] and registration['reason'] in plan['text']
        if case in {'discovered', 'discovered_custom'}:
            assert plan['registration_mode'] == 'aleph' and plan['approval_id'] is None
            assert plan['scope']['confirm_paths'] == ['parser.py', *registration.get('test_paths', [])]
            assert registration['stop_when'] in plan['text'] and not host.permissions.audit
        if case in {'changed_command', 'downgrade'}:
            assert plan['registration_mode'] == 'aleph' and not shell.commands
            if case == 'downgrade':
                assert host.permissions.snapshot()['level'] == 'he'
            else:
                assert rows['changed']['status'] != 'ok'
            return
        if case == 'failed_command':
            checks = [closeout._updates(row).get('closeout_check', {}) for row in task['tool_calls']]
            assert any(check.get('status') == 'failed' for check in checks)
            assert not any(check.get('status') == 'passed' for check in checks)
            assert len(shell.commands) == len(shell.polls) == 1
            return
        if case == 'custom':
            assert plan['registration_mode'] == 'aleph' and plan['approval_id'] is None
            assert not host.permissions.audit
            assert plan['scope']['checks']['verify']['command'] == shlex.join(registration['check_argv'])
            checks = [closeout._updates(row).get('closeout_check', {}) for row in task['tool_calls']]
            assert any(check.get('status') == 'passed' for check in checks)
            assert len(shell.commands) == len(shell.polls) == 1
        if case == 'missing_patch':
            assert turn['view']['status'] == 'partial' and (root / 'parser.py').read_text() == 'VALUE = 1\n'
            return
        assert turn['view']['status'] == 'completed'
        assert (root / 'parser.py').read_text() == 'VALUE = 2\n'
        assert len(shell.commands) == int(case in {'pytest', 'custom', 'discovered', 'discovered_custom'})


@pytest.mark.parametrize('case', ['expired', 'pending_write', 'test_input', 'retest', 'environment', 'still_failed', 'unknown'])
def test_closeout_patch_and_check_receipts(tmp_path, monkeypatch, case):
    """重放预览过期、可独立验收、同命令多版本复验和环境变更。走真实文件和 pytest 子进程。"""
    root = tmp_path / 'project'
    root.mkdir()
    source, test = 'parser.py', 'test_parser.py'
    (root / source).write_text('VALUE = 1\n')
    # 读取原件以避免临时项目在同一秒内修改等长源码时命中 Python 的 pyc。
    (root / test).write_text("from pathlib import Path\n\ndef test_value():\n"
                             "    assert Path('parser.py').read_text().startswith('VALUE = 2')\n")
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 60)
    paths = [source, test] if case in {'expired', 'pending_write'} else [source]
    register = {'paths': paths, 'test_paths': [test], 'reason': '实现已定位，开始写入及验收。', 'stop_when': '核对登记回执。'}
    sequence = [lambda _: tool('register', closeout.NAME, register)]

    def patch(label, path, old, new):
        sequence.append(lambda _: tool(label + '-preview', closeout.PREVIEW, preview(root, path, old, new)))
        def apply(payload):
            # 同一套回放也用于旧版。拿不到预览时如实结束，避免夹具异常遮盖宿主的拒绝。
            packet = json.loads(latest_receipt(payload).rsplit('[host receipt]\n', 1)[1])
            data = packet['data'].get('state_updates', {})
            if not data.get('preview_id'):
                return native_final()
            return tool(label + '-apply', closeout.APPLY, {
                'path': path, 'expected_sha256': data['sha256'], 'preview_id': data['preview_id']})
        sequence.append(apply)

    def check(label):
        sequence.append(lambda _: tool(label, closeout.SHELL, {'check': 'verify'}))

    if case in {'environment', 'still_failed'}:
        # 检查依赖的是登记范围外的暂时条件。理由经工作台可见后才能复验同一版本。
        (root / test).write_text("from pathlib import Path\n\ndef test_ready():\n    assert Path('ready').exists()\n")
    if case == 'unknown':
        # 执行器接收启动后丢失回执。宿主不能从命令内容推断它从未启动。
        execute = shell.execute
        def lose_receipt(**kwargs):
            execute(**kwargs)
            raise ConnectionError('lost shell receipt')
        monkeypatch.setattr(shell, 'execute', lose_receipt)
    patch('source', source, '1', '2')
    if case == 'expired':
        original_apply = WorkspaceTool._apply_patch
        def expire_once(handler, args, context):
            if args['path'] == test and not getattr(handler, 'expired_once', False):
                handler.expired_once = True
                ident = args['preview_id']
                handler.access.previews[ident] = (*handler.access.previews[ident][:4], -1)
            return original_apply(handler, args, context)
        monkeypatch.setattr(WorkspaceTool, '_apply_patch', expire_once)
        patch('expired', test, 'def test_value', 'def test_parser_value')
        patch('renewed', test, 'def test_value', 'def test_parser_value')
    check('check')
    if case == 'retest':
        for value in range(3, 6):
            patch('revision' + str(value), source, str(value - 1), str(value))
            check('check' + str(value))
        patch('final', source, '5', '2 # final')
        check('final-check')
    if case in {'environment', 'still_failed', 'test_input', 'unknown'}:
        def touched(_):
            (root / test).touch()
            return tool('unchanged', closeout.SHELL, {'check': 'verify'})
        sequence.append(touched)
    if case in {'environment', 'still_failed'}:
        def changed(_):
            if case == 'environment':
                (root / 'ready').touch()
            return tool('change', closeout.NAME, {'retry_check': 'verify', 'reason': '依赖的 ready 文件已经就绪。',
                                                 'stop_when': '取一次复验回执。'})
        sequence.append(changed)
        check('environment-check')
        if case == 'still_failed':
            sequence.append(lambda _: tool('second-reason', closeout.NAME, {'retry_check': 'verify',
                            'reason': '再核对一次依赖状态。', 'stop_when': '取得回执。'}))
            check('second-retry')

    def respond(payload, count):
        if case == 'expired' and count == 6:
            assert 'patch_preview_expired_or_wrong_scope' in latest_receipt(payload)
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'receipts',
             'text': '修改 ' + ' 和 '.join(paths) + '，然后运行测试。'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        expected = {'unknown': 'unverified', 'still_failed': 'failed'}.get(case, 'passed')
        assert len(shell.commands) == {'retest': 5, 'environment': 2, 'still_failed': 2}.get(case, 1)
        layers = task['completion']['layers']
        assert layers['registered_checks'] == {'verify': expected}
        assert layers['registered_writes'] == {path: 'pending' if case == 'pending_write' and path == test
                                              else 'passed' for path in paths}
        assert turn['view']['status'] == ('partial' if case == 'pending_write' or expected != 'passed' else 'completed')
        if case == 'expired':
            assert closeout._updates(rows['expired-apply'])['error_code'] == 'patch_preview_expired_or_wrong_scope'
            assert closeout._updates(rows['expired-preview'])['preview_id'] != closeout._updates(rows['renewed-preview'])['preview_id']
            assert rows['renewed-apply']['status'] == 'ok' and 'def test_parser_value' in (root / test).read_text()
        if case == 'still_failed':
            assert rows['second-reason']['status'] == 'error' and rows['second-retry']['executed'] is False
        if case == 'test_input':
            assert closeout._updates(rows['unchanged'])['reused_check']['session_id'] == shell.polls[0]
        if case == 'environment':
            assert 'ready 文件已经就绪' in closeout.notices(task)[-1]['text']
            assert rows['unchanged']['executed'] is False


def test_legacy_closeout_version_is_checked_conservatively():
    old = {'files': 'stamp-A', 'targets': {'parser.py': 'value'}}
    current = {**old, 'content': 'bytes'}
    touched = {**current, 'files': 'stamp-B'}
    assert closeout._same_version(current, old, strict=True)
    assert not closeout._same_version(touched, old)
    assert closeout._same_version(touched, current)
    assert not closeout._same_version(touched, current, strict=True)


def test_closeout_scope_reuses_prior_attempt_reads_and_reports_exact_rejection_reasons(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    context = {'angelos_workspace_binding': {'root': str(root)}}
    binding_prev = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 2,
        'requests': [{'message_id': 'q', 'text': '继续落盘，不要动 forbidden.py'}],
        'tool_calls': [
            {'id': 'read-src', 'name': closeout.READ, 'status': 'ok', 'executed': True,
             'execution_binding': binding_prev, 'data': {'state_updates': {'path': 'src/a.py'}}},
            {'id': 'read-test', 'name': closeout.READ, 'status': 'ok', 'executed': True,
             'execution_binding': binding_prev, 'data': {'state_updates': {'path': 'tests/test_cross.py'}}},
            {'id': 'read-legacy', 'name': closeout.READ, 'status': 'ok', 'executed': True,
             'execution_binding': binding_prev, 'data': {'state_updates': {'path': closeout.TARGETS[0]}}},
            # 旧尝试的写入回执不能当作本尝试已写入而跳过读取/确认核对。
            {'id': 'old-apply', 'name': closeout.APPLY, 'status': 'ok', 'executed': True,
             'execution_binding': binding_prev, 'data': {'state_updates': {'path': 'src/old_patch.py'}}},
        ],
    }

    # 1. 跨 attempt 沿用前序只读回执，且仍须纳入 confirm_paths 记录其范围来源。
    scope, error = closeout._resolve_scope_for_task(
        {'paths': ['src/a.py'], 'test_paths': ['tests/test_cross.py']}, task, context)
    assert error == '' and scope is not None
    assert scope['paths'] == ['src/a.py'] and scope['test_paths'] == ['tests/test_cross.py']
    assert scope['confirm_paths'] == ['src/a.py', 'tests/test_cross.py']

    # 2. 旧无 paths 兼容模式也沿用前序 attempt 的只读回执。
    legacy_scope, legacy_error = closeout._resolve_scope_for_task({}, task, context)
    assert legacy_error == '' and legacy_scope is not None

    # 3. 精确拒因：旧尝试写入不算本尝试 patched、缺少读取的目标、不合规测试名、未读跨模块测试。
    bad_scope, bad_error = closeout._resolve_scope_for_task(
        {'paths': ['src/old_patch.py', 'src/unread.py'],
         'test_paths': ['tests/helper.py', 'tests/test_unseen.py']},
        task, context,
    )
    assert bad_scope is None
    assert 'src/old_patch.py' in bad_error and 'src/unread.py' in bad_error
    assert 'tests/helper.py' in bad_error and 'pytest 文件命名' in bad_error
    assert 'tests/test_unseen.py' in bad_error

    # 4. 精确拒因：用户排除路径、越界路径（不回显原文）与空 paths。
    excl_scope, excl_error = closeout._resolve_scope_for_task({'paths': ['forbidden.py']}, task, context)
    assert excl_scope is None and 'forbidden.py' in excl_error and '明确排除' in excl_error

    out_scope, out_error = closeout._resolve_scope_for_task({'paths': ['../outside.py']}, task, context)
    assert out_scope is None and '超出工作区' in out_error and '../outside.py' not in out_error

    empty_scope, empty_error = closeout._resolve_scope_for_task({'paths': []}, task, context)
    assert empty_scope is None and 'paths 不能为空' in empty_error


def test_closeout_target_read_allows_registered_test_paths_without_expanding_writes(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    context = {
        'angelos_workspace_binding': {'root': str(root)},
        'angelos_permission_level': 'aleph',
        'agent_authority_revision': 'auth-1',
    }
    binding = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    paths = ['src/a.py', 'src/b.py', 'src/c.py']
    test_paths = ['tests/test_a.py', 'tests/test_b.py', 'tests/test_c.py']
    scope = {
        'stage': 'task',
        'workspace': context['angelos_workspace_binding'],
        'paths': paths,
        'test_paths': test_paths,
        'checks': {},
        'confirm_paths': [],
    }
    plan_row = {
        'id': 'plan-1',
        'name': closeout.NAME,
        'status': 'ok',
        'executed': True,
        'execution_binding': binding,
        'data': {'state_updates': {'task_closeout': {
            'binding': closeout._plan_binding(context, scope),
            'registration_mode': 'aleph',
            'approval_id': '',
            'scope': scope,
            'text': '收尾登记',
            'created': 1.0,
        }}},
    }
    fresh_reads = [
        {'id': f'r{i}', 'name': closeout.READ, 'status': 'ok', 'executed': True,
         'execution_binding': binding, 'data': {'state_updates': {'path': paths[i % 3]}}}
        for i in range(5)
    ]
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 1,
        'requests': [{'message_id': 'q', 'text': '落盘并验收'}],
        'tool_calls': [plan_row, *fresh_reads],
    }

    # 1. 仅登记在 test_paths 的测试文件在收尾期允许读取，且新读配额按去重后总数（3 + 3 = 6）放宽。
    ok = closeout.target_read_admission(task, plan_row, context, [ToolInvocation(closeout.READ, {'path': 'tests/test_a.py'})])
    assert ok.kind == 'registered_closeout'
    over_limit = closeout.target_read_admission(
        task, plan_row, context,
        [ToolInvocation(closeout.READ, {'path': 'tests/test_a.py'}),
         ToolInvocation(closeout.READ, {'path': 'tests/test_b.py'})],
    )
    assert not over_limit.kind and '还可新读 1 页' in over_limit.reason

    # 2. paths 与 test_paths 存在重叠路径时去重计数，不虚增页数上限。
    overlap_scope = {**scope, 'paths': ['src/a.py', 'tests/test_a.py'], 'test_paths': ['tests/test_a.py', 'tests/test_b.py']}
    assert closeout._readable_paths(overlap_scope) == ('src/a.py', 'tests/test_a.py', 'tests/test_b.py')
    assert closeout._target_read_limit(overlap_scope) == closeout.TARGET_READ_LIMIT

    # 3. 未登记文件与被用户明确排除的测试文件仍被拦截。
    unregistered = closeout.target_read_admission(
        task, plan_row, context, [ToolInvocation(closeout.READ, {'path': 'tests/test_other.py'})])
    assert not unregistered.kind and 'tests/test_other.py' in unregistered.read_issues[1]

    excluded_task = {**task, 'requests': [{'message_id': 'q', 'text': '不要读取 tests/test_b.py'}]}
    excluded = closeout.target_read_admission(
        excluded_task, plan_row, context, [ToolInvocation(closeout.READ, {'path': 'tests/test_b.py'})])
    assert not excluded.kind and '排除' in excluded.read_issues[1]

    # 4. 写入边界不变：仅登记在 test_paths 中的测试文件仍禁止预览与写入。
    for tool_name in (closeout.PREVIEW, closeout.APPLY):
        reason, record = closeout.evaluate_call(
            None, task, context, ToolInvocation(tool_name, {'path': 'tests/test_a.py'}))
        assert record is None and '写入范围仅限本任务登记的文件' in reason

    # 5. 旧版 CLI6-A2 回执（不含 test_paths 字段）保持兼容。
    legacy_plan = {
        'id': 'legacy-plan', 'name': closeout.NAME, 'status': 'ok', 'executed': True,
        'execution_binding': binding, 'data': {'state_updates': {'task_closeout': {
            'binding': closeout._plan_binding(context, closeout.approval_scope(context)),
            'registration_mode': 'aleph', 'approval_id': '', 'text': '旧收尾登记', 'created': 1.0,
        }}},
    }
    legacy_task = {**task, 'tool_calls': [legacy_plan]}
    legacy_ok = closeout.target_read_admission(
        legacy_task, legacy_plan, context, [ToolInvocation(closeout.READ, {'path': closeout.TARGETS[0]})])
    assert legacy_ok.kind == 'registered_closeout'


def test_closeout_reads_registered_test_path_after_failed_check_without_allowing_test_write(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'parser.py').write_text('VALUE = 1\n')
    (root / 'test_parser.py').write_text('from parser import VALUE\n\ndef test_value():\n    assert VALUE == 2\n')
    for i in range(8):
        (root / f'note{i}.txt').write_text('fixture')
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 48)
    register_receipt = {}
    read_test_receipt = {}

    def run_first_check(payload):
        register_receipt.update(receipt(payload))
        return tool('check-fail', closeout.SHELL, {'check': 'verify'})

    def deny_test_preview(payload):
        read_test_receipt.update(receipt(payload))
        return tool('preview-test-denied', closeout.PREVIEW, preview(root, 'test_parser.py', '2', '1'))

    def apply_parser(payload):
        row = receipt(payload)
        return tool('apply-parser', closeout.APPLY, {
            'path': 'parser.py', 'expected_sha256': row['sha256'], 'preview_id': row['preview_id'],
        })

    sequence = [
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(0, 3))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(3, 6))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(6, 8))),
        lambda _: tool('register', closeout.NAME, {
            'reason': '目标已定位，先验再改。', 'stop_when': '测试通过',
            'paths': ['parser.py'], 'test_paths': ['test_parser.py'],
        }),
        run_first_check,
        lambda _: tool('read-test', closeout.READ, {'path': 'test_parser.py', 'start_line': 1, 'line_count': 10}),
        deny_test_preview,
        lambda _: tool('preview-parser', closeout.PREVIEW, preview(root, 'parser.py', '1', '2')),
        apply_parser,
        lambda _: tool('check-pass', closeout.SHELL, {'check': 'verify'}),
    ]

    def respond(payload, count):
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'p1-1', 'text': '修改 parser.py 并核验结果'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        assert register_receipt['target_reads']['fresh_page_limit'] == closeout.TARGET_READ_LIMIT
        statuses = [row['status'] for row in closeout._check_rows(task['tool_calls'])]
        assert 'failed' in statuses and statuses[-1] == 'passed'
        assert rows['read-test']['status'] == 'ok' and closeout._updates(rows['read-test'])['path'] == 'test_parser.py'
        assert 'assert VALUE == 2' in read_test_receipt['text']
        assert rows['preview-test-denied']['executed'] is False
        assert task['completion']['layers']['registered_checks'] == {'verify': 'passed'}
        assert task['completion']['layers']['registered_writes'] == {'parser.py': 'passed'}
        assert turn['view']['status'] == 'completed'


def _make_fake_venv(venv_dir, *, target=None, with_pytest='bin'):
    """创建最小可执行的虚拟环境桩目录，支持符号链接与 pytest 存在性控制。"""
    bin_dir = venv_dir / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    python = bin_dir / 'python'
    if target is not None:
        python.symlink_to(target)
    else:
        python.write_text('#!/bin/sh\nexit 0\n')
        python.chmod(0o755)
    if with_pytest == 'bin':
        pytest_bin = bin_dir / 'pytest'
        pytest_bin.write_text('#!/bin/sh\nexit 0\n')
        pytest_bin.chmod(0o755)
    elif with_pytest == 'site':
        pkg = venv_dir / 'lib' / 'python3.13' / 'site-packages' / 'pytest'
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / '__init__.py').write_text('')
    return python


def test_closeout_pytest_command_resolves_python_and_pythonpath(tmp_path, monkeypatch):
    """验证 P1-2 解释器解析顺序、边界约束、符号链接保留及 src/ PYTHONPATH 自动注入。"""
    monkeypatch.delenv(closeout.CLOSEOUT_PYTHON_ENV, raising=False)
    grandparent = tmp_path / 'outer'
    parent = grandparent / 'group'
    root = parent / 'project'
    root.mkdir(parents=True)

    # 1. 仅祖父目录（上 2 层）有 venv 时不跨边界误命中，回退 sys.executable。
    _make_fake_venv(grandparent / '.venv-linux')
    assert closeout._resolve_pytest_python(str(root)) == sys.executable
    assert shlex.split(closeout._pytest_command(str(root), ['tests/test_a.py'])) == [
        sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '--', 'tests/test_a.py',
    ]

    # 2. 父目录（上 1 层）不含 pytest 的 .venv-linux 被跳过；带 site-packages/pytest 的 .venv 命中。
    _make_fake_venv(parent / '.venv-linux', with_pytest=None)
    parent_venv_py = _make_fake_venv(parent / '.venv', with_pytest='site')
    assert closeout._resolve_pytest_python(str(root)) == str(parent_venv_py)

    # 3. 父目录带 pytest 的 .venv-linux 优先于父目录 .venv，且保留符号链接路径不 resolve。
    (parent / '.venv-linux' / 'bin' / 'python').unlink()
    parent_linux_py = _make_fake_venv(parent / '.venv-linux', target=Path(sys.executable), with_pytest='bin')
    assert closeout._resolve_pytest_python(str(root)) == str(parent_linux_py)

    # 4. 工作区自身的 .venv / .venv-linux 优先于父目录，且 .venv-linux 优先于 .venv。
    local_venv_py = _make_fake_venv(root / '.venv', with_pytest='bin')
    assert closeout._resolve_pytest_python(str(root)) == str(local_venv_py)
    local_linux_py = _make_fake_venv(root / '.venv-linux', with_pytest='bin')
    assert closeout._resolve_pytest_python(str(root)) == str(local_linux_py)

    # 5. 无效或不可执行的环境变量自动回退；有效环境变量最高优先。
    monkeypatch.setenv(closeout.CLOSEOUT_PYTHON_ENV, str(tmp_path / 'missing-python'))
    assert closeout._resolve_pytest_python(str(root)) == str(local_linux_py)
    non_exec = tmp_path / 'non-exec-python'
    non_exec.write_text('#!/bin/sh\nexit 0\n')
    non_exec.chmod(0o644)
    monkeypatch.setenv(closeout.CLOSEOUT_PYTHON_ENV, str(non_exec))
    assert closeout._resolve_pytest_python(str(root)) == str(local_linux_py)

    env_py = tmp_path / 'custom-python'
    env_py.write_text('#!/bin/sh\nexit 0\n')
    env_py.chmod(0o755)
    monkeypatch.setenv(closeout.CLOSEOUT_PYTHON_ENV, str(env_py))
    assert closeout._resolve_pytest_python(str(root)) == str(env_py)

    # 6. 工作区存在 src/ 目录时自动注入 env PYTHONPATH=src；验证 _resolve_scope_for_task 实际写入 verify 命令。
    (root / 'src').mkdir()
    (root / 'src' / 'pkg.py').write_text('VALUE = 1\n')
    (root / 'tests').mkdir()
    (root / 'tests' / 'test_pkg.py').write_text('def test_ok():\n    assert True\n')
    context = {
        'angelos_workspace_binding': {'root': str(root)},
        'angelos_permission_level': 'aleph',
        'agent_authority_revision': 'auth-1',
    }
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 1,
        'requests': [{'message_id': 'q', 'text': '修改 src/pkg.py 并运行 tests/test_pkg.py'}],
        'tool_calls': [],
    }
    scope, error = closeout._resolve_scope_for_task(
        {'paths': ['src/pkg.py'], 'test_paths': ['tests/test_pkg.py']}, task, context)
    assert error == '' and scope is not None
    assert shlex.split(scope['checks']['verify']['command']) == [
        'env', 'PYTHONPATH=src', str(env_py), '-m', 'pytest', '-p', 'no:cacheprovider', '--', 'tests/test_pkg.py',
    ]

    # 7. 显式传入 check_argv 时保持自定义命令，不被默认 pytest 解析覆盖。
    custom_argv = [sys.executable, '-c', 'print("ok")']
    custom_scope, custom_error = closeout._resolve_scope_for_task(
        {'paths': ['src/pkg.py'], 'check_argv': custom_argv}, task, context)
    assert custom_error == '' and custom_scope['checks']['verify']['command'] == shlex.join(custom_argv)


def test_closeout_runs_pytest_with_parent_venv_and_src_pythonpath(tmp_path, monkeypatch):
    """端到端验证收尾验收自动选用父目录 .venv-linux 解释器并注入 PYTHONPATH=src 执行真实 pytest。"""
    monkeypatch.delenv(closeout.CLOSEOUT_PYTHON_ENV, raising=False)
    parent = tmp_path / 'workspace_group'
    root = parent / 'project'
    (root / 'src').mkdir(parents=True)
    (root / 'tests').mkdir(parents=True)
    (root / 'src' / 'pkg_mod.py').write_text('VALUE = 1\n')
    (root / 'tests' / 'test_pkg_mod.py').write_text(
        'from pkg_mod import VALUE\n\ndef test_value():\n    assert VALUE == 2\n'
    )
    # 构造父目录 ../.venv-linux/bin/python（包装当前测试解释器，避免符号链接在无 pyvenv.cfg 时丢 site-packages）。
    venv_dir = parent / '.venv-linux'
    bin_dir = venv_dir / 'bin'
    bin_dir.mkdir(parents=True)
    parent_py = bin_dir / 'python'
    parent_py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    parent_py.chmod(0o755)
    parent_pytest = bin_dir / 'pytest'
    parent_pytest.write_text('#!/bin/sh\nexit 0\n')
    parent_pytest.chmod(0o755)

    for i in range(8):
        (root / f'note{i}.txt').write_text('fixture')
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 48)

    def apply_pkg(payload):
        row = receipt(payload)
        return tool('apply-pkg', closeout.APPLY, {
            'path': 'src/pkg_mod.py', 'expected_sha256': row['sha256'], 'preview_id': row['preview_id'],
        })

    sequence = [
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(0, 3))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(3, 6))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(6, 8))),
        lambda _: tool('register', closeout.NAME, {
            'reason': '目标已定位，修改源码并运行测试。', 'stop_when': '测试通过',
            'paths': ['src/pkg_mod.py'], 'test_paths': ['tests/test_pkg_mod.py'],
        }),
        lambda _: tool('preview-pkg', closeout.PREVIEW, preview(root, 'src/pkg_mod.py', '1', '2')),
        apply_pkg,
        lambda _: tool('check-pass', closeout.SHELL, {'check': 'verify'}),
    ]

    def respond(payload, count):
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'p1-2', 'text': '修改 src/pkg_mod.py 并核验结果'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        assert len(shell.commands) == 1
        assert shlex.split(shell.commands[0]) == [
            'env', 'PYTHONPATH=src', str(parent_py), '-m', 'pytest', '-p', 'no:cacheprovider', '--',
            'tests/test_pkg_mod.py',
        ]
        assert task['completion']['layers']['registered_checks'] == {'verify': 'passed'}
        assert task['completion']['layers']['registered_writes'] == {'src/pkg_mod.py': 'passed'}
        assert turn['view']['status'] == 'completed'


def test_closeout_extra_checks_multi_step_and_retry_verify_2(tmp_path, monkeypatch):
    """端到端验证 P1-3：test_paths 与 extra_checks 共存（verify/verify_2/verify_3）、枚举同步及 verify_2 复验。"""
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'parser.py').write_text('VALUE = 1\n')
    (root / 'test_parser.py').write_text('from parser import VALUE\n\ndef test_value():\n    assert VALUE == 2\n')
    gate_flag = root / 'env_ready.flag'
    for i in range(8):
        (root / f'note{i}.txt').write_text('fixture')
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 64)
    seen_shell_enum = []

    def inspect_and_register(payload):
        shell_tool = next(item for item in payload['tools'] if (item.get('function') or item)['name'] == closeout.SHELL)
        fn = shell_tool.get('function') or shell_tool
        seen_shell_enum.extend(fn['parameters']['properties']['check']['enum'])
        return tool('register', closeout.NAME, {
            'reason': '目标已定位，需要测试与两步附加校验。',
            'stop_when': '三项登记检查全部通过',
            'paths': ['parser.py'],
            'test_paths': ['test_parser.py'],
            'extra_checks': [
                [sys.executable, '-c',
                 f'from pathlib import Path; import sys; sys.exit(0 if Path({str(gate_flag)!r}).exists() else 1)'],
                [sys.executable, '-c', 'import parser; assert parser.VALUE == 2'],
            ],
        })

    def apply_parser(payload):
        row = receipt(payload)
        return tool('apply-parser', closeout.APPLY, {
            'path': 'parser.py', 'expected_sha256': row['sha256'], 'preview_id': row['preview_id'],
        })

    def register_retry_verify_2(_payload):
        gate_flag.write_text('ready\n')
        return tool('retry-v2', closeout.NAME, {
            'reason': '外部依赖标志文件已就绪，复验 verify_2',
            'stop_when': 'verify_2 复验通过',
            'retry_check': 'verify_2',
        })

    sequence = [
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(0, 3))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(3, 6))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(6, 8))),
        inspect_and_register,
        lambda _: tool('preview-parser', closeout.PREVIEW, preview(root, 'parser.py', '1', '2')),
        apply_parser,
        lambda _: tool('run-v1', closeout.SHELL, {'check': 'verify'}),
        lambda _: tool('run-v2-fail', closeout.SHELL, {'check': 'verify_2'}),
        register_retry_verify_2,
        lambda _: tool('run-v2-pass', closeout.SHELL, {'check': 'verify_2'}),
        lambda _: tool('run-v3-pass', closeout.SHELL, {'check': 'verify_3'}),
        lambda _: tool('unregistered-shell', closeout.SHELL, {
            'action': 'start', 'command': shlex.join([sys.executable, '-c', 'print(1)']), 'cwd': str(root),
        }),
    ]

    def respond(payload, count):
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'p1-3', 'text': '修改 parser.py 并核验结果'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        assert set(closeout.ALL_CHECK_NAMES) == set(seen_shell_enum)
        assert rows['unregistered-shell']['executed'] is False
        assert task['completion']['layers']['registered_checks'] == {
            'verify': 'passed', 'verify_2': 'passed', 'verify_3': 'passed',
        }
        assert task['completion']['layers']['registered_writes'] == {'parser.py': 'passed'}
        assert turn['view']['status'] == 'completed'


def test_closeout_amend_strictly_appends_preserves_history_and_enforces_limits(tmp_path, monkeypatch):
    """端到端验证 P1-4：amend 严格增量追加、衔接前序写入历史，且同尝试最多增补 1 次。"""
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'a.py').write_text('A = 1\n')
    (root / 'b.py').write_text('B = 1\n')
    (root / 'test_a.py').write_text('from a import A\n\ndef test_a():\n    assert A == 2\n')
    for i in range(6):
        (root / f'note{i}.txt').write_text('fixture')
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 64)

    def apply_file(path, ident):
        def _step(payload):
            row = receipt(payload)
            return tool(ident, closeout.APPLY, {
                'path': path, 'expected_sha256': row['sha256'], 'preview_id': row['preview_id'],
            })
        return _step

    sequence = [
        lambda _: native_batch(('read-a', 'read_lines', {'path': 'a.py'}),
                               ('read-b', 'read_lines', {'path': 'b.py'}),
                               ('info0', 'info', {'path': 'note0.txt'})),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(1, 4))),
        lambda _: native_batch(*((f'info{i}', 'info', {'path': f'note{i}.txt'}) for i in range(4, 6))),
        lambda _: tool('register', closeout.NAME, {
            'reason': '先修改 a.py 并运行主测试。', 'stop_when': '测试通过',
            'paths': ['a.py'], 'test_paths': ['test_a.py'],
        }),
        lambda _: tool('preview-a', closeout.PREVIEW, preview(root, 'a.py', '1', '2')),
        apply_file('a.py', 'apply-a'),
        lambda _: tool('check-v1-initial', closeout.SHELL, {'check': 'verify'}),
        lambda _: tool('amend-1', closeout.NAME, {
            'reason': '补充联动文件 b.py 及对应检查。', 'stop_when': 'a/b 与两项检查均通过',
            'amend': True, 'paths': ['b.py'],
            'extra_checks': [[sys.executable, '-c', 'import b; assert b.B == 2']],
        }),
        lambda _: tool('amend-2-denied', closeout.NAME, {
            'reason': '尝试第二次增补应被拒绝。', 'stop_when': '无',
            'amend': True, 'extra_checks': [[sys.executable, '-c', 'print(1)']],
        }),
        lambda _: tool('preview-b', closeout.PREVIEW, preview(root, 'b.py', '1', '2')),
        apply_file('b.py', 'apply-b'),
        lambda _: tool('check-v1-after-amend', closeout.SHELL, {'check': 'verify'}),
        lambda _: tool('check-v2-after-amend', closeout.SHELL, {'check': 'verify_2'}),
    ]

    def respond(payload, count):
        return sequence[count - 1](payload) if count <= len(sequence) else native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'p1-4', 'text': '更新模块并验收'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        assert rows['amend-1']['status'] == 'ok'
        assert closeout._updates(rows['amend-1'])['task_closeout']['amended'] is True
        assert rows['amend-2-denied']['status'] == 'error'
        assert not closeout._updates(rows['amend-2-denied']).get('task_closeout')
        assert closeout._amend_count(task) == 1
        # a.py 在 amend 前写入，amend 后未重复修改，历史衔接后仍为 passed。
        assert task['completion']['layers']['registered_writes'] == {'a.py': 'passed', 'b.py': 'passed'}
        assert task['completion']['layers']['registered_checks'] == {'verify': 'passed', 'verify_2': 'passed'}
        assert turn['view']['status'] == 'completed'


def test_closeout_extra_checks_and_amend_validation_edges(tmp_path):
    """单元测试验证 P1-3/P1-4 参数校验、运行中检查阻塞、增补不覆盖槽位与历史衔接细节。"""
    root = tmp_path / 'project'
    root.mkdir()
    for name in ('a.py', 'b.py', 'c.py', 'blocked.py', 'test_a.py', 'test_b.py'):
        (root / name).write_text('x = 1\n')
    handler = closeout.PrepareTaskCloseout(turn=None)
    # 超过 2 条 extra_checks、空命令、amend 混传 check_argv 或空增补均被 normalize_call 拦截。
    assert handler.normalize_call({
        'reason': 'r', 'stop_when': 's', 'paths': ['a.py'],
        'extra_checks': [['echo', '1'], ['echo', '2'], ['echo', '3']],
    }) is None
    assert handler.normalize_call({
        'reason': 'r', 'stop_when': 's', 'paths': ['a.py'], 'extra_checks': [[]],
    }) is None
    assert handler.normalize_call({
        'reason': 'r', 'stop_when': 's', 'amend': True, 'check_argv': ['pytest'],
    }) is None
    assert handler.normalize_call({'reason': 'r', 'stop_when': 's', 'amend': True}) is None
    assert handler.normalize_call({
        'reason': 'r', 'stop_when': 's', 'retry_check': 'verify_2',
    }) == {'reason': 'r', 'stop_when': 's', 'retry_check': 'verify_2'}

    binding = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    context = {
        'angelos_workspace_binding': {'root': str(root)},
        'angelos_permission_level': 'aleph',
        'agent_authority_revision': 'auth-1',
    }
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 1,
        'requests': [{'message_id': 'q', 'text': '修改 a.py，不要修改 blocked.py'}],
        'tool_calls': [
            {'id': 'r-a', 'name': closeout.READ, 'status': 'ok', 'executed': True,
             'execution_binding': binding, 'data': {'state_updates': {'path': 'a.py'}}},
            {'id': 'r-b', 'name': closeout.READ, 'status': 'ok', 'executed': True,
             'execution_binding': binding, 'data': {'state_updates': {'path': 'b.py'}}},
        ],
    }
    base_scope, err = closeout._resolve_scope_for_task(
        {'paths': ['a.py'], 'test_paths': ['test_a.py']}, task, context)
    assert err == '' and list(base_scope['checks']) == ['verify']

    # 无实质增量、未读文件、被排除路径均返回精确拒因。
    _, err_noop = closeout._resolve_scope_for_task({'amend': True, 'paths': ['a.py']}, task, context, base_scope=base_scope)
    assert '至少需新增一项' in err_noop
    _, err_unread = closeout._resolve_scope_for_task({'amend': True, 'paths': ['c.py']}, task, context, base_scope=base_scope)
    assert '缺少当前任务的读取或补丁回执' in err_unread
    _, err_excluded = closeout._resolve_scope_for_task({'amend': True, 'paths': ['blocked.py']}, task, context, base_scope=base_scope)
    assert '已被用户明确排除' in err_excluded

    # 增补新测试与附加命令时保留原 verify 不被覆盖，依次填入 verify_2 / verify_3；超出 3 条上限则拒绝。
    amended_scope, err_ok = closeout._resolve_scope_for_task(
        {'amend': True, 'paths': ['b.py'], 'test_paths': ['test_b.py'], 'extra_checks': [['python', '-V']]},
        task, context, base_scope=base_scope)
    assert err_ok == ''
    assert amended_scope['paths'] == ['a.py', 'b.py']
    assert amended_scope['test_paths'] == ['test_a.py', 'test_b.py']
    assert amended_scope['checks']['verify'] == base_scope['checks']['verify']
    assert list(amended_scope['checks']) == ['verify', 'verify_2', 'verify_3']
    _, err_overflow = closeout._resolve_scope_for_task(
        {'amend': True, 'paths': ['b.py'], 'test_paths': ['test_b.py'],
         'extra_checks': [['python', '-V'], ['echo', 'ok']]},
        task, context, base_scope=base_scope)
    assert '验收命令总数超过上限' in err_overflow

    # 存在 running / unverified 检查进程时拒绝 amend。
    plan_row = {
        'id': 'plan-1', 'name': closeout.NAME, 'status': 'ok', 'executed': True,
        'execution_binding': binding,
        'data': {'state_updates': {'task_closeout': {
            'binding': closeout._plan_binding(context, base_scope),
            'registration_mode': 'aleph', 'approval_id': None, 'scope': base_scope,
            'text': 'ok', 'created': 1.0,
        }}},
    }
    for active_status in ('running', 'unverified'):
        running_task = {
            **task,
            'tool_calls': [
                *task['tool_calls'],
                plan_row,
                {'id': 'chk-1', 'name': closeout.SHELL, 'status': 'ok', 'executed': True,
                 'execution_binding': binding,
                 'data': {'state_updates': {'closeout_check': {'check': 'verify', 'status': active_status}}}},
            ],
        }
        turn_stub = SimpleNamespace(current=lambda _ctx: (running_task, SimpleNamespace()))
        res = closeout.PrepareTaskCloseout(turn_stub).execute(
            call={'reason': '补范围', 'stop_when': '通过', 'amend': True, 'paths': ['b.py']},
            context=context,
        )
        assert res['status'] == 'blocked' and '尚未终态的登记检查进程' in res['followup_context']
