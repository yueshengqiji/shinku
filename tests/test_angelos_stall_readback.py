"""复现收尾前源码被压缩，以及一批读取跨越提醒和停止线；只用隔离工作台。"""

import pytest

from shinku.angelos import task_closeout as closeout
from shinku.angelos.stall import NOTICE
from shinku.llm import context_compaction
from shinku.llm.working_context import WorkingContextPolicy
from test_angelos import post, wait
from test_angelos_task_checkpoint import checkpoint_sdk
from test_angelos_task_closeout import ProcessShell, install_shell, make_workspace, preview, tool, receipt
from test_angelos_tool_batches import native_batch, native_final
from test_angelos_workspace_tools import conversation, workbench
from test_context_compaction import Summarizer


@pytest.mark.parametrize('next_decision', ['patch', 'reread', 'parallel-reread'])
def test_closeout_restores_lines_and_delivers_warning_before_stopping(tmp_path, monkeypatch, next_decision):
    root = tmp_path / 'project'
    make_workspace(root)
    install_shell(monkeypatch, ProcessShell(), 60)
    target = closeout.TARGETS[0]
    lines = [f'# stored line {i:04} fixture' + ' source' * 12 for i in range(1, 31)]
    file = root / target
    file.write_text('\n'.join(lines) + '\n')
    (root / closeout.TARGETS[1]).write_text('# distinct second target\n')
    compactor = context_compaction.ContextCompactor(Summarizer(), aware=True, working_policy=WorkingContextPolicy())
    # 只控制整理发生的时间。实际摘要投影、SDK 请求、回执和文件工具走正式实现。
    def compact(wire, bundle, current_index):
        if any(m.get('tool_call_id') == 'register' for m in wire['messages']) and not compactor.status('test').get('compacted'):
            compactor.request('test', '整理已读源码')
        return compactor.project(wire, bundle, current_index, 'test')
    monkeypatch.setattr(context_compaction, 'compact_payload', compact)

    def read(key, start, count):
        return (key, 'read_lines', {'path': target, 'start_line': start, 'line_count': count})
    def other(key):
        return (key, 'read_lines', {'path': closeout.TARGETS[1], 'start_line': 1, 'line_count': 1})
    snapshots = []
    def respond(payload, n):
        snapshot = service.task_store.candidates(requester=host.requester, session='angelos:' + cid)[0]
        snapshots.append(snapshot.get('progress', {}).copy())
        if n == 1:
            return native_batch(read('seed', 1, 30), other('second-seed'))
        if n == 2:
            return tool('register', closeout.NAME, {'reason': '修改目标已明确', 'stop_when': '完成登记检查'})
        text = '\n'.join(m.get('content') or '' for m in payload['messages'])
        if n == 3:
            assert lines[3] not in text and 'seed' not in {m.get('tool_call_id') for m in payload['messages']}
            assert snapshots[-1]['last_event']['neutral_reason'] == 'closeout_registered'
            return native_batch(read('recover', 3, 8), other('recover-second'))
        if n == 4:
            assert lines[3] in text
            assert snapshots[-1]['last_event']['neutral_reason'] == 'restored_source_lines'
            assert snapshots[-1]['stalled'] == 0
            # 三条均已可见，先将停滞计数推到 3。
            return native_batch(*(read(f'repeat-{i}', i, 1) for i in (3, 4, 5)))
        if n == 5:
            assert snapshots[-1]['stalled'] == 3
            if next_decision == 'parallel-reread':
                return native_batch(read('parallel-repeated', 4, 1), other('parallel-second'))
            return native_batch(*(read(f'batch-{i}', i, 1) for i in (6, 7, 8, 9)))
        if n == 6:
            assert {'role': 'user', 'content': NOTICE} in payload['messages']
            if next_decision == 'parallel-reread':
                assert snapshots[-1]['stalled'] == 5
            else:
                assert 'stall_batch_deferred' in text and snapshots[-1]['stalled'] == 6
            if next_decision != 'patch':
                return native_batch(read('again', 3, 1))
            return tool('preview', 'workspace_preview_patch', preview(root, target, lines[3], '# changed'))
        if n == 7:
            args = preview(root, target, lines[3], '# changed')
            return tool('apply', 'workspace_apply_patch', {'path': target, 'expected_sha256': args['expected_sha256'],
                        'preview_id': receipt(payload)['preview_id']})
        return native_final()
    failures = []
    def checked_response(payload, n):
        try:
            return respond(payload, n)
        except Exception as exc:
            failures.append(exc)
            raise
    try:
        with checkpoint_sdk(checked_response) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
                client, service, host, _):
            cid = conversation(client, root)
            post(client, f'/conversations/{cid}/messages', {'request_key': 'case', 'text': '执行 CLI6-A2'})
            turn = wait(client, cid)['turns'][0]
            task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
            if failures:
                raise failures[0]
            if next_decision != 'patch':
                assert task['stop_reason'] == 'no_progress'
            else:
                assert '# changed' in file.read_text(), task.get('stop_reason')
            assert len(snapshots) == (8 if next_decision == 'patch' else 6)
            if next_decision != 'parallel-reread':
                assert next(r for r in task['tool_calls'] if r['id'] == 'batch-9')['executed'] is False
    finally:
        compactor.db.close()


def test_partial_return_and_second_compaction_do_not_renew_line_credit(monkeypatch):
    import json
    from types import SimpleNamespace
    from shinku.angelos import stall

    path = closeout.TARGETS[0]
    plan = {'id': 'registered', 'data': {'state_updates': {'task_closeout': {'binding': {'scope': 'test'}}}}}
    monkeypatch.setattr(stall, 'active_plan', lambda task, context: plan)
    history = SimpleNamespace(decision_contents=('already visible line',), receipts={})
    state = SimpleNamespace(native_tool_history=history, progress={}, context={'agent_task_state': {'execution_attempt': 1}})
    raw = 'already visible line\nfirst missing line\nsecond missing line\n'
    updates = {'path': path, 'sha256': 'a'*64, 'start_line': 5, 'end_line': 7, 'text': raw, 'reused_read': True}
    call = SimpleNamespace(id='cache', name=closeout.READ)
    result = SimpleNamespace(status='ok', executed=True, data={'state_updates': updates})
    def rendered(length):
        packet = {'data': {'state_updates': {**updates, 'text': raw[:length]+'[预览截断]'}},
                  'evidence_view': {'field_ranges': {'text': {'end': length}}}}
        return '[工具结果；正文为预览]\n\n[host receipt]\n' + json.dumps(packet, ensure_ascii=False)
    history.receipts['cache'] = rendered(raw.index('second missing') + 3)
    assert stall.neutral_observation(state, call, result) == 'restored_source_lines'
    key = path + '@' + 'a'*64
    assert state.progress['closeout_readback']['ranges'][key] == [[6, 6]]
    # 同一内容再次移出输入不会清空已取回范围；之后只有上次没供全的行可再登记。
    assert stall.neutral_observation(state, call, result) == ''
    history.receipts['cache'] = rendered(len(raw))
    assert stall.neutral_observation(state, call, result) == 'restored_source_lines'
    assert state.progress['closeout_readback']['ranges'][key] == [[6, 7]]
    assert stall.neutral_observation(state, call, result) == ''


def test_failed_command_redirects_first_repeat_and_allows_admitted_mixed_batch(tmp_path, monkeypatch):
    """真实工作区重读、子进程退出码、材料留存及 SDK 投影共同覆盖线上混合批次。"""
    import json
    import shlex
    import sys

    class OutputShell(ProcessShell):
        agent_resume_session = None  # 复现模型显式 poll 的原始调用顺序。

        def execute(self, **kwargs):
            result = super().execute(**kwargs)
            updates = result['state_updates']
            process = self.sessions[updates['execution_session']['session_id']][2]
            updates.update(stdout=process.stdout.decode(), stderr=process.stderr.decode())
            return result

    root = tmp_path / 'project'
    root.mkdir()
    (root / 'source.py').write_text(''.join(f'x = {i}\n' for i in range(30)))
    (root / 'other.py').write_text('distinct = True\n')
    shell = OutputShell()
    install_shell(monkeypatch, shell, 60)
    def read(key, start, count=1):
        return key, 'read_lines', {'path': 'source.py', 'start_line': start, 'line_count': count}
    def start(code):
        return {'action': 'start', 'cwd': str(root), 'timeout_seconds': 5, 'confirm': True, 'command': shlex.join([sys.executable, '-c', code])}

    errors = []
    def respond(payload, n):
        try:
            receipts = {m['tool_call_id']: m['content'] for m in payload['messages'] if m['role'] == 'tool'}
            if n == 1:
                return native_batch(read('seed', 1, 30))
            if n == 2:
                return tool('start-failure', 'private_shell',
                            start("print('a'*9000); print('fixture assertion permission EXPECTED_MISSING'); raise SystemExit(1)"))
            if n == 3:
                return tool('failed-check', 'private_shell', {'action': 'poll', 'session_id': 'check-1', 'cursor': 0})
            if n in (4, 5):
                # 指针指向执行失败的 poll。
                failed_id, failed_receipt = next((key, value) for key, value in receipts.items()
                                                  if value.startswith('[失败命令回执]'))
                feedback = '\n'.join(m.get('content', '') or '' for m in payload['messages'] if m['role'] == 'user')
                assert '宿主诊断分类：permission' not in feedback and '退出码为 1' in feedback
                pointer = json.loads(failed_receipt.splitlines()[0].split('] ', 1)[1])
                assert pointer['tool_call_id'] == failed_id != 'start-failure'
                assert pointer['returncode'] == 1 and pointer['reader'] == 'task_material_read'
                if n == 4:
                    return native_batch(('fresh', 'read_lines', {'path': 'other.py'}), read('old-a', 2), read('old-b', 3))
                hint = receipts['old-a'].split('[工具结果]')[0]
                assert '"start_line": 2' in hint and '"end_line": 2' in hint
                assert failed_id in hint and 'fixture assertion permission EXPECTED_MISSING' in hint
                assert pointer['material_reference'].startswith('tm:') and pointer['material_reference'] in hint
                assert '没有新增行' in receipts['old-b'] and 'EXPECTED_MISSING' not in receipts['old-b']
                return native_batch(*(read(f'repeat-{i}', i) for i in (4, 5, 6, 7)))
            if n == 6:
                assert {'role': 'user', 'content': NOTICE} in payload['messages']
                args = start("print('ok')")
                args['investigation_reason'] = {'gap': '修正后的命令尚未验证', 'impact': '决定能否报告故障已解决'}
                message, finish = native_batch(read('one-more-read', 8), ('corrected-check', 'shell', args))
                message['tool_calls'][1]['function']['name'] = 'private_shell'
                return message, finish
            if n == 7:
                assert 'stall_batch_deferred' not in receipts['corrected-check']
                return tool('successful-check', 'private_shell', {'action': 'poll', 'session_id': 'check-2', 'cursor': 0})
            if n == 8:
                return native_batch(read('after-success', 9))
            assert n == 9 and '失败命令' not in receipts['after-success'] and 'failed-check' not in receipts['after-success']
            return native_final()
        except Exception as exc:
            errors.append(exc)
            raise

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'redirect', 'text': '执行已登记的测试并回报结果'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
    if errors:
        raise errors[0]
    assert len(shell.commands) == 2 and shell.polls == ['check-1', 'check-2'], task.get('stop_reason')
    assert task['stop_reason'] != 'no_progress'


def test_host_polled_failure_keeps_its_own_material_reference(tmp_path, monkeypatch):
    import shlex
    import sys

    root = tmp_path / 'project'
    root.mkdir()
    (root / 'file.py').write_text('a = 1\nb = 2\n')
    shell = ProcessShell()
    install_shell(monkeypatch, shell, 30)
    seen = []
    def respond(payload, n):
        if n == 1:
            return native_batch(('seed', 'read_lines', {'path': 'file.py', 'line_count': 2}))
        if n == 2:
            return tool('start', 'private_shell', {'action': 'start', 'cwd': str(root), 'timeout_seconds': 5,
                'command': shlex.join([sys.executable, '-c', "print('f'*9000); raise SystemExit(1)"])})
        if n == 3:
            return native_batch(('cached', 'read_lines', {'path': 'file.py', 'line_count': 1}))
        seen.extend(m['content'] for m in payload['messages'] if m.get('tool_call_id') == 'cached')
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'auto', 'text': '执行检查并回报。'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
    assert len(seen) == 1 and shell.polls == ['check-1']
    poll = next(row for row in task['tool_calls'] if row.get('arguments', {}).get('action') == 'poll')
    assert poll['id'] in seen[0] and poll['material_reference']['reference'] in seen[0]


def test_stall_closeout_readback_follows_dynamic_active_plan_paths_and_test_paths(monkeypatch):
    """验证 stall.py 联动：按当前动态 active_plan 登记的可读路径（paths + test_paths）判定重读与中性取回。"""
    import json
    from types import SimpleNamespace
    from shinku.angelos import stall

    scope = {
        'stage': 'task',
        'paths': ['src/custom_mod.py'],
        'test_paths': ['tests/test_custom_mod.py'],
        'checks': {},
    }
    plan = {
        'id': 'dynamic-plan',
        'data': {'state_updates': {'task_closeout': {'binding': {'scope': 'dyn-1'}, 'scope': scope}}},
    }
    monkeypatch.setattr(stall, 'active_plan', lambda task, context: plan)
    history = SimpleNamespace(decision_contents=('visible header',), receipts={})
    context = {
        'agent_task_state': {'execution_attempt': 1},
        'angelos_workspace_binding': {'root': '/fixture'},
    }
    state = SimpleNamespace(native_tool_history=history, progress={}, context=context)

    # repeatable_closeout_read 只放行当前动态计划登记的写入目标与测试文件，不再误放行未登记或旧硬编码路径。
    for allowed_path in ('src/custom_mod.py', 'tests/test_custom_mod.py'):
        inv = SimpleNamespace(name=closeout.READ, arguments={'path': allowed_path})
        assert stall.repeatable_closeout_read(state, inv) is True
    for denied_path in ('src/unrelated.py', closeout.TARGETS[0]):
        inv = SimpleNamespace(name=closeout.READ, arguments={'path': denied_path})
        assert stall.repeatable_closeout_read(state, inv) is False

    # neutral_observation 同步覆盖动态登记的源码与测试文件，拦截未登记路径。
    raw = 'visible header\nmissing dynamic line\n'
    for idx, target_path in enumerate(('src/custom_mod.py', 'tests/test_custom_mod.py'), 1):
        updates = {'path': target_path, 'sha256': 'b' * 64, 'start_line': 1, 'end_line': 2,
                   'text': raw, 'reused_read': True}
        packet = {'data': {'state_updates': updates}}
        cid = f'dyn-read-{idx}'
        history.receipts[cid] = '[工具结果]\n\n[host receipt]\n' + json.dumps(packet, ensure_ascii=False)
        call = SimpleNamespace(id=cid, name=closeout.READ)
        result = SimpleNamespace(status='ok', executed=True, data={'state_updates': updates})
        assert stall.neutral_observation(state, call, result) == 'restored_source_lines'

    unrelated_updates = {'path': 'src/unrelated.py', 'sha256': 'c' * 64, 'start_line': 1, 'end_line': 2,
                         'text': raw, 'reused_read': True}
    history.receipts['dyn-unrelated'] = '[工具结果]\n\n[host receipt]\n' + json.dumps(
        {'data': {'state_updates': unrelated_updates}}, ensure_ascii=False)
    assert stall.neutral_observation(
        state,
        SimpleNamespace(id='dyn-unrelated', name=closeout.READ),
        SimpleNamespace(status='ok', executed=True, data={'state_updates': unrelated_updates}),
    ) == ''

    # 无 active_plan 时保持拒绝。
    monkeypatch.setattr(stall, 'active_plan', lambda task, context: None)
    assert stall.repeatable_closeout_read(state, SimpleNamespace(name=closeout.READ, arguments={'path': 'src/custom_mod.py'})) is False
