"""阶段整理只给建议，不改变权限、预算和完成事实；旧原生前缀保持。"""
from types import SimpleNamespace

import pytest

from shinku.agent.investigation import note_investigation, investigation_advisory


def state(enabled=True):
    return SimpleNamespace(context={'angelos_investigation_guidance':enabled,'agent_task_state':{'work_state':{'revision':0}}},
                           progress={},finalization_only=False)


def test_periodic_advice_does_not_disable_tools_or_claim_progress():
    value=state(); invocation=SimpleNamespace(name='workspace_search')
    for _ in range(7): note_investigation(value,invocation,{})
    assert not investigation_advisory(value)
    note_investigation(value,invocation,{})
    advice=investigation_advisory(value)
    assert '具体缺口' in advice and '不是调用次数上限或验收条件' in advice
    assert not value.finalization_only
    for _ in range(3): note_investigation(value,invocation,{})
    assert investigation_advisory(value)==advice
    value.context['agent_task_state']['work_state']['revision']=1
    for _ in range(7): note_investigation(value,invocation,{})
    assert investigation_advisory(value)==advice
    note_investigation(value,invocation,{})
    assert investigation_advisory(value) == advice and not value.finalization_only
    assert value.progress['investigation_checkpoint']['pending'] == 19
    assert '次工具返回' not in advice


def test_waits_plan_tools_and_other_hosts_do_not_advance_counter():
    value=state()
    for _ in range(20):
        note_investigation(value,SimpleNamespace(name='private_shell'),{'waiting':True})
        note_investigation(value,SimpleNamespace(name='update_work_plan'),{})
    assert not value.progress
    value=state(False)
    for _ in range(20): note_investigation(value,SimpleNamespace(name='private_shell'),{})
    assert not value.progress


def test_repeated_receipt_does_not_count_as_new_investigation():
    value=state(); invocation=SimpleNamespace(name='private_shell')
    for _ in range(20):
        note_investigation(value,invocation,{'fingerprint':'same-terminal-receipt','waiting':False})
    assert value.progress['investigation_checkpoint']['calls']==1
    assert not investigation_advisory(value) and not value.finalization_only
    for index in range(7):
        note_investigation(value,invocation,{'fingerprint':f'new-observation-{index}'})
    assert value.progress['investigation_checkpoint']['calls']==8
    assert '具体缺口' in investigation_advisory(value)
    assert not value.finalization_only


def test_mixed_patch_and_shell_need_one_reason_without_changing_business_arguments(monkeypatch):
    from shinku.agent.investigation import continuation_targets, check_continuation, split_reasons
    from shinku.tools.invocation import ToolInvocation
    value = state()
    value.progress['investigation_checkpoint'] = {'pending': 8}
    value.context['agent_task_state']['execution_attempt'] = 1
    monkeypatch.setattr('shinku.agent.investigation._plan_reason', lambda *_: None)
    calls = [ToolInvocation('workspace_apply_patch', {'scope_reason': '已批准的合成修改'}, id='patch'),
             ToolInvocation('private_shell', {'action': 'start', 'command': 'fixture build'}, id='build')]
    _, targets = continuation_targets(value, calls, 'normal', lambda _: 'change')
    assert targets == ['build']
    reasons, clean = split_reasons(calls)
    _, detail = check_continuation(value, clean, targets, reasons)
    assert detail['batch_executed'] is False and detail['retry_with_reason'] is True
    assert detail['target_call_ids'] == ['build'] and detail['reason_count'] == 0
    calls[1].arguments['investigation_reason'] = {'gap': '构建状态尚未核实', 'impact': '决定能否交付产物'}
    reasons, clean = split_reasons(calls)
    assert check_continuation(value, clean, targets, reasons) is None
    assert clean[0].arguments == calls[0].arguments
    assert clean[1].arguments == {'action': 'start', 'command': 'fixture build'}
    for action in ('poll', 'cancel'):
        assert continuation_targets(value, [ToolInvocation('private_shell', {'action': action})],
                                    'normal', lambda _: 'change')[1] == []


def test_reason_schema_explains_conditional_requirement_and_is_stable():
    import copy
    from shinku.agent.investigation import reason_specs
    spec = {'type': 'function', 'function': {'name': 'private_shell', 'parameters': {
        'type': 'object', 'properties': {'command': {'type': 'string'}}}}}
    original = copy.deepcopy(spec)
    handlers = {'private_shell': SimpleNamespace(agent_progress_class='change')}
    result = reason_specs([spec], handlers)
    prop = result[0]['function']['parameters']['properties']['investigation_reason']
    assert 'scope_reason' in prop['description'] and 'poll/cancel 不需要' in prop['description']
    assert prop['required'] == ['gap', 'impact'] and prop['properties']['gap']['minLength'] == 1
    assert 'required' not in result[0]['function']['parameters']
    assert reason_specs([spec], handlers) == result and spec == original


def test_receipt_dedup_survives_resume_without_disabling_tools():
    import copy
    first=state();call=SimpleNamespace(name='workspace_read_lines')
    note_investigation(first,call,{'fingerprint':'original'})
    resumed=state();resumed.progress=copy.deepcopy(first.progress)
    note_investigation(resumed,call,{'fingerprint':'original'})
    assert resumed.progress['investigation_checkpoint']['calls']==1
    assert first.progress==resumed.progress


@pytest.mark.parametrize('second_reason', ['absent', 'duplicate', 'distinct'])
def test_reason_is_bound_to_one_native_batch_and_visible_before_dispatch(tmp_path, monkeypatch, second_reason):
    from threading import Event
    from test_angelos_task_checkpoint import checkpoint_sdk, assert_client_rendering
    from test_angelos_tool_batches import native_batch, native_final, native_read
    from test_angelos_workspace_tools import conversation, send, workbench
    from test_angelos import wait
    from shinku.tools.workspace import WorkspaceAccess

    root = tmp_path / 'project'
    root.mkdir()
    names = [f'{index}.md' for index in range(10)]
    for name in names:
        (root / name).write_text(name)
    entered, release = Event(), Event()
    real_read = WorkspaceAccess.read

    def read(access, path):
        if access.root == root and path == names[8]:
            entered.set()
            assert release.wait(5)
        return real_read(access, path)
    monkeypatch.setattr(WorkspaceAccess, 'read', read)
    reason = {'gap': '版本检查的位置待核实', 'impact': '它决定要修改哪个入口'}

    def respond(payload, count):
        if count in (1, 2):
            return native_batch(*(native_read(name) for name in names[(count-1)*4:count*4]))
        if count == 3:
            tools = {tool['function']['name']: tool['function'] for tool in payload['tools']}
            assert 'investigation_reason' in tools['workspace_read_lines']['parameters']['properties']
            assert any('investigation_reason' in str(row.get('content')) for row in payload['messages'])
            return native_batch(('missing1', 'read_lines', {'path': names[8]}),
                                ('missing2', 'read_lines', {'path': names[9]}))
        if count == 4:
            replies = [row for row in payload['messages'] if row.get('tool_call_id') in ('missing1', 'missing2')]
            assert len(replies) == 2 and all('investigation_reason_required' in row['content'] for row in replies)
            assert all('本批所有工具均未执行' in row['content'] and 'retry_with_reason' in row['content'] for row in replies)
            second = {'path': names[9]}
            if second_reason == 'duplicate':
                second['investigation_reason'] = reason.copy()
            elif second_reason == 'distinct':
                second['investigation_reason'] = {'gap': '确认配置继承关系', 'impact': '决定配置应写在哪一层'}
            return native_batch(('permitted1', 'read_lines', {'path': names[8], 'investigation_reason': reason}),
                                ('permitted2', 'read_lines', second))
        assert count == 5
        return native_final()

    with checkpoint_sdk(respond, explain_discovery=False) as (runtime, requests), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        try:
            assert entered.wait(5)
            turn = client.get(f'/angelos/api/conversations/{cid}/turns/turn').json()['turn']
            updates = turn['live_progress']['updates']['rows']
            row, = [row for row in updates if row.get('source') == 'host_investigation']
            assert row['calls'] == ['permitted1', 'permitted2']
            assert all(text in row['text'] for text in reason.values())
            assert row['text'].count(reason['gap']) == 1
            if second_reason == 'distinct':
                assert '确认配置继承关系' in row['text']
                assert [item['calls'] for item in row['reasons']] == [['permitted1'], ['permitted2']]
            assert_client_rendering(turn, row['text'])
        finally:
            release.set()
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        assert len(requests) == 5 and task['budget']['tools'] == 10
        assert task['progress']['investigation_updates'] == [row]
        assert [item['executed'] for item in task['tool_calls'][-4:]] == [False, False, True, True]
        assert task['tool_calls'][-2]['arguments'] == {'path': names[8]}


@pytest.mark.parametrize('response', ['final', 'deny_twice', 'plan', 'plan_partial'])
def test_investigation_next_decision_in_workbench(tmp_path, response):
    from test_angelos_tool_batches import native_batch, native_final, native_read
    from test_angelos_task_checkpoint import checkpoint_sdk
    from test_angelos_workspace_tools import conversation, send, workbench
    from test_angelos import wait
    from work_state_fixture import plan

    root = tmp_path / 'project'
    root.mkdir()
    for index in range(9):
        (root / f'{index}.md').write_text(f'fixture {index}')

    def respond(payload, count):
        if count <= 2:
            return native_batch(*(native_read(f'{i}.md') for i in range(4*(count-1), 4*count)))
        if response in ('plan', 'plan_partial') and count == 3:
            proposal = dict(plan(), blocker='配置继承尚未确定', decisions=['由继承关系决定修改位置'])
            message, finish = native_batch(('plan', 'plan', {'expected_revision': 0, 'plan': proposal}))
            message['tool_calls'][0]['function']['name'] = 'update_work_plan'
            return message, finish
        if response == 'deny_twice' or response in ('plan', 'plan_partial') and count == 4:
            args = {'path': '8.md'}
            if response in ('plan_partial', 'deny_twice') and count == 4:
                args['investigation_reason'] = {'gap': '确认配置的读取入口'}
            return native_batch((f'read-{count}', 'read_lines', args))
        return native_final()

    with checkpoint_sdk(respond, explain_discovery=False) as (runtime, requests), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        if response == 'final':
            assert len(requests) == 3 and task['stop_reason'] == 'reply_delivered'
            assert not task['progress'].get('investigation_updates')
        elif response == 'deny_twice':
            assert len(requests) == 4 and task['stop_reason'] == 'investigation_reason_required'
            assert task['budget']['tools'] == 8
            missing, incomplete = [row['data'] for row in task['tool_calls'][-2:]]
            assert missing['reason_count'] == 0 and missing['issues'] == []
            assert incomplete['reason_count'] == 1 and incomplete['issues'] == [
                {'call_id': 'read-4', 'missing_fields': ['impact'], 'kind': 'missing_fields'}]
            assert all(row['executed'] is False for row in task['tool_calls'][-2:])
        else:
            assert len(requests) == 5 and task['stop_reason'] == 'reply_delivered'
            reason, = task['progress']['investigation_updates']
            assert reason['calls'] == ['read-4'] and reason['plan_revision'] == 1
            expected_gap = '确认配置的读取入口' if response == 'plan_partial' else '配置继承尚未确定'
            assert expected_gap in reason['text'] and '由继承关系决定修改位置' in reason['text']
            assert '计划 v1' in reason['text']
            assert reason['reasons'][0]['fields_from_plan'] == (['impact'] if response == 'plan_partial' else ['gap', 'impact'])
            assert task['progress']['investigation_checkpoint']['used_plan'] == 1
            assert 'pending' not in task['progress']['investigation_checkpoint']


def test_pending_reason_survives_restart_and_old_input_only_keeps_public_history():
    from shinku.agent.investigation import restore_investigation
    value = state()
    task = value.context['agent_task_state']
    task['requests'] = [{'message_id': 'first'}]
    for index in range(8):
        note_investigation(value, SimpleNamespace(name='workspace_search'), {'fingerprint': str(index)})
    value.progress['investigation_updates'] = [{'id': 'earlier', 'text': '上一段调查的理由'}]
    restored = state()
    restored.context['agent_task_state']['requests'] = task['requests']
    restore_investigation(restored, value.progress)
    assert restored.progress == value.progress
    changed = state()
    changed.context['agent_task_state']['requests'] = [{'message_id': 'next'}]
    restore_investigation(changed, value.progress)
    assert changed.progress == {'investigation_updates': value.progress['investigation_updates']}


def test_approved_resume_cannot_use_another_batch_reason(monkeypatch):
    from shinku.agent.loop import AgentLoop
    from shinku.angelos import tool_batches
    from shinku.tools.invocation import ToolInvocation

    monkeypatch.setattr(tool_batches, 'tool_batch_enabled', lambda context: True)
    context = {'angelos_investigation_guidance': True, 'agent_task_state': {
        'requests': [{'message_id': 'input', 'text': '查一下来源'}],
        'progress': {'investigation_checkpoint': {'pending': 8, 'input': 'input',
                                                   'admitted_ids': ['another-call']}}}}
    loop = AgentLoop(planner=lambda **_: pytest.fail('已拒绝的恢复不应启动模型'), handlers={})
    call = ToolInvocation('workspace_read_lines', {'path': 'source.py'}, id='new-call')
    result = loop.run(task_id='fixture', context=context, approved_invocations=[call])
    assert result.status == 'blocked' and result.reason == 'investigation_reason_required'
    assert not result.tool_envelopes
