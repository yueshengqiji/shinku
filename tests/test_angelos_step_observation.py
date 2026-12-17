"""模型请求上的步骤和读取回执；模型脚本只验证供给，文件工具执行真实读写。"""
import json
from hashlib import sha256

import pytest

from test_angelos import post, wait
from test_angelos_task_checkpoint import checkpoint_sdk, latest_receipt
from test_angelos_tool_batches import native_batch, native_final
from test_angelos_workspace_tools import conversation, workbench
from work_state_fixture import plan, visible_work_state


@pytest.mark.parametrize('source_changed', [False, True])
def test_plan_without_references_can_use_read_or_recheck_version_then_patch(tmp_path, source_changed):
    root = tmp_path / 'project'
    root.mkdir()
    target = root / 'settings.py'
    prefix = ''.join(f'# existing edit {i} ' + 'x' * 130 + '\n' for i in range(120))
    target.write_text(prefix + 'mode = 1\n')
    next_action = '根据当前值生成补丁，再检查写入结果。'
    proposal = plan()
    proposal.update(next_action=next_action, hypotheses=['默认值可能已由其他人修改'])

    def respond(payload, count):
        if count == 1:
            return native_batch(('initial', 'read_lines', {'path': target.name, 'line_count': 121}))
        if count == 2:
            preview = json.loads(latest_receipt(payload).split('[host receipt]\n', 1)[1])
            assert preview['evidence_view']['provided_complete'] is False
            assert 'mode = 1' not in preview['data']['state_updates']['text']
            message, finish = native_batch(('plan', 'plan', {'expected_revision': 0, 'plan': proposal}))
            message['tool_calls'][0]['function']['name'] = 'update_work_plan'
            return message, finish
        if count == 3:
            note = visible_work_state(payload['messages'])
            assert note['plan']['next_action'] == next_action
            assert note['step_observation']['tool_call_id'] == 'initial'
            assert note['references'] == []
            if source_changed:
                target.write_text(prefix.replace('existing edit', 'external edit') + 'mode = 2\n')
            return native_batch(('target-line', 'read_lines', {'path': target.name, 'start_line': 121, 'line_count': 1}))
        receipt = json.loads(latest_receipt(payload).rsplit('[host receipt]\n', 1)[1])['data']['state_updates']
        if count == 4:
            note = visible_work_state(payload['messages'])
            assert note['plan']['hypotheses'] == proposal['hypotheses']
            observation = note['step_observation']
            assert observation['step_id'] == note['plan']['current_step']
            assert observation['lines'] == [121, 121] and observation['tool_call_id'] == 'target-line'
            assert observation['reused_read'] is (not source_changed)
            assert observation['sha256'] == sha256(target.read_bytes()).hexdigest()
            assert receipt['text'] == ('mode = 2\n' if source_changed else 'mode = 1\n')
            return native_batch(('preview', 'preview_patch', {'path': target.name,
                'expected_sha256': observation['sha256'], 'edits': [{'old': receipt['text'], 'new': 'mode = 3\n'}]}))
        if count == 5:
            assert 'step_observation' not in visible_work_state(payload['messages'])
            return native_batch(('apply', 'apply_patch', {'path': target.name,
                'expected_sha256': sha256(target.read_bytes()).hexdigest(), 'preview_id': receipt['preview_id']}))
        assert count == 6 and receipt['changed'] is True
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests), workbench(
            tmp_path, None, runtime=runtime, level='aleph') as (client, _, _, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'edit', 'text': '把 settings.py 的 mode 改为 3。'})
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed', result
        assert len(requests) == 6
    expected = prefix.replace('existing edit', 'external edit') if source_changed else prefix
    assert target.read_text() == expected + 'mode = 3\n'


@pytest.mark.parametrize('condition', ['previous_attempt', 'changed_input', 'newer_version', 'wrong_session'])
def test_stale_observation_does_not_steer_current_step(condition):
    from shinku.agent_runtime.work_context import add_read_feedback

    identity = {'task_id': 'task', 'requester': 'owner', 'session': 'one'}
    binding = {**identity, 'attempt': 2}
    version = 'a' * 64
    data = {'path': 'a.py', 'sha256': version, 'start_line': 1, 'end_line': 2, 'reused_read': True}
    call = {'name': 'workspace_read_lines', 'id': 'read', 'status': 'ok', 'executed': True,
            'execution_binding': binding, 'data': {'state_updates': data}}
    task = {**identity, 'execution_attempt': 2, 'tool_calls': [call]}
    view = {'status': 'active', 'plan': plan()}
    file = {'path': 'a.py', 'sha256': version, 'ranges': [[1, 2]]}
    if condition == 'previous_attempt':
        binding['attempt'] = 1
    elif condition == 'wrong_session':
        binding['session'] = 'two'
    elif condition == 'changed_input':
        view['status'] = 'requires_review'
    else:
        file['sha256'] = 'b' * 64
    add_read_feedback(view, task, {'files': [file]})
    assert 'step_observation' not in view
