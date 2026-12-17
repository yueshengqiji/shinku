"""工作台实链路。只有模型决策是合成的，不接触线上会话或模型。"""
import json

import pytest

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.angelos.task_snapshot import task_snapshot
from shinku.angelos_cli.display import snapshot_lines
from shinku.llm.native_messages import NativeProtocolError
from test_agent_reply_delivery import native_sdk
from test_angelos import post, wait
from test_angelos_tool_batches import native_batch, native_final
from test_angelos_workspace_tools import call, conversation, final, workbench


def submit(client, service, host, cid, key, text):
    post(client, '/conversations/' + cid + '/messages', {'request_key': key, 'text': text})
    turn = wait(client, cid)['turns'][-1]
    return service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)


def tool(name, **arguments):
    return {'tool_call': {'type': name, **arguments}}


def test_interruption_topic_switch_and_material_reuse(tmp_path):
    (tmp_path / 'sample.txt').write_text('ORIGINAL_DATA\n')
    contexts = []

    def respond(kw, n, service):
        if n == 1:
            return call('read_lines', path='sample.txt')
        if n == 2:
            raise NativeProtocolError('context_summary_failed')
        if n in (3, 4):
            contexts.append(json.loads(kw['user_prompt'].splitlines()[1])['work_items'])
            if n == 3:
                return final()
            return tool('link_prior_request', prior_turn_id='first', progress='原文件已检查', pending='核对细节')
        if n == 5:
            return tool('task_material_read', reference=ref, length=1024)
        if n == 6:
            assert 'ORIGINAL_DATA' in kw['user_prompt']
            return tool('link_prior_request', work_status='paused', pending='等待下一轮')
        if n == 8:
            return tool('link_prior_request', prior_turn_id='followup', work_status='completed', pending='')
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        def send(key, text):
            return submit(client, service, host, cid, key, text)
        first = send('first', '分析文件中的数据')
        assert first['status'] == 'failed'
        ref = first['tool_calls'][0]['material_reference']['reference']
        original = service.materials._record(ref, first)
        other = send('other', '讨论其他话题')
        assert other['work_item']['id'] != first['work_item']['id']
        follow = send('followup', '回到最早那件事')
        assert follow['status'] == 'completed', follow['stop_reason']
        assert len(calls) == 7
        assert all(c['candidates'][0]['observations']['items'][0]['reference'] == ref for c in contexts)
        assert 'ORIGINAL_DATA' not in str(contexts)
        assert follow['work_item']['id'] == first['work_item']['id']
        assert follow['work_item']['status'] == 'paused'
        assert follow['work_item']['previous_task_id'] == first['task_id']
        assert follow['work_item']['progress'] == '原文件已检查'
        assert follow['execution_attempt'] == 1 and follow['task_id'] != first['task_id']
        assert [c['status'] for c in follow['tool_calls']] == ['ok'] * 3
        [page] = service.materials.read_receipts(follow)
        assert page['source_task_id'] == first['task_id'] and page['consumer_task_id'] == follow['task_id']
        assert page['provided'] and page['historical_only'] and 'ORIGINAL_DATA' in page['content']
        assert service.materials.limits(first)['reads'] == 0 and service.materials.limits(follow)['reads'] == 1
        assert service.materials._record(ref, first) == original
        assert not any(row['reference'] == ref for row in follow['material_package']['items'])
        with pytest.raises(AgentBoundaryError, match='material_reference_not_in_task'):
            service.materials.resolve(ref, task=follow, still_authorized=lambda: True)
        facts = task_snapshot(follow, {}, {}, follow['tool_calls'], None)
        assert facts['work_item_projection']['references'] == [ref]
        assert facts['reused_materials'][0]['source_task_id'] == first['task_id']
        assert ref in snapshot_lines(facts)['材料复用']
        last = send('last', 'finish it')
        assert last['work_item']['status'] == 'completed'
        assert last['work_item']['id'] == first['work_item']['id']
        assert last['work_item']['previous_task_id'] == follow['task_id']
        assert last['work_item']['pending'] == ''
        assert service.task_store.read_current(first['task_id'], requester=host.requester,
                                               session='angelos:' + cid) == first


@pytest.mark.parametrize('boundary', ['conversation', 'workspace', 'revoked', 'expired', 'forgotten', 'blocked'])
def test_foreign_or_unavailable_material_stays_unreadable(tmp_path, boundary, monkeypatch):
    (tmp_path / 'source').write_text('ORIGINAL_DATA')
    def respond(kw, n, service):
        if n == 1:
            return call('read_lines', path='source')
        if n == 2:
            return {**final(), 'task_outcome': 'partial'}
        if n == 3:
            return tool('task_material_read', reference=ref, length=1024)
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        first = submit(client, service, host, cid, 'first', 'inspect')
        ref = first['tool_calls'][0]['material_reference']['reference']
        if boundary == 'conversation':
            wid = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['workspaceId']
            cid = post(client, '/conversations', {'workspaceId': wid})['conversation']['id']
        elif boundary == 'workspace':
            ws = post(client, '/workspaces', {'name': 'second', 'path': str(tmp_path)})['workspace']
            post(client, '/conversations/' + cid, {'workspaceId': ws['id']})
        elif boundary == 'revoked':
            service.materials.revoke(ref, task=first)
        elif boundary == 'expired':
            clock = service.task_store.clock
            service.task_store.clock = lambda: clock() + 3601
        elif boundary == 'forgotten':
            from types import SimpleNamespace
            store = SimpleNamespace(source_forgotten=lambda *args: True,
                                    forgotten_tasks=lambda principal, workspace, session, ids: set(ids))
            monkeypatch.setattr(service, 'agent_memory', SimpleNamespace(store=store), raising=False)
        elif boundary == 'blocked':
            host.permissions.select('zayin', host.permissions.revision)
        follow = submit(client, service, host, cid, 'next', 'continue')
        assert follow['status'] == 'completed', follow['stop_reason']
        assert 'ORIGINAL_DATA' not in calls[2]['user_prompt'] + calls[3]['user_prompt']
        if boundary in ('forgotten', 'workspace', 'conversation', 'blocked'):
            assert 'inspect' not in str(calls[2]['history_turns'])
        elif boundary == 'expired':
            assert 'inspect' in str(calls[2]['history_turns'])
        assert follow['tool_calls'][0]['status'] != 'ok'
        assert not service.materials.read_receipts(follow)


def test_native_wire_cross_task_read_and_stable_prefix(tmp_path):
    (tmp_path / 'source').write_text('WIRE_ORIGINAL')
    wires = []
    def respond(wire, index):
        wires.append(wire['messages'])
        if index == 1:
            return native_batch(('inspect', 'read_lines', {'path': 'source', 'start_line': 1, 'line_count': 1}))
        if index == 2:
            return {'role': 'assistant', 'content': json.dumps({
                'kind': 'final', 'text': '尚待核对', 'task_outcome': 'partial'})}, 'stop'
        if index == 3:
            return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'page', 'type': 'function',
                'function': {'name': 'task_material_read', 'arguments': json.dumps({
                    'reference': ref, 'length': 1024})}}]}, 'tool_calls'
        return native_final()

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, tmp_path)
        first = submit(client, service, host, cid, 'prior', 'Inspect source')
        ref = first['tool_calls'][0]['material_reference']['reference']
        follow = submit(client, service, host, cid, 'second', 'Inspect the same evidence')
        assert follow['status'] == 'completed', follow['stop_reason']
        assert len(wires) == 4
        assert ref in str(wires[2]) and 'WIRE_ORIGINAL' not in str(wires[2])
        assert wires[3][:len(wires[2])] == wires[2]
        assert 'WIRE_ORIGINAL' in str(wires[3])
        assert service.materials.read_receipts(follow)[0]['provided']
        # 原件可跨目标读取，读取不等于模型已选择同一目标。
        assert follow['work_item']['id'] != first['work_item']['id']


def test_multiple_goals_switch_and_link_only_round_keeps_previous_evidence(tmp_path):
    (tmp_path / 'a').write_text('ALPHA')
    (tmp_path / 'b').write_text('BETA')
    snapshots = []

    def respond(kw, n, service):
        if n in (1, 3):
            return call('read_lines', path='a' if n == 1 else 'b')
        if n in (2, 4):
            return {**final(), 'task_outcome': 'partial'}
        if n == 5:
            snapshots.append(json.loads(kw['user_prompt'].splitlines()[1])['work_items'])
            return tool('link_prior_request', prior_turn_id='one', pending='compare')
        if n == 7:
            snapshots.append(json.loads(kw['user_prompt'].splitlines()[1])['work_items'])
            return tool('read_work_context', view='work_items', turn_id='two')
        if n == 8:
            assert second_ref in kw['user_prompt']
            return tool('link_prior_request', prior_turn_id='two', work_status='abandoned')
        if n == 10:
            snapshots.append(json.loads(kw['user_prompt'].splitlines()[1])['work_items'])
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, tmp_path)
        def send(key):
            return submit(client, service, host, cid, key, 'same text')
        first, second = send('one'), send('two')
        second_ref = second['tool_calls'][0]['material_reference']['reference']
        third = send('three')
        assert third['work_item']['id'] == first['work_item']['id']
        fourth = send('four')
        assert fourth['work_item']['id'] == second['work_item']['id']
        assert fourth['work_item']['status'] == 'abandoned'
        assert send('five')['status'] == 'completed'
        assert [c['turn_id'] for c in snapshots[0]['candidates']] == ['two', 'one']
        current = snapshots[1]['candidates'][0]
        assert current['turn_id'] == 'three' and current['pending'] == 'compare'
        assert current['observations']['source_task_id'] == first['task_id']
        assert current['observations']['items'][0]['reference'] == first['tool_calls'][0]['material_reference']['reference']
        assert all(c['id'] != second['work_item']['id'] for c in snapshots[-1]['candidates'])


def test_work_item_navigation_yields_to_current_input_budget():
    from shinku.agent_runtime.context import _bounded_execution_parts
    payload = {'requests': ['new objective'], 'work_items': {'candidates': ['x' * 5000]}}
    prompt = _bounded_execution_parts(payload, [], '', max_bytes=3000).user_prompt
    assert 'new objective' in prompt and 'work_items' not in prompt


def test_default_workspace_carries_named_goal_without_tool_outputs(tmp_path):
    seen = []
    def respond(kw, n, service):
        if n == 1:
            return tool('link_prior_request', progress='已看第一部分', pending='核对其余部分')
        if n == 3:
            seen.append(json.loads(kw['user_prompt'].splitlines()[1])['work_items'])
            return tool('link_prior_request', prior_turn_id='first')
        return final()
    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client)
        first = submit(client, service, host, cid, 'first', '分两次讨论')
        last = submit(client, service, host, cid, 'last', '接上次')
        assert last['work_item']['id'] == first['work_item']['id']
        assert seen[0]['candidates'][0]['pending'] == '核对其余部分'
        assert not seen[0]['candidates'][0]['observations']['items']
