"""宿主输入分版本，覆盖真实原生消息准备、压缩边界、重启和用户追加条件。"""
import copy
import json
from types import SimpleNamespace

import pytest

from shinku.agent.loop import AgentState
from shinku.agent.native_history import prepare_native_request
from shinku.llm.context_compaction import ContextCompactor
from shinku.llm.supplied_inputs import SuppliedInputs, input_delta, _apply_delta
from shinku.llm.working_context import WorkingContextPolicy
from test_context_compaction import Summarizer, bundle
from test_working_context import native_group, unknown_window


def fields(refs, **changes):
    return {'workspace_instructions': 'UNCHANGED_WORKSPACE_RULE' * 100,
            'authorization': {'access':'read'}, 'supplied_materials': {
                'source_count':len(refs),
                'items':[{'reference':key, 'content':'actual material ' + key} for key in refs]}, **changes}


def patch_body(text):
    return json.loads(text.split('\n', 1)[1])


@pytest.mark.parametrize('old, new', [
    (fields(['a','b']), fields(['a','b','c','d'])),
    (fields(['a','b','c']), fields(['c','a'])),
    (fields(['b','a']), fields(['b','c','a'])),
    (fields(['a','b']), fields([])),
    (fields(['a']), fields(['a','b'], authorization={})),
    (fields([]), {'source_data':[False, 1]}),
    ({'source_data':[1]}, {'source_data':[True]}),
    (fields(['a','a']), fields(['b','b'])),
    (fields(['a']), fields(['a'], supplied_materials={'items':[{'reference':'a','content':'revised'}]})),
])
def test_field_and_reference_updates_are_lossless(old, new):
    base, current = map(SuppliedInputs.from_fields, (old, new))
    delta = input_delta(base, base, current)
    assert 'UNCHANGED_WORKSPACE_RULE' not in delta
    actual = _apply_delta(old, patch_body(delta))
    assert json.dumps(actual, sort_keys=True) == json.dumps(new, sort_keys=True)
    if old.get('supplied_materials', {}).get('items') and new == fields(['a','b','c','d']):
        assert 'actual material a' not in delta and 'actual material b' not in delta


def test_compaction_folds_only_signed_deltas_before_its_stable_boundary(monkeypatch, tmp_path):
    unknown_window(monkeypatch)
    a,b,c,d = [SuppliedInputs.from_fields(fields(refs)) for refs in
               (['a','b'], ['a','b','c'], ['a','c'], ['c','a','d'])]
    history = AgentState(task_id='task')
    planner = SimpleNamespace(runtime=SimpleNamespace(native_message_scope=lambda:'line'), prompt_cache_key='plan')
    def prepare(version, hard):
        prompt = '根请求\n' + hard + '\n' + version
        return prepare_native_request(planner, history, {'user_prompt':prompt, 'history_turns':[], 'user_images':None},
                                      native_hard_context=hard, native_input_update=version)
    prepare(a, '只读')
    first = prepare(b, '先别改前端')
    second = prepare(c, '先别改前端')
    assert second['native_history'][:len(first['native_history'])] == first['native_history']
    assert '先别改前端' == first['native_history'][0]['content']
    assert 'actual material a' not in first['native_history'][1]['content']
    assert 'UNCHANGED_WORKSPACE_RULE' not in json.dumps(second['native_history'])
    # 用户原话刻意完全复制更新正文；不同位置和未签发类型不能获得替换资格。
    copied = {'role':'user','content':str(first['native_history'][-1]['content'])}
    rows = [*second['native_history'], copied, *native_group(1,'old'), *native_group(2,'tail')]
    third = prepare(d, '先别改前端')
    rows.append(third['native_history'][-1])
    model = bundle()
    root = [{'role':'system','content':'系统'}, {'role':'user','content':third['user_prompt']}]
    payload = {'model':model.model, 'messages':root+rows}
    path = tmp_path/'versions.sqlite3'
    saved = json.loads(json.dumps(payload))
    def render(host, packet):
        _, eligible, _, _, assemble, _ = host._projection(packet, model, 1, 'task')
        return assemble({'summary':'已核对'}, eligible[-2:])['messages']
    host = ContextCompactor(Summarizer(), path, aware=True, working_policy=WorkingContextPolicy())
    try:
        assert host.project(payload, model, 1, 'task') == payload
        compact = render(host, payload)
        assert len([r for r in compact if r==copied]) == 1
        assert {'role':'user','content':'先别改前端'} in compact
        checkpoint, = [row for row in compact if str(row.get('content')).startswith('[截至此处')]
        assert patch_body(checkpoint['content'])['set']['supplied_materials']==c.fields()['supplied_materials']
        assert 'UNCHANGED_WORKSPACE_RULE' not in checkpoint['content']
        assert compact[-1] == rows[-1]
        for row in native_group(2,'tail'):
            assert row in compact
        assert payload == saved
    finally:
        host.db.close()
    host = ContextCompactor(Summarizer(), path, aware=True, working_policy=WorkingContextPolicy())
    try:
        assert render(host, saved) == compact
        unrelated = copy.deepcopy(saved)
        unrelated['messages'][1]['content'] += '不同根请求'
        assert not any(str(r.get('content')).startswith('[截至此处') for r in render(host, unrelated))
        altered = copy.deepcopy(saved)
        altered['messages'].insert(2, {'role':'user','content':'用户追加'})
        assert not any(str(r.get('content')).startswith('[截至此处') for r in render(host, altered))
    finally:
        host.db.close()


def test_task_builder_to_actual_sdk_keeps_prefix_and_only_sends_new_attachment(monkeypatch):
    from shinku.agent_runtime.context import build_execution_prompt
    from shinku.agent_runtime.conversation import ConversationTurn
    from shinku.agent_runtime.execution import ExecutionGrant
    from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
    from shinku.tools.execution import ExecutionPolicy
    from test_structured_output_budget import sdk
    unknown_window(monkeypatch)
    task = {'requests':[{'text':'检查资料'}], 'confirmed_constraints':['只读'],
            'source_data':[{'id':'a', 'content':'ORIGINAL_ATTACHMENT'}]}
    grant = ExecutionGrant('fixture', frozenset(), policy=ExecutionPolicy(blocked={'read_self_state'}))
    turn = ConversationTurn(SimpleNamespace(agent_memory=None), None, 'task', 1, grant)
    state = AgentState(task_id='task', context={'agent_task_state':task, '_agent_conversation_turn':turn})
    with sdk(lambda payload: {'reply':'收到'}) as (base, calls):
        from threading import RLock
        base._swap_lock = RLock()  # SDK 夹具没有热切换；补足真实原生作用域读取所用的锁。
        view = ReasoningView()
        runtime = AngelosRuntime(base, view, context_awareness=True)
        planner = SimpleNamespace(runtime=runtime, prompt_cache_key='plan')
        try:
            with runtime.bind_task('task'):
                for i in range(2):
                    if i:
                        task['source_data'].append({'id':'b', 'content':'NEW_ATTACHMENT'})
                        task['confirmed_constraints'].append('不要改前端')
                    parts = build_execution_prompt(state)
                    prepared = prepare_native_request(planner, state, dict(user_prompt=parts.user_prompt,
                        history_turns=[], user_images=None), native_input_update=parts.native_input_update,
                        native_hard_context=parts.native_hard_context)
                    # 这里仅检查请求组装，合成 JSON 回复不参与工具计划。
                    prepared.pop('provider_message_sink')
                    runtime.call_chat_json(system_prompt='助手', fallback={}, **prepared)
            assert len(calls)==2
            old, new = [c['messages'] for c in calls]
            assert old == new[:len(old)]
            suffix = json.dumps(new[len(old):], ensure_ascii=False)
            assert 'NEW_ATTACHMENT' in suffix and '不要改前端' in suffix
            assert 'ORIGINAL_ATTACHMENT' not in suffix
        finally:
            runtime.compactor.db.close()
            view.db.close()


def test_two_tasks_share_workspace_prefix_at_sdk(monkeypatch):
    from threading import RLock
    from shinku.agent_runtime.context import build_execution_prompt
    from shinku.agent_runtime.conversation import ConversationTurn
    from shinku.agent_runtime.execution import ExecutionGrant
    from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
    from shinku.tools.execution import ExecutionPolicy
    from test_structured_output_budget import sdk

    unknown_window(monkeypatch)
    rules = {'files': [{'path': 'AGENTS.md', 'content': 'SYNTHETIC_WORKSPACE_RULE'}]}
    grant = ExecutionGrant('fixture', frozenset(), policy=ExecutionPolicy(blocked={'read_self_state'}))
    with sdk(lambda payload: {'reply': '收到'}) as (base, calls):
        base._swap_lock = RLock()
        view = ReasoningView()
        runtime = AngelosRuntime(base, view, context_awareness=True)
        planner = SimpleNamespace(runtime=runtime, prompt_cache_key='plan')
        try:
            changed = {'files': [{'path': 'AGENTS.md', 'content': 'DIFFERENT_WORKSPACE_RULE'}]}
            for binding, workspace in (('first', rules), ('second', rules), ('third', changed)):
                turn = ConversationTurn(SimpleNamespace(agent_memory=None), None, binding, 1, grant)
                state = AgentState(task_id=binding, context={'_agent_conversation_turn': turn,
                    'angelos_workspace_instructions': workspace, 'agent_task_state': {
                        'requests': [{'text': binding}], 'confirmed_constraints': [], 'source_data': []}})
                with runtime.bind_task(binding):
                    parts = build_execution_prompt(state, native_rules=True)
                    prepared = prepare_native_request(planner, state, {
                        'user_prompt': parts.user_prompt, 'history_turns': [{'role': 'user', 'content': binding}],
                        'user_images': None}, native_input_update=parts.native_input_update,
                        native_hard_context=parts.native_hard_context)
                    prepared.pop('provider_message_sink')
                    runtime.call_chat_json(system_prompt='助手', fallback={}, **prepared)
            first, second, third = (packet['messages'] for packet in calls)
            prefix = next(i for i, row in enumerate(first) if row['role'] == 'user')
            assert first[:prefix + 1] == second[:prefix + 1]
            assert patch_body(third[prefix]['content']) == changed
            assert 'SYNTHETIC_WORKSPACE_RULE' not in json.dumps(third)
            for rows, history in ((first, 'first'), (second, 'second')):
                assert patch_body(rows[prefix]['content']) == rules
                assert rows[prefix + 1] == {'role': 'user', 'content': history}
                assert json.dumps(rows).count('SYNTHETIC_WORKSPACE_RULE') == 1
                assert history in rows[prefix + 2]['content']
        finally:
            runtime.compactor.db.close()
            view.db.close()


@pytest.mark.parametrize('remove', [False, True])
def test_workspace_rules_survive_folding_and_json_restore(tmp_path, remove):
    from shinku.llm.supplied_inputs import WorkspacePrompt
    from shinku.llm.context_awareness import projected_payload

    base = SuppliedInputs.from_fields({'workspace_instructions': {'files': [{'content': 'BASE_RULE'}]},
                                       'authorization': 'read'})
    fields = base.fields()
    if remove:
        del fields['workspace_instructions']
    else:
        fields['workspace_instructions']['files'][0]['content'] = 'CHANGED_RULE'
    revised = SuppliedInputs.from_fields(fields)
    root = WorkspacePrompt.bind('root\n' + base, base)
    kwargs = dict(system_prompt='sys', history_turns=[{'role': 'user', 'content': 'old'}],
                  user_prompt=root, user_images=[{'type': 'image_url', 'image_url': {'url': 'test'}}],
                  native_history=[{'role': 'user', 'content': input_delta(base, base, revised)},
                                  *native_group(1, 'old'), *native_group(2, 'recent')])
    packet = projected_payload(kwargs)
    archived = json.loads(json.dumps(packet))
    for persisted in (False, True):
        host = ContextCompactor(Summarizer(), tmp_path/'versions.db', aware=True, working_policy=WorkingContextPolicy())
        try:
            args = (archived if persisted else packet, bundle(), 2, 'task')
            ordinary, eligible, _, _, render, _ = host._projection(*args, persist_versions=not persisted)
            folded = render({'summary': 'fixture'}, eligible[-2:])['messages']
            assert ordinary['messages'][1] == folded[1]
            assert patch_body(folded[1]['content']) == base.fields()['workspace_instructions']
            assert json.dumps(folded).count('BASE_RULE') == 1
            assert folded[2]['content'][1] == kwargs['user_images'][0]
            checkpoint, = [r for r in folded if str(r.get('content')).startswith('[截至此处')]
            assert _apply_delta(base.fields(), patch_body(checkpoint['content'])) == fields
            assert folded[-2:] == kwargs['native_history'][-2:]
            unrelated = host._projection(archived, bundle(), 2, 'other')[0]['messages']
            assert unrelated == archived['messages']
        finally:
            host.db.close()
    assert archived == packet
