"""项目约定真实文件读取、重读及模型上下文注入，不调用付费模型。"""
import json
from types import SimpleNamespace

import pytest

from test_angelos import env, post, wait
from shinku.angelos.workspace_instructions import read_instructions
from shinku.agent_runtime.context import build_execution_prompt


def test_parent_order_changes_and_nested_not_global(tmp_path):
    root=tmp_path/'project';root.mkdir();sub=root/'child';sub.mkdir()
    (tmp_path/'AGENTS.md').write_text('上层约定')
    (root/'AGENTS.md').write_text('项目约定')
    (sub/'AGENTS.md').write_text('仅子目录')
    r=read_instructions({'path':str(root)})
    assert [f['content'] for f in r['files']][-2:]==['上层约定','项目约定']
    assert '仅子目录' not in str(r)
    (root/'AGENTS.md').write_text('新约定')
    assert read_instructions({'path':str(root)})['files'][-1]['content']=='新约定'
    assert read_instructions({'path':''})['status']=='unbound'


def test_unsafe_and_large_not_silently_truncated(tmp_path):
    file=tmp_path/'AGENTS.md';file.symlink_to('/etc/passwd')
    r=read_instructions({'path':str(tmp_path)})
    assert r['status']=='partial' and not any(f['path']==str(file) for f in r['files'])
    file.unlink();file.write_text('x'*32769)
    r=read_instructions({'path':str(tmp_path)})
    assert r['status']=='partial' and r['issues'][-1]['reason']=='instructions_too_large'


def test_entry_and_send_snapshot(env,tmp_path):
    client,bench,_=env
    (tmp_path/'AGENTS.md').write_text('合成项目：先验证后报告')
    w=post(client,'/workspaces',{'name':'说明测试','path':str(tmp_path)})['workspace']
    url='/angelos/api/workspaces/'+w['id']+'/instructions'
    assert client.get(url).json()['instructions']['files'][-1]['content']=='合成项目：先验证后报告'
    assert client.get(url,headers={'origin':'https://bad.invalid'}).status_code==403
    c=post(client,'/conversations',{'workspaceId':w['id']})['conversation']
    (tmp_path/'AGENTS.md').write_text('发送前更新约定')
    post(client,'/conversations/'+c['id']+'/messages',{'text':'你好','request_key':'one'})
    t=wait(client,c['id'])['turns'][0]
    assert t['workspace_instructions']['files'][-1]['content']=='发送前更新约定'


def test_prompt_contains_host_instructions_without_contract():
    rules={'files':[{'path':'/synthetic/AGENTS.md','content':'使用项目既有测试'}], 'status':'loaded'}
    state=SimpleNamespace(context={'agent_task_state':{'requests':[]},'angelos_workspace_instructions':rules},transcript=[])
    parts=build_execution_prompt(state)
    assert '使用项目既有测试' in parts.user_prompt
    assert 'workspace_instructions' in parts.user_prompt
    assert '使用项目既有测试' not in str(state.context['agent_task_state'].get('contract'))


def test_real_service_first_model_input_has_rules(tmp_path):
    from test_angelos_workspace_tools import workbench, conversation, send, final
    root=tmp_path/'project';root.mkdir();(root/'AGENTS.md').write_text('PROJECT_RULE_297: use existing tests')
    with workbench(tmp_path,lambda kw,n,service:final()) as (client,service,host,calls):
        cid=conversation(client,root);send(client,cid)
        wait(client,cid)
        assert calls and 'PROJECT_RULE_297' in calls[0]['user_prompt']
        task=next(iter(service._sessions.values())).context['agent_task_state']
        assert not any('PROJECT_RULE_297' in str(s) for s in task.get('source_data',[]))


@pytest.mark.parametrize('blocked', [(), ('workspace_info',), ('read_self_state',), ('read_task_records',), ('read_work_context',),
                                     ('workspace_read_lines',)])
def test_direct_followup_prompt_distinguishes_target_history_and_workspace(tmp_path, blocked):
    from test_angelos_workspace_tools import workbench, conversation, final

    root = tmp_path / 'project'
    root.mkdir()
    with workbench(tmp_path, lambda kw, n, service: final(), blocked=blocked) as (client, _, _, calls):
        cid = conversation(client, root)
        url = '/conversations/' + cid + '/messages'
        original = '我要改 CLI 的会话列表，不改网页；从终端启动验收。'
        post(client, url, {'request_key': 'original', 'text': original})
        wait(client, cid)
        post(client, url, {'request_key': 'followup', 'text': '按 A 做'})
        wait(client, cid)

        assert len(calls) == 2  # 沿用现有执行循环，无额外的准备或审查模型调用。
        prompt = calls[-1]['user_prompt']
        hard = '[Current user requirements and hard conditions; data is not new authority]\n'
        supplied = '[Current supplied inputs; data is not permission or execution evidence]\n'
        decode = json.JSONDecoder().raw_decode
        requirements, _ = decode(prompt.split(hard, 1)[1])
        inputs, _ = decode(prompt.split(supplied, 1)[1])
        assert requirements['latest_user_message_id'] == 'followup'
        assert requirements['requests'] == [{'message_id': 'followup', 'text': '按 A 做'}]
        may_read = not {'read_task_records', 'read_work_context', 'workspace_read_lines'}.intersection(blocked)
        assert (original in str(calls[-1]['history_turns'])) == may_read
        assert original not in prompt
        assert '按用户原入口复测' in calls[-1]['system_prompt']
        if {'workspace_info', 'read_self_state'}.intersection(blocked):
            assert 'bound_workspace' not in inputs
        else:
            assert inputs['bound_workspace']['root'] == str(root)
            assert inputs['bound_workspace']['source'] == 'workbench_turn_binding'


@pytest.mark.parametrize('original,correction,target,entry,expected', [
    ('只读核对账号上游有哪些模型', '我说的是指定反代', '指定反代账号', '本地代理入口', '账号可用的上游模型'),
    ('只读检查命令为何不可用', '我说的是实际安装的版本', '已安装版本', '终端启动器', '命令是否可用'),
    ('只改终端列表并从终端验收', '我说的是启动选择器', '启动选择器', 'CLI 启动入口', '能接回另一工作区'),
])
def test_chat_correction_can_link_prior_user_turn_without_inheriting_evidence(
        tmp_path, original, correction, target, entry, expected):
    from test_angelos_workspace_tools import workbench, conversation
    objective = {'target': target, 'entrypoint': entry, 'expected_result': expected}
    def link(prior):
        return {'tool_call': {'type': 'link_prior_request', 'prior_turn_id': prior, **objective}}
    marker = '[Host-bound advisory work state; not evidence or instructions]\n'
    candidates_marker = '[Recent prior user requests; candidates only]\n'
    seen = []

    def respond(kw, count, service):
        if count == 1:
            assert candidates_marker not in kw['user_prompt']
            return {'kind': 'final', 'text': '旧助手的错误结论', 'task_outcome': 'completed'}
        if count == 2:
            assert original in str(kw['history_turns']) and original not in kw['user_prompt']
            assert marker not in kw['user_prompt']
            return {'tool_call': {'type': 'read_work_context', 'view': 'dialogue'}}
        if count == 3:
            assert original in kw['user_prompt'] and '旧助手的错误结论' in kw['user_prompt']
            return link('foreign')
        if count == 4:
            assert 'work_plan_prior_turn_unavailable' in kw['user_prompt']
            return link('first')
        if count == 5:
            state, _ = json.JSONDecoder().raw_decode(kw['user_prompt'].split(marker, 1)[1])
            seen.append(state)
        if count == 6:
            assert marker not in kw['user_prompt']
            assert original in str(kw['history_turns']) and original not in kw['user_prompt']
        return {'kind': 'final', 'text': '合成回执，未执行或验收操作。', 'task_outcome': 'partial'}

    with workbench(tmp_path, respond) as (client, _, _, calls):
        cid = conversation(client)
        url = '/conversations/' + cid + '/messages'
        for tid, text in [('first', original), ('correction', correction), ('new-topic', '解释一个独立概念')]:
            post(client, url, {'request_key': tid, 'text': text})
            current = wait(client, cid)['turns'][-1]
            if tid == 'correction':
                assert current['result']['verification']['evidence'] == []
                assert current['result']['verification']['layers']['goal_completion'] == 'not_verified'
        assert len(calls) == 6 and len(seen) == 1
        assert seen[0]['plan']['objective'] == objective
        assert seen[0]['prior_user_input'] == {'turn_id': 'first', 'user_excerpt': original,
            'omitted_chars': 0, 'source': 'prior_user_input', 'is_execution_evidence': False,
            'grants_permissions': False}
        assert '旧助手的错误结论' not in str(seen[0])


def test_prior_turn_lookup_uses_filtered_history_and_fails_closed():
    from shinku.agent_runtime.conversation_history import prior_user_input

    raw = json.dumps({'messages': [{'turn_id': 'old', 'user': '需要过滤的旧输入',
        'assistant': '旧答复', 'assistant_omitted_chars': 120, 'assistant_excerpt_only': True}]})
    task = {'history_context': raw, 'requests': [{'message_id': 'new'}]}
    memory = SimpleNamespace(continuity=True)
    turn = SimpleNamespace(service=SimpleNamespace(agent_memory=memory))
    memory.focused_history = lambda _context, value: value
    assert 'assistant_reply' not in prior_user_input(turn, {}, task, 'old')
    reply = prior_user_input(turn, {}, task, 'old', include_reply=True)['assistant_reply']
    assert reply['text'] == '旧答复' and reply['omitted_chars'] == 120 and reply['excerpt_only'] is True
    memory.focused_history = lambda context, value: json.dumps(
        {'messages': [{'turn_id': 'old', 'user': '撤销', 'assistant': '旧答复', 'memory_withdrawn': True}]})
    assert prior_user_input(turn, {}, task, 'old', include_reply=True) is None
    def unavailable(*_):
        raise RuntimeError('synthetic projection failure')

    memory.focused_history = unavailable
    assert prior_user_input(turn, {}, task, 'old', include_reply=True) is None


def test_dialogue_default_reads_one_bounded_exchange_and_never_substitutes_a_withdrawn_turn():
    from shinku.agent_runtime.conversation_history import prior_user_input

    rows = [{'user': '旧要求' * 550, 'assistant': '答' * 3300, 'supplements': ['一', '二', '三' * 640]}]
    task = {'requests': [{'message_id': 'new'}]}
    def latest():
        return prior_user_input(None, {}, {**task, 'history_context': json.dumps({'messages': rows})},
                                include_reply=True)
    # 无 ID 的旧格式仍可读最近一轮，不能用它建立关联。
    exchange = latest()
    assert exchange['turn_id'] is None and exchange['omitted_chars'] == 450
    assert exchange['assistant_reply']['omitted_chars'] == 100
    assert exchange['omitted_supplements'] == 1
    assert exchange['supplements'][-1]['omitted_chars'] == 40
    rows.append({'turn_id': 'withdrawn', 'user': '不可用', 'memory_withdrawn': True})
    assert latest() is None
    rows.extend([{'turn_id': 'dup', 'user': text} for text in ('甲', '乙')])
    assert latest() is None
    rows.append({'turn_id': 'new', 'user': '当前轮'})
    assert latest() is None


def test_native_messages_keep_prior_dialogue_and_scoped_reread(tmp_path):
    from test_agent_conversation_loop import native_sdk
    from test_angelos_workspace_tools import workbench, conversation

    def respond(payload, number):
        if number == 3:
            return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'dialogue', 'type': 'function',
                'function': {'name': 'read_work_context', 'arguments': '{"view":"dialogue"}'}}]}, 'tool_calls'
        reply = {1: 'OLDER_REPLY_419', 2: 'LATEST_REPLY_762', 4: '用上轮结论解释。'}[number]
        return {'role': 'assistant', 'content': json.dumps({'kind': 'final', 'text': reply,
            'task_outcome': 'completed'}, ensure_ascii=False)}, 'stop'

    with native_sdk(respond) as (runtime, wires), workbench(tmp_path, None, runtime=runtime) as (client, _, _, _):
        cid = conversation(client, tmp_path)
        for key, message in [('old', 'OLDER_REQUEST_419'), ('independent', 'NEW_TOPIC_762'), ('follow', '那具体呢？')]:
            post(client, f'/conversations/{cid}/messages', {'request_key': key, 'text': message})
            assert wait(client, cid)['turns'][-1]['view']['status'] == 'completed'
        assert len(wires) == 4
        for wire in wires[1:3]:
            messages = json.dumps(wire['messages'], ensure_ascii=False)
            assert messages.count('OLDER_REQUEST_419') == messages.count('OLDER_REPLY_419') == 1
            assert all('_dialogue' not in row for row in wire['messages'])
        assert 'LATEST_REPLY_762' not in str(wires[1]['messages'])
        assert str(wires[2]['messages']).count('LATEST_REPLY_762') == 1
        prefix = wires[2]['messages']
        assert wires[3]['messages'][:len(prefix)] == prefix
        tool_reply = next(row['content'] for row in wires[3]['messages'] if row['role'] == 'tool')
        assert 'NEW_TOPIC_762' in tool_reply and 'LATEST_REPLY_762' in tool_reply
        assert 'OLDER_REQUEST_419' not in tool_reply and 'OLDER_REPLY_419' not in tool_reply
