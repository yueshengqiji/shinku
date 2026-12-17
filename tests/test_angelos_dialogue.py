"""跨任务对话边界和 SDK 请求回归，使用合成工作台及隔离传输。"""
import json
from types import SimpleNamespace

from test_angelos import post, wait


def test_dialogue_snapshot_keeps_short_turns_and_rechecks_revisions_and_withdrawal(tmp_path):
    from shinku.angelos.dialogue import _snapshot
    from shinku.angelos.store import WorkbenchStore
    store = WorkbenchStore(tmp_path / 'workbench.sqlite3')
    conversation = store.conversation('default')
    cid = conversation['id']
    workspace = store.read('workspace', 'default')
    turns = [dict(id=f't{i}', task_id=f'task{i}', text=f'提问{i}', stage='finished', reply=f'答复{i}',
                  workspace_snapshot=workspace) for i in range(34)]
    turns[0]['supplements'] = [{'text': '第一个更正'}]
    turns[1]['reply'] = 'sk-SyntheticTestCredential'
    with store.transaction() as db:
        store.put(db, 'conversation', {**conversation, 'turns': turns})
    task = dict(requester='owner', session='angelos:' + cid, task_id='task32',
                requests=[{'message_id': 't32', 'text': '提问32'}])
    grant = SimpleNamespace(tool_context={})
    original = _snapshot(store, task, grant, None, [])
    assert len(original) == 32 and '第一个更正' in original[0]['content']
    assert 'SyntheticTestCredential' not in str(original)
    assert '答复31' in original[-1]['content'] and '答复32' not in str(original) and '答复33' not in str(original)
    assert _snapshot(store, task, grant, None, original) is original
    store.change_turn(cid, 't2', lambda t: t.update(reply='修订后的答复'))
    updated = _snapshot(store, task, grant, None, original)
    assert '修订后的答复' in updated[2]['content']
    with store.transaction() as db:
        meta = store.conversation_meta(cid, db=db)
        meta.update(compacted_summary='已手动整理的内容', compacted_through_turn_id='t20')
        store.put_meta(db, meta)
    compact = _snapshot(store, task, grant, None, updated)
    assert len(compact) == 12 and '已手动整理的内容' in compact[0]['content']
    memory = SimpleNamespace(store=SimpleNamespace(forgotten_tasks=lambda *args: {'task0'}))
    filtered = _snapshot(store, task, grant, memory, compact)
    assert len(filtered) == 31 and '第一个更正' not in str(filtered) and '已手动整理的内容' not in str(filtered)
    assert '修订后的答复' in str(filtered)


def test_header_lesson_follows_explanation_across_an_intervening_question(tmp_path):
    """中间问过文件位置后仍应看到讲解进度，且不多发准备、检索或总结请求。"""
    from test_agent_conversation_loop import native_sdk
    from test_angelos_workspace_tools import workbench, conversation
    lesson = [
        ('学习用例有 parser.cpp 和 runner.cpp。', '先找出它们共享的接口。'),
        ('只给提示，我来写。头文件后缀是怎么来的？', '已经讨论了后缀来源、封装和重复包含保护。'),
        ('系统头文件一般放在哪？', '先看编译器的包含目录。'),
        ('接下来讲 .h 的书写规则。', '从声明和定义的边界开始。'),
    ]

    def respond(payload, number):
        reply = {'kind': 'final', 'text': lesson[number - 1][1], 'task_outcome': 'completed'}
        return {'role': 'assistant', 'content': json.dumps(reply, ensure_ascii=False)}, 'stop'

    with native_sdk(respond) as (runtime, wires), workbench(tmp_path, None, runtime=runtime) as (client, _, _, _):
        cid = conversation(client, tmp_path)
        for i, (question, _) in enumerate(lesson):
            post(client, f'/conversations/{cid}/messages', {'request_key': f'lesson-{i}', 'text': question})
            assert wait(client, cid)['turns'][-1]['view']['status'] == 'completed'
        assert len(wires) == len(lesson)
        messages = wires[-1]['messages']
        rows = [json.loads(m['content'].splitlines()[1]) for m in messages
                if m['role'] == 'user' and m['content'].startswith('[历史问答')]
        assert [(r['user'], r['assistant']) for r in rows] == lesson[:-1]
        assert any(lesson[-1][0] in m['content'] for m in messages if m['role'] == 'user')
        assert all(m['role'] in ('system', 'user') for m in messages)
        assert '避免重复已讲内容' in str(messages)


def test_sdk_dialogue_summary_survives_new_task_without_extra_call(tmp_path, monkeypatch):
    """按真实系统提示和工具开销设置合成预算，检查从工作台到 SDK 的两次跨任务投影。"""
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    from test_agent_conversation_loop import native_sdk
    from test_angelos_workspace_tools import workbench, conversation
    from test_working_context import unknown_window, working_policy
    unknown_window(monkeypatch)
    summary = '已解释基础结构，保留一项未解问题。'
    questions = ['起点', '原文标记' + '界' * 3600, '最近问答', '本次追问', '再问一次']

    def respond(payload, number):
        if '你只压缩历史资料' in payload['messages'][0]['content']:
            return {'role': 'assistant', 'content': summary}, 'stop'
        reply = {'kind': 'final', 'text': '本节已结束。', 'task_outcome': 'completed'}
        return {'role': 'assistant', 'content': json.dumps(reply, ensure_ascii=False)}, 'stop'

    with native_sdk(respond) as (runtime, wires), workbench(tmp_path, None, runtime=runtime) as (client, service, _, _):
        cid = conversation(client, tmp_path)
        for i, question in enumerate(questions):
            if i == 3:
                base = measure_payload(wires[0], ContextBudgetPolicy())['total']
                service.executor.profile.runtime.compactor.working_policy = working_policy(
                    target_tokens=base + 1200, trigger_tokens=base + 2000, max_input_tokens=base + 8000)
            post(client, f'/conversations/{cid}/messages', {'request_key': f'budget-{i}', 'text': question})
            assert wait(client, cid)['turns'][-1]['view']['status'] == 'completed'
        assert len(wires) == len(questions) + 1
        archive = str(wires[3]['messages'])
        assert '原文标记' in archive and '本次追问' not in archive and '最近问答' not in archive
        for request in wires[4:]:
            body = str(request['messages'])
            assert summary in body and '原文标记' not in body
            assert all('_dialogue' not in row for row in request['messages'])
            assert '最近问答' in body and '本次追问' in body
        assert '再问一次' in str(wires[-1]['messages'])
