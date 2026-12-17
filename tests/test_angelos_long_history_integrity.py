"""长原生工具链的原回执完整性：真实Service/文件/SDK模拟，零供应商请求。"""
from dataclasses import replace
import json
import time

from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.demo import demo_service
from shinku.agent_runtime.materials import TaskMaterialStore
from shinku.angelos.host import ServiceHost
from shinku.tools.workspace import build_workspace_tools
from test_agent_conversation_loop import native_sdk


def test_long_native_history_keeps_earlier_receipts_and_delivers_without_replay(tmp_path, monkeypatch):
    monkeypatch.setenv('SHINKU_LLM_CONTEXT_WINDOW_TOKENS', '0')
    paths = []
    for i in range(28):
        path = tmp_path/f'source-{i}.txt'
        path.write_text(f'独立合成资料{i}：' + '原始正文需保留。'*70)
        paths.append(path)
    service, _, _ = demo_service(tmp_path)
    handlers = build_workspace_tools(tmp_path, authorize=lambda context, write: not write)
    for handler in handlers: service.executor.tool_host.registry.register(handler)
    authorize = service.authorize
    service.authorize = lambda *args: replace(authorize(*args),
        allowed_tools=frozenset(h.tool_type for h in handlers),
        budget_limits={**authorize(*args).budget_limits, 'max_tools':64, 'max_requests':64, 'max_tokens':4000000},
        policy=replace(authorize(*args).policy, risk_by_tool={h.tool_type:'low' for h in handlers}))
    service.materials = TaskMaterialStore(service.task_store, approved_roots=(tmp_path,))
    def reply(wire, index):
        if index <= len(paths):
            # 合成模型也要遵循现行续查协议，才能实际走完长链并核对首条回执。
            args = {'path': paths[index - 1].name, 'investigation_reason': {
                'gap': f'第 {index} 份独立资料尚未读取', 'impact': '缺页时无法确认已读完全部指定资料'}}
            return {'role':'assistant','content':'','tool_calls':[{'id':f'long-{index}', 'type':'function',
                'function':{'name':'workspace_read_lines','arguments':json.dumps(args)}}]}, 'tool_calls'
        return {'role':'assistant','content':'合成资料已读取，本轮未修改文件。'}, 'stop'
    try:
        with native_sdk(reply) as (runtime, calls):
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                runtime_meters_budget=True, native_tool_history=True, max_rounds=64)
            port = ServiceHost(service, requester='owner').port('one')
            handle = port.submit(AgentTurnRequest('long-integrity', '依次读取28份合成资料，只读，不修改文件。'))
            deadline = time.monotonic() + 15
            while port.status(handle.task_id)['status'] not in {'completed','failed','blocked','partial','canceled'}:
                assert time.monotonic() < deadline, 'isolated long chain did not settle'
                time.sleep(.01)
            result = port.result(handle.task_id)
            assert result['execution']['reason'] == 'reply_delivered', result['execution']
            task = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
            assert len(calls) == result['budget']['requests'] == 29
            assert len(task['tool_calls']) == result['budget']['tools'] == 28
            first = next(m for m in calls[1]['messages'] if m.get('tool_call_id') == 'long-1')
            last = next(m for m in calls[-1]['messages'] if m.get('tool_call_id') == 'long-1')
            assert first == last and '原始正文需保留' in last['content']
            assert all(p.exists() for p in paths)
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()
