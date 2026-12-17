"""固定直接交付夹具的提示体积回归；字节额度不代表供应商模型窗口。"""
from dataclasses import replace
import json

from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.demo import demo_service
from shinku.angelos.host import ServiceHost
from shinku.llm.runtime import ProviderToolProfile
from test_agent_conversation_loop import native_sdk
from test_agent_runtime_boundary import settled


def test_direct_sdk_system_and_default_tool_catalogue_stay_compact(tmp_path):
    service, tool, _ = demo_service(tmp_path)
    try:
        with native_sdk(lambda wire, index: ({'role': 'assistant', 'content': '这是普通解释，没有执行外部操作。'}, 'stop')) as (runtime, calls):
            runtime._tool_profile = lambda bundle: ProviderToolProfile(supports_native_tools=True, force_response_json=False)
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                native_tool_history=True, runtime_meters_budget=True)
            port = ServiceHost(service, requester='owner').port('one')
            handle = port.submit(AgentTurnRequest('budget', '解释当前工作方式，不执行操作'))
            assert settled(port, handle.task_id)['status'] in {'completed', 'partial'}
            assert len(calls) == 1 and tool.calls == 0
            wire = calls[0]
            system = sum(len(row['content'].encode()) for row in wire['messages'] if row['role'] == 'system')
            schemas = len(json.dumps(wire['tools'], ensure_ascii=False).encode())
            assert system <= 10000 and schemas <= 10240
            assert 'response_format' not in wire
            assert {'update_work_plan', 'request_context_compaction'} <= {row['function']['name'] for row in wire['tools']}
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
