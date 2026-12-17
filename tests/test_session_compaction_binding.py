"""主动整理的目录与派发必须使用已选会话执行器；不触发真实摘要或供应商请求。"""
from contextlib import contextmanager
from dataclasses import replace

import pytest

from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.demo import demo_service
from shinku.agent_runtime.execution import AgentExecutor
from shinku.angelos.host import ServiceHost
from test_agent_runtime_boundary import settled


class SessionRuntime:
    compaction_supported = True

    def __init__(self, aware):
        self.context_awareness_enabled = aware
        self.calls, self.requests, self.binding = [], [], None

    def chat_supports_native_tools(self):
        return True

    @contextmanager
    def bind_task(self, binding):
        self.binding = binding
        try:
            yield
        finally:
            self.binding = None

    def call_chat_json(self, **kwargs):
        self.calls.append(kwargs)
        names = {row['function']['name'] for row in kwargs.get('native_tools') or []}
        assert ('request_context_compaction' in names) is self.context_awareness_enabled
        if self.context_awareness_enabled and len(self.calls) == 1:
            return {'tool_call': {'type': 'request_context_compaction', 'reason': '当前会话阶段整理'}}
        return {'kind': 'final', 'text': '已按当前会话能力处理，没有使用默认运行时。'}

    def request_context_compaction(self, binding, reason):
        assert binding == self.binding
        self.requests.append((binding, reason))
        return {'status': 'requested', 'is_execution_evidence': False, 'grants_permissions': False}


@pytest.mark.parametrize('selected_aware', [False, True])
def test_selected_session_owns_compaction_catalogue_and_request(tmp_path, selected_aware):
    service, tool, _ = demo_service(tmp_path)
    host = ServiceHost(service, requester='owner')
    default, selected = SessionRuntime(not selected_aware), SessionRuntime(selected_aware)
    service.executor.profile = replace(service.executor.profile, runtime=default)
    chosen = AgentExecutor(service.executor.tool_host, replace(service.executor.profile, runtime=selected))
    service.executor.for_task = lambda scope, task: chosen
    try:
        port = host.port('one')
        handle = port.submit(AgentTurnRequest('selected', '按本次会话能力整理已读上下文'))
        result = settled(port, handle.task_id)
        assert result['status'] == 'completed', port.result(handle.task_id)
        assert len(selected.calls) == 1 + int(selected_aware)
        assert len(selected.requests) == int(selected_aware)
        assert not default.calls and not default.requests and tool.calls == 0
        if selected_aware:
            assert selected.requests[0][0] == handle.task_id
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
