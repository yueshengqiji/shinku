"""C 组装配回归：真实服务/工具/SQLite，合成模型；不读取正式工厂或调用网络。"""
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.demo import DemoFileTool, demo_request, demo_service
from shinku.agent_runtime.execution import AgentExecutor
from shinku.angelos.host import ServiceHost
from shinku.angelos.host_assembly import HostAssembly, HostResources, SelectedExecutor, SessionModelDependencies
from shinku.angelos.permissions import ControlledTool, PermissionControls
from shinku.angelos.runtime_view import ReasoningView
from shinku.angelos.session_models import SessionModels, SessionRuntime
from shinku.angelos.store import WorkbenchStore
from shinku.angelos.usage_view import UsageView
from shinku.hosts.tool_host import ToolHost
from shinku.tools.registry import ToolRegistry


def finish(service, port, handle):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = port.status(handle.task_id)
        if not result.get('worker_active') and result['status'] not in {'running', 'queued'}:
            return result
        time.sleep(.01)
    pytest.fail('isolated task did not finish')


@pytest.mark.parametrize('level,executed', [('zayin', False), ('he', False), ('aleph', True)])
def test_explicit_constructor_composes_real_service_without_replacing_methods(tmp_path, level, executed):
    original, tool, runtime = demo_service(tmp_path)
    original_authorize, original_executor = original.authorize, original.executor
    controls = PermissionControls(tmp_path / 'permissions.json', default=level)
    guarded = controls.bind_registry(original.executor.tool_host.registry)
    executor = AgentExecutor(ToolHost(guarded), original.executor.profile)
    authorizer = controls.authorizer(original_authorize, requester='owner')
    selected = []

    def select(scope, task):
        selected.append((scope.session, task['execution_attempt']))
        return executor

    service = HostAssembly(executor, authorizer, select).create_service(
        task_store=original.task_store, coordinator=original.coordinator)
    try:
        port = service.bind(AgentScope('owner', 'angelos:synthetic'))
        handle = port.submit(demo_request(tool))
        finish(service, port, handle)
        assert tool.path.exists() is executed
        assert bool(tool.calls) is executed
        assert service.authorize is authorizer
        assert original.authorize is original_authorize and original.executor is original_executor
        assert 'for_task' not in vars(executor) and 'for_task' not in vars(original_executor)
        assert selected == [('angelos:synthetic', 1)]
        assert service._sessions[handle.task_id].executor is executor
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


def test_selector_rejects_invalid_result_and_preserves_custom_executor(tmp_path):
    service, _, _ = demo_service(tmp_path)
    class CustomExecutor(AgentExecutor):
        def run(self, **kwargs):
            return ('custom', kwargs)
    base = CustomExecutor(service.executor.tool_host, service.executor.profile)
    selected = SelectedExecutor(base, lambda scope, task: None)
    try:
        assert selected.run(task_id='synthetic') == ('custom', {'task_id': 'synthetic'})
        assert selected.profile is base.profile and selected.tool_host is base.tool_host
        with pytest.raises(AgentBoundaryError, match='host_executor_required'):
            selected.for_task(AgentScope('owner', 'angelos:c'), {})
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


@pytest.mark.parametrize('register_at_source', [False, True])
def test_late_tool_registration_cannot_bypass_permissions(tmp_path, register_at_source):
    source = ToolRegistry()
    controls = PermissionControls(tmp_path / 'permissions.json', default='he')
    guarded = controls.bind_registry(source)
    view = guarded.view()
    tool = DemoFileTool(tmp_path)
    (source if register_at_source else guarded).register(tool)
    assert source.get(tool.tool_type) is tool
    assert view[tool.tool_type] is guarded.get(tool.tool_type)
    assert isinstance(view[tool.tool_type], ControlledTool)
    assert guarded.native_specs(allowed_tool_names={tool.tool_type})
    result = view[tool.tool_type].execute(call={'path': str(tool.path)}, context={
        'angelos_permission_revision': controls.revision})
    assert result['code'] == 'host_authorization_denied'
    assert not tool.path.exists() and tool.calls == 0


def test_plugin_identity_unregistration_and_replacement_are_preserved(tmp_path):
    source = ToolRegistry()
    controls = PermissionControls(tmp_path / 'permissions.json')
    guarded = controls.bind_registry(source)
    old, replacement = DemoFileTool(tmp_path), DemoFileTool(tmp_path)
    guarded.register(old)
    wrapper = guarded.get(old.tool_type)
    source.register(replacement, replace=True)
    assert not guarded.unregister(old.tool_type, expected=old)
    assert not guarded.unregister(old.tool_type, expected=wrapper)
    current = guarded.get(old.tool_type)
    assert current.handler is replacement and current is not wrapper
    assert guarded.unregister(old.tool_type, expected=current)
    assert not guarded.names() and not guarded.view()
    guarded.register(old)
    assert guarded.unregister(old.tool_type, expected=old)


def test_real_plugin_disable_drains_inflight_call_through_permission_view(tmp_path):
    from shinku.plugins import (PluginContext, PluginContributions, PluginDefinition,
                                PluginManager, PluginManifest, PluginUnavailable)
    entered, release = threading.Event(), threading.Event()
    class Tool:
        tool_type = 'synthetic_plugin_read'
        agent_permission_class = 'read'
        def normalize_call(self, call):
            return call
        def execute(self, *, call, context):
            entered.set()
            assert release.wait(5)
            return 'synthetic result'
    class Plugin:
        closed = 0
        def activate(self, context):
            return PluginContributions(tools={Tool.tool_type: Tool()})
        def close(self):
            self.closed += 1
    plugin = Plugin()
    controls = PermissionControls(tmp_path / 'permissions.json', default='he')
    guarded = controls.bind_registry(ToolRegistry())
    context = {'angelos_permission_revision': controls.revision}
    with PluginManager(PluginContext('angelos'), [
            PluginDefinition(PluginManifest('synthetic'), lambda: plugin)]) as manager:
        manager.register_tools(guarded)
        handler = guarded.get(Tool.tool_type)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(handler.execute, call={}, context=context)
            try:
                assert entered.wait(5)
                manager.disable('synthetic')
                assert not guarded.names() and plugin.closed == 0
                with pytest.raises(PluginUnavailable):
                    handler.execute(call={}, context=context)
            finally:
                release.set()
            assert future.result(timeout=5) == 'synthetic result'
        assert plugin.closed == 1
    assert plugin.closed == 1


def test_permission_binding_idempotent_and_foreign_control_fails_closed(tmp_path):
    first = PermissionControls(tmp_path / 'one.json')
    second = PermissionControls(tmp_path / 'two.json')
    source = ToolRegistry()
    guarded = first.bind_registry(source)
    assert first.bind_registry(guarded) is guarded
    assert first.bind_registry(source) is guarded
    with pytest.raises(AgentBoundaryError, match='permission_registry_conflict'):
        first.bind_registry(ToolRegistry())
    with pytest.raises(AgentBoundaryError, match='permission_registry_conflict'):
        second.bind_registry(guarded)
    with pytest.raises(AgentBoundaryError, match='permission_tool_conflict'):
        guarded.register(ControlledTool(DemoFileTool(tmp_path), second))
    wrapped = ControlledTool(DemoFileTool(tmp_path), first)
    guarded.register(wrapped)
    assert guarded.get(wrapped.tool_type) is wrapped  # 旧工作台的显式包装不会重复审批。
    denied = first.authorizer(lambda *args: None, requester='owner')
    assert denied(AgentScope('owner', 'angelos:c'), {}, 'submit') is None
    assert first.authorizer(denied, requester='owner') is denied


def test_authorization_keeps_foreign_scope_and_revokes_existing_grant(tmp_path):
    service, tool, _ = demo_service(tmp_path)
    controls = PermissionControls(tmp_path / 'permissions.json', default='aleph')
    controls.bind_registry(service.executor.tool_host.registry)
    original = service.authorize(AgentScope('owner', 'angelos:c'), {}, 'submit')
    authorize = controls.authorizer(lambda *args: original, requester='owner')
    try:
        assert authorize(AgentScope('other', 'angelos:c'), {}, 'submit') is original
        assert authorize(AgentScope('owner', 'qq:c'), {}, 'submit') is original
        granted = authorize(AgentScope('owner', 'angelos:c'), {}, 'submit')
        assert granted.still_authorized() and tool.tool_type in granted.allowed_tools
        controls.select('he', controls.revision)
        assert not granted.still_authorized()
        assert tool.tool_type not in authorize(AgentScope('owner', 'angelos:c'), {}, 'submit').allowed_tools
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


def test_late_tool_waits_for_exact_approval_and_revocation_prevents_write(tmp_path):
    controls = PermissionControls(tmp_path / 'permissions.json', default='waw', approval_timeout=2)
    source = ToolRegistry()
    guarded = controls.bind_registry(source)
    tool = DemoFileTool(tmp_path)
    source.register(tool)
    context = {'angelos_permission_revision': controls.revision, 'agent_task_state': {
        'task_id': 'synthetic-task', 'session': 'angelos:c', 'execution_attempt': 3}}
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(guarded.get(tool.tool_type).execute, call={'path': str(tool.path)}, context=context)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not controls.snapshot()['pending']:
            time.sleep(.01)
        row, = controls.snapshot()['pending']
        assert row['attempt'] == 3 and row['arguments'] == {'path': str(tool.path)}
        assert not tool.path.exists()
        controls.select('he', controls.revision)
        assert future.result(timeout=2)['code'] == 'approval_canceled'
    assert not tool.path.exists() and tool.calls == 0


def test_owned_resources_reverse_order_close_once_and_continue_after_error(caplog):
    events = []
    resources = HostResources()
    one, two, three = object(), object(), object()
    resources.own('observer', one, lambda: events.append('observer'))
    def broken():
        events.append('compactor')
        raise RuntimeError('synthetic private exception text')
    resources.own('compactor', two, broken)
    resources.own('session', three, lambda: events.append('session'))
    with pytest.raises(ValueError, match='host_resource_already_owned'):
        resources.own('duplicate', one, lambda: None)
    assert resources.close() == (('compactor', 'RuntimeError'),)
    assert resources.close() == (('compactor', 'RuntimeError'),)
    assert events == ['session', 'compactor', 'observer']
    assert 'synthetic private exception text' not in caplog.text
    with pytest.raises(RuntimeError, match='host_resources_closed'):
        resources.own('late', object(), lambda: None)


def test_session_runtime_closes_shared_sdk_once_even_when_metrics_fail(monkeypatch):
    from shinku.llm.runtime import LLMRuntime
    events = []
    runtime = object.__new__(SessionRuntime)
    client = SimpleNamespace(close=lambda: events.append('client'))
    runtime.chat = runtime.aux = SimpleNamespace(client=client)
    def fail_metrics(self):
        events.append('metrics')
        raise OSError('synthetic metrics failure')
    monkeypatch.setattr(LLMRuntime, 'close', fail_metrics)
    runtime.close()
    runtime.close()
    assert events == ['metrics', 'client']


class ModelFactory:
    """仅模拟供应商响应，实际客户端绑定/压缩器/工作台库仍使用产品实现。"""
    def __init__(self):
        self.created = []

    def validate(self, selected):
        assert set(selected) == {'providerId', 'modelId', 'effort'}

    def snapshot(self):
        return {'selected': dict(A)}

    def _metadata(self, provider, model):
        return {'contextWindow': 0, 'contextSource': 'unknown'}

    def create_runtime(self, selected):
        runtime = SimpleNamespace(chat=SimpleNamespace(model=selected['modelId'], client=SimpleNamespace()), closes=0)
        def close():
            runtime.closes += 1
        runtime.close = close
        self.created.append(runtime)
        return runtime


A = {'providerId': 'synthetic', 'modelId': 'model-a', 'effort': 'auto'}
B = {**A, 'modelId': 'model-b'}


@pytest.fixture
def explicit_sessions(tmp_path):
    service, _, _ = demo_service(tmp_path)
    views = HostResources()
    reasoning, usage = ReasoningView(), UsageView()
    views.own('reasoning', reasoning, reasoning.db.close)
    views.own('usage', usage, usage.db.close)
    factory = ModelFactory()
    models = SessionModels(SessionModelDependencies('owner', factory, reasoning, usage), service.executor)
    store = WorkbenchStore(tmp_path / 'workbench.sqlite3')
    try:
        with store.transaction() as db:
            for cid in ('a', 'b'):
                store.put(db, 'conversation', {'id': cid, 'workspaceId': 'synthetic-workspace',
                    'title': '合成会话', 'draft': '', 'created': 1, 'updated': 1,
                    'turns': [], 'modelSettings': dict(A)})
        models.bind_store(store)
        yield models, factory, store
    finally:
        service.coordinator.shutdown(wait=True)
        models.close()
        views.close()
        service.task_store.close()


def test_explicit_session_dependencies_isolate_models_and_capacity_reset(explicit_sessions):
    models, factory, store = explicit_sessions
    first = models.for_task(AgentScope('owner', 'angelos:a'), {})
    models.select('b', B)
    second = models.for_task(AgentScope('owner', 'angelos:b'), {})
    assert first is not second
    assert first.profile.runtime.chat.model == 'model-a'
    assert second.profile.runtime.chat.model == 'model-b'
    assert models.for_task(AgentScope('other', 'angelos:a'), {}) is models.base
    assert models.for_task(AgentScope('owner', 'qq:a'), {}) is models.base
    models.clear()
    assert [r.closes for r in factory.created] == [1, 1]
    replacement = models.for_task(AgentScope('owner', 'angelos:a'), {})
    assert replacement is not first and not models.closed
    models.close()
    models.close()
    assert [r.closes for r in factory.created] == [1, 1, 1]
    with pytest.raises(ValueError, match='session_models_closed'):
        models.for_task(AgentScope('owner', 'angelos:a'), {})


def test_failed_session_persist_keeps_previous_client(explicit_sessions, monkeypatch):
    models, factory, store = explicit_sessions
    previous = models.for_task(AgentScope('owner', 'angelos:a'), {})
    def disk_failure(*args):
        raise sqlite3.OperationalError('synthetic persistence failure')
    monkeypatch.setattr(store, 'change', disk_failure)
    with pytest.raises(sqlite3.OperationalError):
        models.select('a', B)
    assert models.entries['a'][1] is previous
    assert [r.closes for r in factory.created] == [0, 1]
    assert store.read('conversation', 'a')['modelSettings'] == A


def test_session_construction_cleanup_does_not_mask_original_failure(explicit_sessions, monkeypatch, caplog):
    models, factory, store = explicit_sessions
    original = factory.create_runtime
    def create(selected):
        raw = original(selected)
        def close():
            raw.closes += 1
            raise OSError('synthetic cleanup failure')
        raw.close = close
        return raw
    def fail(*args, **kwargs):
        raise ValueError('synthetic primary construction failure')
    monkeypatch.setattr(factory, 'create_runtime', create)
    monkeypatch.setattr('shinku.angelos.runtime_view.AngelosRuntime', fail)
    with pytest.raises(ValueError, match='synthetic primary construction failure'):
        models.select('a', B)
    assert not models.entries and not models._resources
    assert factory.created[0].closes == 1
    assert store.read('conversation', 'a')['modelSettings'] == A
    assert 'synthetic cleanup failure' not in caplog.text


def test_legacy_host_closes_own_views_but_not_borrowed_runtime(tmp_path):
    service, _, runtime = demo_service(tmp_path)
    closed = []
    runtime.close = lambda: closed.append('borrowed')
    host = ServiceHost(service)
    try:
        with host.reasoning_view.track_call('prepare:synthetic'):
            with pytest.raises(ValueError, match='host_close_busy'):
                host.close()
        service.coordinator.shutdown(wait=True)
        assert host.close() == () and host.close() == ()
        assert not host.ready() and not closed
        for db in (host.reasoning_view.db, host.usage_view.db, host.profile.runtime.compactor.db):
            with pytest.raises(sqlite3.ProgrammingError):
                db.execute('SELECT 1')
        with pytest.raises(AgentBoundaryError, match='host_closed'):
            host.port('closed')
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


def test_legacy_host_close_refuses_real_running_task(tmp_path):
    service, tool, runtime = demo_service(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = runtime.call_chat_json
    def blocked(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)
    runtime.call_chat_json = blocked
    host = ServiceHost(service)
    try:
        port = host.port('synthetic')
        handle = port.submit(demo_request(tool))
        assert entered.wait(5)
        with pytest.raises(ValueError, match='host_close_busy'):
            host.close()
        assert host.ready()
        release.set()
        finish(service, port, handle)
        assert tool.path.exists()
    finally:
        release.set()
        service.coordinator.shutdown(wait=True)
        host.close()
        service.task_store.close()


def test_failed_legacy_assembly_closes_owned_views(tmp_path, monkeypatch):
    service, _, runtime = demo_service(tmp_path)
    captured = []
    original = HostResources.own
    def own(self, name, resource, close=None):
        captured.append((name, resource))
        return original(self, name, resource, close)
    monkeypatch.setattr(HostResources, 'own', own)
    try:
        with pytest.raises(TypeError, match='instance_registry_required'):
            ServiceHost(service, runtime_instances=object())
        assert len(captured) == 3
        for _, resource in captured:
            with pytest.raises(sqlite3.ProgrammingError):
                resource.db.execute('SELECT 1')
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
