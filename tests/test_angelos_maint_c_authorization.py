"""C3 显式准备/组合与失败边界；真实注册表、服务和临时 SQLite，无外部调用。"""
import sqlite3
import threading
import time

import pytest

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.demo import DemoFileTool, demo_request, demo_service
from shinku.agent_runtime.service import AgentService
from shinku.agent_memory.service import AgentMemoryService
from shinku.agent_memory import tools as memory_tools
from shinku.angelos.host import ServiceHost
from shinku.angelos.host_assembly import HostResources
from shinku.angelos.host_capabilities import CapabilityAuthorization, compose_authorization
from shinku.angelos.permissions import PermissionAuthorization, PermissionControls
from shinku.angelos.store import WorkbenchStore
from shinku.angelos import instance_tools, service_logs, task_records, workspace_tools
from shinku.tools.registry import ToolRegistry
from test_angelos_maint_c_authorization_equivalence import assembled, instance_registry


def capability_call(service, root, name, *, prepare=True):
    """各模块原参数不变；内存及实例配置只包含本测试合成资料。"""
    if name == 'memory_tools':
        memory = AgentMemoryService(service, 'owner', root/'memory')
        args, kwargs, module = (service, memory), {}, memory_tools
    elif name == 'instance_tools':
        args, kwargs, module = (service, 'owner', instance_registry()), {}, instance_tools
    elif name == 'service_logs':
        args, kwargs, module = (service, 'owner', root/'logs.sqlite3', ('fixture.service',)), {}, service_logs
    elif name == 'task_records':
        args, kwargs, module = (service, 'owner'), {}, task_records
    else:
        args, kwargs, module = (service, 'owner'), {}, workspace_tools
    return getattr(module, ('prepare_' if prepare else 'install_') + name)(*args, **kwargs)


def test_preparations_do_not_publish_or_request_authorization(tmp_path):
    service, file_tool, runtime = demo_service(tmp_path)
    original = service.authorize
    try:
        prepared = []
        for name in ('task_records', 'instance_tools', 'service_logs', 'memory_tools', 'workspace_tools'):
            prepared.append(capability_call(service, tmp_path, name))
            assert service.authorize is original
        owner = prepared[-1].value
        assert owner.store is None and owner.tools == []
        composed = compose_authorization(original, prepared)
        assert isinstance(composed, CapabilityAuthorization) and len(composed.adapters) == 5
        assert service.authorize is original  # 组合本身同样没有接线副作用。
        grant = composed(AgentScope('owner', 'angelos:one'), {}, 'submit')
        assert {'read_task_records', 'read_service_logs', 'read_agent_memory',
                'list_runtime_instances', 'inspect_runtime_instance'} <= grant.allowed_tools
        assert 'manage_agent_memory' not in grant.allowed_tools
        assert not any(n.startswith('workspace_') for n in grant.allowed_tools)
        assert file_tool.calls == 0 and runtime.calls == []
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_service_host_publishes_one_explicit_chain_without_legacy_installers(tmp_path, monkeypatch):
    original_service, _, _ = demo_service(tmp_path)
    class RecordingService(AgentService):
        def __setattr__(self, name, value):
            if name == 'authorize' and 'publications' in vars(self):
                self.publications.append(value)
            super().__setattr__(name, value)
    service = RecordingService(executor=original_service.executor, authorize=original_service.authorize,
        task_store=original_service.task_store, coordinator=original_service.coordinator)
    service.publications = []
    controls = PermissionControls(tmp_path/'permissions.json')
    def forbidden(*args, **kwargs):
        raise AssertionError('explicit host cannot call legacy installers')
    for module, name in ((task_records, 'task_records'), (instance_tools, 'instance_tools'),
                         (service_logs, 'service_logs'), (memory_tools, 'memory_tools'),
                         (workspace_tools, 'workspace_tools')):
        monkeypatch.setattr(module, 'install_' + name, forbidden)
    monkeypatch.setattr(controls, 'install', forbidden)
    host = None
    try:
        host = ServiceHost(service, requester='owner', permissions=controls,
            runtime_instances=instance_registry(), reasoning_path=tmp_path/'reasoning.sqlite3',
            diagnostic_units=('fixture.service',), memory_root=tmp_path/'memory')
        assert service.publications == [service.authorize]
        from shinku.angelos.host_lifecycle import AdmissionAuthorization
        assert isinstance(service.authorize, AdmissionAuthorization)
        assert service.authorize.activity is host.activity
        assert isinstance(service.authorize.original, PermissionAuthorization)
        assert isinstance(service.authorize.original.original, CapabilityAuthorization)
        assert len(service.authorize.original.original.adapters) == 5
        before = service.authorize
        host.bind_workbench(WorkbenchStore(tmp_path/'workbench.sqlite3'))
        assert service.authorize is before and len(service.publications) == 1
        assert 'workspace_read_lines' in service.executor.tool_host.registry.names()
    finally:
        service.coordinator.shutdown(wait=True)
        if host is not None: host.close()
        service.task_store.close()


@pytest.mark.parametrize('name,error', [
    ('task_records', 'task_record_tool_conflict'), ('instance_tools', 'instance_tools_already_installed'),
    ('service_logs', 'service_log_tool_conflict'), ('memory_tools', 'agent_memory_tool_conflict'),
])
def test_old_install_return_values_repeat_and_conflicts_are_preserved(tmp_path, name, error):
    service, _, _ = demo_service(tmp_path)
    try:
        first = capability_call(service, tmp_path, name, prepare=False)
        original = service.authorize
        names = service.executor.tool_host.registry.names()
        if name == 'task_records':
            assert isinstance(first, task_records.TaskRecordsTool)
            assert capability_call(service, tmp_path, name, prepare=False) is first
            assert service.authorize is original
            prepared = task_records.prepare_task_records(service, 'owner')
            assert prepared.value is first and prepared.authorizer(original) is original
            with pytest.raises(AgentBoundaryError, match='^' + error + '$'):
                task_records.install_task_records(service, 'other')
        else:
            if name == 'memory_tools': assert first is None
            elif name == 'instance_tools': assert isinstance(first, tuple) and len(first) == 2
            else: assert isinstance(first, service_logs.ServiceLogsTool)
            with pytest.raises(AgentBoundaryError, match='^' + error + '$'):
                capability_call(service, tmp_path, name, prepare=False)
        assert service.authorize is original and service.executor.tool_host.registry.names() == names
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_workspace_install_repeats_and_bind_conflict_keep_original_behavior(tmp_path):
    service, _, _ = demo_service(tmp_path)
    try:
        first = workspace_tools.install_workspace_tools(service, 'owner')
        second = workspace_tools.install_workspace_tools(service, 'owner')
        assert first is not second and not first.tools and not second.tools
        store = WorkbenchStore(tmp_path/'one.sqlite3')
        first.bind(store, None)
        names, original = service.executor.tool_host.registry.names(), service.authorize
        first.bind(store, None)
        with pytest.raises(AgentBoundaryError, match='^workspace_store_changed$'):
            first.bind(WorkbenchStore(tmp_path/'two.sqlite3'), None)
        assert service.authorize is original and service.executor.tool_host.registry.names() == names
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


class FailAfterInsert(ToolRegistry):
    """模拟已插入再抛错的真实注册边界，不伪造 grant 或执行行为。"""
    fail_name = ''
    replace_name = ''
    replacement = None

    def register(self, handler, **kwargs):
        result = super().register(handler, **kwargs)
        if result == self.fail_name:
            if self.replace_name:
                super().register(self.replacement, name=self.replace_name, replace=True)
            raise ValueError('synthetic_registration_failure')
        return result


@pytest.mark.parametrize('prepare', [False, True])
@pytest.mark.parametrize('guarded', [False, True])
@pytest.mark.parametrize('name,fail_name', [
    ('task_records', 'read_task_records'), ('instance_tools', 'inspect_runtime_instance'),
    ('service_logs', 'read_service_logs'), ('memory_tools', 'manage_agent_memory'),
    ('workspace_tools', 'workspace_read_lines'),
])
def test_partial_registration_unwinds_only_new_tools(tmp_path, name, fail_name, prepare, guarded):
    service, file_tool, _ = demo_service(tmp_path)
    source = FailAfterInsert({'demo_file': file_tool})
    source.fail_name = fail_name
    controls = PermissionControls(tmp_path/'permissions.json') if guarded else None
    service.executor.tool_host.registry = controls.bind_registry(source) if controls else source
    original = service.authorize
    try:
        with pytest.raises(ValueError, match='^synthetic_registration_failure$'):
            value = capability_call(service, tmp_path, name, prepare=prepare)
            if name == 'workspace_tools':
                owner = value.value if prepare else value
                # 旧安装器已接线，但延迟绑定失败必须保持 store=None，不能授予目录。
                original = service.authorize
                owner.bind(WorkbenchStore(tmp_path/'workbench.sqlite3'), controls)
        assert source.names() == ('demo_file',) and source.get('demo_file') is file_tool
        assert service.authorize is original
        if name == 'workspace_tools':
            assert owner.store is None
            source.fail_name = ''
            owner.bind(WorkbenchStore(tmp_path/'workbench.sqlite3'), controls)
            assert len(owner.tools) == 5 and owner.store is not None
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_registration_cleanup_does_not_remove_a_replacement(tmp_path):
    service, tool, _ = demo_service(tmp_path)
    source = FailAfterInsert({'demo_file': tool})
    source.fail_name, source.replace_name = 'manage_agent_memory', 'read_agent_memory'
    replacement = source.replacement = DemoFileTool(tmp_path)
    service.executor.tool_host.registry = source
    original = service.authorize
    try:
        with pytest.raises(ValueError, match='^synthetic_registration_failure$'):
            capability_call(service, tmp_path, 'memory_tools')
        assert source.get('read_agent_memory') is replacement
        assert source.get('manage_agent_memory') is None and source.get('demo_file') is tool
        assert service.authorize is original
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


@pytest.mark.parametrize('failure', ['instance_type', 'permission_binding', 'file_resolver'])
def test_failed_host_is_unusable_preserves_error_and_never_closes_borrowed_runtime(tmp_path, failure, monkeypatch):
    service, tool, runtime = demo_service(tmp_path)
    borrowed_closes, owned = [], []
    runtime.close = lambda: borrowed_closes.append(True)
    original_own = HostResources.own
    def own(self, name, resource, close=None):
        owned.append(resource)
        return original_own(self, name, resource, close)
    monkeypatch.setattr(HostResources, 'own', own)
    options = {}
    if failure == 'instance_type':
        options['runtime_instances'] = object()
        error = 'instance_registry_required'
    elif failure == 'file_resolver':
        options['file_resolver'] = object()
        error = 'file_delivery_host_resolver_required'
    else:
        controls = PermissionControls(tmp_path/'permissions.json')
        controls.bind_registry(ToolRegistry())
        options['permissions'] = controls
        error = 'permission_registry_conflict'
    try:
        with pytest.raises((TypeError, ValueError, AgentBoundaryError), match='^' + error + '$'):
            ServiceHost(service, requester='owner', **options)
        assert owned
        for resource in owned:
            with pytest.raises(sqlite3.ProgrammingError):
                resource.db.execute('SELECT 1')
        with pytest.raises(AgentBoundaryError, match='^host_authorization_denied$'):
            service.bind(AgentScope('owner', 'angelos:one')).submit(demo_request(tool))
        assert borrowed_closes == [] and tool.calls == 0 and runtime.calls == []
        # 已准备的记录工具可留作失败诊断，但不能继续通过服务授权使用。
        assert service.executor.tool_host.registry.get('read_task_records') is not None
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_host_precondition_conflict_does_not_poison_an_untouched_service(tmp_path):
    service, _, _ = demo_service(tmp_path)
    service.conversation_scope = ('existing-owner', 'angelos:')
    original, profile = service.authorize, service.executor.profile
    try:
        with pytest.raises(AgentBoundaryError, match='^conversation_host_conflict$'):
            ServiceHost(service, requester='other')
        assert service.authorize is original and service.executor.profile is profile
        assert service.executor.tool_host.registry.names() == ('demo_file',)
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_failed_assembly_does_not_cancel_an_already_running_attempt(tmp_path):
    service, tool, runtime = demo_service(tmp_path)
    entered, release = threading.Event(), threading.Event()
    closed, original = [], runtime.call_chat_json
    runtime.close = lambda: closed.append(True)
    def run(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)
    runtime.call_chat_json = run
    try:
        handle = service.bind(AgentScope('owner', 'existing:one')).submit(demo_request(tool))
        assert entered.wait(5)
        with pytest.raises(TypeError, match='^instance_registry_required$'):
            ServiceHost(service, runtime_instances=object())
        assert not service.task_store.get(handle.task_id, requester='owner', session='existing:one').get('cancel_requested')
        release.set()
        deadline = time.monotonic() + 5
        while (row := service.coordinator.get(handle.task_id)) and row['worker_active']:
            assert time.monotonic() < deadline
            time.sleep(.005)
        assert not closed and tool.calls == 1 and tool.path.is_file()
        assert service.task_store.get(handle.task_id, requester='owner', session='existing:one')['status'] == 'completed'
    finally:
        release.set()
        service.coordinator.shutdown(wait=True); service.task_store.close()


def test_workspace_binding_and_source_ceiling_are_live_after_composition(tmp_path):
    with assembled(tmp_path, 'host', 'aleph', 'unbound') as f:
        original = f.service.authorize
        first = original(f.scope, f.task, 'inspect')
        assert not any(n.startswith('workspace_') for n in first.allowed_tools)
        f.host.bind_workbench(f.store)
        bound = original(f.scope, f.task, 'inspect')
        assert 'workspace_read_lines' in bound.allowed_tools and f.service.authorize is original
        old = {**f.task, 'host_grant': {'allowed_tools': ['workspace_info']}}
        assert {n for n in original(f.scope, old, 'resume').allowed_tools if n.startswith('workspace_')} == {'workspace_info'}
        f.store.change('workspace', 'fixture-workspace', lambda row: row.update(path=''))
        changed = original(f.scope, f.task, 'inspect')
        assert not any(n.startswith('workspace_') for n in changed.allowed_tools)
        assert changed.tool_context['angelos_workspace_binding'] is None


def test_registration_cleanup_error_keeps_primary_failure_and_host_closed(tmp_path, caplog):
    service, tool, runtime = demo_service(tmp_path)
    class BrokenCleanup(FailAfterInsert):
        def unregister(self, name, *, expected):
            raise OSError('SYNTHETIC_PRIVATE_CLEANUP_DETAIL')
    source = BrokenCleanup({'demo_file': tool})
    source.fail_name = 'inspect_runtime_instance'
    service.executor.tool_host.registry = source
    closed = []
    runtime.close = lambda: closed.append(True)
    try:
        with pytest.raises(ValueError, match='^synthetic_registration_failure$'):
            ServiceHost(service, runtime_instances=instance_registry())
        assert source.get('inspect_runtime_instance') is not None
        assert service.authorize(AgentScope('local-angelos', 'angelos:one'), {}, 'submit') is None
        assert closed == [] and runtime.calls == [] and tool.calls == 0
        assert 'host_registration_cleanup_failed:OSError' in caplog.text
        assert 'SYNTHETIC_PRIVATE_CLEANUP_DETAIL' not in caplog.text
    finally:
        service.coordinator.shutdown(wait=True); service.task_store.close()
