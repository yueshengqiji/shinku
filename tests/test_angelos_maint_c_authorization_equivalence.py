"""C3 新旧授权差分；此文件也在冻结的迁移前源码执行。

真实 ServiceHost、旧安装入口、工具注册表和工作台 SQLite 共用合成输入。
记录授权全字段及撤权结果，供固定基线/候选逐项比较，不访问实例或日志端点。
"""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass, replace
import json
from types import SimpleNamespace

import pytest

from shinku.agent.task_state import new_task
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.demo import demo_service
from shinku.agent_memory.service import AgentMemoryService
from shinku.agent_memory.tools import install_memory_tools
from shinku.angelos.host import ServiceHost
from shinku.angelos.instance_registry import InstanceRegistry, RuntimeInstance
from shinku.angelos.instance_tools import install_instance_tools
from shinku.angelos.permissions import PermissionControls, read_only
from shinku.angelos.service_logs import install_service_logs
from shinku.angelos.store import WorkbenchStore
from shinku.angelos.task_records import install_task_records
from shinku.angelos.workspace_tools import install_workspace_tools


CASES = ('deny', 'foreign_requester', 'foreign_session', 'ask', 'read', 'readonly',
         'full', 'ultra', 'allowlist', 'blocked', 'resume_ceiling', 'unbound', 'empty_root')
LEVELS = ('zayin', 'he', 'waw', 'aleph')


def instance_registry():
    # 只登记不连接；独立网络守卫也会拒绝任何非测试访问。
    return InstanceRegistry((RuntimeInstance('fixture', '合成实例', 'fixture.service',
        'http://127.0.0.1:24567', 'angelos'),))


def grant_snapshot(value, root):
    """只规范化夹具目录；保留全部 grant/policy 字段，回调记录实时布尔结果。"""
    if is_dataclass(value):
        return {f.name: grant_snapshot(getattr(value, f.name), root) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): grant_snapshot(v, root) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(grant_snapshot(v, root) for v in value)
    if isinstance(value, (list, tuple)):
        return [grant_snapshot(v, root) for v in value]
    if getattr(value, '__func__', None) is PermissionControls.check_operation:
        # 此回调需要调用参数。用相同只读操作实测各档位结果，不能当零参存活谓词调用。
        control = value.__self__
        try:
            value('workspace_read_lines', {}, {'angelos_permission_revision': control.revision}, read=True)
            result = 'allowed'
        except AgentBoundaryError as exc:
            result = exc.code
        return {'callback': 'check_operation', 'level': control.level, 'read': result}
    if callable(value):
        return value()
    if isinstance(value, str):
        return value.replace(str(root), '$FIXTURE')
    return value


@contextmanager
def assembled(root, style, level='he', case='ask'):
    root.mkdir(parents=True, exist_ok=True)
    service, file_tool, runtime = demo_service(root)
    base = service.authorize(AgentScope('owner', 'angelos:one'), {}, 'submit')
    live, calls = {'active': True}, []
    policy = replace(base.policy,
        allowed=frozenset({'demo_file', 'read_task_records', 'read_agent_memory', 'workspace_read_lines'})
            if case == 'allowlist' else frozenset(),
        blocked=frozenset({'read_task_records', 'inspect_runtime_instance', 'read_service_logs',
                          'manage_agent_memory', 'workspace_apply_patch'}) if case == 'blocked' else frozenset(),
        risk_by_tool={'demo_file': 'medium', 'read_task_records': 'high', 'workspace_read_lines': 'high',
                      'manage_agent_memory': 'high'})
    base = replace(base, authorization_ref='fixture-authority', policy=policy,
        permission_mode=case if case in {'read', 'readonly', 'full', 'ultra'} else 'ask',
        tool_context={'source_context': 'unchanged'}, still_authorized=lambda: live['active'])
    def authorize(scope, task, operation):
        calls.append((scope.requester, scope.session, operation))
        return None if case == 'deny' else base
    service.authorize = authorize
    controls = PermissionControls(root/'permission.json', default=level)
    controls.revision = 'fixture-permission-revision'
    store, host = WorkbenchStore(root/'workbench.sqlite3'), None
    try:
        if style == 'host':
            host = ServiceHost(service, requester='owner', permissions=controls,
                reasoning_path=root/'reasoning.sqlite3', diagnostic_units=('fixture.service',),
                runtime_instances=instance_registry(), memory_root=root/'memory')
            owner = host.workspace_tools
        else:
            records = install_task_records(service, 'owner')
            install_instance_tools(service, 'owner', instance_registry())
            install_service_logs(service, 'owner', root/'service-log-reads.sqlite3', ('fixture.service',))
            memory = AgentMemoryService(service, 'owner', root/'memory')
            assert install_memory_tools(service, memory) is None
            service.agent_memory = memory
            owner = install_workspace_tools(service, 'owner')
            controls.install(service, 'owner')
        # 与生产 Workbench 写入同形的合成完整记录，身份和时间固定便于跨进程差分。
        project = root/'project'; project.mkdir()
        workspace = {'id': 'fixture-workspace', 'name': '合成工作区',
                     'path': '' if case == 'empty_root' else str(project), 'description': ''}
        task = new_task(task_id='fixture-task', requester='owner', session='angelos:one',
            request='核对合成工作区', message_id='fixture-input', contract=None)
        task['execution_attempt'] = 1
        if case == 'resume_ceiling':
            task['host_grant'] = {'allowed_tools': ['workspace_info', 'workspace_read_lines']}
        turn = {'id': 'fixture-input', 'text': '核对合成工作区', 'task_id': task['task_id'],
                'stage': 'executing', 'workspace_snapshot': workspace}
        with store.transaction() as db:
            store.put(db, 'workspace', workspace)
            store.put(db, 'conversation', {'id': 'one', 'workspaceId': workspace['id'], 'title': '合成会话',
                'draft': '', 'turns': [turn], 'created': 1.0, 'updated': 1.0})
        if case != 'unbound':
            if host is not None:
                host.bind_workbench(store)
            else:
                records.workbench = store
                owner.bind(store, controls)
                controls.store = store
                memory.bind(store)
        scope = AgentScope('other' if case == 'foreign_requester' else 'owner',
            'private:one' if case == 'foreign_session' else 'angelos:one')
        assert calls == []  # 能力准备和工作台绑定不能请求来源授权或启动业务。
        yield SimpleNamespace(service=service, file_tool=file_tool, runtime=runtime, host=host,
            owner=owner, controls=controls, store=store, task=task, scope=scope, base=base, live=live, calls=calls)
    finally:
        service.coordinator.shutdown(wait=True)
        if host is not None:
            host.close()
        service.task_store.close()


@pytest.mark.parametrize('level', LEVELS)
@pytest.mark.parametrize('case', CASES)
def test_old_installers_and_service_host_keep_grant_fields_and_revocation(tmp_path, level, case, record_property):
    traces = {}
    for style in ('legacy', 'host'):
        root = tmp_path/style
        with assembled(root, style, level, case) as f:
            grants = [f.service.authorize(f.scope, f.task, operation) for operation in ('submit', 'inspect', 'resume')]
            assert f.calls == [(f.scope.requester, f.scope.session, op) for op in ('submit', 'inspect', 'resume')]
            before = [grant_snapshot(g, root) for g in grants]
            for grant in grants:
                if case == 'deny':
                    assert grant is None
                    continue
                assert grant.still_authorized()
                if case in {'foreign_requester', 'foreign_session'}:
                    assert grant is f.base
                    continue
                assert grant.authorization_ref == 'fixture-authority:angelos:fixture-permission-revision'
                assert grant.tool_context['source_context'] == 'unchanged'
                assert grant.policy.risk_by_tool['read_task_records'] == 'high'
                assert grant.policy.risk_by_tool['workspace_read_lines'] == 'high'
                assert all(grant.policy.accepts(n) for n in grant.allowed_tools)
                if level == 'zayin':
                    assert grant.allowed_tools == frozenset()
                elif level == 'he':
                    assert all(read_only(f.service.executor.tool_host.registry.get(n)) for n in grant.allowed_tools)
                if case not in {'full', 'ultra'}:
                    assert 'manage_agent_memory' not in grant.allowed_tools
                workspace_names = {n for n in grant.allowed_tools if n.startswith('workspace_')}
                if case == 'unbound':
                    assert not workspace_names
                elif case == 'empty_root':
                    assert workspace_names <= {'workspace_info'}
                elif case == 'resume_ceiling':
                    assert workspace_names <= {'workspace_info', 'workspace_read_lines'}
                if case in {'read', 'readonly'}:
                    assert 'workspace_apply_patch' not in workspace_names
            f.live['active'] = False
            source_revoked = [g.still_authorized() if g else None for g in grants]
            assert all(v in (False, None) for v in source_revoked)
            f.live['active'] = True
            f.controls.select('aleph' if level != 'aleph' else 'he', f.controls.revision)
            permission_revoked = [g.still_authorized() if g else None for g in grants]
            expected = None if case == 'deny' else case in {'foreign_requester', 'foreign_session'}
            assert permission_revoked == [expected] * 3
            assert f.file_tool.calls == 0 and f.runtime.calls == [] and not f.file_tool.path.exists()
            traces[style] = {'grants': before, 'source_revoked': source_revoked,
                             'permission_revoked': permission_revoked, 'source_calls': f.calls}
    assert traces['host'] == traces['legacy']
    record_property('authorization_trace', json.dumps(traces, ensure_ascii=False, sort_keys=True))
