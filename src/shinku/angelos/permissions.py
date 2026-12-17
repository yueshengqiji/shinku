"""Angelos 专属权限与一次性审批；不读写 Bot 的命令状态。

宿主显式安装后，原授权先校验身份/预算，再由本模块收紧候选工具。
审批绑定执行中的任务、尝试、权限版本与完整参数；浏览器只能批准已有请求，
不能提交工具调用。等待有界，取消/撤权/重启不会重放或自动批准。
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.tools.execution import ExecutionPolicy
from shinku.tools.registry import ToolRegistry

LEVELS = (
    {'id': 'zayin', 'label': 'ZAYIN', 'description': '仅对话 · 不调用工具'},
    {'id': 'he', 'label': 'HE', 'description': '只读'},
    {'id': 'waw', 'label': 'WAW', 'description': '执行前批准'},
    {'id': 'aleph', 'label': 'ALEPH', 'description': '授权工具及已登记目录扩展免确认 · 跨区留痕 · 无 root'},
)
INTERNAL = {'declare_task_contract', 'read_self_state', 'update_work_plan', 'link_prior_request',
            'read_work_context', 'task_material_read', 'request_context_compaction', 'request_task_extension', 'prepare_task_closeout', 'discover_tools'}


def require_unprivileged():
    """正式 Linux 宿主启动前设置继承到子进程的 no_new_privs，拒绝 root 启动。"""
    if not hasattr(os, 'geteuid') or os.geteuid() == 0:
        raise RuntimeError('angelos_unprivileged_host_required')
    if sys.platform == 'linux':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.prctl(39, 0, 0, 0, 0) != 1:
            raise RuntimeError('angelos_no_new_privileges_required')
    else:
        raise RuntimeError('angelos_privilege_guard_unsupported')


def read_only(handler):
    return (getattr(handler, 'agent_permission_class', '') == 'read' and not
        set(getattr(handler, 'agent_completion_effects', ()) or ()).intersection(
            {'write', 'delete', 'send', 'process_stop', 'command_run', 'memory_manage'}))


class PermissionControls:
    """唯一权限状态写入者；持久化失败不改变内存中的已生效档位。"""
    def __init__(self, path, *, default='he', approval_timeout=300):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.pending = {}
        self.audit = []
        self.timeout = approval_timeout
        self.level, self.revision = default, uuid.uuid4().hex
        self.store = None
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding='utf-8'))
            self.level = data.get('level')
        if self.level not in {v['id'] for v in LEVELS}:
            raise ValueError('invalid_permission_level')

    def snapshot(self):
        with self.lock:
            return {'available': True, 'level': self.level, 'revision': self.revision,
                    'levels': list(LEVELS), 'root': False,
                    'pending': [dict(v['public']) for v in self.pending.values()]}

    def select(self, level, revision):
        if level not in {v['id'] for v in LEVELS}:
            raise ValueError('invalid_permission_level')
        with self.lock:
            if revision != self.revision:
                raise ValueError('permission_version_conflict')
            if level == self.level:
                return self.snapshot()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex)
            try:
                with temporary.open('x', encoding='utf-8') as f:
                    os.chmod(temporary, 0o600)
                    json.dump({'level': level}, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)
            self.level, self.revision = level, uuid.uuid4().hex
            for row in self.pending.values():
                row['decision'] = 'revoked'
                row['event'].set()
            return self.snapshot()

    def decide(self, identifier, revision, decision):
        with self.lock:
            row = self.pending.get(identifier)
            if (row is None or row['public']['revision'] != revision or revision != self.revision
                    or row['decision'] is not None):
                raise ValueError('approval_expired')
            if decision not in {'approve', 'deny'}:
                raise ValueError('invalid_approval_decision')
            row['decision'] = decision
            row['event'].set()
            return self.snapshot()

    def install(self, service, requester):
        """旧 ServiceHost 的接线适配；新工厂在 AgentService 构造前组合依赖。

        保留旧调用签名，但不再逐个替换注册表中的原对象。后续注册/替换的工具
        也经过同一权限视图，插件仍能用原 handler 身份撤回自己的注册。
        """
        service.executor.tool_host.registry = self.bind_registry(service.executor.tool_host.registry)
        service.authorize = self.authorizer(service.authorize, requester=requester)

    def bind_registry(self, registry):
        """返回执行时始终受控的视图；不改写借入注册表，不绑定第二个宿主。"""
        if isinstance(registry, PermissionRegistry):
            if registry.controls is not self:
                raise AgentBoundaryError('permission_registry_conflict')
            guarded = registry
        else:
            guarded = PermissionRegistry(registry, self)
        current = getattr(self, 'registry', None)
        if current is not None:
            if current.source is not guarded.source:
                raise AgentBoundaryError('permission_registry_conflict')
            return current
        self.registry = guarded
        return guarded

    def authorizer(self, original, *, requester):
        """显式返回授权策略；拒绝不变，身份/预算先由原宿主核对，再收紧。"""
        if not callable(original) or getattr(self, 'registry', None) is None:
            raise TypeError('permission_dependencies_required')
        if isinstance(original, PermissionAuthorization) and original.controls is self:
            if original.requester != requester:
                raise AgentBoundaryError('permission_requester_conflict')
            return original
        return PermissionAuthorization(original, self, requester)

    def restrict(self, grant, *, respect_host_approval=False):
        """与来源宿主的工具集合取交集；跨进程宿主审批也由真实调用参数绑定。"""
        with self.lock:
            level, revision = self.level, self.revision
        registry = self.registry
        names = {n for n in grant.allowed_tools if grant.policy.accepts(n)}
        host_approvals = {n for n in names if grant.policy.requires_approval(n)} if respect_host_approval else set()
        if level == 'zayin':
            names.clear()
        elif level == 'he':
            names = {n for n in names if read_only(registry.get(n))}
        blocked = set(grant.policy.blocked) | (set(registry.names()) - names)
        if level == 'zayin':
            blocked |= INTERNAL
        allowed = names | ({n for n in INTERNAL if grant.policy.accepts(n)} if level != 'zayin' else set())
        policy = ExecutionPolicy(allowed=frozenset(allowed), blocked=frozenset(blocked),
            risk_by_tool=grant.policy.risk_by_tool, approval_required_by_risk=frozenset())
        return replace(grant, allowed_tools=frozenset(names), policy=policy,
            # 跨宿主不能把来源full展示成ultra；WAW仍在真实调用处逐次审批。
            permission_mode=('readonly' if level in {'he', 'zayin'} else
                             grant.permission_mode if respect_host_approval else 'ultra'),
            authorization_ref=grant.authorization_ref + ':angelos:' + revision,
            still_authorized=lambda: grant.still_authorized() and self.revision == revision,
            tool_context={**grant.tool_context, 'angelos_permission_revision': revision,
                          'angelos_permission_level': level, 'angelos_tool_discovery': True,
                          'angelos_check_operation': self.check_operation,
                          'delegation_approval_tools': sorted(host_approvals)})

    def check(self, handler, call, context):
        return self.check_operation(handler.tool_type, call, context, read=read_only(handler))

    def check_operation(self, tool, call, context, *, read, covered_tools=(), confirm_scope=False):
        """普通调用与范围登记共用档位判定；返回人工审批 ID，自动放行时返回 None。"""
        revision = context.get('angelos_permission_revision')
        with self.lock:
            if revision != self.revision:
                raise AgentBoundaryError('agent_permission_changed')
            level = self.level
        if level == 'zayin' or level == 'he' and not read:
            raise AgentBoundaryError('host_authorization_denied')
        host_tools = context.get('delegation_approval_tools', ())
        host_approval = tool in host_tools or not set(covered_tools).isdisjoint(host_tools)
        if not confirm_scope and not host_approval and (level != 'waw' or read):
            return
        return self.request_approval(tool, call, context)

    def request_approval(self, tool, arguments, context):
        """宿主登记精确范围，网页和 CLI 使用原审批通道批准当前操作。"""
        revision = context.get('angelos_permission_revision')
        task = context.get('agent_task_state', {})
        if not task.get('task_id') or (not str(task.get('session', '')).startswith('angelos:')
                and not context.get('agent_delegation_host')):
            raise AgentBoundaryError('approval_task_binding_required')
        identifier = uuid.uuid4().hex
        serialized = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
        public = {'id': identifier, 'revision': revision, 'tool': tool,
            'taskId': task['task_id'], 'conversationId': task['session'][8:] if task['session'].startswith('angelos:') else '',
            'originHost': context.get('agent_delegation_host', ''),
            'attempt': task.get('execution_attempt'), 'arguments': arguments,
            'digest': hashlib.sha256(serialized.encode()).hexdigest(), 'created': time.time()}
        rejected = context.setdefault('_angelos_denied_calls', set())
        if public['digest'] in rejected:
            raise AgentBoundaryError('approval_denied')
        row = {'public': public, 'event': threading.Event(), 'decision': None}
        with self.lock:
            if revision != self.revision:
                raise AgentBoundaryError('agent_permission_changed')
            self.pending[identifier] = row
        superseded = False
        def interrupted():
            nonlocal superseded
            # 收到新指令时解绑旧批准，让执行循环立即重新规划。
            inbox = context.get('angelos_turn_inputs')
            if inbox and not inbox.dispatchable():
                superseded = True
                raise AgentBoundaryError('user_input_changed')
            # 等待人的时间也在原任务预算内；迟到批准不能复活超时/取消的任务。
            from shinku.agent.budget import current_task_budget
            budget = current_task_budget()
            interrupt = context.get('agent_task_interrupt')
            return (revision != self.revision or bool(budget and budget.stop_reason())
                    or bool(callable(interrupt) and interrupt()))
        try:
            deadline = time.monotonic() + self.timeout
            while not row['event'].wait(.2):
                if interrupted():
                    raise AgentBoundaryError('approval_canceled')
                if time.monotonic() >= deadline:
                    raise AgentBoundaryError('approval_timed_out')
            if interrupted():
                raise AgentBoundaryError('approval_canceled')
            if row['decision'] != 'approve':
                rejected.add(public['digest'])
                raise AgentBoundaryError('approval_denied')
            return identifier
        finally:
            with self.lock:
                self.pending.pop(identifier, None)
                record = {**public, 'decision': 'superseded' if superseded else row['decision'] or 'expired', 'finished': time.time()}
                self.audit.append(record)
                self.audit = self.audit[-100:]
                if self.store is not None:
                    with self.store.transaction() as db:
                        self.store.put(db, 'tool_approval', record)


@dataclass(frozen=True)
class PermissionAuthorization:
    """稳定授权链节点；不依赖修改 service.authorize 才能组合或单独测试。"""

    original: object
    controls: PermissionControls
    requester: str

    def __call__(self, scope, task, operation):
        grant = self.original(scope, task, operation)
        if grant is None or scope.requester != self.requester or not scope.session.startswith('angelos:'):
            return grant
        return self.controls.restrict(grant)


class _PermissionView(Mapping):
    """动态只读目录；原注册表增删不会留下能执行的裸 handler 快照。"""

    def __init__(self, registry):
        self.registry = registry

    def __getitem__(self, name):
        handler = self.registry.get(name)
        if handler is None:
            raise KeyError(name)
        return handler

    def __iter__(self):
        return iter(self.registry.names())

    def __len__(self):
        return len(self.registry.names())


class PermissionRegistry(ToolRegistry):
    """在工具消费边界包权限，消除先安装权限/后安装工具的顺序漏洞。

    source 是插件注册的唯一所有者；这里不复制目录。unregister 保留原身份
    检查，不撤掉他人替换的对象，也不把退出目录等同于取消在途调用。
    """

    def __init__(self, source, controls):
        self.source, self.controls = source, controls
        self._wrapped = {}
        self._lock = threading.RLock()
        self._view = _PermissionView(self)

    def _wrap(self, name, handler):
        if handler is None:
            self._wrapped.pop(name, None)
            return None
        if isinstance(handler, ControlledTool):
            if handler.controls is not self.controls:
                raise AgentBoundaryError('permission_tool_conflict')
            return handler
        cached = self._wrapped.get(name)
        if cached is None or cached.handler is not handler:
            cached = self._wrapped[name] = ControlledTool(handler, self.controls)
        return cached

    def register(self, handler, *, name='', replace=False):
        if isinstance(handler, ControlledTool) and handler.controls is not self.controls:
            raise AgentBoundaryError('permission_tool_conflict')
        with self._lock:
            key = self.source.register(handler, name=name, replace=replace)
            self._wrapped.pop(key, None)
            return key

    def get(self, name):
        key = str(name or '').strip()
        with self._lock:
            return self._wrap(key, self.source.get(key))

    def unregister(self, name, *, expected):
        with self._lock:
            original = self.source.get(name)
            # 同时支持插件保留的原对象和执行视图返回的包装对象，身份必须对应。
            if (isinstance(expected, ControlledTool) and expected.controls is self.controls
                    and expected.handler is original):
                expected = original
            removed = self.source.unregister(name, expected=expected)
            if removed:
                self._wrapped.pop(str(name or '').strip(), None)
            return removed

    def view(self):
        return self._view

    def names(self):
        return self.source.names()

    def native_specs(self, *, allowed_tool_names=None):
        from shinku.tools.native_schema import build_openai_native_tool_specs
        return build_openai_native_tool_specs(self.view(), allowed_tool_names=allowed_tool_names)


class ControlledTool:
    """保留原工具的验证器/观察凭据，仅在实际副作用入口增加审批。"""
    def __init__(self, handler, controls):
        self.handler, self.controls = handler, controls

    def __getattr__(self, name):
        return getattr(self.handler, name)

    def execute(self, *, call, context, before_execute=None):
        try:
            self.controls.check(self.handler, call, context)
        except AgentBoundaryError as exc:
            return {"status": "blocked", "code": exc.code, "followup_context": "操作未执行：" + exc.code,
                    "state_updates": {"executed": False, "information_gap": exc.code}}
        # 可选的宿主守卫在批准后复核执行条件。没有权限时不会触发守卫或底层工具。
        if before_execute is not None:
            blocked = before_execute()
            if blocked is not None:
                return blocked
        inbox = context.get('angelos_turn_inputs') if isinstance(context, dict) else None
        if inbox and not inbox.dispatchable():
            return {'status': 'blocked', 'code': 'user_input_changed', 'followup_context': '等待批准期间收到新指令，此调用未执行。',
                    'state_updates': {'executed': False}}
        return self.handler.execute(call=call, context=context)
