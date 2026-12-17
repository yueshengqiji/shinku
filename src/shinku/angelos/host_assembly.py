"""Angelos 的显式装配边界；依赖构造与独立宿主组合根，不替换服务执行方法。

阅读顺序：SessionModelDependencies 描述会话客户端依赖，SelectedExecutor 选择
一次派发的执行器，HostAssembly 保留基础构造入口，assemble_host 组合完整宿主
并把最终绑定交给真正的 AgentService 构造器。
HostResources 只关闭显式登记的自有资源；协调器、原始模型和外部监听器默认
仍由工厂管理。工厂先停止入口并等待工作线程，再关闭这里的资源。
"""
from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.execution import AgentExecutor


@dataclass(frozen=True)
class SessionModelDependencies:
    """只传会话模型需要的依赖，不把整个可变 ServiceHost 当作服务定位器。"""

    requester: str
    models: Any
    reasoning_view: Any
    usage_sink: Any
    compaction_path: Path | None = None


class SelectedExecutor(AgentExecutor):
    """具名选择适配器；既有执行器的 run、profile 和工具宿主仍由原对象持有。

    AgentService 在 _queue 中调用 for_task，并把返回对象固定到本次尝试。
    这里不保存任务、客户端或凭据副本，也不在执行分片中重新选择模型。
    """

    def __init__(self, base: AgentExecutor, selector: Callable):
        if not isinstance(base, AgentExecutor) or not callable(selector):
            raise TypeError('host_executor_selection_required')
        self.base, self.selector = base, selector

    @property
    def profile(self):
        return self.base.profile

    @profile.setter
    def profile(self, value):
        self.base.profile = value

    @property
    def tool_host(self):
        return self.base.tool_host

    def for_task(self, scope, task):
        executor = self.selector(scope, task)
        if not isinstance(executor, AgentExecutor) or executor is self:
            raise AgentBoundaryError('host_executor_required')
        return executor

    def run(self, **kwargs):
        return self.base.run(**kwargs)


class HostResources:
    """唯一的登记/关闭责任表，按创建逆序关闭；借入资源不登记。

    失败只留下资源名和异常类型，不能把凭据或数据库内容写进诊断。清理失败
    不阻止其它资源释放，也不能把已交付任务变成需要业务重跑的失败。
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._entries = []
        self._identities = set()
        self.closing = False
        self.closed = False
        self.failures = ()

    def own(self, name, resource, close=None):
        callback = close if close is not None else getattr(resource, 'close', None)
        if not callable(callback):
            raise TypeError('host_resource_close_required')
        with self._lock:
            if self.closed or self.closing:
                raise RuntimeError('host_resources_closed')
            if id(resource) in self._identities or any(row[0] == name for row in self._entries):
                raise ValueError('host_resource_already_owned')
            self._identities.add(id(resource))
            self._entries.append((name, resource, callback))
        return resource

    def close(self):
        with self._lock:
            if self.closed:
                return self.failures
            if self.closing:
                raise RuntimeError('host_resources_closing')
            self.closing = True
            failures = list(self.failures)
            try:
                while self._entries:
                    name, resource, close = self._entries.pop()
                    self._identities.discard(id(resource))
                    try:
                        close()
                    except BaseException as exc:
                        failure = (name, type(exc).__name__)
                        failures.append(failure)
                        logging.getLogger(__name__).warning('host_resource_close_failed:%s:%s', *failure)
                        if not isinstance(exc, Exception):
                            raise
            finally:
                # close 回调可能阻塞；开始关闭不是已经关完。上游持有同一个关闭
                # Future，期限届满不会取消它，也不会越过仍被它借用的后续资源。
                self.failures = tuple(failures)
                self.closing = False
                self.closed = not self._entries
            return self.failures


@dataclass(frozen=True)
class HostAssembly:
    """给集成人/工厂的构造入口；授权链必须先组合好再注入。

    这不接管旧工具安装器的副作用，也不默认为共享 QQ 服务启用 Angelos。
    现有 ServiceHost(service, ...) 是兼容入口；完全显式的工厂应使用此入口
    创建服务，工具/委托/契约接线仍由各自所有者提供。
    """

    executor: AgentExecutor
    authorize: Callable
    executor_selector: Callable | None = None

    def create_service(self, *, task_store, coordinator, **options):
        from shinku.agent_runtime.service import AgentService

        if not isinstance(self.executor, AgentExecutor) or not callable(self.authorize):
            raise TypeError('host_dependencies_required')
        executor = (SelectedExecutor(self.executor, self.executor_selector)
                    if self.executor_selector is not None else self.executor)
        return AgentService(executor=executor, authorize=self.authorize,
                            task_store=task_store, coordinator=coordinator, **options)


def assemble_host(*, tool_registry, profile, authorize, task_store, coordinator,
                  requester='local-angelos', ready=None, models=None, reasoning_path=None, usage_sink=None,
                  memory_root=None, memory_policy=None, permissions=None,
                  diagnostic_units=('shinku-angelos.service', 'shinku-console.service'), delegation_principals=None,
                  file_resolver=None, reply_delivery=True, runtime_instances=None,
                  service_options=None, authorization_adapter=None):
    """独立宿主组合根：先建观察/执行依赖，再由真实 AgentService 一次绑定授权。

    profile/runtime、tasks、coordinator、models 配置和 usage_sink 均借入；本入口
    创建自己的 ToolHost/AgentExecutor，不改借入 profile 或外部执行器。registry
    是工厂明确提供的可变目录，内置工具注册在此；插件仍持有原 handler 身份。
    host.resources 唯一持有新观察库、压缩器和会话客户端。工厂使用 HostLifetime
    显式登记其余自有资源，排空后关闭。authorization_adapter 在未发布的 host 上
    装配宿主特有插件/材料，返回完整链，不能在返回后再覆盖 service.authorize。
    """
    from shinku.agent_runtime.execution import ExecutionProfile
    from shinku.agent_runtime.service import AgentService, ServiceBinding
    from shinku.hosts.tool_host import ToolHost
    from .host import ServiceHost
    from .host_lifecycle import HostActivity

    if not isinstance(profile, ExecutionProfile) or not callable(authorize):
        raise TypeError('host_dependencies_required')
    if type(reply_delivery) is not bool:
        raise TypeError('reply_delivery_host_boolean_required')
    options = dict(service_options or {})
    if set(options) - {'task_view_reader', 'material_store', 'recovery_enabled', 'result_exporter'}:
        raise TypeError('host_service_option_invalid')
    host = ServiceHost.__new__(ServiceHost)
    host.resources = HostResources()
    host.activity = HostActivity(host)
    host.requester, host.single_loop = requester, True
    try:
        bind_limits = getattr(models, 'bind_runtime_limits', None)
        if callable(bind_limits):
            bind_limits()
        executor = host._observe_executor(AgentExecutor(ToolHost(tool_registry), profile),
                                          models, reasoning_path, usage_sink)
        host._executor_identity(executor, models, ready)

        def binding(service, original):
            host.service = service
            combined = host._prepare_authorization(service, original, memory_root=memory_root,
                memory_policy=memory_policy, permissions=permissions, reasoning_path=reasoning_path,
                diagnostic_units=diagnostic_units, runtime_instances=runtime_instances, file_resolver=file_resolver)
            host._catalog(executor)
            if authorization_adapter is not None:
                combined = authorization_adapter(host, combined)
            combined, conversation_authorizer = host._prepare_delegation(service, combined, delegation_principals)
            if not callable(combined):
                raise TypeError('host_authorizer_required')
            return ServiceBinding(host.activity.authorizer(combined), (requester, 'angelos:'),
                                  reply_delivery, conversation_authorizer)

        AgentService(executor=executor, authorize=authorize, task_store=task_store, coordinator=coordinator,
                     binding_factory=binding, **options)
        return host
    except BaseException:
        # 尚未发布，也没有执行任务；只释放本入口自有视图，借入 SDK/账本由工厂清理。
        host.resources.close()
        raise
