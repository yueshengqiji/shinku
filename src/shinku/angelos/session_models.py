"""会话模型配置与执行器绑定。工作台拥有持久化，任务派发时冻结运行实例。

读取顺序：ensure绑定旧会话默认 -> select保存本会话 -> for_task冻结本次派发。
模型/消息不能选择执行器；跨角色委托继续使用原宿主执行器。SDK凭据仅存在内存。
"""
from dataclasses import replace
import os
import threading

from shinku.llm.runtime import LLMRuntime
from shinku.llm.policy import RuntimePolicy
from shinku.agent_runtime.execution import AgentExecutor
from .host_assembly import HostResources, SessionModelDependencies


class OwnedRuntime(LLMRuntime):
    """显式工厂自建的运行时；拥有每次构造/热切换创建的 SDK，不接管借入实例。

    通用 LLMRuntime.close 只刷新计数。这里仅补所有权，不改变调用或模型策略。
    热切换前的 SDK 可能仍被在途任务借用，保留到宿主排空后统一关闭。
    """

    def __init__(self, **options):
        self._init_ownership()
        try:
            super().__init__(**options)
        except BaseException:
            self.close()
            raise

    def _init_ownership(self):
        self._client_lock = threading.RLock()
        self._client_resources = HostResources()
        self._client_ids = set()
        self._client_closing = False
        self.close_failures = ()

    def _remember_client(self, bundle):
        client = bundle.client
        if id(client) not in self._client_ids and callable(getattr(client, 'close', None)):
            self._client_resources.own('client_' + str(len(self._client_ids)), client)
            self._client_ids.add(id(client))
        return bundle

    def _make_aux_bundle(self):
        with self._client_lock:
            if self._client_closing:
                raise ValueError('owned_runtime_closed')
            return self._remember_client(super()._make_aux_bundle())

    def _make_chat_bundle(self):
        with self._client_lock:
            if self._client_closing:
                raise ValueError('owned_runtime_closed')
            return self._remember_client(super()._make_chat_bundle())

    def _make_fallback_bundle(self):
        with self._client_lock:
            if self._client_closing:
                raise ValueError('owned_runtime_closed')
            bundle = super()._make_fallback_bundle()
            return self._remember_client(bundle) if bundle is not None else None

    def reload_from_config(self, **options):
        with self._client_lock:
            if self._client_closing:
                raise ValueError('owned_runtime_closed')
            return super().reload_from_config(**options)

    def close(self):
        # 兼容跳过构造器的旧适配/夹具；正常路径已从 bundle 创建时追踪全部 SDK。
        if not hasattr(self, '_client_resources'):
            self._init_ownership()
        with self._client_lock:
            if self._client_closing:
                return
            self._client_closing = True
            for name in ('chat', 'aux', 'fallback_chat'):
                bundle = getattr(self, name, None)
                if bundle is not None:
                    self._remember_client(bundle)
            self._client_resources.own('runtime_metrics', self, super().close)
            self.close_failures = self._client_resources.close()

    def close_checked(self):
        """严格工厂关闭汇总故障；旧 close 保持兼容，同一 SDK 不重复释放。"""
        self.close()
        if self.close_failures:
            from .host_lifecycle import HostShutdownError
            raise HostShutdownError('runtime_clients', self.close_failures)


class SessionRuntime(OwnedRuntime):
    """每个实例固定环境快照，调用时也不读取另一会话的思考/供应商配置。"""
    def __init__(self, settings, selection, metadata, *, native_tool_allowlist):
        self.environment = dict(os.environ)
        for channel in ('CHAT', 'AUX'):
            self.environment.update({f'SHINKU_{channel}_API_KEY': settings.api_key,
                f'SHINKU_{channel}_BASE_URL': settings.base_url,
                f'SHINKU_{channel}_API_PROTOCOL': settings.protocol,
                f'SHINKU_{channel}_MODEL_NAME': selection['modelId']})
        effort = selection['effort']
        self.environment['SHINKU_LLM_THINKING_MODE'] = 'disabled' if effort == 'off' else 'auto' if effort == 'auto' else 'enabled'
        self.environment['SHINKU_LLM_REASONING_EFFORT'] = '' if effort in {'auto', 'off'} else effort
        # ModelControls 已按本次供应商/模型解析能力；不能继承默认会话的旧白名单。
        self.environment['SHINKU_NATIVE_TOOL_PROVIDER_ALLOWLIST'] = native_tool_allowlist
        policy = replace(RuntimePolicy.from_environment(self.environment),
                         chat_timeout_seconds=settings.timeout_seconds, aux_timeout_seconds=settings.timeout_seconds)
        super().__init__(runtime_policy=policy)
        self.chat.client._shinku_model_limits = dict(metadata)
        self.aux.client._shinku_model_limits = dict(metadata)

    def _env(self, key, default=''):
        return self.environment.get('SHINKU_' + key, default)

    def _apply_circuit_policy(self):
        # 默认宿主已配置进程级熔断器；创建会话客户端不得重新配置共享状态。
        pass

class SessionModels:
    """持有本会话 SDK/压缩器；基础执行器、观察器和配置由上游借入。

    选择/删除/clear 的调用方先持有工作台与服务锁并确认相关任务空闲。
    本地锁保护客户端集合，不反向获取服务锁；close 是永久退出，容量刷新用 clear。
    """

    def __init__(self, dependencies: SessionModelDependencies, base):
        if not isinstance(dependencies, SessionModelDependencies):
            raise TypeError('session_model_dependencies_required')
        self.dependencies, self.base, self.store = dependencies, base, None
        self.lock = threading.RLock()
        self.entries = {}
        self._resources = {}
        self.closed = False
        self.close_failures = ()

    def bind_store(self, store):
        with self.lock:
            self._require_open()
            if self.store is not None and self.store.path != store.path:
                raise ValueError('session_model_store_conflict')
            self.store = store

    def _require_open(self):
        if self.closed:
            raise ValueError('session_models_closed')

    def ensure(self, cid):
        """已保存的会话不再跟随全局默认；旧会话优先保留最近一轮的模型选择。"""
        with self.lock:
            self._require_open()
            if self.store is None:
                raise ValueError('session_model_store_required')
            # 模型目录会被页面轮询；已有选择只读元信息，不重复解码历史正文。
            # 真正缺选择的旧会话仍走原完整读取/再检查/首次绑定，保留最近模型优先级。
            meta = self.store.conversation_meta(cid)
            if meta.get('modelSettings'):
                return dict(meta['modelSettings'])
            c = self.store.read('conversation', cid)
            if not c.get('modelSettings'):
                previous = next((t['model_settings'] for t in reversed(c['turns']) if t.get('model_settings')), None)
                selected = dict(previous or self.dependencies.models.snapshot()['selected'])
                c = self.store.change('conversation', cid, lambda row: row.update(modelSettings=selected))
            return dict(c['modelSettings'])

    def dispatch_selection(self, cid):
        """对本次派发核验已保存选择，目录变化后不得复用已撤下模型的执行器。"""
        from shinku.agent_runtime.contracts import AgentBoundaryError
        selected = self.ensure(cid)
        try:
            self.dependencies.models.validate(selected)
        except ValueError as exc:
            if str(exc) == 'model_not_discovered':
                raise AgentBoundaryError('selected_model_unavailable') from exc
            raise
        return selected

    def snapshot(self, cid):
        result = self.dependencies.models.snapshot()
        selected = self.ensure(cid)
        result.update(selected=selected, scope='conversation', conversationId=cid)
        metadata = self.dependencies.models._metadata(selected['providerId'], selected['modelId'])
        from shinku.llm.model_limits import model_limits
        with self.lock:
            entry = self.entries.get(cid)
            result['contextLimits'] = (model_limits(entry[1].profile.runtime.chat) if entry and entry[0] == selected else
                {'window_tokens': metadata['contextWindow'], 'source': metadata['contextSource'] if metadata['contextWindow'] else 'unknown'})
        return result

    def _build(self, selected):
        from .runtime_view import AngelosRuntime
        resources = HostResources()
        raw = self.dependencies.models.create_runtime(selected)
        resources.own('model_client', raw, getattr(raw, 'close_checked', None))
        try:
            runtime = AngelosRuntime(raw, self.dependencies.reasoning_view, usage_sink=self.dependencies.usage_sink,
                compaction_path=self.dependencies.compaction_path, compaction_supported=self.base.profile.runtime_meters_budget,
                context_awareness=True)
            resources.own('compactor', runtime.compactor, runtime.compactor.db.close)
            executor = AgentExecutor(self.base.tool_host, replace(self.base.profile, runtime=runtime, profile_id=selected['modelId']))
        except BaseException:
            # 清理错误只记类型，不能掩盖构造失败；基础客户端/共享观察器不在此表。
            resources.close()
            raise
        self._resources[executor] = resources
        return executor

    def _close(self, executor):
        # 新选择已提交/旧会话已删除后，清理故障不能谎报保存失败并诱发重试。
        resources = self._resources.pop(executor, None)
        if resources is not None:
            return resources.close()
        return ()

    def select(self, cid, data):
        # 调用方持有工作台及服务锁并确认该会话没有活动任务；客户端构建不调用模型。
        with self.lock:
            self._require_open()
            self.dependencies.models.validate(data)
            candidate = self._build(data)
            try:
                self.store.change('conversation', cid, lambda c: c.update(modelSettings=dict(data)))
                old = self.entries.get(cid)
                self.entries[cid] = (dict(data), candidate)
                if old:
                    self._close(old[1])
            except Exception:
                self._close(candidate)
                raise
        return self.snapshot(cid)

    def for_task(self, scope, task):
        with self.lock:
            self._require_open()
            if scope.requester != self.dependencies.requester or not scope.session.startswith('angelos:'):
                return self.base
            cid = scope.session.removeprefix('angelos:')
            selected = self.dispatch_selection(cid)
            entry = self.entries.get(cid)
            if entry and entry[0] == selected:
                return entry[1]
            candidate = self._build(selected)
            self.entries[cid] = (dict(selected), candidate)
            if entry:
                self._close(entry[1])
            return candidate

    def context_status(self, cid, binding):
        with self.lock:
            self._require_open()
            entry = self.entries.get(cid)
            return (entry[1] if entry else self.base).profile.runtime.compactor.status(binding)

    def forget(self, cid):
        with self.lock:
            entry = self.entries.pop(cid, None)
            if entry:
                self._close(entry[1])

    def clear(self):
        """全局空闲时刷新缓存；不关闭借入的基础运行时和观察器。"""
        with self.lock:
            failures = []
            for _, executor in self.entries.values():
                failures.extend(self._close(executor))
            self.entries.clear()
            return tuple(failures)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.close_failures = self.clear()

    def close_checked(self):
        """全部会话都尝试关闭后报告故障，不让一个 SDK 失败阻断其它会话释放。"""
        self.close()
        if self.close_failures:
            from .host_lifecycle import HostShutdownError
            raise HostShutdownError('session_models', self.close_failures)
