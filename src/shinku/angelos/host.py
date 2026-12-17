"""把工作台输入接到已组装的独立 Agent，复用运行模型、工具、权限和业务账本。

浏览器不能提供 requester、权限、预算或工具实例。本机身份由宿主配置绑定；
每个工作台会话使用 angelos: 前缀，与 QQ 会话隔离，也不调用 QQ 送达入口。
"""
import json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

from shinku.agent.budget import TaskBudget, bind_task_budget
from shinku.agent.loop import AgentDecision
from shinku.agent.task_state import TaskContractError, validate_contract
from shinku.agent.verification import SmartCompletionVerifier
from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import AgentBoundaryError, canonical_hash
from shinku.agent_runtime.context import EXECUTION_METADATA_SYSTEM_PROMPT
from shinku.agent_runtime.answer_guidance import ANSWER_GUIDANCE, answer_context
from shinku.agent_runtime.task_contracts import task_guidance, task_target_coverage_gaps, validate_task_effects
from shinku.llm.response_protocol import observe_response, response_failure_kind, call_failure_metadata
from shinku.llm.output_budget import structured_output_scope
from shinku.agent_runtime.information import safe_text


def preparation_output(texts, response=None):
    """保留准备正文供故障复核；记录是资料，不授予执行或事实证据资格。"""
    if texts:
        text = '\n'.join(texts)
        source = 'preparation_model_output'
    else:
        try:
            text = json.dumps(response, ensure_ascii=False) if response is not None else ''
        except (TypeError, ValueError):
            text = ''
        source = 'preparation_return_object'
    return {'text': safe_text(text), 'source': source, 'validated': False,
            'is_fact_evidence': False, 'complete': False}


class PreparationFailure(AgentBoundaryError):
    """准备失败携带原费用、安全正文及结构化原因；不携带可执行契约。"""
    def __init__(self, code, usage, texts, response=None, *, detail=None):
        super().__init__(code)
        self.usage = usage
        self.failure = dict(preparation_output(texts, response), reason=code)
        if detail is not None:
            self.failure['detail'] = detail


class BridgeHost:
    def __init__(self, bridge):
        self.bridge = bridge
        # 只使用宿主确认的本机主人，不接收来自页面的账号标识。
        self.requester = next(iter(sorted(bridge.master_user_ids)), 'local-angelos')
        self.profile = bridge.execution_adapter.executor.profile
        self.model = str(getattr(getattr(self.profile.runtime, 'chat', None), 'model', '') or self.profile.profile_id)
        self.effect_catalog = bridge._task_effect_catalog
        self.registry_handlers = bridge._registry_handlers

    def port(self, conversation_id):
        return self.bridge.agent_calls.port_factory(AgentScope(self.requester, 'angelos:' + conversation_id))

    def task_id(self, conversation_id, request_key):
        return "agent:" + canonical_hash([self.requester, "angelos:" + conversation_id, request_key])[:32]

    def ready(self):
        commands = self.bridge.command_state
        return commands.is_agent_enabled() and not commands.is_stopped()

    def prepare(self, text, sources, workspace):
        if not self.ready():
            raise ValueError('agent_disabled')
        from shinku.agent_runtime.capability_answer import self_tool_question, capability_contract
        # 当前原话的纯自查由宿主选型；历史/附件不能将研究或行动任务改成自查。
        if self_tool_question(text) and all(s.get('id') == 'conversation-history' for s in sources):
            return {'contract': capability_contract(), 'preparation_usage': {'requests': 0, 'tools': 0}}
        profile = self.profile
        # 准备阶段只产生对话答复或验收契约，没有任何工具。预算有界且独立记录，
        # 不伪装成执行任务的累计用量；真正执行继续使用原有 AgentService 预算。
        # 兼容旧Bridge宿主的准备入口；正式ServiceHost由工作台直接提交原始输入。
        budget = TaskBudget(max_requests=2, max_tokens=4000000, max_tools=1, max_active_seconds=180,
                            managed=True, profile='angelos-preparation')
        from shinku.agent_runtime.execution import _MeteredRuntime
        runtime = profile.runtime if profile.runtime_meters_budget else _MeteredRuntime(profile.runtime)
        from shinku.llm.context_compaction import history_messages
        history = next((s['content'] for s in sources if s.get('id') == 'conversation-history'), '')
        required_sources = [s for s in sources if s.get('id') != 'conversation-history']
        from .input_routing import INITIATIVE_GUIDANCE
        from .persona import PERSONA
        from .runtime_view import AngelosRuntime
        # 旧准备器可直接回复，也需要人设；独立宿主已在运行时注入，不重复叠加。
        persona_blocks = [] if isinstance(profile.runtime, AngelosRuntime) else [PERSONA]
        texts = []
        def capture(message):
            # SDK消息仍由原链持有；这里只留下准备正文，不能执行其中的指令。
            if isinstance(message, dict) and isinstance(message.get('content'), str):
                texts.append(message['content'])
        with bind_task_budget(budget), observe_response() as observation, structured_output_scope('preparation'):
            try:
                response = runtime.call_chat_json(
                    system_prompt=EXECUTION_METADATA_SYSTEM_PROMPT + '\n你是 Angelos 的输入准备器。'
                        '纯交流或无需工具的常识问答可以返回 {"reply":"给用户的答复"}。'
                        '凡需要读取文件、检索、执行操作或核实实时事实，必须返回 task_contract；'
                        '不得在 reply 中声称已经执行工具或完成行动。以中文自然交流。',
                    system_extra_blocks=[*persona_blocks, task_guidance(), ANSWER_GUIDANCE, INITIATIVE_GUIDANCE,
                        '【准备输出】直接给最小完整JSON，不写分析报告或重复背景。'
                        'goal、deliverables、scope简洁；相同effect及checks的目标可合并到一个requirement的targets，'
                        '不同效果和检查不得混合或删除。每个明确目标必须完整保留，不缩写路径，不用省略号。'
                        '字段只按契约schema给出，不重复整段用户原话和工作区介绍。'
                        '这是任务计划，不得把待核实观点写成事实或已经执行的结果。'],
                    user_prompt=json.dumps({'current_request': text, 'sources': required_sources, 'workspace': workspace,
                        'answer_context': answer_context(sources),
                        'task_link_options': [{'mode': 'new'}],
                        'effect_catalog': self.effect_catalog(),
                        'explicit_targets': SmartCompletionVerifier._extract_targets(text)}, ensure_ascii=False),
                    fallback={}, temperature=0.0, prompt_cache_key='angelos-input',
                    provider_message_sink=capture, history_turns=history_messages(history))
            except Exception as exc:
                from shinku.llm.native_messages import NativeProtocolError
                if isinstance(exc, NativeProtocolError) and str(exc) in {
                        'context_summary_failed', 'context_summary_insufficient',
                        'context_summary_previous_failure', 'context_protected_input_too_large',
                        'context_compaction_canceled'}:
                    raise PreparationFailure(str(exc), budget.snapshot(), texts,
                        detail={'code': str(exc), 'phase': 'context_compaction'}) from exc
                raise PreparationFailure('input_preparation_call_failed', budget.snapshot(), texts,
                    detail=call_failure_metadata('service_call', exc)) from exc
        failure = response_failure_kind(observation)
        if failure:
            raise PreparationFailure('input_preparation_' + failure, budget.snapshot(), texts, response)
        if not isinstance(response, dict):
            raise PreparationFailure('contract_preparation_failed', budget.snapshot(), texts, response)
        if set(response) == {'reply'} and isinstance(response['reply'], str) and response['reply'].strip():
            return {'reply': response['reply'], 'preparation_usage': budget.snapshot(),
                    'preparation_output': preparation_output(texts, response)}
        # 模型只提出契约；沿用现有宿主的效果资格和明确目标覆盖检查，
        # 防止把写入伪装成只读工具成功，或漏掉用户指定文件后仍进入执行。
        deps = SimpleNamespace(registry_handlers=self.registry_handlers, task_effect_catalog=self.effect_catalog)
        try:
            contract = validate_contract(response.get('task_contract'))
            validate_task_effects(contract, deps=deps)
            if task_target_coverage_gaps({'contract': contract, 'requests': [{'text': text}]},
                                         AgentDecision.final(''), deps=deps):
                raise TaskContractError('contract_explicit_targets_uncovered')
        except TaskContractError as exc:
            # 仅保存验证器的代码和字段路径，不暴露传输异常原文或推理内容。
            detail = {k: safe_text(str(v)) for k, v in {
                'code': str(exc), 'field_path': exc.field_path, 'phase': exc.phase}.items()}
            raise PreparationFailure('contract_preparation_rejected', budget.snapshot(), texts, response, detail=detail) from exc
        return {'contract': contract, 'preparation_usage': budget.snapshot(),
                'preparation_output': preparation_output(texts, response)}


def host_for_assembly(assembly):
    bridge = getattr(assembly, 'bridge', None)
    if bridge is None or getattr(bridge, 'execution_adapter', None) is None or getattr(bridge, 'agent_calls', None) is None:
        return None
    return BridgeHost(bridge)


def _turn_identity_reader(method):
    """保证本回调只需要 turn.id/task_id；覆写未声明时调用方须传完整原 turn。

    标记属于函数而非宿主类型，不把父类的字段承诺自动套到子类新实现。
    """
    method.reads_turn_identity_only = True
    return method


def _turn_references_reader(method):
    """累计用量仅需要完整身份集合；函数级声明不自动授予覆写回调相同契约。"""
    method.reads_turn_references_only = True
    return method


class ServiceHost(BridgeHost):
    """独立工作台的旧工厂兼容入口；自有资源统一登记，外部服务仍由工厂关闭。

    新工厂使用 host_assembly.assemble_host 在服务构造期间完成接线。本类的
    __init__ 保留已构造服务的兼容入口；两条路径共用能力组合与自有资源规则。
    """
    def __init__(self, service, *, requester='local-angelos', ready=None, models=None, reasoning_path=None, usage_sink=None,
                 memory_root=None, memory_policy=None, permissions=None,
                 diagnostic_units=('shinku-angelos.service', 'shinku-console.service'), delegation_principals=None,
                 file_resolver=None, reply_delivery=True, runtime_instances=None):
        from .host_assembly import HostResources
        self.resources = HostResources()
        from .host_lifecycle import HostActivity
        self.activity = HostActivity(self)
        self._assembly_started = False
        try:
            self._assemble(service, requester=requester, ready=ready, models=models, reasoning_path=reasoning_path,
                usage_sink=usage_sink, memory_root=memory_root, memory_policy=memory_policy, permissions=permissions,
                diagnostic_units=diagnostic_units, delegation_principals=delegation_principals,
                file_resolver=file_resolver, reply_delivery=reply_delivery, runtime_instances=runtime_instances)
        except BaseException:
            # 构造未完成时只能释放本入口新建资源；不关闭借入模型，也不重放业务。
            # 准备可能已经注册工具或替换执行视图；明确封住再次使用，不能恢复旧
            # 授权后继续启动这个半成品服务。未通过宿主前置校验则不影响原服务。
            if self._assembly_started:
                from .host_capabilities import failed_host_authorization
                self.service.authorize = failed_host_authorization
            self.resources.close()
            raise

    def _assemble(self, service, *, requester, ready, models, reasoning_path, usage_sink,
                  memory_root, memory_policy, permissions, diagnostic_units, delegation_principals,
                  file_resolver, reply_delivery, runtime_instances):
        from shinku.agent_runtime import AgentService
        if not isinstance(service, AgentService):
            raise TypeError('agent_service_required')
        self.service, self.requester = service, requester
        self.single_loop = True
        # 独立工厂可能先恢复选择、后创建SDK客户端；容量须在包装执行器前绑定。
        bind_limits = getattr(models, 'bind_runtime_limits', None)
        if callable(bind_limits):
            bind_limits()
        # 普通会话默认直接交付；仅宿主装配可选旧模式，页面/模型不能切换此策略。
        if type(reply_delivery) is not bool:
            raise TypeError('reply_delivery_host_boolean_required')
        if service.conversation_scope not in (None, (requester, 'angelos:')):
            raise AgentBoundaryError('conversation_host_conflict')
        self._assembly_started = True
        service.conversation_reply_delivery = reply_delivery
        service.conversation_scope = (requester, 'angelos:')
        service.executor = self._observe_executor(service.executor, models, reasoning_path, usage_sink)
        self._executor_identity(service.executor, models, ready)
        authorize = self._prepare_authorization(service, service.authorize, memory_root=memory_root,
            memory_policy=memory_policy, permissions=permissions, reasoning_path=reasoning_path,
            diagnostic_units=diagnostic_units, runtime_instances=runtime_instances, file_resolver=file_resolver)
        # 旧工厂兼容入口也只发布一次最终授权；新组合根使用构造期 ServiceBinding。
        authorize, conversation_authorizer = self._prepare_delegation(service, authorize, delegation_principals)
        service.conversation_authorizer = conversation_authorizer
        service.angelos_submit_read = self.activity.submit_read
        service.authorize = self.activity.authorizer(authorize)
        self._catalog(service.executor)

    def _observe_executor(self, executor, models, reasoning_path, usage_sink):
        """装配自有观察器；新组合根传新建执行器，旧兼容入口仍按旧约定接线。"""
        from .runtime_view import AngelosRuntime, ReasoningView
        from .usage_view import UsageView
        self.reasoning_view = ReasoningView(reasoning_path)
        self.resources.own('reasoning_view', self.reasoning_view, self.reasoning_view.db.close)
        self.usage_view = UsageView(Path(reasoning_path).with_name('usage-view.sqlite3') if reasoning_path else None,
                                   downstream=usage_sink)
        self.resources.own('usage_view', self.usage_view, self.usage_view.db.close)
        runtime = AngelosRuntime(executor.profile.runtime, self.reasoning_view, usage_sink=self.usage_view,
            compaction_path=Path(reasoning_path).with_name('context-compactions.sqlite3') if reasoning_path else None,
            compaction_supported=executor.profile.runtime_meters_budget, context_awareness=True)
        self.resources.own('default_compactor', runtime.compactor, runtime.compactor.db.close)
        # 兼容已构造服务的工厂；原始模型仍借入，不因本视图关闭而关闭它。
        executor.profile = replace(executor.profile, runtime=runtime)
        self.session_models = None
        if models is not None and callable(getattr(models, 'create_runtime', None)):
            from .session_models import SessionModels
            from .host_assembly import SelectedExecutor, SessionModelDependencies
            dependencies = SessionModelDependencies(self.requester, models, self.reasoning_view, self.usage_view,
                Path(reasoning_path).with_name('context-compactions.sqlite3') if reasoning_path else None)
            sessions = SessionModels(dependencies, executor)
            self.session_models = self.resources.own('session_models', sessions, sessions.close_checked)
            executor = SelectedExecutor(executor, self.session_models.for_task)
        return executor

    def _executor_identity(self, executor, models, ready):
        self.models = models
        self.profile = executor.profile
        self.model = str(getattr(getattr(self.profile.runtime, 'chat', None), 'model', '') or self.profile.profile_id)
        self._ready = ready or (lambda: True)

    def _prepare_authorization(self, service, original, *, memory_root, memory_policy, permissions,
                               reasoning_path, diagnostic_units, runtime_instances, file_resolver):
        """沿用 C3 的能力次序和判断，只返回完整授权，不发布半成品服务。"""
        requester = self.requester
        from .host_capabilities import compose_authorization
        from .task_records import prepare_task_records
        # 顺序与旧安装链保持一致；准备阶段只登记能力，不逐次覆盖授权入口。
        capabilities = [prepare_task_records(service, requester)]
        self.task_records = capabilities[-1].value
        self.task_records.output_reader = self.reasoning_view.outputs
        # 实例目录必须由可信工厂显式传入；默认不发现邻居服务、不读取其配置。
        self.instance_tools = ()
        if runtime_instances is not None:
            from .instance_registry import InstanceRegistry
            from .instance_tools import prepare_instance_tools
            if not isinstance(runtime_instances, InstanceRegistry):
                raise TypeError('instance_registry_required')
            capabilities.append(prepare_instance_tools(service, requester, runtime_instances))
            self.instance_tools = capabilities[-1].value
        self.service_logs = None
        # 独立工作台的 Linux user 日志能力；服务白名单由宿主固定，先注册再由
        # PermissionControls 收紧，ZAYIN 不能调用，HE 只获得真实只读能力。
        import sys
        if reasoning_path is not None and diagnostic_units and sys.platform == 'linux':
            from .service_logs import prepare_service_logs
            capabilities.append(prepare_service_logs(service, requester,
                Path(reasoning_path).with_name('service-log-reads.sqlite3'), diagnostic_units, instances=runtime_instances))
            self.service_logs = capabilities[-1].value
        self.memory = None
        if memory_root is not None:
            from shinku.agent_memory.service import AgentMemoryService
            from shinku.agent_memory.tools import prepare_memory_tools
            if getattr(service, 'agent_memory', None) is not None:
                raise AgentBoundaryError('agent_memory_host_conflict')
            self.memory = AgentMemoryService(service, requester, memory_root, policy=memory_policy)
            capabilities.append(prepare_memory_tools(service, self.memory))
            service.agent_memory = self.memory
        # 工作台延迟注册的工具也由权限目录包装；安装器不再承担补包裹的正确性。
        from .workspace_tools import prepare_workspace_tools
        capabilities.append(prepare_workspace_tools(service, requester))
        self.workspace_tools = capabilities[-1].value
        self.file_delivery = None
        if file_resolver is not None:
            from shinku.agent_runtime.file_delivery import TaskFileDelivery
            self.file_delivery = TaskFileDelivery(service, file_resolver)
        # 子代理管理器属于宿主；模型工具只由当前任务的显式登记动态供给。
        from .subagents import Subagents
        self.subagents = service.subagents = Subagents(service, requester, self.usage_view)
        self.permissions = permissions
        authorize = compose_authorization(original, capabilities)
        if permissions is not None:
            service.executor.tool_host.registry = permissions.bind_registry(service.executor.tool_host.registry)
            authorize = permissions.authorizer(authorize, requester=requester)
        return authorize

    def _catalog(self, executor):
        from shinku.agent_runtime.task_contracts import task_effect_catalog
        self.registry_handlers = executor.tool_host.registry.view
        self.effect_catalog = lambda: task_effect_catalog(deps=SimpleNamespace(
            registry_handlers=self.registry_handlers))

    def _prepare_delegation(self, service, authorize, principals):
        """复用原委托安装器；构造目标只收集接线，不先发布半条服务授权链。"""
        self.delegation = None
        conversation = getattr(service, 'conversation_authorizer', None)
        if not principals:
            return authorize, conversation
        from shinku.agent_runtime.delegation import DelegationGateway
        target = SimpleNamespace(executor=service.executor, task_store=service.task_store,
                                 authorize=authorize, conversation_authorizer=conversation)
        permissions = self.permissions
        gateway = DelegationGateway(target, principals, file_delivery=self.file_delivery,
            grant_filter=(lambda grant: permissions.restrict(grant, respect_host_approval=True)) if permissions else None)
        gateway.service = service
        self.delegation = gateway
        return target.authorize, target.conversation_authorizer

    def configure_delegation(self, configure):
        """旧 CLI 的可选配置在发布 HTTP 前接线；新工厂直接传 delegation_principals。

        配置安装器只写临时目标，成功后一次替换完整链；移除旧停机门后再包一层，
        避免叠包或让委托绕过最外层的临时停机门。已有任务时禁止重新装配。
        """
        from .host_lifecycle import AdmissionAuthorization
        with self.service._lock:
            current = self.service.authorize
            if (self.service._sessions or self.activity.stopping or self.resources.closed
                    or not isinstance(current, AdmissionAuthorization) or current.activity is not self.activity):
                raise AgentBoundaryError('delegation_binding_conflict')
            service = SimpleNamespace(executor=self.service.executor, task_store=self.service.task_store,
                authorize=current.original, conversation_authorizer=self.service.conversation_authorizer)
            target = SimpleNamespace(service=service, delegation=self.delegation, permissions=self.permissions,
                                     file_delivery=self.file_delivery, ready=self.ready)
            gateway = configure(target)
            gateway.service = self.service
            self.delegation = gateway
            self.service.conversation_authorizer = service.conversation_authorizer
            self.service.authorize = self.activity.authorizer(service.authorize)
            return gateway

    def ready(self):
        return not (self.resources.closed or self.resources.closing) and bool(self._ready())

    def close(self):
        """工厂停止入口/等待线程后关闭自有资源；忙时拒绝，不强杀在途调用。

        本方法不关闭借入的 AgentService、原始 SDK 或下游用量监听器；它们的
        唯一关闭责任仍在创建它们的工厂。服务重启、模式切换不属于此方法。
        """
        with self.service._lock, self.activity.condition:
            if self.resources.closed:
                return self.resources.failures
            rows = [self.service.coordinator.get(tid) or {} for tid in self.service._sessions]
            if (any(r.get('worker_active') or r.get('status') in {'queued', 'running', 'waiting_background'}
                    for r in rows) or self.reasoning_view.active_calls or self.activity.observations or self.activity.read_jobs):
                raise ValueError('host_close_busy')
            self.activity.stop_submissions()
            self.activity.reads_closed = True
            return self.resources.close()

    def bind_workbench(self, store):
        """只接受宿主工作台实例，浏览器不能提供数据库路径或替换已有绑定。"""
        current = self.task_records.workbench
        if current is not None and current.path != store.path:
            raise AgentBoundaryError('task_record_workbench_conflict')
        self.task_records.workbench = store
        if self.session_models is not None:
            self.session_models.bind_store(store)
        self.workspace_tools.bind(store, self.permissions)
        if self.permissions is not None:
            self.permissions.store = store
        if self.memory is not None:
            self.memory.bind(store)
        from .task_continuity import TaskContinuity
        if getattr(self.service, 'angelos_task_continuity', None) is None:
            self.service.angelos_task_continuity = TaskContinuity(self.service, store, self.requester)

    def capture_memory(self, cid, turn):
        """索引失败只记录记忆缺口，不能把已完成业务任务改成失败或重跑。"""
        if self.memory is None:
            return
        return self.memory.capture(cid, turn)

    def port(self, conversation_id):
        if self.resources.closed or self.resources.closing:
            raise AgentBoundaryError('host_closed')
        return self.service.bind(AgentScope(self.requester, 'angelos:' + conversation_id))

    def observation_scope(self, cid, key):
        return self.activity.observation(self.profile.runtime, 'prepare:' + cid + ':' + key)

    @_turn_identity_reader
    def read_reasoning(self, cid, turn):
        rows = self.reasoning_view.read('prepare:' + cid + ':' + turn['id'])
        return rows + (self.reasoning_view.read(turn['task_id']) if turn.get('task_id') else [])

    @_turn_identity_reader
    def read_outputs(self, cid, turn):
        return self.reasoning_view.outputs(turn['task_id'], include_text=False) if turn.get('task_id') else []

    def read_progress(self, cid, turn):
        from .progress_view import read_progress
        return read_progress(self, cid, turn)

    @_turn_references_reader
    def read_usage(self, cid, conversation):
        from .usage_view import read_usage
        return read_usage(self, cid, conversation)

    @_turn_identity_reader
    def context_status(self, cid, turn):
        binding = turn.get('task_id') or 'prepare:' + cid + ':' + turn['id']
        return (self.session_models.context_status(cid, binding) if self.session_models else
                self.profile.runtime.compactor.status(binding))

    def model_options(self):
        return self.models.snapshot() if self.models else {'available': False, 'providers': [], 'selected': {}}

    def select_model(self, data):
        if self.models is None:
            raise ValueError('model_controls_unavailable')
        # 与提交共用服务锁，防止检查无任务后另一个调用立即提交。
        with self.service._lock:
            if self.activity.stopping or self.resources.closed:
                raise AgentBoundaryError('host_stopping')
            rows = [self.service.coordinator.get(tid) or {} for tid in self.service._sessions]
            if any(r.get('worker_active') or r.get('status') in {'queued','running','waiting_background'} for r in rows):
                raise ValueError('model_change_busy')
            result = self.models.apply(data)
            self.profile = replace(self.service.executor.profile, profile_id=data['modelId'])
            self.service.executor.profile = self.profile
            self.model = data['modelId']
            return result

    def update_model_capacity(self, data, *, refresh=False):
        """容量刷新与手动值沿用提交锁；运行中不改变同一任务的压缩边界。"""
        if self.models is None:
            raise ValueError('model_controls_unavailable')
        with self.service._lock:
            if self.activity.stopping or self.resources.closed:
                raise AgentBoundaryError('host_stopping')
            rows = [self.service.coordinator.get(tid) or {} for tid in self.service._sessions]
            if any(r.get('worker_active') or r.get('status') in {'queued','running','waiting_background'} for r in rows):
                raise ValueError('model_change_busy')
            result = self.models.refresh(data['providerId']) if refresh else self.models.set_context_window(data)
            if self.session_models is not None:
                self.session_models.clear()  # 已确认全局空闲；下一任务重新绑定容量元数据。
            return result
