"""模型调用和响应协议边界；不裁决任务完成，有限恢复委托独立调用组件。

有效输入、原稿、截断类别仍由原观察器产生；调用返回前按原顺序登记到同一 state。
下方纯解析函数只返回 AgentDecision，不执行工具，也不信任模型自报的执行结果。
"""
from collections.abc import Mapping
from typing import Any

from .answer_protocol import draft_scope, retain_answer_draft
from .loop import AgentDecision
from shinku.llm.response_protocol import observe_response, response_failure_kind
from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD, legacy_tool_call_to_invocation


def call_planner(runtime, state, prepared):
    """转交原响应、拒绝标记和登记输入时的材料引用；异常仍直接向上传播。

    材料引用只连接同一次调用的两个阶段，不能在收尾重新读取 context 而换掉原局部值。
    """
    call_kwargs = prepared.kwargs
    required_materials, information = prepared.required_materials, prepared.information
    input_binding = prepared.input_binding
    original_draft_scope = draft_scope(state)
    isolated_local_draft = prepared.isolated_local_draft
    from shinku.llm.context_compaction import observe_effective_inputs
    from shinku.agent_runtime.conversation import conversation_turn
    readonly_recovery = False
    turn = conversation_turn(state.context)
    if turn is not None:
        if state.context.get('agent_delegation_host'):
            call_kwargs['system_extra_blocks'] = [*(call_kwargs.get('system_extra_blocks') or []),
                '交付给主助手时，text直接写可给用户看的答复：先结论、再必要依据、限制与未完成项。'
                '完整保留用户明确要求的正文、日期、阈值和否定条件，不为简短而删交付物。'
                '工具JSON、内部任务编号、重复哈希留在宿主执行详情，不逐项抄进正文；'
                '用户明确要求这些细节时正常提供。无需再生成一份重复摘要，也不附带旧task_contract。']
        from shinku.agent_runtime.recovery import repeatable_read
        # 可重复只读历史才允许丢弃旧契约/关联字段；其他任务的恢复只接收纯成稿。
        rows = (state.context.get('agent_completion_contract') or {}).get('requirements', [])
        readonly_recovery = (all(r.get('effect') in {'read', 'local_answer', 'research_answer', 'history_answer'}
            or r.get('effect', '').startswith('tool:') and repeatable_read(turn.handlers.get(r['effect'][5:]))
            for r in rows) and all(repeatable_read(turn.handlers.get(c.get('name')))
            for c in state.tool_calls if c.get('executed') is not False))
    # 完整纯成稿的换行恢复不执行工具，不能因历史里有浏览或写入而关闭。
    # 旧契约元数据的丢弃仍仅限原只读条件；恢复候选继续经过原完成验收。
    from shinku.llm.call_recovery import invoke_observed, ModelRecoveryPolicy
    policy = getattr(runtime, 'model_call_recovery_policy', None) if turn is not None else None
    def check_active():
        from .budget import current_task_budget, TaskBudgetExceeded
        from shinku.agent_runtime.contracts import AgentBoundaryError
        budget = current_task_budget()
        if budget is not None and budget.stop_reason():
            raise TaskBudgetExceeded(budget.stop_reason())
        interrupt = state.context.get('agent_task_interrupt')
        reason = interrupt() if callable(interrupt) else ''
        if reason:
            raise AgentBoundaryError(reason)
        turn.current(state.context, read_only=True)
    def recovery_event(event):
        if event and event.get('status') in {'exhausted', 'stopped'}:
            state.progress['model_failures'] = event['failures']
        report = getattr(runtime, 'report_model_recovery', None)
        if callable(report):
            report(event)

    with observe_effective_inputs() as effective_inputs:
        response, answer_observation = invoke_observed(lambda: runtime.call_chat_json(**call_kwargs),
            options={'allow_final_text_json': turn is not None,
                     'discard_final_task_metadata': readonly_recovery, 'classify_invalid_output': True},
            policy=policy if isinstance(policy, ModelRecoveryPolicy) else None,
            check=check_active if turn is not None else None,
            notify=recovery_event,
            can_park=bool(turn and getattr(turn.service, 'model_wait_enabled', False) and turn.scope.session.startswith('angelos:')),
            prior=state.progress.pop('model_wait', None))
    recovered = next((e['stage'] for e in answer_observation.events
                      if e.get('stage') in {'final_text_json_recovered', 'wait_text_json_recovered'}), None)
    if recovered:
        state.progress['answer_format_recovery'] = {'kind': 'wait_text_control_characters' if recovered == 'wait_text_json_recovered' else 'final_text_control_characters',
            'original_provider_message_retained': True, 'is_fact_evidence': False}
    failure = response_failure_kind(answer_observation)
    if turn is not None and turn.reply_delivery and state.native_tool_history is not None and turn.scope.session.startswith('angelos:'):
        from shinku.angelos.stall import observe_decision_input
        observe_decision_input(state, effective_inputs[-1] if effective_inputs and not failure else None)
    # 传输/空白/解析失败的固定 fallback 是宿主文案，不是模型新原稿，不能
    # 遮住本轮此前收到的真实分析。截断原稿仍按原协议留存，不升级为完成。
    if failure not in {'call_timeout', 'call_failed', 'output_empty', 'output_invalid', 'output_tool_protocol'}:
        retain_answer_draft(state, response, **original_draft_scope)
    material_session = state.context.get("agent_material_session") if isinstance(state.context, Mapping) else None
    if material_session is not None:
        # 以最终SDK正文确认读取；摘要投影移出的原文不能被假记为已提供。
        if effective_inputs or effective_inputs.sdk_observed:
            for sent in effective_inputs:
                for message in sent.get("messages", []):
                    if isinstance(message.get("content"), str):
                        material_session.mark_model_input(message["content"])
        else:
            # 自定义适配器没有SDK观测时沿用原接口契约，不从摘要记录制造回执。
            material_session.mark_model_input(call_kwargs["user_prompt"])
            for native_message in call_kwargs.get("native_history") or []:
                material_session.mark_model_input(native_message["content"])
        if (state.local_answer.enabled and not isolated_local_draft and required_materials
                and callable(information) and information()["required_status"] == "complete"):
            state.progress["draft_required_input_binding"] = input_binding
    from shinku.agent_runtime.conversation import conversation_turn
    if conversation_turn(state.context) is not None and failure:
        # 新会话没有独立准备调用；首个决策的截断也必须在任何契约/工具
        # 生效前停止，不能因半份JSON可解析而执行。原文由Angelos宿主留存。
        state.progress['conversation_protocol_failure'] = failure
        # 安全类别来自当前调用观察器，不接受模型对象伪造；原始输出另行留存。
        state.progress['conversation_call_failure'] = dict(answer_observation.call_failure)
        return response, True, material_session
    if failure and (state.local_answer.enabled or failure in {'output_empty', 'output_invalid'}):
        # 截断/过滤不是完整成稿，兼容kind也不能把它改成完成。原稿仍保留。
        state.progress["answer_protocol_failure"] = failure
        return response, True, material_session
    state.progress.pop("answer_protocol_failure", None)
    return response, False, material_session


def parse_decision(response: Any) -> AgentDecision | None:
    if not isinstance(response, Mapping):
        return None
    native_payload = response.get(NATIVE_TOOL_CALL_FIELD)
    if isinstance(native_payload, Mapping) and native_payload.get("_malformed") is True:
        return None
    direct = AgentDecision.from_value(response)
    if direct is not None:
        return direct
    native_payload = response.get(NATIVE_TOOL_CALL_FIELD)
    if isinstance(native_payload, Mapping):
        native_calls = native_payload.get("tool_calls")
        if isinstance(native_calls, list):
            decision = AgentDecision.from_value({**response, "kind": "tool", "tool_calls": native_calls})
            if decision is not None:
                return decision
        invocation = legacy_tool_call_to_invocation(native_payload)
        if invocation is not None:
            return AgentDecision.tool(invocation).with_task_metadata(response)
    native = response.get("tool_calls")
    if isinstance(native, list) and native:
        call = native[0]
        if isinstance(call, Mapping):
            function = call.get("function") if isinstance(call.get("function"), Mapping) else call
            if isinstance(function, Mapping):
                payload = {
                    "kind": "tool",
                    "tool_call": {
                        "name": function.get("name"),
                        "arguments": function.get("arguments", {}),
                        "id": call.get("id", ""),
                    },
                }
                direct = AgentDecision.from_value(payload)
                if direct is not None:
                    return direct
    if response.get("reply") or response.get("speech"):
        return AgentDecision.final(
            str(response.get("reply") or response.get("speech") or ""),
            outcome=str(response.get("task_outcome") or response.get("outcome") or ""),
        ).with_task_metadata(response)
    return None


def missing_final_reply(response: Any, decision: AgentDecision | None) -> bool:
    if decision is not None:
        return decision.kind == "final" and not decision.text
    if not isinstance(response, Mapping):
        return False
    kind = str(response.get("kind") or response.get("action") or "").strip().lower()
    if kind not in {"", "final", "answer", "done", "complete"}:
        return False
    if any(response.get(key) for key in ("tool_call", "tool_calls", "invocation", NATIVE_TOOL_CALL_FIELD)):
        return False
    return any(key in response for key in ("task_link", "task_contract", "task_notes", "task_outcome"))


def wrapped_final_reply(response: Any) -> AgentDecision | None:
    """Accept one explicit final text in a repair envelope, not arbitrary JSON.

    A real gateway sample wrapped the repaired reply in responses=[...].
    No recursive flattening, tool dispatch, or implicit status upgrade occurs.
    """
    if not isinstance(response, Mapping) or any(response.get(key) for key in (
            "tool_call", "tool_calls", "invocation", NATIVE_TOOL_CALL_FIELD)):
        return None
    rows = response.get("responses")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping):
        return None
    row = rows[0]
    if str(row.get("kind") or "").strip().lower() != "final" or any(row.get(key) for key in (
            "tool_call", "tool_calls", "invocation", NATIVE_TOOL_CALL_FIELD)):
        return None
    text = row.get("text") or row.get("speech")
    if not isinstance(text, str) or not text.strip():
        return None
    inner_outcome = str(row.get("task_outcome") or row.get("outcome") or "").strip().lower()
    outer_outcome = str(response.get("task_outcome") or response.get("outcome") or "").strip().lower()
    outcome = outer_outcome if outer_outcome in {"partial", "failed", "blocked", "waiting_background"} else inner_outcome or outer_outcome
    return AgentDecision.final(text, outcome=outcome).with_task_metadata(response)
