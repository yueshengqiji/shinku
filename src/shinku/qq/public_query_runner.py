"""Bounded anonymous source calls, evidence checks and final delivery."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from shinku.agent.budget import TaskBudget, TaskBudgetExceeded, current_task_budget
from shinku.agent.loop import AgentDecision, AgentState
from shinku.agent.reply_body import is_empty_reply
from shinku.conversation import AnswerEvidence
from shinku.tools.execution import execute_invocation
from shinku.tools.invocation import ToolInvocation
from shinku.tools.registry import ToolRegistry

from .public_query_evidence import PublicQueryEvidence
from .public_query_feedback import PublicQueryFeedback, argument_fields, rejected_followup
from .public_query_model import request_public_query_decision
from .dialogue_grounding import capture_sources
from .daily_reads import context_reply
from .query_grounding import requires_query
from .query_models import PUBLIC_QUERY_MAX_SECONDS, QQPublicQueryRun, QQQueryDependencies
from .reply_models import QQAgentReply
from .turns import QQTurn


def run_public_query(
    turn: QQTurn,
    decision: AgentDecision,
    *,
    context: dict[str, Any],
    initial_transcript: list[dict[str, Any]],
    trace_id: str = "",
    deps: QQQueryDependencies,
) -> QQAgentReply:
    if deps.existing_query is not None:
        existing = deps.existing_query(turn, context, trace_id)
        if existing is not None:
            return existing
    run = _prepare_query(turn, decision, context, initial_transcript, trace_id, deps)
    from shinku.llm.request_ledger import bind_provider_calls, provider_call_context
    binding, sink = provider_call_context()
    def observe(row):
        # 实际 SDK 派发（含重试/审查）与宿主逻辑决定分开计数，转交原账本不截断外层观测。
        if row.get("status") == "started":
            run.provider_requests += 1
        if sink is not None:
            sink(row)
    from shinku.llm.runtime_transport import completion_deadline
    with bind_provider_calls(binding or trace_id or "public_query", observe), completion_deadline(PUBLIC_QUERY_MAX_SECONDS):
        # 模型每次消费真实回执后决定下一步；总时限、撤权与共享预算始终有效。
        while True:
            budget = current_task_budget()
            batch = _admit_batch(run, budget, deps)
            if batch is None:
                break
            feedback_before = len(run.feedback)
            if not _execute_batch(run, *batch, budget, deps):
                break
            run.last_batch_size = len(run.feedback) - feedback_before
            proceed, next_decision, final_only = request_public_query_decision(run, budget, deps)
            if not proceed or not _accept_next_decision(run, next_decision, final_only, budget, deps):
                break
        if run.lookup_purpose == "chat_context" and run.envelopes and run.reason in {
                "public_query_context_unresolved", "public_query_time_budget_exhausted",
                "public_query_model_call_timeout", "public_query_model_time_budget"}:
            return _resume_group_chat(run, deps, initial_transcript)
        return _finish_query(run, deps)


def _prepare_query(
    turn: QQTurn,
    decision: AgentDecision,
    context: dict[str, Any],
    initial_transcript: list[dict[str, Any]],
    trace_id: str,
    deps: QQQueryDependencies,
) -> QQPublicQueryRun:
    deps.model.effects.conversation_step(trace_id, phase="query", route="public_query", evidence=AnswerEvidence("public", "unverified"))
    handlers = deps.public_handlers(context)
    if deps.foreground_policy is not None:
        budget = current_task_budget()
        context.setdefault("agent_query_turn_started", deps.foreground_policy.clock() -
            (budget.snapshot()["active_seconds"] if budget is not None else 0))
    authority = context.get("agent_authority_revision", deps.routes.command_state.authority_revision())
    # 目的只取自首次、已审核的群聊搜索。后续网页、回执或工具调用不能切换交付方式。
    lookup_purpose, fallback, chat_sources = "answer", "", None
    calls = decision.invocations or ((decision.invocation,) if decision.invocation else ())
    if calls and turn.conversation_type == "group":
        first = calls[0]
        capability = getattr(handlers.get(first.name), "capability", None)
        if capability and "lookup_purpose" in capability.parameters["properties"] and capability.admits(first.arguments, context):
            lookup_purpose = first.arguments.get("lookup_purpose", "answer")
            if lookup_purpose == "chat_context" and requires_query(deps.routes.primary_request(turn)):
                lookup_purpose = "answer"
            if lookup_purpose == "chat_context":
                fallback = context_reply(first.arguments)
                chat_sources = capture_sources(deps.model, context, trace_id=trace_id)
    state = AgentState(context=context, transcript=list(initial_transcript))
    parts = deps.model.build_prompt(state, include_agent_control=False)
    dialogue = [{"role": str(item.get("role")), "content": str(item.get("content") or "")}
        for item in initial_transcript if isinstance(item, Mapping)
        and item.get("role") in {"user", "assistant"} and str(item.get("content") or "").strip()]
    current_message = dialogue.pop()["content"] if dialogue and dialogue[-1]["role"] == "user" else turn.combined_text
    feedback = []
    envelopes = []
    source_read = False
    schema_repaired = False
    model_outcome = ""
    goal_status = "unverified"
    from shinku.agent.request_scope import RequestScope
    request_scope = context.get("agent_request_scope")
    goal = "\n".join(request_scope.user_messages()) if isinstance(request_scope, RequestScope) else turn.combined_text
    evidence = PublicQueryEvidence(goal=goal, context=context, handlers=handlers, allow_correction=lookup_purpose != "chat_context",
        runtime=deps.model.runtime, system_prompt=deps.model.system_prompt_for(turn), prompt_cache_key=deps.model.prompt_cache_key)
    diagnostics = PublicQueryFeedback()
    rejection = None
    model_error = ""
    safe_specs = ToolRegistry(handlers).native_specs(allowed_tool_names=set(handlers)) if handlers else []
    text = "这次没有取得足够的来源资料，还不能确认答案。"
    outcome = "failed"
    reason = "lightweight_public_query_fast_track"
    deps.model.effects.trace(trace_id, "chat_decision", kind="fast_public_query",
        mode=lookup_purpose)
    return QQPublicQueryRun(
        turn=turn,
        decision=decision,
        context=context,
        trace_id=trace_id,
        handlers=handlers,
        lookup_purpose=lookup_purpose, reply_if_unresolved=fallback, chat_sources=chat_sources,
        authority=authority,
        parts=parts,
        dialogue=dialogue,
        current_message=current_message,
        feedback=feedback,
        envelopes=envelopes,
        source_read=source_read,
        schema_repaired=schema_repaired,
        model_outcome=model_outcome,
        goal_status=goal_status,
        goal=goal,
        evidence=evidence,
        diagnostics=diagnostics,
        rejection=rejection,
        model_error=model_error,
        safe_specs=safe_specs,
        text=text,
        outcome=outcome,
        reason=reason,
        started=deps.foreground_policy.clock() if deps.foreground_policy is not None else time.monotonic(),
        deadline=time.monotonic() + PUBLIC_QUERY_MAX_SECONDS,
    )


def _admit_batch(
    run: QQPublicQueryRun,
    budget: TaskBudget | None,
    deps: QQQueryDependencies,
) -> tuple[Sequence[ToolInvocation], list[str]] | None:
    if _time_exhausted(run):
        return None
    if (deps.routes.command_state.authority_revision() != run.authority
            or not deps.routes.command_state.is_agent_enabled() or not deps.routes.command_state.responses_enabled()
            or (budget and budget.stop_reason())):
        run.reason = "public_query_authority_or_budget_stopped"
        run.text = "查询已停止，没有继续调用工具或执行新操作。"
        run.outcome = "partial" if run.envelopes else "blocked"
        return None
    if run.context.get("qq_dialogue_sources_changed") or run.turn.suppression_reason("reply"):
        run.reason, run.outcome, run.text = "public_query_authority_or_budget_stopped", "blocked", "本轮查询已停止。"
        return None
    if not deps.is_public_query(run.decision, context=run.context, handlers=run.handlers):
        run.reason = "public_query_scope_guard"
        run.rejection = rejected_followup(run.decision, safe_names=set(run.handlers), registered_names=set(deps.routes.registry_handlers()))
        deps.model.effects.trace(run.trace_id, "fast_public_query_rejected", **run.rejection)
        run.text = "这次公开查询未能完成，我已停止后续执行。"
        run.outcome = "partial" if run.envelopes else "blocked"
        return None
    calls = run.decision.invocations or ((run.decision.invocation,) if run.decision.invocation else ())
    # 先按完整声明准入，再剥离宿主元数据。外部适配器、去重键和来源账本只消费实际查询参数。
    calls = tuple(_adapter_invocation(call, run.handlers[call.name]) for call in calls)
    keys = [json.dumps([call.name, call.arguments], ensure_ascii=False, sort_keys=True, default=str) for call in calls]
    return calls, keys


def _adapter_invocation(call, handler):
    capability = getattr(handler, "capability", None)
    if capability is None or "lookup_purpose" not in capability.parameters["properties"]:
        return call
    arguments = dict(call.arguments)
    arguments.pop("lookup_purpose", None)
    arguments.pop("reply_if_unresolved", None)
    return replace(call, arguments=arguments)


def _execute_batch(
    run: QQPublicQueryRun,
    calls: Sequence[ToolInvocation],
    keys: list[str],
    budget: TaskBudget | None,
    deps: QQQueryDependencies,
) -> bool:
    policy = deps.foreground_policy
    for call, key in zip(calls, keys):
        if _time_exhausted(run):
            return False
        # 每次实际读取前重新核对权限、引用状态和剩余额度，批量请求不能越过边界。
        if (deps.routes.command_state.authority_revision() != run.authority
                or not deps.routes.command_state.is_agent_enabled()
                or not deps.routes.command_state.responses_enabled() or run.context.get("qq_dialogue_sources_changed")
                or run.turn.suppression_reason("reply") or (budget and budget.stop_reason())):
            run.reason = "public_query_authority_or_budget_stopped"
            break
        if key in run.cached_feedback:
            # 命中本轮已成功的相同请求时返回已有回执，让模型继续选择行动。失败允许重试。
            run.feedback.append("[复用本轮相同参数的成功回执] " + run.cached_feedback[key])
            deps.model.effects.trace(run.trace_id, "fast_public_query_cached", tool=call.name)
            continue
        if policy and policy.enabled and policy.reached(len(run.envelopes), run.started):
            break
        if budget:
            try:
                budget.use_tool()
            except TaskBudgetExceeded:
                run.reason = "public_query_authority_or_budget_stopped"
                break
        started = time.perf_counter()
        tool_context = {**run.context, "agent_permission_mode": deps.routes.command_state.permission_mode()}
        if deps.routes.tool_decision_mode == "task":
            # 同一轮共享原始工具回执和已实际消耗的额度。
            run.context["agent_permission_mode"] = deps.routes.command_state.permission_mode()
            tool_context = run.context
        previous_deadline = tool_context.get("_public_query_deadline")
        tool_context["_public_query_deadline"] = run.deadline
        try:
            if getattr(run.context.get("qq_turn"), "conversation_type", "") == "desktop":
                deps.model.effects.trace(run.trace_id, "desktop_query_started")
            _, envelope = execute_invocation(call, handlers=run.handlers,
                context=tool_context,
                policy=deps.routes.policy_for_permission_mode(deps.routes.command_state.permission_mode()))
        finally:
            # 截止时间仅约束本次前台读取，不能泄漏到后续已授权的后台续跑。
            if previous_deadline is None:
                tool_context.pop("_public_query_deadline", None)
            else:
                tool_context["_public_query_deadline"] = previous_deadline
        run.calls.append(call)
        run.envelopes.append(envelope)
        run.evidence.observe(call, envelope, run.handlers[call.name])
        error = run.diagnostics.observe(call, envelope, run.handlers[call.name])
        if error:
            # Add host-verified structured causes to the existing result;
            # never copy raw arguments/exceptions into the trace or reply.
            envelope.data = {**(envelope.data or {}), "public_query_error": error}
            envelope.model_feedback = "[宿主核实的失败原因] " + json.dumps(error, ensure_ascii=False) + "\n" + str(envelope.model_feedback or "")
        updates = envelope.data.get("state_updates", {})
        content_field = getattr(run.handlers[call.name], "agent_research_content_field", "")
        if (envelope.status == "ok" and isinstance(updates, Mapping)
                and updates.get("site_access_ok") is True
                and content_field and str(updates.get(content_field) or "").strip()):
            run.source_read = True
        raw = str(envelope.model_feedback or "")
        run.feedback.append(f"[外部资料 tool={call.name} status={envelope.status}]\n" + raw[:6000]
            + ("\n[回执超过6000字符，末尾已截断；不得当作全文已读]" if len(raw) > 6000 else ""))
        if envelope.status == "ok":
            run.cached_feedback[key] = run.feedback[-1]
        deps.model.effects.trace(run.trace_id, "fast_public_query_tool", tool=call.name, status=envelope.status,
            tool_count=len(run.envelopes), duration_ms=round((time.perf_counter() - started) * 1000, 2),
            argument_fields=argument_fields(call), error=error)
    return _tools_can_continue(run, budget, deps)


def _tools_can_continue(
    run: QQPublicQueryRun,
    budget: TaskBudget | None,
    deps: QQQueryDependencies,
) -> bool:
    if run.reason == "public_query_authority_or_budget_stopped":
        run.text, run.outcome = "查询已停止，没有继续调用工具或执行新操作。", "partial"
        return False
    # Never start another model request after permissions/budget changed.
    if (deps.routes.command_state.authority_revision() != run.authority
            or not deps.routes.command_state.is_agent_enabled() or not deps.routes.command_state.responses_enabled()
            or (budget and budget.stop_reason())):
        run.reason, run.text, run.outcome = "public_query_authority_or_budget_stopped", "查询已停止，没有继续调用工具或执行新操作。", "partial"
        return False
    if _time_exhausted(run):
        return False
    return True


def _time_exhausted(run: QQPublicQueryRun) -> bool:
    """宿主持有查询阶段截止时间；已取得的资料保留，不再开始新的操作。"""
    if run.deadline and time.monotonic() >= run.deadline:
        run.reason, run.outcome = "public_query_time_budget_exhausted", "partial"
        run.text = "这次查询已到时间上限，未核实的部分还不能确认。"
        return True
    return False


def _accept_next_decision(
    run: QQPublicQueryRun,
    next_decision: AgentDecision | None,
    final_only: bool,
    budget: TaskBudget | None,
    deps: QQQueryDependencies,
) -> bool:
    if (deps.routes.command_state.authority_revision() != run.authority
            or not deps.routes.command_state.is_agent_enabled() or not deps.routes.command_state.responses_enabled()
            or run.context.get("qq_dialogue_sources_changed") or (budget and budget.stop_reason())):
        run.reason, run.outcome, run.text = "public_query_authority_or_budget_stopped", "partial", "查询已停止，没有发布未通过核验的答复。"
        return False
    if next_decision is None:
        run.reason = "public_query_invalid_decision"
        run.text = "模型没有返回可用的最终答复或工具决定，已停止查询，不能确认完整答案。"
        return False
    if next_decision.kind in {"final", "wait"}:
        run.ended_by_model = not final_only
        run.text = str(next_decision.text or "").strip()
        if is_empty_reply(run.text):
            run.text, run.outcome, run.reason = "没有取得可核实的完整答案。", "failed", "public_query_empty_answer"
        else:
            run.outcome = "waiting_user" if next_decision.kind == "wait" else next_decision.outcome
            if not run.outcome and run.source_read and next_decision.kind == "final":
                run.outcome = "completed"  # 纯文本只提出待验答案，实际完成仍由正文证据决定。
            if run.outcome not in {"completed", "partial", "failed", "blocked", "waiting_user"}:
                run.outcome = "partial"
            run.model_outcome = run.outcome
            if not run.source_read:
                if run.lookup_purpose == "chat_context":
                    run.reason = "public_query_context_unresolved"
                    return False
                run.outcome = "partial"
                run.text = "尚未核实来源正文，这次还不能确认答案；没有将模型生成的未核实信息当作查询结果。"
            elif (deps.routes.command_state.authority_revision() == run.authority and deps.routes.command_state.is_agent_enabled()
                    and deps.routes.command_state.responses_enabled() and not (budget and budget.stop_reason())):
                def remaining_seconds():
                    seconds = run.deadline - time.monotonic()
                    if budget:
                        snapshot = budget.snapshot()
                        seconds = min(seconds, snapshot["max_active_seconds"] - snapshot["active_seconds"])
                    return seconds

                run.text, run.outcome, run.goal_status, review_reason = run.evidence.finish(run.text, run.outcome,
                    remaining_seconds=remaining_seconds, admitted=lambda: deps.routes.command_state.authority_revision() == run.authority
                        and deps.routes.command_state.is_agent_enabled() and deps.routes.command_state.responses_enabled()
                        and not run.context.get("qq_dialogue_sources_changed") and not (budget and budget.stop_reason()))
                if review_reason:
                    if review_reason == "public_query_answer_unverified" and run.lookup_purpose == "chat_context":
                        run.reason = "public_query_context_unresolved"
                        return False
                    # 时间截止和撤权走不同出口。撤权或资料改变时不能展示此前的正文进度。
                    expired = review_reason == "public_query_authority_or_budget_stopped" and remaining_seconds() <= 0
                    run.reason = "public_query_time_budget_exhausted" if expired else review_reason
            else:
                run.reason, run.outcome, run.text = "public_query_authority_or_budget_stopped", "partial", "查询已停止，没有完成后续答案核验。"
            if not any(envelope.status == "ok" for envelope in run.envelopes):
                run.reason = "public_query_no_successful_read"
                run.text, run.outcome = "这次查询的工具没有成功取得来源资料，还不能确认答案。", "failed"
            run.turn = deps.response_turn(run.turn, next_decision.reply_routing)
        return False
    if final_only:
        run.reason, run.outcome = "public_query_tool_limit", "partial"
        run.text = "这次查询已到简短查询的调用上限，还没有形成完整答案；没有继续执行其他操作。"
        return False
    # The first choice must explicitly say none. Missing metadata on a
    # later raw native call cannot create/continue a task in this runner.
    run.decision = next_decision if next_decision.task_link is not None else replace(next_decision, task_link={"mode": "none"})
    return True


def _resume_group_chat(run, deps, transcript):
    """保留查询失败或未核实的回执。查前的接话走普通直复，不能成为查证结果。"""
    from .turn_models import QQTurnDecision
    from shinku.agent_runtime.results import build_query_result

    def guard():
        state = deps.routes.command_state
        budget = current_task_budget()
        if budget and budget.stop_reason():
            return budget.stop_reason()
        if (state.authority_revision() != run.authority or not state.responses_enabled() or not state.is_agent_enabled()
                or run.context.get("qq_dialogue_sources_changed") or run.chat_sources is None
                or run.chat_sources != capture_sources(deps.model, run.context, trace_id=run.trace_id)):
            return "public_query_authority_or_sources_changed"
        return run.turn.suppression_reason("publish") or ""

    status = "partial" if any(e.status == "ok" for e in run.envelopes) else "failed"
    run.context["agent_query_result"] = build_query_result(run.context, run.turn, run.envelopes,
        route="public_query", status=status, reason=run.reason)
    deps.model.effects.trace(run.trace_id, "fast_public_query_finished", reason=run.reason, outcome=status,
        tool_count=len(run.envelopes), source_read=run.source_read, goal_status="unverified", verified=False,
        extra_model_calls=run.evidence.ledger.answer_review_calls, decision_calls=run.decision_calls,
        provider_requests=run.provider_requests, error_codes=[e["code"] for e in run.diagnostics.errors])
    denied = guard()
    if denied or deps.deliver_chat is None:
        return QQAgentReply("blocked", reason=denied or "chat_delivery_unavailable", delivery_status="suppressed")
    selection = QQTurnDecision(run.turn, run.trace_id, deps.is_poke(run.turn), run.context, "", transcript,
        AgentDecision.final(run.reply_if_unresolved), set())
    return deps.deliver_chat(selection, publication_guard=guard)


def _finish_query(run: QQPublicQueryRun, deps: QQQueryDependencies) -> QQAgentReply:
    if run.outcome == "partial" and not any(envelope.status == "ok" for envelope in run.envelopes):
        run.outcome = "failed"
    # 已审核过的部分答案按原正文哈希发布；追加诊断会使它失去绑定。
    answer_evidence = AnswerEvidence.from_source_ledger(run.evidence.ledger, kind="public", query_count=len(run.envelopes))
    ledger = run.evidence.ledger
    partial_hash = ""
    if (run.outcome == "partial" and run.goal_status == "partial"
            and ledger.evaluate_answer(run.text, "partial").accepted):
        from shinku.conversation.models import text_digest
        partial_hash = text_digest(run.text)
    group_summary = run.turn.conversation_type == "group" and run.lookup_purpose != "diagnostics"
    if group_summary and run.outcome == "failed" and run.diagnostics.errors and not run.source_read:
        run.text = "我没找到能确认这个说法的来源。"
    elif not group_summary and run.outcome != "completed" and not partial_hash and not answer_evidence.bound_to(run.text).resolved:
        run.text = run.diagnostics.explain(run.text, reason=run.reason, source_read=run.source_read,
                                   rejection=run.rejection, model_error=run.model_error)
    # 无成功工具时只发布上面生成的宿主失败说明；模型断言已在接纳边界丢弃。
    run.host_failure = bool(run.outcome == "failed" and run.envelopes
        and not any(envelope.status == "ok" for envelope in run.envelopes))
    from shinku.agent_runtime.results import image_query_failure_report, query_progress_text
    failure_receipt = {}
    if run.outcome == "failed" and any(row.status == "ok" for row in run.envelopes):
        report = image_query_failure_report(run.reason, run.last_request_image_count)
        if report:
            run.text = report["text"]
            failure_receipt["failed_image_count"] = run.last_request_image_count
    progress = query_progress_text(run.reason, run.envelopes) if run.outcome == "partial" else ""
    if (run.context.get("qq_dialogue_sources_changed") or run.turn.suppression_reason("publish")):
        return QQAgentReply("blocked", reason="public_query_authority_or_sources_changed", delivery_status="suppressed")
    if progress or failure_receipt:
        if (deps.routes.command_state.authority_revision() != run.authority
                or not deps.routes.command_state.responses_enabled() or not deps.routes.command_state.is_agent_enabled()
                or run.context.get("qq_dialogue_sources_changed")):
            return QQAgentReply("blocked", reason="public_query_authority_or_sources_changed", delivery_status="suppressed")
        if progress:
            run.text = progress
    if not progress and not run.ended_by_model and run.lookup_purpose != "chat_context" and deps.continue_query is not None:
        continued = deps.continue_query(run)
        if continued is not None:
            return continued
    deps.model.effects.trace(run.trace_id, "fast_public_query_finished", tool_count=len(run.envelopes),
                source_read=run.source_read, outcome=run.outcome, model_outcome=run.model_outcome,
                goal_status=run.goal_status, verified=run.evidence.corrected,
                extra_model_calls=run.evidence.ledger.review_calls + run.evidence.ledger.answer_review_calls + run.evidence.correction_calls, reason=run.reason,
                decision_calls=run.decision_calls, provider_requests=run.provider_requests,
                error_codes=[error["code"] for error in run.diagnostics.errors],
                rejection_code=run.rejection["code"] if run.rejection else "")
    is_poke = deps.is_poke(run.turn)
    deps.model.effects.conversation_step(run.trace_id, phase="verification",
        evidence=answer_evidence)
    if deps.express_query is not None:
        return deps.express_query(run.turn, run.text, context=run.context, status=run.outcome, reason=run.reason,
            route="public_query", envelopes=run.envelopes, trace_id=run.trace_id,
            **({"host_failure": True} if run.host_failure else {}), **failure_receipt,
            answer_evidence=answer_evidence, **({"partial_answer_hash": partial_hash} if partial_hash else {}))
    reply = deps.model.effects.deliver(run.turn, run.text, agent_status=run.outcome, reason=run.reason,
        record_memory=not is_poke, track_chat_flow=not is_poke, trace_id=run.trace_id,
        tool_envelopes=run.envelopes, autonomous_authorized=bool(run.context.get("qq_chat_model_decision_valid")))
    from shinku.agent_runtime.results import capture_query_result
    capture_query_result(run.context, run.turn, reply, run.envelopes, route="public_query",
        answer_evidence=answer_evidence, **failure_receipt, **({"partial_answer_hash": partial_hash} if partial_hash else {}))
    return reply
