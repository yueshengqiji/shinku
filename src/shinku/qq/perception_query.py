"""Read system/history observations, generate a reply and verify history receipts."""

from __future__ import annotations

import time
import json
from collections.abc import Mapping, Sequence
from typing import Any

from shinku.agent.loop import AgentDecision, AgentState
from shinku.agent.planner import LLMPlanner
from shinku.agent.reply_body import finalize_reply
from shinku.conversation import AnswerEvidence
from shinku.conversation.models import text_digest
from shinku.memory.history_requirement import history_requirement_for_context
from shinku.tools.execution import execute_invocation
from shinku.tools.invocation import ToolInvocation

from .query_models import QQQueryDependencies
from .reply_models import QQAgentReply
from .turns import QQTurn


def run_perception_query(
    turn: QQTurn,
    decision: AgentDecision,
    *,
    context: dict[str, Any],
    initial_transcript: list[dict[str, Any]],
    trace_id: str = "",
    deps: QQQueryDependencies,
) -> QQAgentReply:
    started = deps.foreground_policy.clock() if deps.foreground_policy is not None else time.monotonic()
    if deps.existing_query is not None:
        existing = deps.existing_query(turn, context, trace_id)
        if existing is not None:
            return existing
    context.pop("agent_query_answer_evidence", None)
    context.pop("self_state_answer_gap", None)
    context.pop("self_state_required_fields", None)
    context.pop("history_read_basis_observations", None)
    context.pop("history_detail_sought", None)
    context.pop("history_expression_dialogue", None)
    context.pop("history_answer_gap", None)
    context.pop("history_read_unresolved", None)
    if deps.foreground_policy is not None:
        from shinku.agent.budget import current_task_budget
        budget = current_task_budget()
        context.setdefault("agent_query_turn_started", started - (budget.snapshot()["active_seconds"] if budget else 0))
    try:
        invocations, handlers, tool_envelopes, observations_text, has_error = _execute_observations(
            turn, decision, context, trace_id, deps,
        )
        # 检索先收齐可用原文，再由回复模型一次作答；只有这里能派发第二读。
        state_read = bool(invocations) and all(
            getattr(handlers.get(call.name), "agent_self_state_answer_source", False) is True for call in invocations)
        regular_history = _is_regular_history_read(context, invocations, handlers, tool_envelopes)
        if regular_history and _can_check_history(context, deps):
            plan = _plan_history_read(turn, context, initial_transcript, invocations[0],
                                      handlers["memory_search"], tool_envelopes[0], observations_text, trace_id, deps)
            previous = context["bot_history_sources"]
            if previous != _checked_history(context, turn, invocations, handlers, tool_envelopes):
                context["bot_history_sources_invalid"] = True
            elif plan and not context.get("qq_dialogue_sources_changed") and not _observation_stop_reason(context, deps):
                detail, arguments = plan
                context["history_detail_sought"] = detail
                followup = AgentDecision.tool(ToolInvocation("memory_search", arguments))
                extra, _, envelopes, feedback, error = _execute_observations(turn, followup, context, trace_id, deps)
                if previous != _checked_history(context, turn, invocations, handlers, tool_envelopes):
                    context["bot_history_sources_invalid"] = True
                invocations = (*invocations, *extra)
                tool_envelopes.extend(envelopes)
                # 全量回执保留给核验；写答复时排除第二次读回的同一段原话。
                observations_text += "\n\n" + _additional_feedback(tool_envelopes, feedback)
                has_error = has_error or error
                context["bot_history_sources"] = _checked_history(context, turn, invocations, handlers, tool_envelopes)
                deps.model.effects.trace(trace_id, "history_read_followup", status="read", calls=2, has_error=error)
        context.pop("current_image_answer", None)
        stopped = _observation_stop_reason(context, deps)
        if stopped:
            reply_text = "只读检查已停止，没有继续派发或核实完整答案。"
            parsed = AgentDecision.final(reply_text, outcome="blocked")
        else:
            from .reply_sources import negative_history_reply
            negative = negative_history_reply(invocations, handlers, tool_envelopes)
            # 查无旧记录时，本次新图仍可能足以回答。权限拒绝和读失败仍按回执处理。
            try_image_after_miss = (negative and regular_history and not turn.visual_context_inherited
                and _lookup(tool_envelopes[-1]).get("status") == "not_found" and deps.model.user_images(context))
            if negative and not try_image_after_miss and not _can_answer_after_empty_read(context, tool_envelopes):
                reply_text, status = negative
                parsed = AgentDecision.final(reply_text, outcome=status)
            elif (context.get("bot_history_sources_invalid") or context.get("qq_dialogue_sources_changed")
                  or context.get("qq_query_history_only") and context.get("bot_history_sources") is None):
                reply_text = _history_failure_text(_history_failure_reason(context))
                parsed = AgentDecision.final(reply_text, outcome="failed")
            else:
                reply_text, parsed = _generate_observation_reply(
                    turn, context, initial_transcript, observations_text, has_error, trace_id, deps, regular_history=regular_history, state_read=state_read)
        if stopped:
            history_status = "blocked"
        else:
            reply_text, history_status = _verify_history_receipts(
                turn, context, invocations, handlers, tool_envelopes, reply_text, parsed, trace_id, deps,
            )
            # 自查只回答当前实例的状态；模型要求另一次动作时也不能把本次读取算作完成。
            if state_read:
                from shinku.agent.self_state_receipts import state_receipt_reply
                # 缺字段、解析失败或模型主动保留结论，均不能靠读取成功升级成已答完。
                fields = context.get("self_state_required_fields") if parsed and parsed.kind == "final" else None
                checked = state_receipt_reply(invocations, tool_envelopes, handlers, context, required_fields=fields,
                    answer_complete=bool(parsed and parsed.kind == "final" and parsed.outcome in {"", "completed"}))
                if checked is not None:
                    reply_text, history_status, evidence = checked
                    context["agent_query_answer_evidence"] = evidence
                    deps.model.effects.conversation_step(trace_id, phase="verification", evidence=evidence)
        # 取消/撤权与真实行动完成度仍是硬门；读取回执不能替代写入或命令回执。
        if stop_reason := _observation_stop_reason(context, deps):
            return deps.model.effects.deliver(turn, "本轮权限、预算或运行状态已变化，候选未发布。",
                agent_status="blocked", reason=stop_reason, trace_id=trace_id, record_memory=False)
        if has_error:
            history_status = "failed"
        if history_status == "completed" or has_error or context.get("current_image_answer"):
            from shinku.agent.verification import SmartCompletionVerifier
            state = AgentState(context=context, transcript=list(initial_transcript), tool_calls=[
                {"name": inv.name, "arguments": inv.arguments, "status": env.status, "data": env.data}
                for inv, env in zip(invocations, tool_envelopes)])
            verdict = SmartCompletionVerifier().evaluate(state, reply_text, outcome=history_status)
            if not verdict.accepted:
                return deps.model.effects.deliver(turn, "这项操作没有相应的真实执行回执，不能确认完成。",
                    agent_status="failed", reason="read_reply_execution_unverified", trace_id=trace_id, record_memory=False)
        if deps.routes.tool_decision_mode == "task" and any(envelope.status != "ok" for envelope in tool_envelopes):
            history_status = "failed"
            # 历史失败已有宿主回执措辞，不能被通用分支覆盖成内部字段和原始反馈。
            # 没有历史回执的拒绝或普通感知失败仍沿用原处理。
            from .reply_sources import negative_history_reply
            if (not context.get("qq_query_history_only")
                    or negative_history_reply(invocations, handlers, tool_envelopes) is None):
                reply_text = "这次只读检查未取得有效回执，尚不能确认结果。\n" + observations_text
        if parsed is not None:
            turn = deps.response_turn(turn, parsed.reply_routing)
        if context.get("bot_history_sources_invalid") or context.get("qq_dialogue_sources_changed"):
            cause = _history_failure_reason(context)
            deps.model.effects.trace(trace_id, "history_source_check", status="rejected", reason=cause)
            return deps.model.effects.deliver(turn,
                _history_failure_text(cause),
                agent_status="failed", reason="reply_sources_unavailable", trace_id=trace_id,
                record_memory=False, tool_envelopes=tool_envelopes)
        from shinku.agent.self_state_receipts import asks_delegation_access
        if (not context.get("qq_query_history_only") and deps.continue_query is not None
                and not has_error and parsed is not None) and (
                parsed.kind in {"tool", "wait"} or parsed.outcome in {"partial", "failed", "blocked", "waiting_user"}) and not (
                state_read and asks_delegation_access(context)):
            # 权限咨询没有指派 Angelos；其他明确的多范围检查继续使用原预算和续查入口。
            history_status = "waiting_user" if parsed.kind == "wait" else parsed.outcome or "partial"
            from types import SimpleNamespace
            run = SimpleNamespace(turn=turn, goal=deps.routes.primary_request(turn), text=reply_text,
                outcome=history_status, goal_status="unverified", context=context, trace_id=trace_id,
                calls=list(invocations), envelopes=tool_envelopes,
                handlers={name: handler for name, handler in handlers.items() if name in (deps.routes.read_capabilities or {})},
                authority=context.get("agent_authority_revision", deps.routes.command_state.authority_revision()),
                started=started, dialogue=list(initial_transcript), rejection=None,
                model_error="invalid_observation_response" if context.get("agent_query_response_invalid") else "",
                reason="lightweight_perception_fast_track")
            continued = deps.continue_query(run)
            if continued is not None:
                return continued
        if deps.express_query is not None:
            return deps.express_query(turn, reply_text, context=context, status=history_status,
                reason="lightweight_perception_fast_track", route="perception", envelopes=tool_envelopes,
                trace_id=trace_id, answer_evidence=context.get("agent_query_answer_evidence"),
                source_guard=_history_publication_guard(turn, context, invocations, handlers, tool_envelopes,
                    trace=lambda cause: deps.model.effects.trace(trace_id, "history_source_check", status="rejected", reason=cause)))
        is_poke = deps.is_poke(turn)
        reply = deps.model.effects.deliver(
            turn,
            reply_text,
            agent_status=history_status,
            reason="lightweight_perception_fast_track",
            record_memory=not is_poke,
            track_chat_flow=not is_poke,
            trace_id=trace_id,
            tool_envelopes=tool_envelopes,
            autonomous_authorized=bool(context.get("qq_chat_model_decision_valid")),
        )
        from shinku.agent_runtime.results import capture_query_result
        capture_query_result(context, turn, reply, tool_envelopes, route="perception",
                             answer_evidence=context.get("agent_query_answer_evidence"))
        return reply
    except Exception as exc:
        deps.model.effects.trace(trace_id, "fast_perception", status="error", error=type(exc).__name__)
        return QQAgentReply("failed", reason=f"fast_perception_error:{type(exc).__name__}")


def _observation_stop_reason(context, deps):
    from shinku.agent.budget import current_task_budget
    commands = deps.routes.command_state
    if (not commands.is_agent_enabled() or not commands.responses_enabled()
            or commands.authority_revision() != context.get("agent_authority_revision", commands.authority_revision())):
        return "query_authority_revoked"
    interrupt = context.get("agent_task_interrupt")
    if callable(interrupt) and interrupt():
        return "task_canceled"
    budget = current_task_budget()
    return budget.stop_reason() if budget is not None else ""


def _execute_observations(
    turn: QQTurn,
    decision: AgentDecision,
    context: dict[str, Any],
    trace_id: str,
    deps: QQQueryDependencies,
) -> tuple[Sequence[ToolInvocation], Mapping[str, Any], list[Any], str, bool]:
    invocations = decision.invocations or (
        (decision.invocation,) if decision.invocation is not None else ()
    )
    handlers = deps.routes.registry_handlers()
    if deps.routes.tool_decision_mode == "task":
        from .interaction_tools import audited_handlers
        handlers = audited_handlers(handlers, deps.routes.read_capabilities or {}, route="perception")
    history_requested = any(getattr(handlers.get(inv.name), "agent_history_answer_source", False) for inv in invocations)
    context["qq_query_history_only"] = bool(invocations) and all(
        getattr(handlers.get(inv.name), "agent_history_answer_source", False) is True for inv in invocations)
    deps.model.effects.conversation_step(trace_id, phase="query", route="history" if history_requested else "perception")
    mode = str(
        (context.get("agent_permission_mode") if isinstance(context, Mapping) else None)
        or deps.routes.command_state.permission_mode()
    )
    policy = deps.routes.policy_for_permission_mode(mode)

    deps.model.effects.trace(
        trace_id,
        "chat_decision",
        kind="fast_perception",
        requested_tool_count=len(invocations),
        tools=[inv.name for inv in invocations],
    )

    t0 = time.perf_counter()
    tool_envelopes: list[Any] = []
    feedback_blocks: list[str] = []

    def _invoke_single(inv: Any) -> tuple[Any, Any]:
        # 并发感知线程不继承请求诊断；每次历史调用显式收集，再汇入原回合。
        if getattr(handlers.get(inv.name), "agent_history_answer_source", False) is True:
            from shinku.memory.diagnostics import capture_to_trace
            with capture_to_trace(lambda name, **details: deps.model.effects.trace(trace_id, name, **details)):
                return _invoke_untraced(inv)
        return _invoke_untraced(inv)

    def _invoke_untraced(inv: Any) -> tuple[Any, Any]:
        try:
            if deps.foreground_policy is not None or context.get("qq_query_history_only"):
                from shinku.agent.budget import current_task_budget
                from shinku.agent_runtime.contracts import AgentBoundaryError
                if reason := _observation_stop_reason(context, deps):
                    raise AgentBoundaryError(reason)
                budget = current_task_budget()
                if budget is not None:
                    budget.use_tool()
            return execute_invocation(
                inv,
                handlers=handlers,
                context=context,
                policy=policy,
            )
        except Exception as exc:
            from shinku.tools.invocation import ToolResultEnvelope

            error_env = ToolResultEnvelope(
                invocation_id=inv.id,
                status="error",
                model_feedback=f"<tool_use_error>感知工具执行异常：{type(exc).__name__}: {exc}</tool_use_error>",
                data={"code": "perception_execution_error", "tool": str(inv.name or "")},
            )
            return None, error_env

    if len(invocations) > 1 and deps.foreground_policy is None:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(len(invocations), 4)) as executor:
            exec_results = list(executor.map(_invoke_single, invocations))
    else:
        exec_results = [_invoke_single(inv) for inv in invocations]

    has_error = False
    for inv, (_res, envelope) in zip(invocations, exec_results):
        tool_envelopes.append(envelope)
        if getattr(handlers.get(inv.name), "agent_history_answer_source", False) is True:
            deps.model.effects.trace(trace_id, "memory_tool",
                status="error" if getattr(envelope, "status", "") == "error" else "completed")
        label = ("历史原文读取" if getattr(handlers.get(inv.name), "agent_history_answer_source", False) is True
                 else "系统感知工具")
        feedback_blocks.append(
            f"【{label}回执: {inv.name}】\n{envelope.model_feedback}"
        )
        if getattr(envelope, "status", "") == "error":
            has_error = True
        elif getattr(handlers.get(inv.name), "agent_history_answer_source", False) is True:
            # 与最终表达共用成功条件和字段白名单；本轮依据摘要只留署名，不重复正文。
            from shinku.memory.read_contract import read_observation
            observation = read_observation(envelope.data, status=envelope.status, invocation_id=inv.id)
            if observation is not None:
                context.setdefault('history_read_basis_observations', []).append({
                    'records':[{'record_id':r.get('record_id',''), 'metadata':r['metadata']}
                        for r in observation['records']],
                    'lookup':observation['lookup']})

    perception_duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    deps.model.effects.trace(
        trace_id,
        "fast_perception_executed",
        tool_count=len(invocations),
        duration_ms=perception_duration_ms,
        has_error=has_error,
    )

    context["bot_history_sources"] = _checked_history(context, turn, invocations, handlers, tool_envelopes)
    observations_text = "\n\n".join(feedback_blocks)
    return invocations, handlers, tool_envelopes, observations_text, has_error


def _additional_feedback(envelopes, feedback):
    from shinku.memory.read_contract import distinct_read_observations, read_observation
    observations = [read_observation(env.data, status=env.status, invocation_id=env.invocation_id)
                    for env in envelopes]
    if any(item is None for item in observations):
        return feedback
    _, second = distinct_read_observations(observations)
    if len(second["records"]) == len(observations[1]["records"]):
        return feedback
    return "【补查回执及新增原文】\n" + json.dumps(second, ensure_ascii=False)


def _lookup(envelope):
    return (envelope.data or {}).get("state_updates", {}).get("memory_lookup", {})


def _can_answer_after_empty_read(context, envelopes):
    # 专项补查未命中仍可用首读材料；负面回执不再覆盖整段原稿。
    return (len(envelopes) == 2 and bool(context.get("history_detail_sought"))
            and _lookup(envelopes[0]).get("status") == "candidates"
            and _lookup(envelopes[-1]).get("status") == "not_found")


def _is_regular_history_read(context, invocations, handlers, envelopes):
    """只处理已获准的常规历史检索；任务卡、已发送群活动和权限拒绝保留各自的回执路径。"""
    if len(invocations) != 1 or invocations[0].name != "memory_search" or not context.get("qq_query_history_only"):
        return False
    args = invocations[0].arguments
    return (getattr(handlers.get("memory_search"), "model_retrieval", False) and not args.get("task_id")
            and args.get("mode") != "activity" and context.get("bot_history_sources") is not None
            and envelopes[0].status == "ok" and _lookup(envelopes[0]).get("status") in {"candidates", "not_found"})


def _can_check_history(context, deps):
    if _observation_stop_reason(context, deps):
        return False
    from shinku.agent.budget import current_task_budget
    budget = current_task_budget()
    if budget and (budget.tool_remaining() == 0 or
            (budget.max_requests is not None and budget.max_requests - budget.requests <= 1)):
        return False  # 先把最后一次模型请求留给作答。
    if deps.routes.tool_decision_mode == "task":
        capability = (deps.routes.read_capabilities or {}).get("memory_search")
        return capability is not None and capability.max_calls is not None and capability.max_calls >= 2
    return True


def _plan_history_read(turn, context, transcript, first, handler, envelope, feedback, trace_id, deps):
    from functools import partial
    from shinku.memory.followup import check_read
    # 用与聊天相同的作用域生成当前材料，投影内含带署名的紧邻问答及可读定位符。
    # 不缓存已渲染正文；call_json 在判断前后按本次提示重新核验来源。
    state = AgentState(context=context, transcript=transcript)
    current = deps.model.build_prompt(state, include_agent_control=False)
    dialogue = [dict(role=item["role"], content=item["content"]) for item in transcript
                if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str)]
    recent = {"对话": dialogue[-6:], "当前可见材料": current.user_prompt}
    ids = {r["record_id"] for group in context.get("history_read_basis_observations", ()) for r in group["records"]}
    diagnostics = {}
    try:
        reason, plan = check_read(partial(deps.model.call_json, trace_id=trace_id, source_context=context,
                                  allow_stream=False, call_phase="history_read_check"),
                          question=deps.routes.primary_request(turn), recent=recent, feedback=feedback,
                          first=first.arguments, lookup=_lookup(envelope), handler=handler, observed_ids=ids,
                          diagnostics=diagnostics,
                          missing_sources=envelope.data["state_updates"]["memory_inspection"].get("missing_dialogue_sources", ()))
    except Exception as exc:
        deps.model.effects.trace(trace_id, "history_read_check", status="unavailable", error=type(exc).__name__)
        return None
    if not plan and reason != "answer":
        context["history_read_unresolved"] = True
    deps.model.effects.trace(trace_id, "history_read_check",
                             status="read" if plan else "finish" if reason == "answer" else "invalid",
                             reason=reason, **diagnostics)
    return plan


def _history_read_basis(observations):
    """为读后生成标出原话归属与覆盖缺口；它不是语义裁判或事实认证。"""
    authors = {'user_statement_ids':[], 'assistant_utterance_ids':[], 'unknown_author_ids':[]}
    seen = set()
    incomplete = False
    for group in observations[:3]:
        if not isinstance(group,Mapping):
            continue
        lookup = group.get('lookup',{})
        coverage = lookup.get('coverage',{}) if isinstance(lookup,Mapping) else {}
        incomplete |= not isinstance(coverage,Mapping) or coverage.get('complete') is not True
        for record in group.get('records',[])[:12]:
            if not isinstance(record,Mapping):
                continue
            rid = record.get('record_id')
            if not isinstance(rid,str) or not rid or rid in seen:
                continue
            seen.add(rid)
            meta = record.get('metadata',{})
            role = meta.get('role') if isinstance(meta,Mapping) else None
            key = ('assistant_utterance_ids' if role=='assistant' else
                   'user_statement_ids' if role=='user' else 'unknown_author_ids')
            authors[key].append(rid)
    return {**authors, 'coverage_incomplete':incomplete,
        'source_validity_is_not_claim_support':True, 'absence_means':'unknown'}


def _checked_history(context, turn, invocations, handlers, envelopes):
    """保留本轮第一次原件拒绝原因。只记录固定原因码，不复制正文或身份。"""
    from .reply_sources import history_snapshot
    return history_snapshot(turn, invocations, handlers, envelopes,
        on_rejection=lambda reason: context.setdefault("history_source_rejection", reason))


def _history_failure_reason(context):
    return context.get("history_source_rejection") or (
        "source_turn_changed" if context.get("qq_dialogue_sources_changed") else "source_version_changed")


def _history_failure_text(cause):
    if cause == "activity_receipt_unavailable":
        return "刚才查到的群发言没能再次核实送达回执，这次我没法据此回答。"
    if cause in {"scope_not_allowed", "requester_unavailable"}:
        return "当前会话无法核实读取这条记录的权限，这次我没法引用它。"
    if cause in {"source_version_changed", "source_turn_changed"}:
        return "核对时发现前后两次的来源不一致，这次我没法引用原来的记录。"
    if cause in {"source_revoked", "source_expired", "source_inactive", "source_missing"}:
        return "核对时原记录已不可用，这次我没法引用它。"
    if cause == "source_budget":
        return "这次核对原记录超时了，我暂时没法确认。"
    return "我查到了候选记录，但重新读取原件时没有核实成功。"


def _history_publication_guard(turn, context, invocations, handlers, envelopes, *, trace=None):
    """表达前后及最终发送继续重读同一来源；未认证草稿不绕过撤销或当前授权。"""
    if not context.get("qq_query_history_only"):
        return None
    expected = context.get("bot_history_sources")
    dialogue_handles = tuple((r["record_id"], r["scope"], r["source_version"])
                             for r in context.get("history_expression_dialogue", ()))
    def check():
        if dialogue_handles:
            from .reply_sources import checked_prompt_snapshot
            checked = checked_prompt_snapshot(getattr(handlers.get("memory_search"), "service", None), turn, dialogue_handles)
            if not checked.valid:
                if trace is not None:
                    trace(checked.reason)
                return "reply_sources_unavailable"
        current = _checked_history(context, turn, invocations, handlers, envelopes)
        if expected is None or current != expected:
            if trace is not None:
                trace(_history_failure_reason(context))
            return "reply_sources_unavailable"
        return ""
    return check


def _generate_observation_reply(
    turn: QQTurn,
    context: dict[str, Any],
    initial_transcript: list[dict[str, Any]],
    observations_text: str,
    has_error: bool,
    trace_id: str,
    deps: QQQueryDependencies,
    *, regular_history=False, state_read=False,
) -> tuple[str, AgentDecision | None]:
    state = AgentState(
        context=context,
        transcript=[dict(item) for item in initial_transcript if isinstance(item, Mapping)],
    )
    prompt_parts = deps.model.build_prompt(state, include_agent_control=False)
    dialogue = [
        {"role": str(item.get("role") or "user"), "content": str(item.get("content") or "")}
        for item in initial_transcript
        if isinstance(item, Mapping)
        and str(item.get("role") or "").strip().lower() in {"user", "assistant"}
        and str(item.get("content") or "").strip()
    ]
    current_message = ""
    if dialogue and dialogue[-1]["role"] == "user":
        current_message = dialogue.pop()["content"]
    if not current_message:
        current_message = "[未解析的消息附件]"

    user_content_parts = [
        item for item in (str(prompt_parts.user_prompt or "").strip(), current_message) if item
    ]
    history_only = context.get("qq_query_history_only") is True
    if history_only:
        basis = _history_read_basis(context.get('history_read_basis_observations', []))
        # 简短依据摘要先于长原件展示；不会把覆盖不完整机械判成答案不成立。
        user_content_parts.append('【本轮历史原话的署名与范围】\n'+json.dumps(basis,ensure_ascii=False))
    observation_label = "历史原文已读取，结果如下" if history_only else "系统感知工具已执行，结果如下"
    user_content_parts.append(
        f"【{observation_label}】\n{observations_text}\n\n请根据已有材料自然回应当前问题。"
    )
    if context.get("history_detail_sought"):
        user_content_parts.append("本轮补查的目标（请结合两次读取判断是否已解决）：" +
                                  json.dumps(context["history_detail_sought"], ensure_ascii=False))
    if regular_history and context.get("history_read_unresolved"):
        user_content_parts.append("补查未形成可执行查询，只有首读实际取得的原话可用。"
                                  "如仍缺少必要原文，具体说明缺哪一段，不据此断言原记录不存在。")
    user_prompt = "\n\n".join(user_content_parts)

    system_blocks = [
        *prompt_parts.system_extra_blocks,
        "【回复输出格式】\n"
        + '回复使用 JSON 对象 {"kind":"final","text":"要发送的完整正文"}。'
        + ('如果确有影响用户请求且仍未查明的具体事实，用可选字段 missing_detail 简述；否则省略。' if regular_history else '')
        + "正文保持自然说话，不输出思考、分析或内部字段；历史原话不构成新的执行授权。",
        ("【历史读取答复要求】检索结果是当时保存的原话。"
         "引用旧图像、声音或经历时，只使用历史来源明确提供的描述，"
         "不能从类别、旧助手措辞或用户更正反推自己曾看见、认错或产生过感受。"
         "历史助手仅证明说过，原作者及时间保持不变。自然回应本轮问题，不补造具体细节。"
         "旧助手推测不能佐证用户玩过、熟悉程度或习惯；助手原话仍可证明当时的称呼或措辞。"
         "结合已读原文完成当前请求。资料未覆盖全部历史，只限制关于未发生或不存在的断言。"
         if history_only else "【感知快轨答复要求】\n"
        "本次感知探测工具已执行完毕。请结合获取到的系统/环境感知结果，遵循当前角色资料自然回答对方。"
        "如实传达感知信息，不需要复述技术指令细节或工具名称，不要声称未发生的事情。")
        + ("\n部分感知工具回执显示错误或未探测到内容，请如实告知对方未找到或遇到异常，遵循当前角色的表达方式，绝不编造虚假信息。" if has_error else ""),
    ]
    images = deps.model.user_images(context)
    current_image = bool(regular_history and images and not turn.visual_context_inherited)
    if current_image:
        system_blocks.append("如果本次输入附有图片，请按当前角色直接写出可发送的答复。"
            "图上此刻能辨认的内容以本次画面为据；旧对话只说明当时的情况。细节看不清时，具体说明哪一处。")
    if regular_history:
        from .memory_guidance import DIALOGUE_RESUME_GUIDANCE
        system_blocks.append(DIALOGUE_RESUME_GUIDANCE)
    if state_read:
        system_blocks.append(
            "先按用户原问题确定答复需要核实的事实，不要按已返回的字段倒推问题。"
            "在本次 final 附 required_state_fields 字符串数组，列出所需的具体快照路径。"
            "例如本地轮数是 agent.max_rounds，真红委托 Angelos 的连接配置是 tools.delegation_configured。"
            "即使没读到也列出所需字段；范围外的要求用 outside_snapshot。连接配置只能说明是否配置，"
            "不能证明上线、已执行、具体操作已获授权或必需加权。")
    fallback_text = deps.model.effects.direct_chat_fallback if history_only else observations_text or deps.model.effects.direct_chat_fallback
    parsed = None
    try:
        from shinku.llm.response_protocol import incomplete_finish_reason, observe_response, response_failure_kind
        # 作答阶段不提供工具；供应商返回的异常调用也不能变成第三次读取。
        with observe_response(single_tool_call=True, watch_image_input=current_image) as observation:
            response = deps.model.call_json(trace_id=trace_id, source_context=context,
                system_prompt=deps.model.system_prompt_for(turn),
                user_prompt=user_prompt,
                fallback={"kind": "final", "text": fallback_text},
                temperature=deps.model.temperature,
                prompt_cache_key=deps.model.prompt_cache_key,
                user_images=images or None,
                native_tools=None,
                system_extra_blocks=system_blocks or None,
                history_turns=dialogue[-deps.model.history_turns :],
            )
        if state_read and isinstance(response, Mapping):
            response = dict(response)
            context["self_state_required_fields"] = response.pop("required_state_fields", None)
        gap = ""
        if regular_history and isinstance(response, Mapping):
            response = dict(response)
            detail = response.pop("missing_detail", "")
            if isinstance(detail, str):
                gap = detail.strip()[:200]
        if deps.foreground_policy is not None:
            from .interaction_tools import validate_interaction_response
            from shinku.agent_runtime.contracts import AgentBoundaryError
            if not isinstance(response, Mapping) or response.get("task_outcome", "") not in {
                    "", "completed", "partial", "failed", "blocked", "waiting_user"}:
                raise AgentBoundaryError("chat_interface_fields_rejected")
            parsed = validate_interaction_response({k: v for k, v in response.items() if k != "task_outcome"},
                deps.routes.read_capabilities or {}, context)
            from dataclasses import replace
            parsed = replace(parsed, outcome=str(response.get("task_outcome") or ""))
        else:
            parsed = LLMPlanner._parse(response)
        if history_only:
            if parsed is None or parsed.kind != "final" or not parsed.text:
                raise ValueError("history_final_reply_required")
            if regular_history:
                context["history_answer_gap"] = gap
                context["history_expression_dialogue"] = prompt_parts.dialogue_sources
        reply_text = str(parsed.text or "").strip() if parsed is not None else ""
        if not reply_text and isinstance(response, Mapping):
            reply_text = str(
                response.get("text")
                or response.get("speech")
                or response.get("reply")
                or ""
            ).strip()
        reply_text = finalize_reply(reply_text, fallback_text)
        # 只认生成这段正文的 SDK 请求。准备好的附件、历史图、截断响应和宿主兜底均不能签发回执。
        if (current_image and not has_error and observation.request_image_count and observation.finish_reason == "stop"
                and not incomplete_finish_reason(observation.finish_reason, observation.native_finish_reason)
                and not response_failure_kind(observation) and any(e["stage"] == "json_object" for e in observation.events)
                and parsed.kind == "final" and parsed.outcome in {"", "completed", "partial"}
                and parsed.text.strip() == reply_text):
            context["current_image_answer"] = (text_digest(reply_text), observation.request_image_count)
    except Exception as call_exc:
        deps.model.effects.trace(
            trace_id,
            "fast_perception_chat",
            status="error",
            error=type(call_exc).__name__,
        )
        reply_text = fallback_text
        if history_only or deps.foreground_policy is not None:
            context["agent_query_response_invalid"] = True
            parsed = AgentDecision.final(reply_text, outcome="partial")
    return reply_text, parsed


def _verify_history_receipts(
    turn: QQTurn,
    context: dict[str, Any],
    invocations: Sequence[ToolInvocation],
    handlers: Mapping[str, Any],
    tool_envelopes: list[Any],
    reply_text: str,
    parsed: AgentDecision | None,
    trace_id: str,
    deps: QQQueryDependencies,
) -> tuple[str, str]:
    from shinku.agent.history_answer import (
        HistoryAnswerLedger,
    )
    # Two separate questions, one definition each:
    #   * gate this reply on the receipt?  Always, on this path — the
    #     model may have read memory even on a continuation turn.
    #   * does this turn have to be *proven* from original messages?
    #     The current host requirement may establish this before a read.
    #     A host-opted-in reader may establish it after actual execution as
    #     well: model-selected retrieval bypasses the old lexical router.
    #     Do not derive this from the tool catalog or automatic recent
    #     projection, which would force a query on ordinary continuation.
    read_obligation = any(
        getattr(envelope, "executed", False) is True
        and getattr(handlers.get(invocation.name), "agent_history_answer_source", False) is True
        and getattr(handlers.get(invocation.name), "agent_history_answer_verification_required", False) is True
        for invocation, envelope in zip(invocations, tool_envelopes)
    )
    requirement = history_requirement_for_context(
        context,
        deps.routes.primary_request(turn),
        obligation=context.get("qq_history_verification_requested") is True or read_obligation,
    )
    history = HistoryAnswerLedger(enabled=True, verification_requested=requirement is not None)
    history_context = requirement.contract_context(context) if requirement else context
    for invocation, envelope in zip(invocations, tool_envelopes):
        history.observe(envelope, handlers.get(invocation.name))
    history_status = "completed"
    if history.lookups:
        lookup_status = history.lookups[-1].get("status")
        negative = history.negative_feedback()
        answered_after_miss = context.get("current_image_answer") and lookup_status == "not_found"
        if negative and not answered_after_miss and not _can_answer_after_empty_read(context, tool_envelopes):
            # The refusal wording lives in one place.  This path used to
            # keep its own copy and the scope_limited string had already
            # drifted from the other one.
            reply_text, history_status, disposition = negative
            history.publish_receipt_reply(reply_text, disposition, history_context)
        else:
            from shinku.agent.history_answer import digest
            before = context.get("bot_history_sources")
            current = _checked_history(context, turn, invocations, handlers, tool_envelopes)
            if before is None or current is None or before != current or context.get("qq_dialogue_sources_changed"):
                reply_text = "这轮读取的原始来源已变化或不可验证，原候选未发布，请重新提问。"
                history_status = "failed"
                context["bot_history_sources_invalid"] = True
            else:
                # 读取与来源版本已核验；生成文字不再经模型裁判，不能冒称语义已获证明。
                history_status = parsed.outcome if parsed is not None and parsed.outcome else "completed"
            history.answer_check = {"answer_sha256": digest(reply_text), "valid": False,
                                    "disposition": "unverified", "review": "not_requested"}
        deps.model.effects.conversation_step(trace_id, phase="verification", evidence=AnswerEvidence.from_history(history))
        deps.model.effects.trace(trace_id, "history_lookup_finished", status=lookup_status,
            outcome=history_status, goal_status=history.answer_check.get("disposition", "unverified"),
            result_count=len(history.sources), calls=history.review_calls)
        context["agent_query_answer_evidence"] = AnswerEvidence.from_history(history)
    return reply_text, history_status
