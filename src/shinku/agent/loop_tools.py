"""Exact approved-call restoration, tool-batch admission and authorization."""

from __future__ import annotations

import json
import hashlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from shinku.tools.execution import validate_invocation
from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope

from .loop_models import AgentLoopDependencies, AgentLoopRun, LoopToolBatch
from .budget import current_task_budget
from .tool_closeout import close_repeated_tools


def _ledger_tool_limit() -> int:
    budget = current_task_budget()
    return 2048 if budget is not None and budget.managed else 128

if TYPE_CHECKING:
    from .loop import AgentDecision, AgentRunResult


def _restored_mutation_duplicate(run, invocation, deps):
    if not (isinstance(run.context, dict) and (run.context.get("agent_budget_resume") or run.context.get("agent_recovery_resume"))):
        return False
    handler = deps.handlers().get(invocation.name)
    effects = getattr(handler, "agent_completion_effects", ()) or ()
    effects = (effects,) if isinstance(effects, str) else effects
    if getattr(handler, "agent_permission_class", "") == "read" and not set(effects) & {
            "write", "delete", "send", "process_stop", "command_run", "reminder"}:
        return False
    fingerprint = hashlib.sha256(deps.call_signature(invocation).encode("utf-8")).hexdigest()
    return any(old.get("status") == "ok" and old.get("name") == invocation.name and (
        old.get("call_fingerprint") == fingerprint or (not old.get("call_fingerprint")
            and old.get("arguments") == dict(invocation.arguments)))
        for old in run.context.get("agent_restored_tool_calls", ()))


def execute_approved_calls(
    run: AgentLoopRun,
    approved_invocation: ToolInvocation | None,
    approved_invocations: Sequence[ToolInvocation] | None,
    note_execution: Callable[[ToolInvocation, ToolResultEnvelope], None],
    deps: AgentLoopDependencies,
) -> AgentRunResult | None:
    approved_calls = tuple(
        item
        for item in (
            approved_invocations
            if approved_invocations is not None
            else ((approved_invocation,) if approved_invocation is not None else ())
        )
        if isinstance(item, ToolInvocation)
    )

    # 用户已经在上一轮批准了确定的调用时，恢复这些调用本身，
    # 而不是让模型重新猜一次工具，避免重复调用或换错工具。
    if approved_calls:
        from shinku.angelos.tool_batches import tool_batch_enabled
        checkpoint_kind = 'normal'
        if tool_batch_enabled(run.context):
            from shinku.angelos.task_checkpoint import admission
            decision = admission(run.context, approved_calls)
            checkpoint_kind = decision.kind
            if not checkpoint_kind:
                return deps.result(run.state, run.envelopes, status="blocked",
                                   reason="task_checkpoint_required", final_text=decision.reason)
            if decision.extension:
                from shinku.angelos.checkpoint_reads import recorded
                if not recorded(run.context, decision.extension):
                    return deps.result(run.state, run.envelopes, status="blocked", reason="investigation_reason_required",
                                       final_text="恢复时无法核对本批补读范围和续查理由。")
            from .investigation import continuation_targets
            checkpoint_kind, targets = continuation_targets(run.state, approved_calls, checkpoint_kind, deps.progress_class)
            if targets and not set(targets).issubset(run.state.progress['investigation_checkpoint'].get('admitted_ids', ())):
                return deps.result(run.state, run.envelopes, status="blocked", reason="investigation_reason_required",
                                   final_text="恢复时未找到与这批调查对应的续查理由。")
        if checkpoint_kind != 'registered_recheck' and any(_restored_mutation_duplicate(run, item, deps) for item in approved_calls):
            return deps.result(run.state, run.envelopes, status="blocked", reason="approved_effect_already_recorded")
        if len(approved_calls) + len(run.state.tool_calls) > _ledger_tool_limit():
            return deps.result(run.state, run.envelopes, status="blocked", reason="tool_budget_exhausted")
        if run.state.rounds >= run.round_end:
            return deps.result(run.state, run.envelopes, status="failed", reason="max_rounds")
        run.state.rounds += 1
        run.state.transcript.append(
            {
                "role": "assistant",
                "kind": "tool",
                "content": "执行用户刚刚明确授权的工具调用。",
                "tool_calls": [
                    {
                        "id": item.id,
                        "name": item.name,
                        "arguments": dict(item.arguments or {}),
                    }
                    for item in approved_calls
                ],
            }
        )
        execution_context = ({**run.context, '_angelos_cache_only_read': True}
                             if checkpoint_kind == 'cache_only' else run.context)
        for approved in approved_calls:
            signature = deps.call_signature(approved)
            run.signature_attempts[signature] = run.signature_attempts.get(signature, 0) + 1
            note_execution(
                approved,
                deps.execute_and_record(run.state, run.envelopes, approved, context=execution_context, approved=True,
                                        checkpoint_closeout=checkpoint_kind == 'closeout'),
            )
    return None


def execute_tool_decision(
    run: AgentLoopRun,
    decision: AgentDecision,
    note_execution: Callable[[ToolInvocation, ToolResultEnvelope], None],
    deps: AgentLoopDependencies,
) -> AgentRunResult | None:
    batch = _prepare_tool_batch(run, decision, deps)
    if not isinstance(batch, LoopToolBatch):
        return batch
    from shinku.angelos.tool_batches import MAX_TOOL_CALLS_PER_BATCH, tool_batch_enabled
    angelos_batch = tool_batch_enabled(run.context)
    if angelos_batch and len(batch.invocations) > MAX_TOOL_CALLS_PER_BATCH:
        if len(batch.invocations) + len(run.state.tool_calls) > _ledger_tool_limit():
            return deps.result(run.state, run.envelopes, status="blocked", reason="tool_budget_exhausted")
        for invocation in batch.invocations:
            _record_rejection(run, invocation, "本批未执行。请将工具调用重新组织为每批最多 4 项。",
                              {"code": "tool_batch_limit_exceeded", "limit": MAX_TOOL_CALLS_PER_BATCH}, deps)
        return None
    checkpoint_kind = 'normal'
    if angelos_batch:
        from shinku.angelos.task_checkpoint import admission, first_limit, tool_count
        from shinku.angelos.tool_batches import doc_discovery_limited
        from .investigation import split_reasons, check_continuation, continuation_targets
        reasons = {}
        supervised = run.context.get('angelos_investigation_guidance') is True
        if supervised:
            reasons, batch.invocations = split_reasons(batch.invocations)
        # 原样记录运行策略，快照无需按后来版本反推历史阈值。
        run.state.progress['task_checkpoint_limit'] = first_limit(run.context)
        admitted = admission(run.context, batch.invocations)
        checkpoint_kind = admitted.kind
        if not checkpoint_kind:
            if len(batch.invocations) + len(run.state.tool_calls) > _ledger_tool_limit():
                return deps.result(run.state, run.envelopes, status="blocked", reason="tool_budget_exhausted")
            task = run.context['agent_task_state']
            for position, invocation in enumerate(batch.invocations, 1):
                doc_search = (invocation.name == 'workspace_search' or deps.is_source_discovery(invocation.name))
                code = ('document_discovery_soft_limit' if doc_search and doc_discovery_limited(run.context, tool_count(task))
                        else 'task_checkpoint_required')
                feedback, data = admitted.rejection_receipt(position, code)
                _record_rejection(run, invocation, feedback, data, deps)
            # 协议纠正与范围拒绝分别限次。交替犯错也不会互相清零。
            counter = 'checkpoint_corrections' if admitted.correction else 'checkpoint_denials'
            run.state.progress[counter] = run.state.progress.get(counter, 0) + 1
            # 拒绝不会消耗工具预算，也不能用重复提议无限触发模型请求。
            deps.observe_state(run.state, "running")
            if run.state.progress[counter] >= 3:
                from shinku.angelos.task_closeout import stop_summary
                return deps.result(run.state, run.envelopes, status="blocked", reason="task_checkpoint_required",
                                   final_text=stop_summary(run.context, admitted.reason))
            return None
        checkpoint_kind, targets = continuation_targets(run.state, batch.invocations, checkpoint_kind, deps.progress_class)
        if targets:
            rejection = check_continuation(run.state, batch.invocations, targets, reasons, extension=admitted.extension)
            if rejection:
                feedback, detail = rejection
                for item in batch.invocations:
                    _record_rejection(run, item, feedback, detail, deps)
                if run.state.progress['investigation_checkpoint']['denials'] >= 2:
                    return deps.result(run.state, run.envelopes, status="blocked",
                                       reason="investigation_reason_required",
                                       final_text="调查已暂停。" + feedback)
                return None
            # 与正常任务进度共用持久化和实时通知，写盘成功后才进入工具适配器。
            deps.observe_state(run.state, "running")
            if admitted.extension:
                from shinku.angelos.checkpoint_reads import recorded
                if not recorded(run.context, admitted.extension):
                    return deps.result(run.state, run.envelopes, status="blocked", reason="investigation_reason_required",
                                       final_text="无法核对已保存的续查理由，本批未执行。")
        for counter in ('checkpoint_denials', 'checkpoint_corrections'):
            if run.state.progress.get(counter):
                run.state.progress[counter] = 0
    for invocation in batch.invocations:
        result = _admit_invocation(run, batch, invocation, note_execution, deps, checkpoint_kind=checkpoint_kind)
        if result is not None:
            return result
    approval = _request_batch_approval(run, batch.ready_calls, deps)
    if approval is not None:
        return approval
    return _execute_ready_calls(run, batch.ready_calls, note_execution, deps,
                                angelos_batch=angelos_batch, all_admitted=len(batch.invocations) == len(batch.ready_calls),
                                checkpoint_kind=checkpoint_kind)


def _prepare_tool_batch(
    run: AgentLoopRun,
    decision: AgentDecision,
    deps: AgentLoopDependencies,
) -> LoopToolBatch | AgentRunResult:
    invocations = decision.invocations or ((decision.invocation,) if decision.invocation is not None else ())
    if not invocations:
        return deps.result(run.state, run.envelopes, status="failed", reason="missing_invocation")

    # 记录助理发起的工具调用，保持完整的时序上下文 (user -> assistant -> tool)
    assistant_content = str(decision.text or "").strip()
    if not assistant_content:
        call_descs = [
            f"调用工具 `{inv.name}` 参数={json.dumps(inv.arguments or {}, ensure_ascii=False)}"
            for inv in invocations
        ]
        assistant_content = "；".join(call_descs)
    run.state.transcript.append(
        {
            "role": "assistant",
            "kind": "tool",
            "content": assistant_content,
            "tool_calls": [
                {
                    "id": inv.id,
                    "name": inv.name,
                    "arguments": dict(inv.arguments or {}),
                }
                for inv in invocations
            ],
        }
    )

    ready_calls: list[ToolInvocation] = []
    round_signatures: set[str] = set()
    discovery_slots = max(0, deps.max_source_discovery_calls() - run.state.source_discovery_calls)
    return LoopToolBatch(invocations, ready_calls, round_signatures, discovery_slots)


def _record_rejection(
    run: AgentLoopRun,
    invocation: ToolInvocation,
    feedback: str,
    data: dict,
    deps: AgentLoopDependencies,
) -> None:
    """保留未执行的真实回执，并在下一项工具覆盖它之前同步原生调用 ID。"""
    envelope = ToolResultEnvelope(invocation.id, "error", feedback, data, executed=False)
    run.envelopes.append(envelope)
    run.state.last_envelope = envelope
    run.state.tool_calls.append(
        {"name": invocation.name, "id": invocation.id, "arguments": dict(invocation.arguments),
         "status": "error", "executed": False, "data": dict(data)}
    )
    run.state.transcript.append(
        {"role": "tool", "name": invocation.name, "invocation_id": invocation.id,
         "status": "error", "content": feedback, "data": dict(data)}
    )
    # 与真实调用共用观察入口，先保存宿主记录，再追加模型可见回执。
    deps.observe_state(run.state, "running")


def _allow_source_discovery(
    run: AgentLoopRun,
    batch: LoopToolBatch,
    invocation: ToolInvocation,
    deps: AgentLoopDependencies,
) -> bool:
    if deps.is_source_discovery(invocation.name):
        read_required = run.state.research.enabled and run.state.research.read_before_search()
        suppressed = invocation.name in run.state.suppressed_tool_names
        if batch.discovery_slots == 0 or read_required or suppressed:
            message = ("已有值得阅读的关联候选；本次扩搜未执行，先读必要正文或说明候选无法访问。" if read_required
                       else "本轮发现已暂停或额度已用完；该调用未执行。仍可读取已有来源或如实总结资料缺口。")
            code = "source_read_required" if read_required else "source_discovery_budget_exhausted"
            _record_rejection(run, invocation, message, {"code": code}, deps)
            return False
        batch.discovery_slots -= 1
    return True


def _previous_observation_summary(run: AgentLoopRun, invocation: ToolInvocation, *, max_chars: int = 800) -> str:
    """从当前运行回执中提取最近一次同签名成功调用的有界摘要，供重复只读拦截时直接返回给模型。"""
    target_args = dict(invocation.arguments or {})
    matched_id = ""
    for call in reversed(run.state.tool_calls):
        if (
            call.get("name") == invocation.name
            and call.get("status") == "ok"
            and call.get("executed") is not False
            and dict(call.get("arguments") or {}) == target_args
        ):
            matched_id = str(call.get("id") or "")
            break
    feedback = ""
    if matched_id:
        for env in reversed(run.envelopes):
            if env.invocation_id == matched_id and env.status == "ok":
                feedback = str(env.model_feedback or "").strip()
                break
        if not feedback:
            for item in reversed(run.state.transcript):
                if (
                    item.get("role") == "tool"
                    and item.get("invocation_id") == matched_id
                    and item.get("status", "ok") == "ok"
                ):
                    feedback = str(item.get("content") or "").strip()
                    break
    if not feedback:
        for item in reversed(run.state.transcript):
            if item.get("role") == "tool" and item.get("name") == invocation.name and item.get("status", "ok") == "ok":
                feedback = str(item.get("content") or "").strip()
                if feedback:
                    break
    if len(feedback) > max_chars:
        return feedback[:max_chars].rstrip() + " ... [已截断]"
    return feedback


def _admit_invocation(
    run: AgentLoopRun,
    batch: LoopToolBatch,
    invocation: ToolInvocation,
    note_execution: Callable[[ToolInvocation, ToolResultEnvelope], None],
    deps: AgentLoopDependencies,
    *, checkpoint_kind='normal',
) -> AgentRunResult | None:
    if not _allow_source_discovery(run, batch, invocation, deps):
        return None
    signature = deps.call_signature(invocation)
    previous_success = run.successful_signatures.get(signature)
    restored_duplicate = _restored_mutation_duplicate(run, invocation, deps)
    read_after_change = bool(
        previous_success
        and previous_success[0] == "observe"
        and previous_success[1] < run.mutation_epoch
    )
    handler = deps.handlers().get(invocation.name)
    changed = getattr(handler, "agent_previous_observation_changed", None)
    if previous_success and previous_success[0] == "observe" and callable(changed):
        try:
            read_after_change = read_after_change or changed(invocation=invocation, context=run.context) is True
        except Exception:
            pass
    progress_class = deps.progress_class(invocation)
    repeatable_read = bool(
        progress_class == "observe"
        and getattr(handler, "agent_repeatable_observation", False)
    )
    if previous_success and checkpoint_kind == 'cache_only':
        from shinku.angelos.stall import repeatable_closeout_read
        repeatable_read = repeatable_read or repeatable_closeout_read(run.state, invocation)
    # Background observations may change independently of this
    # Agent's mutation epoch. Existing attempt/read budgets still apply.
    # 已登记检查由宿主按文件版本去重；预览在工作区锁内复用有效凭据或重建过期凭据。
    registered_repeat = checkpoint_kind in {'registered_recheck', 'registered_preview', 'registered_retry_reason'}
    unchanged = previous_success and not read_after_change and not repeatable_read
    duplicate = signature in batch.round_signatures or (not registered_repeat and (restored_duplicate or unchanged))
    if duplicate:
        from shinku.agent_runtime.reply_delivery import delivery_turn
        # direct_reply 模式下只读（observe）重复拦截放宽：拦截该次调用并返回上一次回执摘要，
        # 不在第 2 次重复就强杀整条任务；仅在连续无推进重复达到更高阈值时再熔断防死循环。
        direct_observe_dup = bool(
            not restored_duplicate
            and progress_class == "observe"
            and delivery_turn(run.context) is not None
        )
        if direct_observe_dup:
            if signature in batch.round_signatures:
                feedback = "<tool_use_error>本批次已包含相同参数的只读工具调用，本次未重复执行；请复用首次调用结果。</tool_use_error>"
            else:
                summary = _previous_observation_summary(run, invocation)
                if summary:
                    feedback = (
                        "<tool_use_error>该只读工具已以相同参数执行过，本次未重复执行。"
                        f"上一次回执摘要：{summary}\n"
                        "如相关状态未发生变化，请直接基于上一次结果继续推进或回复，不要重复同一调用。</tool_use_error>"
                    )
                else:
                    feedback = "<tool_use_error>该只读工具已以相同参数执行过，本次未重复执行；请直接基于上一次结果继续推进或回复。</tool_use_error>"
        else:
            feedback = "<tool_use_error>相同工具调用已经执行过，请根据上一次结果收尾，不要改写命令绕过重复保护。需要用户操作时说明当前状态并等待用户。</tool_use_error>"
        detail = {"code": "duplicate_tool_call", "tool": invocation.name}
        from .shell_receipts import latest_shell_poll_receipt
        latest = latest_shell_poll_receipt(run.state.tool_calls, invocation)
        if latest:
            # 保留去重和次数上限，但交还最新终态/游标，不能只让模型回看旧参数结果。
            detail['latest_execution_receipt'] = latest
            feedback += '\n本任务已记录该会话的更新结果：' + json.dumps(latest, ensure_ascii=False)
        _record_rejection(run, invocation, feedback, detail, deps)
        run.duplicate_rejections[signature] = run.duplicate_rejections.get(signature, 0) + 1
        dup_limit = max(6, deps.max_consecutive_observations() + 2) if direct_observe_dup else 2
        if run.duplicate_rejections[signature] >= dup_limit:
            return close_repeated_tools(run, deps)
        return None
    failure_key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    if checkpoint_kind != 'registered_recheck' and (run.signature_attempts.get(signature, 0) >= 3
            or run.state.progress.get("failure_attempts", {}).get(failure_key, 0) >= 3):
        return close_repeated_tools(run, deps)
    run.signature_attempts[signature] = run.signature_attempts.get(signature, 0) + 1
    batch.round_signatures.add(signature)
    validation = validate_invocation(
        invocation,
        deps.handlers(),
        policy=deps.policy(),
        context=run.context,
    )
    if validation.ok:
        if progress_class == "observe":
            run.state.observation_calls += 1
        batch.ready_calls.append(invocation)
    else:
        note_execution(invocation, deps.execute_and_record(run.state, run.envelopes, invocation, context=run.context))
    return None


def _request_batch_approval(
    run: AgentLoopRun,
    ready_calls: list[ToolInvocation],
    deps: AgentLoopDependencies,
) -> AgentRunResult | None:
    # 先完成本批次的无副作用校验，再一次性请求授权，避免模型连续
    # 规划多个工具时出现“批准一个、漏掉其余”的半执行状态。
    if len(ready_calls) + len(run.state.tool_calls) > _ledger_tool_limit():
        return deps.result(run.state, run.envelopes, status="blocked", reason="tool_budget_exhausted",
                            final_text="本轮已达到工具调用预算，尚未完成的部分先保留，不继续执行。")
    # 默认策略对未知工具按 medium 处理；只有明确标为不需授权的
    # 低风险批次才自动执行。
    approval_calls = list(ready_calls)
    if deps.approval_gate() is None and deps.policy() is not None:
        approval_calls = [item for item in ready_calls if deps.policy().requires_approval(item.name)]
        if approval_calls:
            return deps.result(
                run.state,
                run.envelopes,
                status="failed",
                reason="approval_gate_unavailable",
                final_text="这项工具操作需要授权，但当前宿主没有可用的授权通道，因此我没有执行。",
            )
    if ready_calls and deps.approval_gate() is not None and deps.policy() is not None:
        if not any(deps.policy().requires_approval(item.name) for item in ready_calls):
            approval_calls = []
    if approval_calls and deps.approval_gate() is not None:
        try:
            try:
                # 混合批次只要含有一个需要授权的调用，就整体等待授权，避免
                # 用户批准前先执行同一批里的另一项副作用。
                approval = deps.approval_gate()(invocations=tuple(ready_calls), state=run.state, context=run.context)
            except TypeError:
                if len(ready_calls) != 1:
                    raise
                approval = deps.approval_gate()(invocation=ready_calls[0], state=run.state, context=run.context)
        except Exception as exc:
            return deps.result(run.state, run.envelopes, status="failed", reason=f"approval_gate_error:{type(exc).__name__}")
        if approval is not None:
            run.state.transcript.append(
                {
                    "role": "system",
                    "content": f"工具调用等待用户授权：{approval.question}",
                    "approval_id": approval.request_id,
                }
            )
            return deps.result(
                run.state,
                run.envelopes,
                status="waiting_user",
                final_text=approval.question,
                reason="tool_approval_required",
                pending_approval=approval,
            )
    return None


def _execute_ready_calls(
    run: AgentLoopRun,
    ready_calls: list[ToolInvocation],
    note_execution: Callable[[ToolInvocation, ToolResultEnvelope], None],
    deps: AgentLoopDependencies,
    *,
    angelos_batch: bool,
    all_admitted: bool,
    checkpoint_kind: str,
) -> AgentRunResult | None:
    from shinku.angelos.tool_batches import parallel_read_batch
    # 缓存预判到执行之间可能改写文件；这种批次使用独立上下文，禁止回退到正文读盘。
    execution_context = ({**run.context, '_angelos_cache_only_read': True}
                         if checkpoint_kind == 'cache_only' else run.context)
    budget = current_task_budget()
    remaining = budget.tool_remaining() if budget is not None and angelos_batch else None
    # 预算不足时走原执行顺序，避免并行预留把还有额度的单项也挡掉。
    if (angelos_batch and all_admitted and not run.state.finalization_only
            and (remaining is None or len(ready_calls) <= remaining)
            and parallel_read_batch(ready_calls, deps.handlers(), deps.policy(), run.context)):
        for invocation, envelope in deps.execute_read_batch(run.state, run.envelopes, ready_calls, context=execution_context):
            note_execution(invocation, envelope)
        return _tool_progress_result(run, deps)

    for position, invocation in enumerate(ready_calls):
        if run.state.finalization_only:
            break
        envelope = deps.execute_and_record(run.state, run.envelopes, invocation, context=execution_context,
                                           checkpoint_closeout=checkpoint_kind == 'closeout')
        note_execution(invocation, envelope)
        if angelos_batch and envelope.status == "error":
            from shinku.angelos.task_closeout import APPROVAL_STOPPED, NAME as CLOSEOUT_TOOL
            if invocation.name == CLOSEOUT_TOOL and (envelope.data or {}).get("code") == APPROVAL_STOPPED:
                # 拒绝、撤权和过期结束该次收尾，避免模型改走普通工具继续同一动作。
                return deps.result(run.state, run.envelopes, status="blocked", reason=APPROVAL_STOPPED,
                                   final_text=envelope.model_feedback)
        if (angelos_batch and getattr(run.state.native_tool_history, 'decision_observed', False)
                and run.progress_ledger.stalled >= deps.max_consecutive_observations() + 2
                and not run.state.progress.get('last_event', {}).get('neutral_reason')
                and not run.state.progress.get('last_event', {}).get('waiting')):
            # 提醒已送达时，允许同批已准入的改道动作按原顺序获得一次执行机会。
            # 只放过已确认的缓存重读，不跨过审批、预算、真实新读取或其他失败。
            updates = (envelope.data or {}).get('state_updates', {})
            if (run.state.progress.get('stall_notice') == 'delivered'
                    and invocation.name == 'workspace_read_lines' and envelope.status == 'ok'
                    and updates.get('reused_read') is True
                    and any(item.name in ('private_shell', 'update_work_plan') or deps.progress_class(item) == 'change'
                            for item in ready_calls[position + 1:])):
                continue
            # 到线后余项仍需配对原生调用 ID；先交出真实回执，再让模型看到提醒。
            for deferred in ready_calls[position + 1:]:
                _record_rejection(run, deferred, '本项尚未执行，先依据本批回执重新决策。',
                                  {'code': 'stall_batch_deferred'}, deps)
            return _tool_progress_result(run, deps)
        result = _tool_progress_result(run, deps)
        if result is not None:
            return result
    return None


def _tool_progress_result(run, deps):
    if run.state.progress.get("last_event", {}).get("waiting"):
        return None
    if getattr(run.state.native_tool_history, 'decision_observed', False):
        if run.progress_ledger.stalled < deps.max_consecutive_observations():
            return None
        notice = run.state.progress.get('stall_notice')
        if not notice:
            run.state.progress['stall_notice'] = 'pending'
            run.state.observation_budget_rejections += 1
        if notice != 'delivered' or run.state.progress.get('last_event', {}).get('neutral_reason'):
            return None
    elif run.progress_ledger.stalled == deps.max_consecutive_observations():
        run.state.transcript.append({"role": "system", "content": "连续调用没有增加证据或推进条件，请换策略或说明阻塞原因；不要为重置预算而做无关修改。"})
        run.state.observation_budget_rejections += 1
    if run.progress_ledger.stalled >= deps.max_consecutive_observations() + 2:
        return deps.result(run.state, run.envelopes, status="blocked", reason="no_progress",
                            final_text="连续尝试没有增加证据或推进任务，我先停在这里；这次还没有完成。")
    return None
