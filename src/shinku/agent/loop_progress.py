"""Evidence, discovery and duplicate-call progress for one run/checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import Any

from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope

from .loop_models import AgentLoopDependencies, AgentLoopRun
from .execution_sessions import execution_event


def note_loop_execution(
    run: AgentLoopRun,
    invocation: ToolInvocation,
    envelope: ToolResultEnvelope,
    deps: AgentLoopDependencies,
) -> None:
    handler = deps.handlers().get(invocation.name)
    from shinku.agent_runtime.reply_delivery import delivery_turn
    direct = delivery_turn(run.context) is not None
    prior_candidates = set(run.state.research.candidates)
    if not direct:
        # ResearchLedger.observe 会自行开启研究模式；直接交付不能被一次搜索
        # 悄悄带回候选/答案复核。原工具原文和回执仍由原执行记录完整保留。
        run.state.research.observe(invocation, envelope, handler)
        run.state.local_answer.observe(invocation, envelope, handler, run.state.context)
        run.state.history_answer.observe(envelope, handler)
    _note_source_discovery(run, invocation, envelope, deps)
    receipt = (envelope.data or {}).get("state_updates", {})
    neutral = ''
    if direct and getattr(run.state.native_tool_history, 'decision_observed', False):
        from shinku.angelos.stall import neutral_observation
        neutral = neutral_observation(run.state, invocation, envelope)
    event = run.progress_ledger.observe(invocation, envelope, progress_class=deps.progress_class(invocation),
        navigation_only=getattr(handler, "agent_tool_discovery", False) is True,
        candidate_only=not direct and bool(getattr(handler, "agent_research_candidate_field", "")),
        execution_event=execution_event(handler, receipt, run.context), neutral_reason=neutral)
    if event.get("stage") == "candidate_discovery":
        event["new_candidates"] = bool(set(run.state.research.candidates) - prior_candidates)
    run.state.progress = {**run.state.progress, "stalled": run.progress_ledger.stalled, "last_event": event,
                      "fingerprints": list(run.progress_ledger.seen)[-128:],
                      "source_discovery_calls": run.state.source_discovery_calls,
                      "source_discovery_limit": deps.max_source_discovery_calls()}
    run.state.consecutive_observation_calls = run.progress_ledger.stalled
    if event.get("progress"):
        run.state.progress.pop("stall_notice", None)
        run.rejected_finals = 0
        if run.saved:
            run.saved.rejected_finals = 0
    history = run.state.native_tool_history
    shell_event = event.get('execution_event') if direct and invocation.name == 'private_shell' else None
    if shell_event and getattr(history, 'decision_observed', False):
        from shinku.angelos.stall import remember_command_result
        remember_command_result(history, run.state.tool_calls[-1], receipt, shell_event)
    if shell_event == 'execution_error':
        # 子进程断言可包含 permission 等字样。用实际退出码反馈，避免误导为宿主拒权。
        run.state.transcript.append({"role": "system", "content":
            f"命令回执 {invocation.id} 的退出码为 {receipt['execution_session'].get('returncode')}，请依据该次输出定位。"})
    elif event["obstacle"]:
        run.state.transcript.append({"role": "system", "content":
            f"宿主诊断分类：{event['obstacle']}。依据实际错误选择替代方案；分类不是授权，修复环境不等于目标站可用。"})
    _note_signature_result(run, invocation, envelope, event, deps)
    from .investigation import note_investigation
    note_investigation(run.state, invocation, event, executed=envelope.executed is True)
    deps.observe_state(run.state, "running")
    _compact_transcript(run.state)


def _compact_transcript(state) -> None:
    """transcript 超过软上限时压缩旧 tool 条目为摘要，控制每轮 prompt 体积。

    保留最近 24 条不动；更早的 role=tool 条目压缩为头 100 + 尾 50 字符摘要。
    user/assistant/system 条目原样保留，不丢失决策上下文。
    """
    TRANSCRIPT_SOFT_LIMIT = 24
    transcript = getattr(state, "transcript", None)
    if not isinstance(transcript, list) or len(transcript) <= TRANSCRIPT_SOFT_LIMIT:
        return
    cutoff = len(transcript) - TRANSCRIPT_SOFT_LIMIT
    old = transcript[:cutoff]
    kept = transcript[cutoff:]
    compacted = []
    for item in old:
        if not isinstance(item, Mapping):
            compacted.append(item)
            continue
        role = str(item.get("role") or "").strip().lower()
        if role == "tool":
            content = str(item.get("content") or "")
            if len(content) > 200:
                summary = (
                    content[:100]
                    + f"\n[...已压缩 {len(content) - 150} 字符...]\n"
                    + content[-50:]
                )
                compacted.append({**dict(item), "content": summary})
            else:
                compacted.append(item)
        else:
            compacted.append(item)
    state.transcript = compacted + kept


def _note_source_discovery(
    run: AgentLoopRun,
    invocation: ToolInvocation,
    envelope: ToolResultEnvelope,
    deps: AgentLoopDependencies,
) -> None:
    evidence_field = getattr(deps.handlers().get(invocation.name), "agent_evidence_collection_field", "")
    if evidence_field and deps.progress_class(invocation) == "observe":
        run.state.source_discovery_calls += 1
        if run.state.source_discovery_calls >= deps.max_source_discovery_calls():
            run.state.suppressed_tool_names.update(name for name in deps.handlers() if deps.is_source_discovery(name))
            run.state.transcript.append({"role": "system", "content":
                "本轮资料发现额度已用完，但正文读取和其他核验工具仍可用。请评估已有候选来源；有相关来源就读取必要正文，没有相关来源则明确说明缺口，不再扩搜。"})
        rows = (envelope.data or {}).get("state_updates", {}).get(evidence_field, [])
        urls = {str(row.get("url")) for row in rows if isinstance(row, Mapping) and row.get("url")}
        run.search_stalled = 0 if urls - run.search_urls else run.search_stalled + 1
        run.search_urls.update(urls)
        from shinku.agent_runtime.reply_delivery import delivery_turn
        if run.search_stalled >= 2 and run.search_urls and delivery_turn(run.context) is None:
            if run.state.research.enabled:
                run.state.suppressed_tool_names.update(name for name in deps.handlers() if deps.is_source_discovery(name))
                run.state.transcript.append({"role": "system", "content": "连续扩搜没有新增候选，暂停发现工具；已有关联候选可继续读正文，不能把发现停滞当成正文阅读也已结束。"})
            else:
                run.state.finalization_only = True


def _note_signature_result(
    run: AgentLoopRun,
    invocation: ToolInvocation,
    envelope: ToolResultEnvelope,
    event: dict[str, Any],
    deps: AgentLoopDependencies,
) -> None:
    signature = deps.call_signature(invocation)
    failure_key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    failures = run.state.progress.setdefault("failure_attempts", {})
    run.duplicate_rejections.pop(signature, None)
    if envelope.status == "ok":
        failures.pop(failure_key, None)
        from shinku.agent_runtime.reply_delivery import delivery_turn
        if delivery_turn(run.context) is not None:
            # direct_reply 下只要有其他工具成功执行，就重置此前只读拦截的连续计数，
            # 防止长任务跨多轮后的偶发重复读取累计触发整任务熔断。
            for prior_sig in [
                key for key in list(run.duplicate_rejections)
                if key != signature and (run.successful_signatures.get(key) or ("", 0))[0] == "observe"
            ]:
                run.duplicate_rejections.pop(prior_sig, None)
        # The three-attempt cap is for failures, not successful polling
        # with fresh results. Duplicate/no-progress guards still apply.
        run.signature_attempts[signature] = 0
        progress_class = deps.progress_class(invocation)
        if event["verified_change"]:
            run.mutation_epoch += 1
        run.successful_signatures[signature] = (progress_class, run.mutation_epoch)
    else:
        failures[failure_key] = min(3, failures.get(failure_key, 0) + 1)
        run.successful_signatures.pop(signature, None)
    if run.saved:
        run.saved.mutation_epoch, run.saved.search_stalled = run.mutation_epoch, run.search_stalled
