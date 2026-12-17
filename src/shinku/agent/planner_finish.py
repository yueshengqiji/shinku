"""planner 成稿后的既有收尾次序；完成 gate 仍由 AgentLoop 独占。

能力独立成稿、正文修复和研究/本地/历史审查只消费已有 planner 方法与账本。
direct/closeout 在原位置返回，不新增语义审查、引用或材料完成条件。
"""
from dataclasses import replace


def finish_planner_response(planner, state, prepared, response, *, material_session, direct, closeout):
    """保留原调用/monkeypatch 入口；不拥有模式、授权、预算或持久状态。"""
    from shinku.agent_runtime.capability_answer import capability_report_prompt
    call_kwargs, system_extra_blocks = prepared.kwargs, prepared.system_extra_blocks
    observer, capability_loading = prepared.capability_observer, prepared.capability_loading
    decision = planner._parse(response)
    if (capability_loading and decision is not None and decision.kind == 'final'
            and (material_session is None or material_session.information()['required_status'] == 'complete')):
        report_kwargs = dict(call_kwargs)
        for key in ('native_history', 'provider_message_sink'):
            report_kwargs.pop(key, None)
        report_kwargs.update(user_prompt=capability_report_prompt(state, observer.observation(state)),
            history_turns=None, native_tools=None, native_tool_choice='', user_images=None,
            system_extra_blocks=system_extra_blocks + [
                '当前为工具能力评估成稿，原文已经提供并留存。只依据current_tool_observation作当前工具判断，'
                'answer_context只作用户目标和历史状态背景，不能补写历史未记录的方法或故障原因。'
                '直接回答是否需要补工具，建议必须有当前需求依据并区分现有通用能力；不要把未请求的额外核验当作缺陷。'
                '没问工具清单时不逐类盘点；首句直接给出明确判断，表达自然干练。'
                '必要数量使用当前快照，核验限制简短说明一次；不要为了完整而罗列假设性未来需求。'
                '只返回kind=final、text、task_outcome。正文会原样交付，宿主不另加重复说明。'])
        call_kwargs = report_kwargs
        response = planner.runtime.call_chat_json(**call_kwargs)
        decision = planner._parse(response)
    if closeout or direct:
        # 答复不再经过语义复核或独立成稿调用；工具协议错误仍在上方拒绝。
        return decision
    if planner._missing_final_reply(response, decision):
        decision = planner._repair_final_reply(state, response, call_kwargs)
    if decision is not None and decision.kind == "final" and decision.text:
        if isinstance(state.context, dict) and decision.reply_routing is not None:
            state.context["qq_reply_routing"] = decision.reply_routing
        planner._review_research_answer(state, decision)
        planner._review_local_answer(state, decision)
        if state.history_answer.enabled:
            from .history_answer import review_history_answer
            negative = state.history_answer.negative_feedback()
            if negative:
                feedback, status, disposition = negative
                # These are executor facts, not a semantic opinion. Even a
                # reviewer can wrongly endorse "I forgot" for a scope limit.
                decision = replace(decision, text=feedback, outcome=status)
                state.history_answer.publish_receipt_reply(feedback, disposition, state.context)
                state.progress["history_host_feedback"] = True
            else:
                review_history_answer(state.history_answer, runtime=planner.runtime, system_prompt=planner.system_prompt,
                    answer=decision.text, goal=planner._research_goal(state), context=state.context, prompt_cache_key=planner.prompt_cache_key)
                unconfirmed = state.history_answer.unconfirmed_feedback()
                if state.history_answer.validated_partial(decision.text):
                    decision = replace(decision, outcome="partial")
                elif unconfirmed:
                    feedback, status, disposition = unconfirmed
                    decision = replace(decision, text=feedback, outcome=status)
                    state.history_answer.publish_receipt_reply(feedback, disposition, state.context)
                    state.progress["history_host_feedback"] = True
            state.progress["history_review_calls"] = state.history_answer.review_calls
            state.progress["history_disposition"] = state.history_answer.answer_check.get("disposition", "unverified")
        outcome = state.research.recommended_outcome(decision.text, decision.outcome, state.context)
        if outcome != decision.outcome:
            state.progress["research_outcome_downgrades"] = state.progress.get("research_outcome_downgrades", 0) + 1
            decision = replace(decision, outcome=outcome)
    return decision
