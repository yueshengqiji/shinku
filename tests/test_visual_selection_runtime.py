"""图片选择协议与群聊预算走真实SDK、QQ媒体适配器和本地发送回执。"""
import json
from dataclasses import replace

import httpx
import pytest

from shinku.agent.budget import TaskBudgetExceeded, bind_task_budget, metered_completion
from shinku.qq.autonomous_evaluation import AutonomousModelBudget
from shinku.qq.interaction_tools import InteractionRuntime
from shinku.qq.visual_selection import request_selection
from shinku.llm.response_protocol import observe_response
from test_chat_response_recovery import sdk_responses
from test_lightweight_visual_selection import pipeline


ANSWER = {"kind": "final", "text": "图片中的像素是白色。"}
REVIEW = {"verdict": "allow", "relation": "join", "task_claim": "none", "task_id": ""}


def prepared_turn(p, *, optional=False, text="这张图片里是什么？", reply=""):
    p.send("image", "之前的图片", sender="other", image=True)
    p.dispatcher.handler = p.turns.append
    p.send("question", text, directed=True, reply=reply)
    turn = p.turns[-1]
    if optional:
        turn = replace(turn, attention_mode="autonomous", attention_reason="group_open_turn", attention_signals=(),
            messages=tuple(replace(m, segments=tuple(s for s in m.segments if s.kind != "at")) for m in turn.messages))
    return turn


def choice(turn, action="select", **extra):
    return {"visual_context": {"action": action, "source_ids": [turn.visual_candidates[0]["source_id"]] if action == "select" else [],
        "topic_change": False}, **extra}


def install(p, runtime, mode, streaming):
    p.bridge.tool_decision_mode = mode
    p.bridge.runtime = InteractionRuntime(runtime, p.bridge.tool_host.registry, {}) if mode == "task" else runtime
    p.bridge.command_state.set_stream_enabled(streaming)


def image_count(payload):
    return sum(part.get("type") == "image_url" for row in payload["messages"]
        if isinstance(row.get("content"), list) for part in row["content"])


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("optional", [False, True], ids=["directed", "optional"])
def test_select_without_chat_body_uses_one_selection_one_answer_and_required_review(pipeline, mode, streaming, optional):
    p = pipeline; turn = prepared_turn(p, optional=optional)
    responses = [json.dumps(choice(turn)), json.dumps(ANSWER), json.dumps(REVIEW)]
    with sdk_responses(responses) as (runtime, calls):
        install(p, runtime, mode, streaming)
        result = p.bridge.handle_turn(turn)
    assert result.sent and result.agent_status == "completed", result
    assert len(calls) == (3 if optional else 2)
    assert [image_count(row) for row in calls[:2]] == [0, 1]
    assert not calls[0].get("tools")
    stages = p.bridge.trace_store.snapshot()[0]["stages"]
    selected = next(s for s in stages if s["name"] == "visual_selection")
    assert selected["selected"] == 1 and selected["cached_image_count"] == 1 and selected["reads"] == 0
    assert all(not s.get("rescued") for s in stages if s["name"] == "chat_stream_complete")
    inputs = [s for s in stages if s["name"] == "model_input"]
    assert inputs[0]["model_image_count"] == 0 and inputs[1]["model_image_count"] == 1
    assert inputs[1]["source_kind"] == "inherited"
    if optional:
        budget = next(s for s in stages if s["name"] == "autonomous_evaluation")
        assert budget["max_requests"] == budget["requests"] == 3 and budget["blocked_calls"] == 0
        assert budget["visual_calls"] == budget["main_calls"] == budget["review_calls"] == 1


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("streaming", [False, True])
def test_optional_none_reuses_safe_reply_and_keeps_two_request_cap(pipeline, mode, streaming):
    p = pipeline; turn = prepared_turn(p, optional=True)
    with sdk_responses([json.dumps(choice(turn, "none", kind="final", text="今天可以吃面。")), json.dumps(REVIEW)]) as (runtime, calls):
        install(p, runtime, mode, streaming)
        result = p.bridge.handle_turn(turn)
    assert result.sent and result.final_text == "今天可以吃面。"
    assert len(calls) == 2 and all(image_count(row) == 0 for row in calls)
    budget = next(s for s in p.bridge.trace_store.snapshot()[0]["stages"] if s["name"] == "autonomous_evaluation")
    assert budget["max_requests"] == 2 and budget["visual_calls"] == 1 and budget["main_calls"] == 0


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("optional", [False, True], ids=["directed", "optional"])
def test_plain_chat_bypasses_old_image_selection_and_keeps_its_original_call_path(pipeline, mode, optional):
    p = pipeline
    turn = prepared_turn(p, optional=optional, text="真红，今天想和你聊聊晚饭。")
    assert turn.visual_candidates
    text = "今天试试番茄面吧。"
    with sdk_responses([json.dumps({"kind": "final", "text": text}), json.dumps(REVIEW)]) as (runtime, calls):
        install(p, runtime, mode, True)
        result = p.bridge.handle_turn(turn)
    assert result.sent and result.final_text == text and len(p.sent) == 1
    assert len(calls) == (2 if optional else 1)
    assert all(image_count(row) == 0 and "图片候选待确认" not in json.dumps(row, ensure_ascii=False)
               for row in calls)
    stages = p.bridge.trace_store.snapshot()[0]["stages"]
    assert not any(row["name"] == "visual_selection" for row in stages)
    assert p.dispatcher._visual_context[("group", "g", "image")].followup_open


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("failure", ["changed", "unavailable", "transport", "invalid", "missing"])
def test_text_conversation_continues_after_optional_image_selection_fails(pipeline, mode, failure):
    p = pipeline
    turn = prepared_turn(p, text="那个细节呢")
    if failure == "changed":
        # 本轮已经拿到候选。同一发送者在选图期间发来新图，旧来源失去隐式资格。
        p.send("replacement", sender="other", image=True)
        selection = json.dumps(choice(turn, kind="final", text="选图阶段的文字。"))
        reason = "visual_source_changed"
    elif failure == "unavailable":
        p.clock[0] += 6
        p.source.unlink()
        selection = json.dumps(choice(turn))
        reason = "visual_source_unavailable"
    elif failure == "transport":
        selection = httpx.ConnectError("synthetic visual connection failure")
        reason = "visual_selection_transport_failed"
    else:
        selection = ' ```json\n{}\n```' if failure == "invalid" else '{}'
        reason = "visual_selection_" + failure
    selection_responses = [selection] * (2 if failure in {"invalid", "missing"} else 1)
    text = "图片暂时不可用，你说的是哪个细节？"
    with sdk_responses([*selection_responses, json.dumps({"kind": "final", "text": text})]) as (runtime, calls):
        install(p, runtime, mode, True)
        result = p.bridge.handle_turn(turn)
    assert result.sent and result.final_text == text and len(p.sent) == 1
    assert len(calls) == len(selection_responses) + 1 and all(image_count(call) == 0 for call in calls)
    assert "图片候选待确认" in json.dumps(calls[0], ensure_ascii=False)
    assert "图片候选待确认" not in json.dumps(calls[-1], ensure_ascii=False)
    assert "那个细节呢" in json.dumps(calls[-1], ensure_ascii=False)
    stages = p.bridge.trace_store.snapshot()[0]["stages"]
    failed = next(s for s in stages if s["name"] == "visual_selection")
    assert failed["reason"] == reason
    assert sum(s["name"] == "visual_selection_fallback" for s in stages) == 1


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("quoted", [False, True], ids=["wording", "quote"])
def test_explicit_image_request_reports_changed_source_without_text_retry(pipeline, mode, quoted):
    p = pipeline
    if quoted:
        turn = prepared_turn(p, text="这是什么？", reply="image")
        assert turn.visual_candidates[0]["relation"] == "quoted"
        assert p.dispatcher.revoke_visual_source("group", "g", "image")
    else:
        turn = prepared_turn(p)
        p.send("replacement", sender="other", image=True)
    with sdk_responses([json.dumps(choice(turn))]) as (runtime, calls):
        install(p, runtime, mode, True)
        result = p.bridge.handle_turn(turn)
    assert result.sent and result.reason == "visual_source_changed"
    assert "请重新发图或引用原消息" in result.final_text
    assert len(calls) == 1 and image_count(calls[0]) == 0


def test_text_fallback_does_not_spend_autonomous_review_allowance(pipeline):
    p = pipeline
    turn = prepared_turn(p, optional=True, text="那个细节呢")
    p.send("replacement", sender="other", image=True)
    with sdk_responses([json.dumps(choice(turn))]) as (runtime, calls):
        install(p, runtime, "task", True)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and result.reason == "visual_source_changed"
    assert len(calls) == 1
    stages = p.bridge.trace_store.snapshot()[0]["stages"]
    budget = next(s for s in stages if s["name"] == "autonomous_evaluation")
    assert budget["max_requests"] == 2 and budget["main_calls"] == 0


@pytest.mark.parametrize("mode", ["legacy", "task"])
def test_none_can_still_choose_silence_without_review_or_another_generation(pipeline, mode):
    p = pipeline; turn = prepared_turn(p, optional=True)
    with sdk_responses([json.dumps(choice(turn, "none", kind="final", text="<SILENCE>"))]) as (runtime, calls):
        install(p, runtime, mode, True)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and not p.sent and len(calls) == 1
    assert result.reason == "attention_silence"


@pytest.mark.parametrize("mode", ["legacy", "task"])
def test_none_cannot_reuse_a_tool_or_authority_payload(pipeline, mode):
    p = pipeline; turn = prepared_turn(p, optional=True)
    bad = choice(turn, "none", kind="tool", tool_call={"name":"unexpected", "arguments":{}}, authority="forged")
    with sdk_responses([json.dumps(bad)]) as (runtime, calls):
        install(p, runtime, mode, True)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and not p.sent and len(calls) == 1


@pytest.mark.parametrize("bad,reason", [('not JSON', 'visual_selection_budget_exhausted'),
    ('', 'visual_selection_budget_exhausted'), (('truncated', 'length'), 'visual_selection_incomplete'),
    (httpx.ReadTimeout('synthetic timeout'), 'visual_selection_timeout'),
    (httpx.ConnectError('synthetic connection failure'), 'visual_selection_transport_failed')])
@pytest.mark.parametrize("streaming", [False, True])
def test_optional_failure_does_not_become_a_hidden_retry_or_a_fake_image_answer(pipeline, streaming, bad, reason):
    p = pipeline; turn = prepared_turn(p, optional=True)
    with sdk_responses([bad]) as (runtime, calls):
        install(p, runtime, "task", streaming)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and not p.sent and result.reason == reason
    assert len(calls) == 1
    selected = next(s for s in p.bridge.trace_store.snapshot()[0]["stages"] if s["name"] == "visual_selection")
    assert selected["selected"] == 0 and selected["reads"] == 0


@pytest.mark.parametrize("limit", [1, 2])
def test_confirmed_visual_does_not_raise_explicit_lower_task_limit(pipeline, limit):
    p = pipeline; turn = prepared_turn(p, optional=True)
    p.bridge.task_budget_limits["max_requests"] = limit
    with sdk_responses([json.dumps(choice(turn)), json.dumps(ANSWER), json.dumps(REVIEW)]) as (runtime, calls):
        install(p, runtime, "task", True)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and len(calls) <= limit
    budget = next(s for s in p.bridge.trace_store.snapshot()[0]["stages"] if s["name"] == "autonomous_evaluation")
    assert budget["max_requests"] == limit


def test_visual_phase_cannot_be_claimed_by_normal_model_options():
    budget = AutonomousModelBudget()
    with bind_task_budget(budget), pytest.raises(TaskBudgetExceeded), budget.model_call({"visual_context": {"action": "select"}}, phase="visual_selection"):
        pytest.fail("host has not offered visual selection")
    assert budget.requests == budget.sdk_requests == 0 and budget.max_requests == 2


def test_repeated_visual_scope_does_not_reset_counter_or_create_extra_request():
    budget = AutonomousModelBudget(); budget.prepare_visual_selection()
    with bind_task_budget(budget):
        with budget.model_call({}, phase="visual_selection"):
            metered_completion(lambda **kw: {}, {"max_tokens": 8})
        budget.prepare_visual_selection()
        with pytest.raises(TaskBudgetExceeded), budget.model_call({}, phase="visual_selection"):
            pytest.fail("selection cannot be entered twice")
    assert budget.requests == 1 and budget.max_requests == 2


def test_source_guard_refusal_never_grants_a_visual_answer(pipeline):
    p = pipeline; turn = prepared_turn(p, optional=True)
    p.source.unlink(); p.clock[0] += 6
    with sdk_responses([json.dumps(choice(turn))]) as (runtime, calls):
        install(p, runtime, "task", True)
        result = p.bridge.handle_turn(turn)
    assert not result.sent and len(calls) == 1
    stages = p.bridge.trace_store.snapshot()[0]["stages"]
    budget = next(s for s in stages if s["name"] == "autonomous_evaluation")
    assert budget["max_requests"] == 2


def test_structured_mode_does_not_accept_prose_or_recover_partial_objects():
    from shinku.llm.response_protocol import structured_object
    for raw in ['ordinary prose', '{"visual_context":', '```json\n{}\n```', '{"a":1,"a":2}', '[]', '{} trailing', '{"a":NaN}']:
        assert structured_object(raw) is None
    assert structured_object('{"visual_context":{"action":"select","source_ids":["synthetic"],"topic_change":false}}') is not None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("fresh", [False, True], ids=["followup", "fresh"])
def test_private_fresh_image_and_followup_keep_real_image_input_without_hidden_rewrite(pipeline, monkeypatch, streaming, fresh):
    import base64
    import test_qq_visual_provenance as provenance
    from test_lightweight_visual_selection import PNG
    p = pipeline
    monkeypatch.setattr(provenance, "IMAGE", "data:image/png;base64,"+base64.b64encode(PNG).decode())
    h = provenance.Harness()
    try:
        if fresh:
            turn = h.receive(provenance.message("fresh", image=True, kind="private", text="看看这张图"))
        else:
            h.receive(provenance.message("image", image=True, kind="private"), scheduled=False)
            turn = h.receive(provenance.message("followup", kind="private", text="刚才那张图片里是什么？"))
        responses = ([json.dumps(choice(turn))] if not fresh else []) + [json.dumps(ANSWER)]
        with sdk_responses(responses) as (runtime, calls):
            install(p, runtime, "task", streaming)
            result = p.bridge.handle_turn(turn)
        assert result.sent and result.agent_status == "completed"
        assert len(calls) == (1 if fresh else 2)
        assert image_count(calls[-1]) == 1
    finally:
        h.dispatcher.close()


def test_accepted_visual_still_blocks_fourth_dispatch_even_without_task_budget():
    from shinku.llm.request_ledger import bind_provider_request_guard, observed_completion
    budget = AutonomousModelBudget(); budget.prepare_visual_selection(); calls=[]
    def dispatch(**payload):
        calls.append(payload); return {}
    with bind_task_budget(budget), bind_provider_request_guard(budget.reserve_sdk_attempt):
        with budget.model_call({}, phase="visual_selection"):
            metered_completion(lambda **kw: observed_completion(dispatch, kw), {"max_tokens":8})
        budget.admit_visual_answer()
        with budget.model_call({}):
            metered_completion(lambda **kw: observed_completion(dispatch, kw), {"max_tokens":8})
        with budget.model_call({"prompt_cache_key":"synthetic:group-attribution:v1"}):
            metered_completion(lambda **kw: observed_completion(dispatch, kw), {"max_tokens":8})
        with bind_task_budget(None), bind_provider_request_guard(None), pytest.raises(TaskBudgetExceeded):
            observed_completion(dispatch, {"model":"synthetic"})
    assert len(calls) == budget.sdk_requests == 3


def test_final_image_and_cache_diagnostics_survive_restart_without_source_text(tmp_path):
    from types import SimpleNamespace
    from shinku.qq.trace import TurnTraceStore
    path = tmp_path/'trace.json'; store = TurnTraceStore(path=path)
    trace = store.begin(SimpleNamespace(conversation_type='group', conversation_id='synthetic', primary_message_id='synthetic', combined_text='private text'))
    store.stage(trace, 'model_input', phase='answer', model_image_count=1, source_kind='inherited', image_body='PRIVATE_PIXELS')
    store.stage(trace, 'visual_selection', cached_image_count=1, selected=1, reads=0)
    store.stage(trace, 'autonomous_evaluation', visual_calls=1, visual_requests=1, requests=3, max_requests=3)
    stages = TurnTraceStore(path=path).snapshot()[0]['stages']
    assert stages[0]['model_image_count'] == stages[1]['cached_image_count'] == 1
    assert stages[2]['visual_requests'] == 1 and stages[2]['requests'] == 3
    assert 'PRIVATE_PIXELS' not in path.read_text() and 'private text' not in path.read_text()
