"""自主评估成本回归：合成时钟/消息经真实入站、预算、桥接与本地 OneBot 回执。

SDK create 被本地脚本替代，仍走实际 metered_completion 和 provider ledger；
因此断言的是派发边界次数，而不是测试替身自己维护的一份预算计数。
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from shinku.agent.budget import TaskBudgetExceeded, bind_task_budget, metered_completion
from shinku.api.debug_hub_snapshots import _autonomous_usage_snapshot
from shinku.llm.request_ledger import observed_completion
from shinku.qq.agent_bridge import QQAgentBridge, QQAgentReply
from shinku.qq.attention import AutonomousAttentionTracker
from shinku.qq.autonomous_evaluation import AutonomousModelBudget
from shinku.qq.delivery import deliver
from shinku.qq.host import NapCatHost
from shinku.qq.napcat import NapCatActionTransport
from shinku.qq.trace import TurnTraceStore
from shinku.qq.turns import NapCatTurnDispatcher
from test_turn_state_attention import adapter, event


class ScriptedRuntime:
    def __init__(self, response=None):
        self.response = response or {"speech": "<SILENCE>"}
        self.calls = []

    def call_chat_json(self, **options):
        def create(**payload):
            self.calls.append(options)
            value = ({"verdict": "allow", "relation": "join", "task_claim": "none", "task_id": ""}
                     if options["system_prompt"] == "群聊说话人与任务归属核验" else self.response)
            return {"model": "synthetic-model", "value": value,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}

        payload = {"model": "synthetic-model", "messages": [], "max_tokens": 64}
        result = metered_completion(lambda **kw: observed_completion(create, kw), payload)
        return result["value"]


@pytest.fixture
def rig():
    clock = [1000.0]
    ingress = adapter()
    runtime = ScriptedRuntime()
    sends = []

    def caller(*, action, params):
        sends.append((action, params))
        return {"status": "ok", "retcode": 0, "data": {"message_id": f"out-{len(sends)}"}}

    transport = NapCatActionTransport(caller)
    bridge = QQAgentBridge(runtime=runtime, system_prompt="合成角色", bot_ids=("bot",),
        sender=lambda message: deliver(transport, message), reply_segment_delay_seconds=0)
    host = NapCatHost(ingress=ingress, clock=lambda: clock[0])
    dispatcher = NapCatTurnDispatcher(handler=bridge, flush_batch=ingress.flush, clock=lambda: clock[0])
    host.set_turn_dispatcher(dispatcher)

    def turn(mid, *, text="今天吃了饺子", group="g", at=""):
        result = ingress.ingest(event(mid, "alice", text, group=group, at=at), at=clock[0])
        batch = ingress.flush()
        assert result.scheduled and batch is not None
        return dispatcher._build_turn_locked(batch, now=clock[0])

    yield SimpleNamespace(clock=clock, ingress=ingress, runtime=runtime, bridge=bridge,
                          dispatcher=dispatcher, sends=sends, turn=turn)
    bridge.task_store.close()
    bridge.conversation_runtime.close()


def test_silence_receipt_blocks_new_and_already_queued_candidates(rig):
    first = rig.turn("m1")
    queued = rig.turn("m2")  # 在首轮评估前已经排队，开始时仍必须重新核验。
    reply = rig.bridge(first)
    assert reply.reason == "attention_silence" and len(rig.runtime.calls) == 1
    assert rig.bridge(queued).reason == "autonomous_evaluation_cooldown"
    result = rig.ingress.ingest(event("m3", "alice", "还有一句普通补充"), at=1001)
    assert result.attention.reason == "autonomous_evaluation_cooldown"
    assert not result.scheduled and not rig.sends and len(rig.runtime.calls) == 1
    rig.clock[0] = 1045
    assert rig.bridge(rig.turn("m4")).reason == "attention_silence"
    assert len(rig.runtime.calls) == 2
    rig.clock[0] = 1100
    assert not rig.ingress.ingest(event("m5", "alice", "同话题补充"), at=1100).scheduled
    rig.clock[0] = 1135
    assert rig.bridge(rig.turn("m6")).reason == "attention_silence"
    assert len(rig.runtime.calls) == 3  # 45、90秒结束时各只放行一次。


def test_backoff_is_group_local_and_an_old_finish_cannot_refreeze_addressed_turn(rig):
    rig.bridge(rig.turn("m1"))
    assert rig.bridge(rig.turn("other", group="other-group")).reason == "attention_silence"
    direct = rig.turn("direct", at="bot")
    assert direct.attention_mode == "immediate"
    rig.ingress.note_autonomous_evaluation("g", "finished", trace_id="obsolete",
        at=1001, requests=1, sent=False)
    assert not rig.ingress.autonomous_tracker.signals(direct.messages[0], now=1001).evaluation_cooldown


def test_attribution_review_uses_the_second_request_and_real_local_delivery(rig):
    rig.runtime.response = {"speech": "饺子听起来不错。"}
    result = rig.bridge(rig.turn("join"))
    assert result.sent and rig.sends and len(rig.runtime.calls) == 2
    row = rig.bridge.trace_store.snapshot()[0]
    summary = _autonomous_usage_snapshot([row, row])
    assert summary["turns"] == 1 and summary["requests"] == 2 and summary["review_requests"] == 1
    assert summary["input_tokens"] == 20 and summary["unknown_usage_requests"] == 0
    assert summary["sent"] == 1
    requests = [s for s in row["stages"] if s["name"] == "provider_request"]
    assert all(s["requested_model"] == "synthetic-model" for s in requests)
    assert {s.get("call_kind") for s in requests} == {"main", "review"}


def test_invalid_main_output_does_not_spend_another_call_on_format_repair(rig):
    rig.runtime.response = {"unusable": "synthetic"}
    result = rig.bridge(rig.turn("invalid"))
    assert not result.sent and not rig.sends and len(rig.runtime.calls) == 1
    stage = next(s for s in rig.bridge.trace_store.snapshot()[0]["stages"]
                 if s["name"] == "autonomous_evaluation")
    assert stage["requests"] == 1


def test_transport_retry_cannot_dispatch_a_second_attempt_for_the_same_main_call():
    budget = AutonomousModelBudget()
    attempts = []

    def failed(**payload):
        attempts.append(payload)
        raise OSError("synthetic network failure")

    with bind_task_budget(budget), budget.model_call({}):
        with pytest.raises(OSError):
            metered_completion(failed, {"messages": [], "max_tokens": 8})
        with pytest.raises(TaskBudgetExceeded):
            metered_completion(failed, {"messages": [], "max_tokens": 8})
    assert len(attempts) == budget.requests == 1


def test_an_extra_logical_main_cannot_obtain_fresh_retry_budget():
    budget = AutonomousModelBudget()
    calls = []
    with bind_task_budget(budget):
        with budget.model_call({}):
            metered_completion(lambda **kw: calls.append(kw) or {}, {"max_tokens": 8})
        with pytest.raises(TaskBudgetExceeded), budget.model_call({}):
            metered_completion(lambda **kw: calls.append(kw) or {}, {"max_tokens": 8})
    assert len(calls) == 1 and budget.blocked_calls == 1


def test_other_members_continuation_signal_does_not_bypass_primary_message_budget(rig):
    from shinku.qq.autonomous_evaluation import is_optional_interjection
    turn = replace(rig.turn("mixed"), attention_signals=("participating_followup",),
                   attention_reason="group_open_turn")
    assert is_optional_interjection(turn)


@pytest.mark.parametrize("mode,signals,private", [
    ("immediate", (), False), ("autonomous", (), True),
    ("autonomous", ("participating_followup",), False),
    ("autonomous", ("bot_thread",), False),
    ("autonomous", ("own_image_question",), False),
])
def test_explicit_private_and_confirmed_continuations_keep_existing_budget(rig, mode, signals, private):
    turn = rig.turn("priority")
    turn = replace(turn, attention_mode=mode, attention_signals=signals, attention_reason="",
                   conversation_type="private" if private else "group")
    calls = []

    def handler(turn, *, trace_id):
        for _ in range(3):
            metered_completion(lambda **kw: calls.append(kw) or {}, {"max_tokens": 8})
        return QQAgentReply("completed", reason="synthetic")

    rig.bridge._handle_turn = handler
    rig.bridge(turn)
    assert len(calls) == 3
    assert not any(s["name"] == "autonomous_evaluation" for s in rig.bridge.trace_store.snapshot()[0]["stages"])


def test_unlabelled_nested_calls_still_share_the_two_request_budget(rig):
    calls = []

    def handler(turn, *, trace_id):
        for _ in range(3):
            metered_completion(lambda **kw: observed_completion(
                lambda **data: calls.append(data) or {}, kw), {"max_tokens": 8})
        raise AssertionError("third create must be denied")

    rig.bridge._handle_turn = handler
    result = rig.bridge(rig.turn("nested"))
    assert result.reason == "autonomous_model_budget_exhausted"
    assert len(calls) == 2 and not rig.sends


def test_request_mode_models_and_call_kind_survive_trace_restart(tmp_path):
    path = tmp_path / "trace.json"
    store = TurnTraceStore(path=path, clock=lambda: 1000)
    turn = SimpleNamespace(conversation_type="group", conversation_id="synthetic",
        primary_message_id="m", message_ids=("m",), combined_text="private input",
        attention_mode="autonomous")
    trace_id = store.begin(turn)
    with store.observe(trace_id):
        from shinku.llm.request_ledger import bind_provider_call_kind
        with bind_provider_call_kind("review"):
            observed_completion(lambda **kw: {"model": "synthetic", "usage": {"prompt_tokens": 3}},
                                {"model": "synthetic", "stream": False})
    restored = TurnTraceStore(path=path, clock=lambda: 1001).snapshot()[0]
    assert restored["attention_mode"] == "autonomous"
    requests = [s for s in restored["stages"] if s["name"] == "provider_request"]
    assert requests[-1]["reported_model"] == "synthetic" and requests[-1]["call_kind"] == "review"
    assert "private input" not in path.read_text()


def test_unknown_usage_and_legacy_mode_are_not_claimed_as_complete_zero_cost():
    traces = [{"trace_id": "old", "stages": []},
        {"trace_id": "new", "attention_mode": "autonomous", "status": "silent",
         "timing_truncated": True, "stages": [
             {"name": "provider_request", "request_id": "r", "status": "started"},
             {"name": "provider_request", "request_id": "r", "status": "failed"}]}]
    summary = _autonomous_usage_snapshot(traces)
    assert summary["legacy_turns"] == 1 and summary["requests"] == 1
    assert summary["unknown_usage_requests"] == 1 and summary["partial"]


def test_backoff_caps_at_180_seconds_and_zero_dispatch_does_not_penalize():
    tracker = AutonomousAttentionTracker()
    for i, at in enumerate([1000, 1045, 1135, 1315]):
        key = str(i)
        assert not tracker.note_evaluation("g", "started", trace_id=key, now=at)
        tracker.note_evaluation("g", "finished", trace_id=key, now=at, requests=1)
    assert tracker.note_evaluation("g", "started", trace_id="early", now=1494)
    assert not tracker.note_evaluation("g", "started", trace_id="next", now=1495)
    tracker.note_evaluation("g", "finished", trace_id="next", now=1495, requests=0)
    assert not tracker.note_evaluation("g", "started", trace_id="zero-cost", now=1495)


def test_request_guard_survives_expression_thread_and_unbound_task_budget():
    from shinku.llm.request_ledger import bind_provider_request_guard
    from shinku.result_expression.service import ExpressionService
    from shinku.result_expression.models import ModelReply
    calls = []

    def expression(**options):
        # 表达宿主在线程中主动解除 TaskBudget；最终派发门仍须保留。
        observed_completion(lambda **kw: calls.append(kw) or {}, {"model": "synthetic"})
        return ModelReply({"safe": True}, {}, "")

    service = ExpressionService(SimpleNamespace(usage=lambda *args, **kwargs: None))
    budget = AutonomousModelBudget()
    runtime = SimpleNamespace(call_expression_json=expression)
    with bind_provider_request_guard(budget.reserve_sdk_attempt):
        for _ in range(2):
            value, error = service._call(runtime, system="synthetic", payload={}, timeout=1,
                record={"expression_id": "synthetic"}, scope="synthetic", channel="expression")
            assert value == {"safe": True} and not error
        value, error = service._call(runtime, system="synthetic", payload={}, timeout=1,
            record={"expression_id": "synthetic"}, scope="synthetic", channel="expression")
    assert value is None and error and len(calls) == budget.sdk_requests == 2
    assert service.active_calls == 0


def test_request_guard_cannot_be_cleared_after_a_logical_call_was_rejected():
    from shinku.llm.request_ledger import bind_provider_request_guard
    budget = AutonomousModelBudget()
    calls = []
    create = lambda **kw: calls.append(kw) or {}
    with bind_provider_request_guard(budget.reserve_sdk_attempt), bind_task_budget(budget):
        with budget.model_call({}):
            metered_completion(lambda **kw: observed_completion(create, kw), {"max_tokens": 8})
        with pytest.raises(TaskBudgetExceeded), budget.model_call({}):
            pytest.fail("a second main call must not enter")
        with bind_task_budget(None), bind_provider_request_guard(None), pytest.raises(TaskBudgetExceeded):
            observed_completion(create, {"model": "synthetic"})
    assert len(calls) == budget.sdk_requests == 1


def test_shared_request_guard_is_atomic_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    from shinku.llm.request_ledger import bind_provider_request_guard
    budget = AutonomousModelBudget()
    calls = []

    def run(_):
        with bind_provider_request_guard(budget.reserve_sdk_attempt):
            try:
                observed_completion(lambda **kw: calls.append(kw) or {}, {"model": "synthetic"})
                return True
            except TaskBudgetExceeded:
                return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(8)))
    assert sum(results) == len(calls) == budget.sdk_requests == 2


def test_frontend_evaluation_sample_shows_unknown_usage_and_escapes_values():
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path(__file__).resolve().parents[1] / "frontend/control-center/app.js"
    script = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('function autonomousEvaluationHTML(');
const end=source.indexOf('\nfunction renderMemoryRouting(',start);
let html='';
const context={document:{getElementById:()=>({})},setHTML:(_,value)=>{html=value},
 esc:value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'),
 traceDetails:JSON.stringify};
vm.createContext(context);vm.runInContext(source.slice(start,end),context);
const evaluation={turns:2,requests:3,sent:0,silent:1,discarded:1,review_requests:1,
 input_tokens:100,unknown_usage_requests:1,blocked_calls:2,legacy_turns:4,partial:true};
context.renderAttention({available:true,items:[],evaluation});
assert(html.includes('模型请求 3 次')&&html.includes('未知用量请求 1')&&html.includes('非累计账单'));
assert(html.includes('记录不完整')&&html.includes('暂无注意力记录'));
context.renderAttention({available:true,items:[{trace_id:'<untrusted>',attention:{},turn:{}}],evaluation});
assert(!html.includes('<untrusted>')&&html.includes('&lt;untrusted&gt;'));
'''
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
