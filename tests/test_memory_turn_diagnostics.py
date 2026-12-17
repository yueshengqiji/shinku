"""真实读取/Bridge/表达与追踪恢复的离线联通验证，只用合成资料。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from shinku.api.debug_hub import build_debug_hub_router
from shinku.memory.diagnostics import capture_to_trace, clean_retrieval
from shinku.memory.retrieval_trace import observe, capture_retrieval, bind_retrieval_worker
from shinku.qq.trace import TurnTraceStore
from test_memory_retrieval_trace import store_at, put, NOW, SCOPE
from test_memory_read_acceptance import bridge_factory
from test_memory_answer_handoff import configure_history, read_call, check_again, SOURCE, DRAFT
from test_private_dialogue_continuity import turn


def start(store, label="sample"):
    return store.begin(SimpleNamespace(conversation_type="private", conversation_id=label,
        primary_message_id=label, combined_text="synthetic user text"))


def test_store_observation_restores_with_no_source_identity_and_no_result_change(tmp_path):
    memory = store_at(tmp_path)
    target = put(memory)
    memory.backfill_embeddings(limit=20)
    expected = memory.search(query="宁静的工作环境", scope=SCOPE, now=NOW)
    with memory._connect() as conn:
        before = tuple(conn.iterdump())
    path = tmp_path / "trace.json"
    traces = TurnTraceStore(path=path)
    tid = start(traces)
    with traces.observe(tid):
        actual = memory.search(query="宁静的工作环境", scope=SCOPE, now=NOW)
    traces.finish(tid, agent_status="completed")
    with memory._connect() as conn:
        assert tuple(conn.iterdump()) == before
    assert actual == expected
    first = traces.snapshot()[0]["memory"]
    restored = TurnTraceStore(path=path).snapshot()[0]["memory"]
    assert first == restored and first["complete"]
    assert any(e["stage"] == "store.selected" and e["count"] for e in first["retrieval"])
    for forbidden in (target.text, target.record_id, SCOPE, "宁静的工作环境", "query_hash", "sample", "watch"):
        assert forbidden not in json.dumps(first, ensure_ascii=False)
        if forbidden != "sample":
            assert forbidden not in path.read_text()


@pytest.mark.parametrize("entry", ["legacy", "task"])
def test_real_bridge_reread_expression_and_fake_delivery_are_one_trace(bridge_factory, entry, tmp_path):
    from shinku.result_expression import ExpressionProfile, ExpressionService, ExpressionArchive, ModelReply
    from shinku.qq.delivery import DeliveryResult
    bridge, chat, memory, coordinator, _ = configure_history(bridge_factory, entry)
    path = tmp_path / "bridge-trace.json"
    bridge.trace_store = TurnTraceStore(path=path)
    calls = []
    def respond(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return read_call("错向命名")
        if len(calls) == 2:
            return check_again("南庭溪 约定称呼")
        return {"kind": "final", "text": DRAFT}
    chat.call_chat_json = respond
    class Writer:
        def call_expression_json(self, **kw):
            data = json.loads(kw["user_prompt"])
            assert SOURCE in json.dumps(data["read_observations"], ensure_ascii=False)
            return ModelReply({"binding_hash": data["binding_hash"], "text": DRAFT})
    bridge.result_expression = ExpressionService(ExpressionArchive(bridge.task_store),
        ExpressionProfile(Writer(), configuration_id="fixture", content_policy="selective"))
    sent = []
    bridge.sender = lambda output: sent.append(output) or DeliveryResult(True, "sent", ("fixture",))
    reply = bridge(turn("你给我选的称呼是什么？", mid="trace-integration"))
    assert reply.sent and reply.final_text == DRAFT and len(sent) == 1 and len(calls) == 3
    report = bridge.trace_store.snapshot()[0]["memory"]
    assert report["reads"] == {"attempted": 2, "failed": 0}
    assert report["expression"] == "observed" and report["delivery"]["sent"]
    assert report["answer_correctness"] == "not_evaluated"
    assert sum(e["stage"] == "inspection.finished" for e in report["retrieval"]) == 2
    assert any(e["stage"] == "expression.materials" and e["displayed_records"] for e in report["retrieval"])
    assert SOURCE not in path.read_text() and DRAFT not in path.read_text()
    assert TurnTraceStore(path=path).snapshot()[0]["memory"] == report


def test_failed_tool_is_not_reported_as_empty_success(bridge_factory):
    bridge, chat, memory, _ = bridge_factory("legacy", "unused")
    def broken(**kw):
        raise ValueError("synthetic private exception text")
    memory.inspect = broken
    bridge(turn("记得以前的约定吗", mid="failed"))
    report = bridge.trace_store.snapshot()[0]["memory"]
    assert report["reads"]["failed"] == 1
    assert report["absence_means"] == "unknown"
    assert "synthetic private exception text" not in json.dumps(report)


def test_counts_only_is_bounded_and_rejects_unknown_text():
    result = []
    with capture_to_trace(lambda name, **d: result.append(d)):
        for i in range(70):
            observe("store.selected", state="private", scope="private:someone", query_hash="private")
    assert not result[0]["complete"] and result[0]["dropped_events"] == 6
    assert len(result[0]["events"]) == 64
    assert "private" not in json.dumps(result)
    dirty = {"events": [{"stage": []}, {"stage": "store.request", "mode": [], "count": True}], "complete": True}
    assert not clean_retrieval(dirty)["complete"]
    assert "count" not in clean_retrieval(dirty)["events"][0]
    assert not clean_retrieval({"events": "malformed", "complete": True})["complete"]


def test_concurrent_and_nested_turns_never_mix():
    traces = TurnTraceStore()
    def work(count):
        tid = start(traces, str(count))
        with traces.observe(tid):
            observe("store.selected", [()] * count)
        return tid, count
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(work, [2, 5]))
    for tid, count in results:
        assert traces.snapshot(trace_id=tid)[0]["memory"]["retrieval"][0]["count"] == count
    async def run():
        tid = start(traces, "async")
        with traces.observe(tid):
            async def child():
                observe("store.selected", [()] * 99)
            await asyncio.create_task(child())
            observe("store.selected", [()] * 3)
        return tid
    tid = asyncio.run(run())
    assert [e["count"] for e in traces.snapshot(trace_id=tid)[0]["memory"]["retrieval"]] == [3]


def test_diagnostic_error_does_not_replace_business_exception():
    def broken(*a, **kw):
        raise OSError("diagnostic unavailable")
    with pytest.raises(ValueError, match="business failure"):
        with capture_to_trace(broken):
            raise ValueError("business failure")


def test_late_worker_never_changes_closed_trace():
    entered, release = threading.Event(), threading.Event()
    def operation():
        entered.set()
        assert release.wait(2)
        observe("store.selected", [()] * 9)
    with capture_retrieval(counts_only=True) as parent:
        thread = threading.Thread(target=bind_retrieval_worker(operation))
        thread.start()
        assert entered.wait(2)
        snapshot = parent.snapshot()
        assert not snapshot["complete"] and snapshot["pending_workers"] == 1
    release.set()
    thread.join(2)
    assert not thread.is_alive() and parent.snapshot() == snapshot


def test_truncated_trace_does_not_claim_complete_memory_observation():
    traces = TurnTraceStore(max_stages=1)
    tid = start(traces)
    with traces.observe(tid):
        observe("store.selected", [()] * 2)
        traces.stage(tid, "memory_tool", status="completed")
    assert not traces.snapshot()[0]["memory"]["complete"]


def test_api_selects_exact_old_turn_and_preserves_local_guard():
    traces = TurnTraceStore(max_items=50)
    wanted = start(traces, "old")
    for i in range(35):
        start(traces, str(i))
    app = FastAPI()
    app.include_router(build_debug_hub_router(settings=SimpleNamespace(),
        assembly=SimpleNamespace(bridge=SimpleNamespace(trace_store=traces))))
    client = TestClient(app, client=("127.0.0.1", 1234))
    rows = client.get("/debug/hub/traces", params={"trace_id": wanted}).json()["traces"]
    assert len(rows) == 1 and rows[0]["trace_id"] == wanted
    assert rows[0]["memory"]["observation"] == "not_observed"
    assert client.get("/debug/hub/traces", params={"trace_id": "missing"}).json()["traces"] == []
    assert TestClient(app, client=("192.0.2.1", 1234)).get("/debug/hub/traces").status_code == 403
