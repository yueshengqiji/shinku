"""用合成 SQLite 原件验证排除原因贯通；计数不改变准入、提示或读取次数。

覆盖投影候选、语义补读、最终重验，以及现有追踪落盘/恢复/API 的安全边界。
不装配生产服务，不调用真实模型或发送消息。
"""
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from shinku.api.debug_hub import build_debug_hub_router
from shinku.memory.context_sources import CONTEXT_SOURCE_REJECTION_REASONS
from shinku.memory.diagnostics import clean_retrieval
from shinku.memory.projection.contracts import Deadline
from shinku.memory.retrieval_trace import capture_retrieval, observe
from shinku.qq.trace import TurnTraceStore
from test_context_projection import engine, put, req, NOW


@pytest.mark.parametrize("change,reason", [
    ("expire", "source_expired"), ("forget", "source_revoked"),
    ("edit", "source_version_changed"), ("scope", "scope_not_allowed"),
    ("delete", "source_missing"), ("invalid", "invalid_source_handle"),
    ("inactive", "source_inactive"), ("later", "source_after_current_turn"),
    ("same_second", "source_after_current_turn"),
])
def test_projection_preserves_each_reader_reason(tmp_path, change, reason):
    store, projector = engine(tmp_path, retrieval_strategy="model")
    row = put(store, "old", "合成私密条件：如果下雨就不去，尚未同意。")
    fresh = projector.sources.read(((row.record_id, row.scope, ""),), req(), Deadline(300))[0]
    handle = (row.record_id, row.scope, fresh.metadata["source_version"])
    if change == "forget":
        store.forget(scope=row.scope, record_id=row.record_id, query="", now=NOW)
    elif change == "scope":
        handle = (row.record_id, "private:other", handle[2])
    elif change == "invalid":
        handle = ("bad:id", row.scope, handle[2])
    elif change in {"later", "same_second"}:
        put(store, "current", "本轮输入。", age=50)
        row = put(store, "late", "随后到达的消息。", age=40 if change == "later" else 50)
        handle = (row.record_id, row.scope, "")
    else:
        with store._connect() as conn:
            if change == "expire":
                conn.execute("UPDATE memory_events SET expires_at=?", (NOW-1,))
            elif change == "edit":
                conn.execute("UPDATE memory_events SET text='合成更正后的原文'")
            elif change == "inactive":
                conn.execute("UPDATE memory_events SET status='inactive'")
            else:
                conn.execute("DELETE FROM memory_events")
    view = projector.project(req(continuity_handles=(handle, handle)))
    assert not view.records and row.text not in view.rendered
    assert view.diagnostics["source_reads"] == {
        "requested": 1, "rejected": 1, "reason_counts": {reason: 1}}
    # 不改变模型可见的既有缺口协议；详细归因只在诊断里出现。
    assert view.gaps == [{"reason": "source_unavailable", "source_id": handle[0]}]
    assert reason == "source_unavailable" or reason not in view.rendered


@pytest.mark.parametrize("targeted", [False, True])
def test_semantic_reread_and_final_validation_count_actual_slots(tmp_path, monkeypatch, targeted):
    store, projector = engine(tmp_path, semantic_enabled=True)
    row = put(store, "a", "小红说她不去。")
    put(store, "b", "小雪说她也不去。")

    def changed_source(kind, *args, **kwargs):
        assert kind == "judge"
        with store._connect() as conn:
            conn.execute("UPDATE memory_events SET text='合成更正' WHERE event_id=?",
                         (row.record_id.removeprefix("event:"),))
        return {"selected_entity": "", "uncertain": True,
                "read_ids": [row.record_id] if targeted else []}, {"status": "completed", "calls": 1}

    monkeypatch.setattr(projector.semantic, "process", changed_source)
    view = projector.project(req("做建筑设计的她后来呢"))
    assert row.record_id not in {r["record_id"] for r in view.records}
    assert "source_changed_during_projection" in view.diagnostics["gap_reasons"]
    reads = view.diagnostics["source_reads"]
    # 同一失效来源若实际读取两次，就记两次，不能冒称两个不同来源。
    assert reads["reason_counts"] == {"source_version_changed": 2 if targeted else 1}
    assert reads["requested"] == (5 if targeted else 4)
    assert "judge" not in view.topic


def test_reason_counts_survive_trace_disk_restore_and_local_api(tmp_path):
    store, projector = engine(tmp_path, retrieval_strategy="model")
    row = put(store, "valid", "合成私密内容，勿进入诊断。")
    handles = ((row.record_id, row.scope, ""), ("event:missing-a", row.scope, ""),
               ("event:missing-b", row.scope, ""))
    path = tmp_path / "trace.json"
    traces = TurnTraceStore(path=path)
    tid = traces.begin(SimpleNamespace(conversation_type="private", conversation_id="synthetic",
        primary_message_id="fixture", combined_text="合成问题。"))
    with traces.observe(tid):
        view = projector.project(req(continuity_handles=handles))
    traces.finish(tid, agent_status="completed")
    assert {r["record_id"] for r in view.records} == {row.record_id}
    expected = {"requested": 4, "rejected": 2, "reason_counts": {"source_missing": 2}}
    assert view.diagnostics["source_reads"] == expected
    memory = traces.snapshot()[0]["memory"]
    event = next(e for e in memory["retrieval"] if e["stage"] == "projection.source_reads")
    assert {k: event[k] for k in expected} == expected
    assert memory["complete"]
    for secret in (row.text, row.record_id, row.scope, "event:missing-a", "合成问题"):
        assert secret not in path.read_text()
    restored = TurnTraceStore(path=path)
    assert restored.snapshot()[0]["memory"] == memory
    app = FastAPI()
    app.include_router(build_debug_hub_router(settings=SimpleNamespace(),
        assembly=SimpleNamespace(bridge=SimpleNamespace(trace_store=restored))))
    response = TestClient(app, client=("127.0.0.1", 1234)).get(
        "/debug/hub/traces", params={"trace_id": tid})
    assert response.status_code == 200 and response.json()["traces"][0]["memory"] == memory


@pytest.mark.parametrize("counts_only", [False, True])
def test_reason_mapping_has_fixed_vocabulary_and_bounded_values(counts_only):
    dirty = {"source_missing": 2, "private-text-or-identity": 7, "source_expired": True,
             "source_revoked": -1, "source_inactive": 2**31, "source_version_changed": "private text"}
    with capture_retrieval(counts_only=counts_only) as trace:
        observe("projection.source_reads", requested=4, rejected=2, reason_counts=dirty)
    snap = trace.snapshot()
    assert snap["events"][0]["reason_counts"] == {"source_missing": 2}
    assert not snap["complete"] and snap["dropped_events"] == 1
    assert "private" not in json.dumps(snap)
    snap["events"][0]["reason_counts"]["source_missing"] = 99
    assert trace.snapshot()["events"][0]["reason_counts"] == {"source_missing": 2}
    all_codes = {code: 2**31-1 for code in CONTEXT_SOURCE_REJECTION_REASONS}
    safe = clean_retrieval({"events": [{"stage": "projection.source_reads", "reason_counts": all_codes}],
                            "complete": True})
    assert safe["complete"] and safe["events"][0]["reason_counts"] == all_codes


@pytest.mark.parametrize("malformed", [None, [], "private text", {"source_missing": {"text": "private"}}])
def test_malformed_counts_do_not_claim_complete(malformed):
    safe = clean_retrieval({"events": [{"stage": "projection.source_reads", "reason_counts": malformed}],
                            "complete": True})
    assert not safe["complete"] and safe["events"][0]["reason_counts"] == {}
    assert "private" not in json.dumps(safe)


def test_old_and_unrelated_events_do_not_acquire_source_read_counts():
    old = {"events": [{"stage": "projection.validated", "count": 1}], "complete": True}
    assert clean_retrieval(old)["complete"]
    old["events"][0]["reason_counts"] = {"source_missing": 1}
    assert "reason_counts" not in clean_retrieval(old)["events"][0]
