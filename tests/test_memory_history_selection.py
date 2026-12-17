"""历史选材的真实SQLite回归；自动承接与显式读取保留各自的日期、层和回退语义。"""
from datetime import datetime
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import pytest

from shinku.memory import MemoryPolicy, MemoryRouter, MemoryService, MemoryStore
from shinku.memory.models import MemoryDecision
from shinku.memory import service_history_selection
from shinku.memory.service_query_models import MemoryInspectionQuery, MemoryTurnQuery


DAY = int(datetime(2027, 1, 15).timestamp())
NOW = DAY + 4 * 86400 + 12 * 3600
SCOPES = ("private:synthetic-a", "private:synthetic-b")
SCENARIOS = ("retrieve", "summary_match", "summary_timeline", "summary_raw",
             "summary_empty_precise", "summary_fallback", "summary_undated",
             "empty", "recent", "empty_query")


def selection_case(root, entry, scenario, *, selection_module=service_history_selection):
    """同一合成场景也供本机前后行为对照使用，不保存第二份选材实现。"""
    store = MemoryStore(root / "memory.sqlite3")
    service = MemoryService(store=store, router=MemoryRouter(), clock=lambda: NOW,
        policy=MemoryPolicy(event_ttl_seconds=0, retrieval_limit=3, recent_limit=3))
    def put(scope, source, stamp, layer="episodic"):
        # 固定合成记录ID，前后回放可以直接比较完整来源与排序，不掩去版本字段。
        with patch("shinku.memory.store_records.uuid.uuid4", return_value=uuid5(NAMESPACE_URL, scope + source)):
            store.record_event(conversation_id=scope.split(":", 1)[1], scope=scope,
                source_id=source, text="蓝玻璃仅用于样品，尚未批准采购。" + source,
                layer=layer, created_at=stamp, metadata={"role": "user", "sender_id": "synthetic"})
    if scenario != "empty":
        for index, scope in enumerate(SCOPES):
            put(scope, "outside-" + str(index), DAY - 100)
            put(scope, "recent-" + str(index), NOW - 50 + index)
            if scenario != "summary_empty_precise":
                put(scope, "common", DAY + 100 + index)
                put(scope, "inside-" + str(index), DAY + 200 + index)
        if scenario != "summary_empty_precise":
            put(SCOPES[1], "legacy-detail", DAY + 400, "legacy_raw")
        if scenario in {"summary_match", "summary_timeline", "summary_undated"}:
            put(SCOPES[0], "summary", DAY + 3600, "daily_summary")
        put("private:unrelated", "unrelated-secret", DAY + 500)

    reads = []
    for name in ("search", "timeline", "recent_events", "nearby_events"):
        original = getattr(store, name)
        def read(_name=name, _original=original, **kwargs):
            reads.append({"method": _name, "arguments": kwargs})
            return _original(**kwargs)
        setattr(store, name, read)
    # 本夹具固定已有摘要集合，以覆盖无摘要时的选材回退；摘要创建另有真实链路测试。
    def rollup(**kwargs):
        reads.append({"method": "rollup_daily_summaries", "arguments": kwargs})
        return 0
    store.rollup_daily_summaries = rollup
    mode = "summary" if scenario.startswith("summary") else "recent" if scenario == "recent" else "retrieve"
    query = ("2027年1月15日 蓝玻璃" if scenario == "summary_match" else
             "2027年1月15日 天文" if scenario in {"summary_timeline", "summary_raw", "summary_empty_precise"}
             else "" if scenario == "empty_query" else "蓝玻璃")
    deps = service._service_queries_dependencies()
    if entry == "turn":
        q = MemoryTurnQuery("synthetic-a", "private", query, "", {}, now=NOW, scope=SCOPES[0],
            decision=MemoryDecision(True, query=query, history_mode=mode),
            history_scopes=SCOPES, sender_id="synthetic")
        selected = selection_module.select_turn_records
    else:
        q = MemoryInspectionQuery("synthetic-a", "private", "synthetic", query, mode, 3,
            "current", query, "bot", now=NOW, scope=SCOPES[0], selected_mode=mode,
            clean_query=query, wanted=3, history_scopes=SCOPES)
        selected = selection_module.select_inspection_records
    def database():
        with store._connect() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM memory_events ORDER BY event_id")]
    before = database()
    try:
        selected(q, deps)
        after = database()
        # 搜索会标记最后使用时间；选材不能改写事实正文、作者或其他持久字段。
        without_usage = lambda rows: [{k: v for k, v in row.items() if k != "last_used_at"} for row in rows]
        assert without_usage(before) == without_usage(after)
        assert all(row["last_used_at"] in {0, NOW} for row in after)
        return {"records": [r.as_dict() for r in q.records], "fallback": q.fallback,
                "mode": q.decision.history_mode if entry == "turn" else q.selected_mode,
                "reads": reads, "database_before": before, "database_after": after}
    finally:
        service.lifecycle_review.stop()


@pytest.mark.parametrize("entry", ["turn", "inspection"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_selection_keeps_scope_budget_and_distinct_date_fallbacks(tmp_path, entry, scenario):
    result = selection_case(tmp_path, entry, scenario)
    records = result["records"]
    assert len(records) <= 3 and len({r["source_id"] for r in records}) == len(records)
    assert all(r["scope"] in SCOPES and "unrelated-secret" not in r["text"] for r in records)
    assert all("蓝玻璃仅用于样品，尚未批准采购。" in r["text"] for r in records)
    assert all(read["arguments"]["scope"] in SCOPES for read in result["reads"])
    for read in result["reads"]:
        if read["method"] in {"search", "timeline", "recent_events"}:
            assert read["arguments"]["limit"] == 3
    if scenario in {"summary_match", "summary_timeline", "summary_raw"}:
        assert records and all(DAY <= r["created_at"] < DAY + 86400 for r in records)
    if scenario == "summary_raw":
        assert ("legacy-detail" in {r["source_id"] for r in records}) is (entry == "turn")
    if scenario in {"summary_empty_precise", "empty"}:
        assert records == []
    if scenario == "summary_fallback":
        assert records and result["fallback"] == ("summary_to_evidence" if entry == "turn" else "summary_to_timeline")
    if scenario == "empty_query" and entry == "inspection":
        assert result["mode"] == "recent" and result["fallback"] == "retrieve_without_query_to_recent"
