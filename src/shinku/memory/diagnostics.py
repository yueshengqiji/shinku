"""把已有读取观测投影成单轮诊断；不参与检索、授权或答案正确性判断。

请求内收集由 retrieval_trace 持有，持久化仍归 TurnTraceStore。这里只接受固定
阶段和数值，不保留正文、身份、来源定位符、查询哈希或外部错误文本。
"""
from contextlib import contextmanager
from collections.abc import Mapping

from .context_sources import CONTEXT_SOURCE_REJECTION_REASONS


STAGES = frozenset({
    "service.request", "service.special", "service.route", "service.selected", "service.refreshed",
    "inspection.request", "inspection.selected", "inspection.refreshed", "inspection.finished",
    "store.request", "store.skipped", "store.lexical", "store.semantic", "store.ranked", "store.selected",
    "store.lexical_fallback", "store.lexical_fallback_skipped", "store.l1_candidates",
    "source.validated", "render.delivered", "projection.request", "projection.skipped",
    "projection.validated", "projection.visible", "projection.source_reads", "archive.request", "archive.lexical",
    "archive.vector", "archive.fused", "expression.materials",
})
COUNTS = frozenset({"count", "requested", "rejected", "source_count", "candidate_count",
                    "rendered_chars", "limit", "partial_count", "input_records", "displayed_records"})
FLAGS = frozenset({"vector_truncated", "lexical_truncated", "index_ready", "excerpted"})
MODES = frozenset({"none", "recent", "retrieve", "summary", "activity", "automatic"})
STATES = frozenset({"ready", "fallback", "unavailable", "retained_vectors", "pending_background_l1",
                    "completed", "source_read_failed", "retrieval_budget_exhausted",
                    "sources_changed_during_read", "empty", "selected"})


def clean_retrieval(value):
    """落盘与恢复共用白名单；诊断截断必须显式报告，不能变成完整覆盖。"""
    value = value if isinstance(value, Mapping) else {}
    rows = value.get("events", [])
    malformed = not isinstance(rows, (list, tuple))
    rows = rows if isinstance(rows, (list, tuple)) else []
    events = []
    omitted = int(malformed)
    for row in rows[:64]:
        if not isinstance(row, Mapping) or not isinstance(row.get("stage"), str) or row["stage"] not in STAGES:
            omitted += 1
            continue
        clean = {"stage": row["stage"]}
        if type(row.get("observed_ns")) is int and 0 <= row["observed_ns"] < 2**63:
            clean["observed_ns"] = row["observed_ns"]
        for key in COUNTS:
            if type(row.get(key)) is int and 0 <= row[key] <= 2**31 - 1:
                clean[key] = row[key]
        for key in FLAGS:
            if type(row.get(key)) is bool:
                clean[key] = row[key]
        if isinstance(row.get("mode"), str) and row["mode"] in MODES:
            clean["mode"] = row["mode"]
        if isinstance(row.get("state"), str) and row["state"] in STATES:
            clean["state"] = row["state"]
        if row["stage"] == "projection.source_reads":
            # 仅此阶段允许原因计数映射；遍历固定词表，不放行任意嵌套诊断或来源身份。
            counts = row.get("reason_counts")
            clean["reason_counts"] = {
                code: counts[code] for code in sorted(CONTEXT_SOURCE_REJECTION_REASONS)
                if isinstance(counts, Mapping) and type(counts.get(code)) is int
                and 1 <= counts[code] <= 2**31 - 1
            }
            # 丢弃未知/畸形计数后不能把剩余原因宣称为完整观测。
            omitted += int(not isinstance(counts, Mapping) or len(counts) != len(clean["reason_counts"]))
        events.append(clean)
    dropped = value.get("dropped_events", 0)
    dropped = dropped if type(dropped) is int and 0 <= dropped <= 2**31 - 1 else 1
    dropped += omitted + max(0, len(rows) - 64)
    pending = value.get("pending_workers", 0)
    pending = pending if type(pending) is int and 0 <= pending <= 256 else 1
    return {"version": "memory-diagnostics-v1", "events": events,
            "pending_workers": pending,
            "dropped_events": min(dropped, 2**31 - 1),
            "complete": value.get("complete") is True and dropped == 0 and pending == 0}


@contextmanager
def capture_to_trace(emit):
    """每个同步片段独立收集，结束时一次写入原追踪；异常不覆盖业务结果。"""
    from .retrieval_trace import capture_retrieval
    with capture_retrieval(counts_only=True) as trace:
        try:
            yield
        finally:
            try:
                emit("memory_retrieval", **clean_retrieval(trace.snapshot()))
            except Exception:
                # 诊断写入失败不能改变检索/发送结果；缺少片段时摘要保持未观测。
                pass


def summarize_turn(row):
    """只报告本轮观测，不把未读取、空结果、发送成功解释成记忆正确。"""
    segments = [clean_retrieval(s) for s in row.get("stages", [])
                if isinstance(s, Mapping) and s.get("name") == "memory_retrieval"]
    events = [e for segment in segments for e in segment["events"]]
    events.sort(key=lambda e: e.get("observed_ns", 0))
    tools = [s for s in row.get("stages", []) if s.get("name") == "memory_tool"]
    checks = [s for s in row.get("stages", []) if s.get("name") == "context_sources"]
    return {
        "version": "memory-diagnostics-v1",
        "observation": "captured" if segments else "not_observed",
        "complete": bool(segments) and all(s["complete"] for s in segments)
                    and len(events) <= 256 and not bool(row.get("timing_truncated")),
        "coverage": "observed_segments_and_history_tools",
        "reads": {"attempted": len(tools) if segments or tools else None,
                  "failed": sum(s.get("status") == "error" for s in tools) if segments or tools else None},
        # 每次读取消费独立预算，保留有序事件，不把多次候选数相加成唯一来源数。
        "retrieval": events[:256],
        "omitted_events": max(0, len(events) - 256),
        "source_checks": {"observed": len(checks), "invalid": sum(s.get("state") == "invalid" for s in checks)},
        "expression": "observed" if any(e["stage"] == "expression.materials" for e in events) else "not_observed",
        "delivery": {"sent": row.get("sent") is True, "status": row.get("delivery_status", "not_sent")},
        "answer_correctness": "not_evaluated", "absence_means": "unknown",
    }
