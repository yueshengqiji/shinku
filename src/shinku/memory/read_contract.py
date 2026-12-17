"""历史工具返回边界：统一已有回执的组装与观察提取，不另建存储协议。

MemorySearchTool 把服务读取结果交给 build_read_result；感知生成和查询结果导出
共用 read_observation 的完成条件与字段白名单。memory_inspection 保留服务详情，
memory_lookup 只描述本次读取；二者均不能授予来源权限或认证模型答案。
发布前的当前身份、版本和撤销检查仍由 qq.reply_sources 持有。
"""
from collections.abc import Mapping
import copy
import re
from typing import Any


def lookup_receipt(result: Mapping[str, Any], *, query: str) -> dict[str, Any]:
    """从服务结果生成读取事实；查询文字只能缩小范围，不能授予群聊访问权。"""
    scopes = result.get("retrieval_scopes", [result.get("scope", "")])
    scopes = [s for s in scopes if isinstance(s, str)] if isinstance(scopes, (list, tuple)) else []
    matches = re.findall(r"(?<!\d)(\d{5,12})\s*群|群\s*[:：]?\s*(\d{5,12})(?!\d)", query)
    groups = list(dict.fromkeys("group:" + (first or second) for first, second in matches))
    records = result.get("records", [])
    records = records if isinstance(records, (list, tuple)) else []
    origins = set(scopes)
    for row in records:
        if isinstance(row, Mapping):
            metadata = row.get("metadata", {})
            if isinstance(metadata, Mapping):
                origins.add(str(metadata.get("owner_source_scope") or metadata.get("owner_origin_scope") or ""))
    supported = all(group in origins for group in groups)
    error = result.get("error")
    # 没有覆盖声明时保留未知；完成一次查询不等于穷尽历史，也不补造读取时间。
    coverage = result.get("coverage")
    coverage = dict(coverage) if isinstance(coverage, Mapping) else {}
    coverage.setdefault("complete", False)
    coverage.setdefault("absence_means", "unknown")
    status = ("scope_missing" if error == "conversation_scope_missing" else "read_failed" if error
              else "scope_limited" if not supported else "candidates" if records else "not_found")
    return {"status": status, "query_completed": not bool(error),
            "requested_scopes": groups, "retrieval_scopes": scopes,
            "query": str(result.get("query") or "")[:2000], "mode": str(result.get("mode") or "")[:32],
            "read_at": result.get("read_at"), "coverage": coverage,
            "requested_scope_supported": supported, "record_count": len(records)}


def build_read_result(result: Mapping[str, Any], *, query: str,
                      retain_followup: bool = False) -> dict[str, Any]:
    """所有 memory_search 分支共用外层状态；错误码来自读取器，不解析自然措辞。

    任务卡的 status 属于被查询的历史任务，不能当作本次读取状态。
    retain_followup 仅兼容旧检索在 inspection 内保留反馈的形状，无额外权限。
    """
    lookup = lookup_receipt(result, query=query)
    failed = not lookup["query_completed"]
    inspection = {k: v for k, v in result.items() if retain_followup or k != "followup_context"}
    return {"tool_type": "memory_search", "status": "error" if failed else "ok", "ok": not failed,
            **({"error_code": result["error"]} if failed else {}),
            "followup_context": result.get("followup_context", result.get("rendered", "")),
            "state_updates": {"memory_inspection": inspection, "memory_lookup": lookup}}


_RECORD_FIELDS = ("record_id", "scope", "source_id", "text", "created_at", "updated_at")
_METADATA_FIELDS = ("role", "sender_id", "requester_id", "self_id", "source_version",
                    "owner_source_scope", "owner_participant_id", "reading_representation",
                    "delivery_status", "delivery_content_complete", "source_time")
_LOOKUP_FIELDS = ("status", "query_completed", "query", "mode", "read_at", "coverage")


def read_observation(data: Any, *, status: str, invocation_id: str) -> dict[str, Any] | None:
    """提取本次成功读取的有界表达材料；历史矛盾回执也不能借外层 ok 混入。

    返回独立拷贝供下游裁剪，原始回执继续由宿主持有。这里只投影最多12条，
    不替代后续对完整原始 records 的来源重验，也不保留隐藏/未来扩展字段。
    """
    if status != "ok" or not isinstance(data, Mapping) or data.get("tool_type") != "memory_search":
        return None
    updates = data.get("state_updates", {})
    if not isinstance(updates, Mapping):
        return None
    inspection, lookup = updates.get("memory_inspection"), updates.get("memory_lookup")
    if not isinstance(inspection, Mapping) or not isinstance(lookup, Mapping):
        return None
    if (inspection.get("error") or lookup.get("query_completed") is not True
            or lookup.get("status") not in ("candidates", "scope_limited")):
        return None
    rows = inspection.get("records", [])
    if not isinstance(rows, (list, tuple)):
        return None
    records = []
    for row in rows[:12]:
        if not isinstance(row, Mapping) or not isinstance(row.get("text"), str):
            continue
        item = {key: copy.deepcopy(row[key]) for key in _RECORD_FIELDS if key in row}
        meta = row.get("metadata", {})
        item["metadata"] = {key: copy.deepcopy(meta[key]) for key in _METADATA_FIELDS
                            if isinstance(meta, Mapping) and key in meta}
        records.append(item)
    if not records:
        return None
    return {"invocation_id": invocation_id, "records": records,
            "lookup": {key: copy.deepcopy(lookup[key]) for key in _LOOKUP_FIELDS if key in lookup}}


def distinct_read_observations(observations):
    """合并展示材料时只去掉同一署名、版本及摘录的重复原话；每次查询仍有独立回执。"""
    seen = set()
    for group in observations:
        records = []
        for row in group.get("records", ()):
            meta = row.get("metadata", {})
            key = (row.get("scope"), row.get("record_id"), meta.get("source_version"),
                   meta.get("role"), meta.get("sender_id"), row.get("text"))
            if key[1] and key in seen:
                continue
            seen.add(key)
            records.append(row)
        yield {**group, "records": records}
