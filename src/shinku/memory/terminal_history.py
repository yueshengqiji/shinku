"""终端回看：按单个桌面对话读取仍可展示的原文，不触发检索、强化或模型。"""

from contextlib import closing
import json
import sqlite3


def history_page(memory, conversation_id: str, owner: str, before: int | None):
    scope = memory.scope_for(conversation_id, "desktop")
    # 独立只读快照，不调用会执行 expire 或更新检索指标的公共搜索入口。
    with closing(sqlite3.connect(memory.store.path.resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=3)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        cursor_filter = " AND t.rowid < ?" if before is not None else ""
        params = (conversation_id, scope) if before is None else (conversation_id, scope, before)
        rows = conn.execute("""
            SELECT t.rowid AS position, t.role, t.content, t.created_at, t.source_id, t.metadata_json,
                   e.event_id, f.fact_id
            FROM memory_turns t
            LEFT JOIN memory_events e ON e.source_id=t.source_id AND e.scope=t.scope
            LEFT JOIN memory_facts f ON f.source_id=t.source_id AND f.scope=t.scope
            WHERE t.conversation_id=? AND t.scope=? AND t.role IN ('user','assistant')
            """ + cursor_filter + " ORDER BY t.rowid DESC", params)
        items = []
        now = int(memory.clock())
        for row in rows:
            meta = json.loads(row["metadata_json"])
            if meta.get("conversation_type") != "desktop":
                continue
            if row["role"] == "user":
                if meta.get("sender_id") != owner:
                    continue
            elif not (meta.get("requester_id") == owner and meta.get("delivery_channel") == "desktop_http"
                      and meta.get("delivery_status") == "sent" and meta.get("delivery_content_complete") is True
                      and meta.get("delivery_message_ids")):
                continue
            source = ("event:" + row["event_id"] if row["event_id"] else
                      "fact:" + row["fact_id"] if row["fact_id"] else None)
            if not source:
                continue
            record = memory.integrity_reader.retained_original(
                conn, record_id=source, scope=scope, conversation_id=conversation_id, now=now)
            if record is None:
                continue
            original = row["content"]
            # “记住”指令的来源只保留指令正文；事实被改写后不能借旧 turn 恢复原稿。
            if not row["event_id"]:
                match = memory._FACT_RE.match(original)
                if not match:
                    continue
                original = match.group("fact").strip()
            if (record.text != original or memory.store.lifecycle.revoked(
                    conn, scope=scope, source_id=row["source_id"], text=row["content"])):
                continue
            if len(items) == 20:
                return {"items": list(reversed(items)), "before": oldest}
            oldest = row["position"]
            items.append({key: row[key] for key in ("role", "content", "created_at")})
        return {"items": list(reversed(items)), "before": None}
