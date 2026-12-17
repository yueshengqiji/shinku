"""按当前会话、原话时间和消息位置读取日记材料；保存前复核同一批原件。"""
from datetime import datetime

from .projection.contracts import Deadline, ProjectionRequest
from .projection.sources import connection
from .projection.view import admissible
from .query_time import recorded_time_window


def collect(service, turn, primary, period):
    start, end = recorded_time_window(period)
    now = int(service.clock())
    cutoff = min(now, int(primary.timestamp)) if primary.timestamp else now
    end = min(end, cutoff + 1) if end is not None else cutoff + 1
    if start is None or start >= end:
        raise ValueError("journal_period_invalid")
    scope = service.scope_for(turn.conversation_id, turn.conversation_type)
    request = ProjectionRequest(scope=scope, allowed_scopes=(scope,), requester=primary.sender_id,
        self_id=str(primary.raw_event.get("self_id") or ""), query="", message_id=turn.primary_message_id,
        now=now, start_at=start, end_at=end)
    projector = service.projection
    deadline = Deadline(projector.policy.retrieval_ms)
    evidence, handles = [], []
    with connection(projector.store, deadline) as db:
        position = projector.sources.turn_position(db, request)
        # 一次快照内按原消息顺序分页，同秒消息依据 rowid；排除本轮及后到的输入。
        rows = db.execute("""SELECT event_id FROM memory_events
            WHERE scope=? AND layer IN ('episodic','observation') AND status='active'
            AND source_id LIKE 'turn:%' AND created_at>=? AND created_at<?
            AND rowid<? ORDER BY created_at,rowid""",
            (scope, start, end, position["rowid"] if position else 2**63-1))
        while page := rows.fetchmany(64):
            found = projector.sources.read([("event:" + row[0], scope, "") for row in page], request, deadline)
            for record in found:
                if record is None or not admissible(record, request):
                    continue
                meta = record.metadata
                evidence.append({"time": datetime.fromtimestamp(record.created_at).astimezone().isoformat(),
                    "role": meta.get("role") or "user", "speaker": meta.get("sender_name") or meta["sender_id"],
                    "text": record.text})
                handles.append((record.record_id, scope, meta["source_version"]))
    return request, handles, evidence


def still_current(service, request, handles):
    """生成可能耗时；发布前按当前时钟复核撤销、到期和来源版本。"""
    from dataclasses import replace
    request = replace(request, now=int(service.clock()))
    deadline = Deadline(service.projection.policy.retrieval_ms)
    for offset in range(0, len(handles), 64):
        batch = service.projection.sources.read(handles[offset:offset + 64], request, deadline)
        if not all(record is not None and admissible(record, request) for record in batch):
            return False
    return True
