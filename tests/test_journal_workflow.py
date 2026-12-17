"""在隔离终端 HTTP、实际数据库和 SDK 序列化边界回放跨午夜日记。"""
from datetime import datetime, time, timedelta
import json
import time as clock

import pytest

from shinku.api.pet import _desktop_conversation
from shinku.qq.journal_workflow import NAME, WRITE
from shinku.tools.shinku_journal import ShinkuJournalTool
from test_chat_response_recovery import sdk_responses
from test_memory_read_acceptance import bridge_factory
from test_public_query_image_reply import terminal_client
from test_terminal_image_history import send


@pytest.mark.parametrize("route,mode", [(NAME, "save"), ("memory_search", "save"), (WRITE, "save"), (NAME, "draft")])
def test_terminal_writes_full_period_or_returns_draft(tmp_path, bridge_factory, route, mode):
    bridge, chat, memory, _ = bridge_factory("task", "unused", master_user_ids=("owner",))
    dest = tmp_path / "journal"
    bridge.tool_host.registry.register(ShinkuJournalTool(str(dest)))
    bridge.command_state.set_stream_enabled(False)
    session = "terminal:diary"
    conversation = _desktop_conversation("owner", session)
    # 跨过午夜共 138 条，其中的其他会话和边界外记录不允许混入。
    evening = datetime.combine(datetime.now().date()-timedelta(days=2), time(19))
    def record(mid, when, text, channel=conversation, assistant=False):
        memory.clock = lambda: when.timestamp()
        meta = {"sender_id":"owner", "message_id":mid, "self_id":"shinku:desktop"}
        if assistant:
            meta.update(sender_id="shinku:desktop", requester_id="owner", delivery_status="sent",
                        delivery_channel="desktop_http", delivery_message_ids=["desktop-http:desktop_" + mid])
        memory.record_turn(conversation_id=channel, conversation_type="desktop", message_id=mid,
            text=text, role="assistant" if assistant else "user", metadata=meta)
    for i in range(138):
        record(f"line-{i}", evening+timedelta(minutes=i*3), f"第{i:03}条材料" + "。" * 150, assistant=bool(i % 2))
    record("outside", evening-timedelta(hours=3), "太早的材料")
    record("foreign", evening, "其他会话材料", "desktop:foreign")
    memory.clock = clock.time
    period = {"start": evening.isoformat(timespec="minutes"), "end": (evening+timedelta(hours=8)).isoformat(timespec="minutes")}
    choice = {"mode":mode, **period}
    seen = []

    def initial(wire):
        offered = {s["function"]["name"] for s in wire["tools"]}
        assert {NAME, WRITE, route} <= offered
        arguments = {
            NAME: choice,
            "memory_search": {"query":"","mode":"summary","limit":10,"recorded_time":period},
            WRITE: {"title":"仓促的日记", "content":"仅有片段"},
        }[route]
        return {"name":route, "arguments":arguments}

    def compose(wire):
        payload = json.loads(wire["messages"][-1]["content"])
        assert not wire.get("tools") and payload["sections"] >= 2
        rows = payload["records"]
        seen.extend(r["text"].rstrip("。") for r in rows)
        return json.dumps({"title":"纸桥手记","content":rows[0]["text"][:7]+" 至 "+rows[-1]["text"][:7]}, ensure_ascii=False)

    responses = [initial]
    if route == "memory_search" or mode == "save":
        responses.append(json.dumps(choice))
    responses += [compose, compose]
    with sdk_responses(responses) as (runtime, requests):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            text = ("帮我写篇日记" if mode == "save" else "日记只给我看草稿，不要保存") + "，记下从那天晚上到次日凌晨的经历。"
            result = send(client, 1, text, session=session)
            assert result["ok"], result
            assert seen == [f"第{i:03}条材料" for i in range(138)], (result, len(requests))
            if mode == "save":
                files = list(dest.glob("*.md"))
                assert len(files) == 1 and "已记录保存" in result["reply"]
                body = files[0].read_text()
                assert "仅有片段" not in body
                duplicate = client.post("/api/pet/turn", headers={"X-Shinku-Turn": f"{1:032x}"},
                    json={"conversation_id": session, "text": text, "attachments":[]})
                assert duplicate.status_code == 409 and duplicate.json()["reason"] == "terminal_duplicate"
                assert list(dest.glob("*.md")) == files
            else:
                assert not list(dest.glob("*.md"))
                body = result["reply"]
            assert "第000条材料" in body and "第137条材料" in body


@pytest.mark.parametrize("fault", ["revoked", "readonly", "length", "model_requests_save_on_draft", "empty"])
def test_failed_or_draft_composition_creates_no_file(tmp_path, bridge_factory, fault):
    from test_context_projection import NOW
    from test_private_dialogue_continuity import turn
    bridge, chat, memory, _ = bridge_factory("task", "unused", master_user_ids=("owner",))
    dest = tmp_path / "journal"
    bridge.tool_host.registry.register(ShinkuJournalTool(str(dest)))
    bridge.command_state.set_stream_enabled(False)
    memory.clock = lambda: NOW - 120
    memory.record_turn(conversation_id="owner", conversation_type="private", message_id="prior-note",
        text="展架完工", metadata={"sender_id":"owner", "message_id":"prior-note", "self_id":"bot"})
    memory.clock = lambda: NOW
    period = {"start":datetime.fromtimestamp(NOW - (60 if fault == "empty" else 3600)).isoformat(timespec="minutes"), "end":""}
    choice = {"mode":"save", **period}
    request = "把今晚的展览记录成日记" if fault != "model_requests_save_on_draft" else "仅起草日记，不要保存"

    def respond(wire):
        if fault == "readonly":
            bridge.command_state.set_permission_mode("readonly")
        elif fault == "revoked":
            rec = memory.store.event_by_source_id(scope="private:owner", source_id="turn:owner:prior-note")
            memory.store.forget(scope="private:owner", record_id=rec.record_id, query="", now=NOW)
        text = json.dumps({"title":"展览","content":"记下展架完工的这一天。"}, ensure_ascii=False)
        return (text, "length") if fault == "length" else text

    def plan(wire):
        payload = json.loads(wire["messages"][-1]["content"])
        assert payload["request"] == request and "展架完工" not in str(payload)
        return json.dumps({**choice, "mode":"draft" if fault == "model_requests_save_on_draft" else "save"})

    with sdk_responses([{"name":NAME, "arguments":choice}, plan, respond]) as (runtime, requests):
        chat.call_chat_json = runtime.call_chat_json
        reply = bridge(turn(request, mid="make-journal"))
    assert not list(dest.glob("*.md"))
    if fault == "model_requests_save_on_draft":
        assert reply.reason == "journal_draft" and "展架完工" in reply.final_text
    else:
        assert reply.agent_status in {"failed", "blocked"}, (reply, len(requests))
        assert "已记录保存" not in reply.final_text
