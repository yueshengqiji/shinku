"""通过真实记忆工具和临时 SQLite 回归私聊中的群发言来源复核。"""
from types import SimpleNamespace

from shinku.memory.tools import MemorySearchTool
from shinku.qq.reply_sources import history_snapshot
from test_memory_read_acceptance import bridge_factory
from test_self_group_activity import QUESTION, service, source, turn


def receipt(memory, message):
    tool = MemorySearchTool(memory)
    args = {"mode": "recent", "query": QUESTION}
    data = tool.execute(call=args, context={"qq_turn": message})
    assert data["state_updates"]["memory_inspection"]["records"]
    return ([SimpleNamespace(name="memory_search", arguments=args)],
            {"memory_search": tool}, [SimpleNamespace(data=data)])


def test_private_activity_snapshot_tracks_original_delivery(service):
    source(service)
    message = turn()
    call = receipt(service, message)
    assert history_snapshot(message, *call)
    assert not history_snapshot(turn(sender="stranger"), *call)
    assert not history_snapshot(turn(group="100001"), *call)
    other_bot = turn()
    other_bot.messages[0].raw_event["self_id"] = "different-bot"
    assert not history_snapshot(other_bot, *call)
    with service.store._connect() as conn:
        conn.execute("UPDATE memory_events SET metadata_json=json_set(metadata_json,'$.role','user') WHERE scope='group:100002'")
    assert not history_snapshot(message, *call)
    with service.store._connect() as conn:
        conn.execute("UPDATE memory_events SET status='inactive', metadata_json=json_set(metadata_json,'$.role','assistant') WHERE scope='group:100002'")
    assert not history_snapshot(message, *call)


def test_unrelated_new_receipts_do_not_displace_original(service):
    source(service)
    message = turn()
    call = receipt(service, message)
    before = history_snapshot(message, *call)
    for i in range(14):
        source(service, message=f"later-{i}", at=int(service.clock()) - 1)
    assert before and history_snapshot(message, *call) == before


def test_lost_proof_have_a_specific_publication_failure(service):
    from shinku.qq.perception_query import _history_publication_guard, _history_failure_text

    source(service)
    message = turn()
    call = receipt(service, message)
    context = {"qq_query_history_only": True, "bot_history_sources": history_snapshot(message, *call)}
    causes = []
    check = _history_publication_guard(message, context, *call, trace=causes.append)
    assert check() == ""
    with service.store._connect() as conn:
        conn.execute("UPDATE memory_events SET metadata_json=json_set(metadata_json,'$.delivery_proof','none')")
    assert check() == "reply_sources_unavailable"
    assert causes == ["activity_receipt_unavailable"]
    assert "送达回执" in _history_failure_text(causes[0])


def test_ordinary_history_receipt_cannot_open_a_group(service):
    source(service)
    message = turn()
    call = receipt(service, message)
    call[2][0].data["state_updates"]["memory_inspection"]["mode"] = "retrieve"
    reasons = []
    assert history_snapshot(message, *call, on_rejection=reasons.append) is None
    assert reasons == ["scope_not_allowed"]


def test_model_selected_activity_followup_answers_private_chat(bridge_factory):
    bridge, chat, memory, _ = bridge_factory("task", "unused", mode="recent", master_user_ids=("owner",))
    now = int(memory.clock())
    source(memory, at=now - 12)
    memory.record_turn(conversation_id="owner", conversation_type="private", message_id="earlier",
                       text="刚才在讨论安排", metadata={"sender_id": "owner"})
    original = chat.call_chat_json
    calls = []
    def respond(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "mode": "activity", "query": QUESTION, "limit": 4, "recorded_time": {"start": "", "end": ""}}}}
        if len(calls) == 3:
            return {"kind": "final", "text": "我刚才回复了活动安排。"}
        return original(**kwargs)
    chat.call_chat_json = respond
    reply = bridge(turn("好啦"))
    assert len(calls) == 3
    assert reply.agent_status == "completed" and "回复了活动安排" in reply.final_text
