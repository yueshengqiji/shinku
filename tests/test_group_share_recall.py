"""合成群事件从 NapCat 被动观察到聊天 SDK 的出站请求，所有传输都在进程内。"""
import json
from dataclasses import replace

import pytest

from shinku.qq.host import NapCatHost
from shinku.qq.message import IncomingMessage
from test_chat_response_recovery import sdk_responses
from test_context_projection import NOW
from test_memory_read_acceptance import bridge_factory
from test_qq_cards import as_turn, bili, event, segment


def group_event(mid, *parts, at=NOW, sender="reader", group="workshop"):
    return {**event(*parts, group=True, message_id=mid), "time": at, "group_id": group,
            "user_id": sender, "sender": {"user_id": sender, "nickname": sender}}


@pytest.mark.parametrize("card", [
    bili(title="纸桥承重实验", desc="桥面发生了什么变化", secret_token="fixture-secret"),
    segment("xml", data='<msg><item><title>纸桥承重实验</title></item></msg>'),
    segment("share", title="纸桥承重实验", url="https://example.invalid/?ticket=fixture-secret"),
])
def test_passive_card_survives_with_caption_and_platform_identity(bridge_factory, card):
    _, _, memory, _ = bridge_factory("legacy", "unused")
    message = IncomingMessage.from_event(group_event("share", segment("text", text="明天也想试试"), card))
    assert memory.observe_message(message)
    row = memory.store.event_by_source_id(scope="group:workshop", source_id="turn:workshop:share")
    assert "明天也想试试" in row.text and "纸桥承重实验" in row.text
    assert "fixture-secret" not in row.text
    assert row.metadata["sender_id"] == "reader" and row.metadata["message_id"] == "share"
    assert row.created_at == NOW
    assert not memory.observe_message(message)


def test_only_readable_direct_shares_enter_passive_group_memory(bridge_factory):
    _, _, memory, _ = bridge_factory("legacy", "unused")
    for idx, part in enumerate((
        segment("json", data="{broken"),
        segment("location", title="位置", address="fixture-address"),
        segment("json", data=json.dumps({"app": "com.tencent.multimsg", "prompt": "转发标题",
                                        "meta": {"detail": {"resid": "fixture-resid"}}})),
    )):
        assert not memory.observe_message(IncomingMessage.from_event(group_event(str(idx), part)))
    memory.policy = replace(memory.policy, passive_observe_group=False)
    assert not memory.observe_message(IncomingMessage.from_event(group_event("disabled", bili())))


def test_long_caption_keeps_original_allowance_and_card_title(bridge_factory):
    _, _, memory, _ = bridge_factory("legacy", "unused")
    caption = "长配文" * 700
    card = segment("share", title="两个纸塔", content="边缘的纹理" * 200)
    message = IncomingMessage.from_event(group_event("long", segment("text", text=caption), card))
    assert memory.observe_message(message)
    row = memory.store.event_by_source_id(scope="group:workshop", source_id="turn:workshop:long")
    assert row.text.startswith(caption[:2000] + "\n") and "两个纸塔" in row.text
    assert len(row.text) <= memory.projection.policy.record_chars


def test_later_group_turn_receives_attributed_share_on_first_model_request(bridge_factory):
    bridge, chat, memory, _ = bridge_factory("task", "unused", read=False)
    host = NapCatHost(passive_observer=memory.observe_message)

    def receive(mid, *parts, age, **kwargs):
        stamp = NOW - age
        result = host.handle_event(group_event(mid, *parts, at=stamp, **kwargs), at=stamp)
        assert not host.last_observer_error
        return result.ingress.message

    receive("original-card", bili(title="纸艺小站", desc="纸桥承重实验 第七集"), age=32 * 60)
    receive("aside", segment("text", text="刚在首页刷到的"), age=30 * 60)
    receive("other-card", segment("share", title="观星手册 第三集"), sender="stargazer", age=28 * 60)
    receive("private-to-other-group", bili(title="隔壁读书会书单"), group="book-club", age=25 * 60)
    for i in range(8):
        parts = [segment("text", text=f"讨论第 {i} 号场地的开放时间")]
        if i == 1:
            parts = [segment("reply", id="chatter-0"), segment("text", text="上周五去过场地")]
        receive(f"chatter-{i}", *parts, sender="scheduler", age=(20 - i) * 60)
    current = receive("reaction", segment("at", qq="fixture-bot"), segment("text", text="这期节目挺有意思"),
                      age=0)
    bridge.command_state.set_stream_enabled(False)
    with sdk_responses(["收到。"]) as (runtime, requests):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        reply = bridge(as_turn(current))
    assert len(requests) == 1 and reply.agent_status == "completed"
    user_prompt = next(m["content"] for m in requests[0]["messages"] if m["role"] == "user")
    rows = [json.loads(line) for line in user_prompt.splitlines() if line.startswith('{"record_id":')]
    by_id = {row["attribution"]["message_id"]: row for row in rows}
    for mid, sender, title, age in (
        ("original-card", "reader", "纸桥承重实验 第七集", 32),
        ("other-card", "stargazer", "观星手册 第三集", 28),
    ):
        row = by_id[mid]
        assert title in row["text"] and row["source_id"] == f"turn:workshop:{mid}"
        assert row["attribution"]["sender_id"] == sender and row["created_at"] == NOW - age * 60
        assert row["evidence_kind"] == "shared_card" and row["execution_authority"] is False
    assert "纸艺小站" in by_id["original-card"]["text"]
    schedule = by_id["chatter-1"]["attribution"]
    assert schedule["reply_to_message_id"] == "chatter-0"
    assert schedule["source_time"]["event_times"][0]["raw_expression"] == "上周五"
    assert "隔壁读书会书单" not in user_prompt
