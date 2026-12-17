"""真实本地 API、Bot 桥接与 SQLite 的合成联测，不连接模型或 QQ。"""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from shinku.api import create_app
from shinku.config import load_settings
from shinku.conversation import ConversationRuntime
from shinku.memory import MemoryPolicy, MemoryRouter, MemoryService, MemoryStore
from shinku.memory.owner_continuity import owner_continuity
from shinku.memory.projection.contracts import ProjectionPolicy
from shinku.qq.agent_bridge import QQAgentBridge
from shinku.qq.delivery import DeliveryResult
from shinku.qq.message import IncomingMessage, MessageSegment
from shinku.qq.turns import QQTurn

NOW = 1_800_000_000


class Runtime:
    def __init__(self):
        self.calls = []
        self.before_return = lambda: None
        self.text = "我记下这个条件了。"
        self.emotion = None

    def chat_supports_native_tools(self):
        return False

    def call_chat_json(self, **kwargs):
        self.calls.append(kwargs)
        self.before_return()
        payload = {"speech": self.text}
        if self.emotion is not None:
            payload["emotion"] = self.emotion
        return payload


def service(path, clock, *, projection=False):
    return MemoryService(store=MemoryStore(path), router=MemoryRouter(),
        policy=MemoryPolicy(master_user_ids=("owner",),
            projection=ProjectionPolicy(enabled=projection)), clock=lambda: clock[0])


def setup(tmp_path, *, projection=False):
    clock = [NOW]
    memory = service(tmp_path / "memory.db", clock, projection=projection)
    runtime, sends = Runtime(), []
    def sender(message):
        sends.append(message)
        return DeliveryResult(True, "sent", ("qq-receipt",))
    bridge = QQAgentBridge(runtime=runtime, system_prompt="测试人格", sender=sender,
        bot_ids=("bot",), master_user_ids=("owner",), memory_service=memory,
        conversation_runtime=ConversationRuntime(tmp_path / "conversations.db"))
    settings = load_settings({"SHINKU_DATA_ROOT": str(tmp_path / "data"),
        "SHINKU_CONFIG_ROOT": str(tmp_path / "config"), "SHINKU_LOG_ROOT": str(tmp_path / "logs")})
    app = create_app(settings, qq_agent_assembly=SimpleNamespace(bridge=bridge))
    return SimpleNamespace(clock=clock, memory=memory, runtime=runtime, bridge=bridge,
                           sends=sends, app=app, client=TestClient(app))


def qq_turn(text, mid="q1", *, sender="owner", kind="private"):
    conversation = sender if kind == "private" else "group"
    message = IncomingMessage(mid, sender, conversation, kind, (MessageSegment("text", text),),
                              timestamp=NOW, raw_event={"self_id": "bot"})
    return QQTurn(conversation, kind, mid, (mid,), text, (message,))


def records(memory, scope="private:master"):
    with memory.store._connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM memory_events WHERE scope=? AND status='active'", (scope,))]


def shared(memory, *, kind="desktop", requester="owner", self_id="bot"):
    return owner_continuity(memory, conversation_id="desktop:reader", conversation_type=kind,
        requester=requester, self_id=self_id, message_id="new")


def record(memory, text, *, mid="old", kind="private", conversation="owner", sender="owner"):
    memory.record_turn(conversation_id=conversation, conversation_type=kind,
        message_id=mid, text=text, metadata={"sender_id": sender, "self_id": "bot",
                                            "message_id": mid, "shinku_involved": True})


@pytest.mark.parametrize("projection", [False, True])
def test_http_delivery_and_immediate_bidirectional_context(tmp_path, projection):
    rig = setup(tmp_path, projection=projection)
    response = rig.client.post("/api/pet/chat", json={
        "text": "蓝晶安排只有下雨才取消，还没有决定。", "conversation_id": "first"})
    assert response.status_code == 200
    assert not rig.sends
    rows = records(rig.memory)
    assert {json.loads(r["metadata_json"])["role"] for r in rows} == {"user", "assistant"}
    assistant = next(r for r in rows if json.loads(r["metadata_json"])["role"] == "assistant")
    meta = json.loads(assistant["metadata_json"])
    assert meta["delivery_channel"] == "desktop_http"
    assert meta["delivery_status"] == "sent" and meta["delivery_message_ids"]
    trace = rig.bridge.trace_store.snapshot(limit=1)[0]
    assert trace["sent"] and trace["delivery_status"] == "sent"
    assert not any(s["name"] == "conversation_runtime" and s.get("status") == "unavailable"
                   for s in trace["stages"])
    rig.clock[0] += 1
    reply = rig.bridge.handle_turn(qq_turn("接着说这个安排"))
    assert reply.agent_status == "completed"
    prompt = json.dumps(rig.runtime.calls[-1], ensure_ascii=False)
    assert "只有下雨才取消，还没有决定" in prompt and "我记下这个条件了" in prompt
    assert len(rig.sends) == 1
    rig.clock[0] += 1
    response = rig.client.post("/api/pet/chat", json={"text": "接着刚才", "conversation_id": "new-window"})
    assert response.status_code == 200
    assert "接着说这个安排" in json.dumps(rig.runtime.calls[-1], ensure_ascii=False)
    assert len(rig.sends) == 1


def test_http_body_failure_never_records_assistant_delivery(tmp_path):
    rig = setup(tmp_path)
    body = json.dumps({"text": "本轮连接会断开"}).encode()
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    async def send(message):
        if message["type"] == "http.response.body":
            raise RuntimeError("synthetic_disconnect")
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/api/pet/chat", "raw_path": b"/api/pet/chat",
        "query_string": b"", "root_path": "", "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1000), "server": ("localhost", 80)}
    with pytest.raises(RuntimeError, match="synthetic_disconnect"):
        asyncio.run(rig.app(scope, receive, send))
    assert not rig.sends
    assert not any(json.loads(r["metadata_json"])["role"] == "assistant" for r in records(rig.memory))
    trace = rig.bridge.trace_store.snapshot(limit=1)[0]
    assert trace["delivery_status"] == "uncertain" and trace["agent_status"] == "failed"


@pytest.mark.parametrize("owners", [(), ("owner", "other")])
def test_desktop_refuses_ambiguous_host_identity(tmp_path, owners):
    rig = setup(tmp_path)
    rig.bridge.master_user_ids = frozenset(owners)
    response = rig.client.post("/api/pet/chat", json={"text": "你好", "sender_id": "owner"})
    assert response.status_code == 409 and not rig.runtime.calls and not rig.sends


def test_client_conversation_cannot_impersonate_qq_scope(tmp_path):
    rig = setup(tmp_path)
    rig.client.post("/api/pet/chat", json={"text": "只在桌面", "conversation_id": "owner",
                                         "sender_id": "other"})
    rows = records(rig.memory)
    assert rows and all(json.loads(r["metadata_json"])["owner_source_scope"].startswith("private:desktop:")
                        for r in rows)
    assert not records(rig.memory, "private:owner")


def test_terminal_history_after_reopen_is_exact_local_and_read_only(tmp_path):
    rig = setup(tmp_path)
    text = "合成蓝杯放在窗边"
    sent = rig.client.post("/api/pet/chat", json={"text": text, "conversation_id": "terminal:日常"})
    assert sent.status_code == 200
    record(rig.memory, "不属于终端的QQ消息")
    rig.client.post("/api/pet/chat", json={"text": "另一段合成对话", "conversation_id": "terminal:别处"})
    reopened = setup(tmp_path)
    path = "/api/pet/history"
    with TestClient(reopened.app, base_url="http://127.0.0.1:9998") as client:
        def read(**params):
            return client.get(path, params={"session": "日常", **params})
        before = reopened.memory.store.stats()
        page = read()
        assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
        assert [(row["role"], row["content"]) for row in page.json()["items"]] == [
            ("user", text), ("assistant", sent.json()["reply"])]
        assert read(session="从未使用").json() == {"ok": True, "items": [], "before": None}
        assert reopened.memory.store.stats() == before and not reopened.runtime.calls and not reopened.sends
        for headers in [{"Host": "example.org"}, {"Origin": "https://example.org"}, {"Sec-Fetch-Site": "cross-site"}]:
            assert client.get(path, params={"session":"日常"}, headers=headers).status_code == 403
        reopened.memory.store.forget(query=text, scope="private:master")
        assert [r["role"] for r in read().json()["items"]] == ["assistant"]
        reopened.bridge.master_user_ids = frozenset({"owner", "other"})
        assert read().status_code == 503


def test_terminal_history_pages_stay_stable_across_insert_and_exclude_unavailable_sources(tmp_path):
    from shinku.api.pet import _desktop_conversation
    rig = setup(tmp_path)
    cid = _desktop_conversation("owner", "terminal:日常")
    def add(number):
        record(rig.memory, f"合成记录{number:02d}", kind="desktop", conversation=cid, mid=str(number))
    for number in range(24):
        add(number)
    rig.memory.store.forget(query="合成记录02", scope="private:" + cid)
    rig.memory.record_turn(conversation_id=cid, conversation_type="desktop", message_id="draft",
                           role="assistant", text="无回执草稿", metadata={"requester_id":"owner"})
    with rig.memory.store._connect() as conn:
        conn.execute("UPDATE memory_events SET text='已折叠摘要' WHERE text='合成记录00'")
    with TestClient(rig.app, base_url="http://127.0.0.1") as client:
        def page(**params):
            return client.get("/api/pet/history", params={"session":"日常", **params}).json()
        newest = page()
        assert [r["content"] for r in newest["items"]] == [f"合成记录{n:02d}" for n in range(4,24)]
        add(24)
        older = page(before=newest["before"])
        assert [r["content"] for r in older["items"]] == ["合成记录01", "合成记录03"]
        assert older["before"] is None and not rig.runtime.calls and not rig.sends


def test_terminal_history_requires_retained_original_and_owner(tmp_path):
    from shinku.api.pet import _desktop_conversation

    rig = setup(tmp_path)
    cid = _desktop_conversation("owner", "terminal:日常")
    fact_command = "记住：合成规则使用白色方块"
    record(rig.memory, fact_command, kind="desktop", conversation=cid, mid="original")
    record(rig.memory, "合成他人消息", kind="desktop", conversation=cid, mid="other", sender="other")
    record(rig.memory, "合成已过期消息", kind="desktop", conversation=cid, mid="expired")
    record(rig.memory, "合成摘要", kind="desktop", conversation=cid, mid="condensed")
    with rig.memory.store._connect() as conn:
        conn.execute("UPDATE memory_events SET expires_at=? WHERE text='合成已过期消息'", (NOW - 1,))
        conn.execute("UPDATE memory_events SET layer='summary' WHERE text='合成摘要'")
    with TestClient(rig.app, base_url="http://127.0.0.1") as client:
        def read(**params):
            return client.get("/api/pet/history", params={"session": "日常", **params})
        assert [r["content"] for r in read().json()["items"]] == [fact_command]
        with rig.memory.store._connect() as conn:
            conn.execute("UPDATE memory_facts SET text='已修正的合成事实' WHERE conversation_id=?", (cid,))
        assert read().json()["items"] == []
        assert read(before=-1).status_code == 400
        assert read(before=2**63).status_code == 400


def test_two_connections_restart_and_ttl_do_not_need_embedding_worker(tmp_path):
    clock = [NOW]
    writer = service(tmp_path / "shared.db", clock)
    reader = service(tmp_path / "shared.db", clock)
    assert not shared(reader)["rendered"]
    record(writer, "绿晶任务如果周五下雨就延期，尚未执行。")
    assert "尚未执行" in shared(reader)["rendered"]
    reader = service(tmp_path / "shared.db", clock)
    assert "绿晶任务" in shared(reader)["rendered"]
    clock[0] += 300
    assert not shared(reader)["rendered"]
    row = records(writer)[0]
    assert reader.integrity_reader.read_source(record_id="event:" + row["event_id"],
        scope="private:master", now=clock[0]) is not None


@pytest.mark.parametrize("kind,requester", [("group", "owner"), ("desktop", "other"), ("private", "other")])
def test_private_continuity_never_enters_group_or_other_user(tmp_path, kind, requester):
    memory = service(tmp_path / "db", [NOW])
    record(memory, "主人私人安排")
    assert shared(memory, kind=kind, requester=requester) is None


def test_origin_change_and_owner_forget_invalidate_other_connection(tmp_path):
    clock = [NOW]
    memory = service(tmp_path / "db", clock)
    reader = service(tmp_path / "db", clock)
    record(memory, "紫晶计划仍未确定")
    assert shared(reader)["rendered"]
    with memory.store._connect() as conn:
        conn.execute("UPDATE memory_events SET text=? WHERE scope=?",
                     ("紫晶计划取消了", "private:owner"))
    assert not shared(reader)["rendered"]  # 旧共享副本不能覆盖原件更正。
    record(memory, "橙晶计划仅限周六", mid="second")
    origin = memory.store.event_by_source_id(scope="private:owner", source_id="turn:owner:second")
    memory.store.forget(query="橙晶", scope="private:master", now=NOW)
    assert reader.integrity_reader.read_source(record_id=origin.record_id,
        scope=origin.scope, now=NOW) is None
    # 相同字面内容的另一用户没有同源关系，不受主人撤销影响。
    record(memory, "橙晶计划仅限周六", mid="other", conversation="other", sender="other")
    other = memory.store.event_by_source_id(scope="private:other", source_id="turn:other:other")
    assert reader.integrity_reader.read_source(record_id=other.record_id, scope=other.scope, now=NOW)


@pytest.mark.parametrize("change", ["expire", "forget", "new_information", "revoke_identity", "revoke_bridge"])
def test_generation_cannot_publish_stale_cross_channel_basis(tmp_path, change):
    rig = setup(tmp_path)
    record(rig.memory, "蓝晶约定：只有晴天才出门。", kind="desktop", conversation="desktop:first")
    def mutate():
        if change == "expire":
            # 原件真实TTL到期仍拒绝；300秒自动选材边界不充当发布期限。
            with rig.memory.store._connect() as conn:
                conn.execute("UPDATE memory_events SET expires_at=?", (NOW + 1,))
            rig.clock[0] += 2
        elif change == "forget":
            rig.memory.store.forget(query="蓝晶", scope="private:master", now=NOW)
        elif change == "new_information":
            rig.clock[0] += 1
            record(rig.memory, "蓝晶约定现在取消。", mid="new", kind="desktop", conversation="desktop:first")
        elif change == "revoke_identity":
            rig.memory.policy = replace(rig.memory.policy, master_user_ids=())
        else:
            rig.bridge.master_user_ids = frozenset()
    rig.runtime.before_return = mutate
    result = rig.bridge.handle_turn(qq_turn("接着刚才"))
    assert result.agent_status == "failed"
    assert result.final_text != rig.runtime.text
    assert len(rig.runtime.calls) == 1


def test_local_fallback_identity_can_be_read_from_qq(tmp_path):
    rig = setup(tmp_path)
    rig.bridge.bot_ids = frozenset()
    rig.client.post("/api/pet/chat", json={"text": "只在桌面讨论的安排"})
    assert rig.runtime.text in shared(rig.memory, self_id="qq-bot")["rendered"]


def test_local_receipt_is_idempotent_and_never_changes_qq_sender(tmp_path):
    from shinku.qq.local_delivery import DesktopReplyDelivery
    from shinku.qq.reply_delivery import QQReplyPublication
    rig = setup(tmp_path)
    delivery = DesktopReplyDelivery(rig.bridge, requester="owner")
    received, reinforced = [], []
    deps = SimpleNamespace(accept_receipt=lambda *args: received.append(args),
        finalize_usage=lambda *args: reinforced.append(args), trace=lambda *a, **kw: None)
    publication = QQReplyPublication(qq_turn("本机输入"), "本机回答")
    original_sender = rig.bridge.sender
    delivery.prepare(publication, deps)
    delivery.confirm("伪造的其他正文")
    assert not received
    delivery.confirm("本机回答")
    delivery.confirm("本机回答")
    delivery.fail()
    assert len(received) == len(reinforced) == 1
    assert rig.bridge.sender is original_sender and not rig.sends


@pytest.mark.parametrize("change", ["revoke", "write_error"])
def test_local_receipt_always_finishes_transport_state(tmp_path, change):
    from shinku.qq.local_delivery import DesktopReplyDelivery
    from shinku.qq.reply_delivery import QQReplyPublication
    rig = setup(tmp_path)
    finished, accepted = [], []
    rig.bridge._conversation_finish = lambda trace_id, reply: finished.append(reply)
    def accept(*args):
        accepted.append(args)
        if change == "write_error":
            raise RuntimeError("synthetic_write_error")
    deps = SimpleNamespace(accept_receipt=accept, finalize_usage=lambda *a: None,
                           trace=lambda *a, **kw: None)
    delivery = DesktopReplyDelivery(rig.bridge, requester="owner")
    delivery.prepare(QQReplyPublication(qq_turn("输入"), "实际返回正文"), deps)
    if change == "revoke":
        rig.bridge.master_user_ids = frozenset()
        delivery.confirm("实际返回正文")
        assert not accepted
    else:
        with pytest.raises(RuntimeError, match="synthetic_write_error"):
            delivery.confirm("实际返回正文")
    delivery.fail()
    assert len(finished) == 1 and finished[0].sent and finished[0].delivery_status == "sent"


def test_greeting_does_not_read_stale_copy_through_legacy_handoff(tmp_path):
    rig = setup(tmp_path)
    record(rig.memory, "旧副本中的约定", kind="group", conversation="group")
    with rig.memory.store._connect() as conn:
        conn.execute("UPDATE memory_events SET text=? WHERE scope='group:group'",
                     ("原件已经更正",))
    rig.bridge.handle_turn(qq_turn("真红，在吗"))
    assert "旧副本中的约定" not in json.dumps(rig.runtime.calls[-1], ensure_ascii=False)


@pytest.mark.parametrize("change", ["delivery", "role", "version"])
def test_origin_metadata_is_live_evidence_not_authority_of_owner_copy(tmp_path, change):
    rig = setup(tmp_path)
    rig.client.post("/api/pet/chat", json={"text": "本机原话"})
    before = shared(rig.memory)
    assert rig.runtime.text in before["rendered"]
    with rig.memory.store._connect() as conn:
        row = conn.execute("""SELECT event_id,metadata_json FROM memory_events
            WHERE scope LIKE 'private:desktop:%'
            AND json_extract(metadata_json,'$.role')='assistant'""").fetchone()
        meta = json.loads(row["metadata_json"])
        if change == "delivery":
            meta["delivery_status"] = "uncertain"
        elif change == "role":
            meta["role"] = "user"
        else:
            meta["source_revision"] = "corrected"
        conn.execute("UPDATE memory_events SET metadata_json=? WHERE event_id=?",
                     (json.dumps(meta), row["event_id"]))
    after = shared(rig.memory)
    assert before["signature"] != after["signature"]
    if change != "version":
        assert rig.runtime.text not in after["rendered"]


def test_new_omitted_long_correction_invalidates_initially_empty_context(tmp_path):
    rig = setup(tmp_path)
    def mutate():
        record(rig.memory, "长材料。" * 500 + "但是旧约定取消了", mid="long",
               kind="desktop", conversation="desktop:first")
    rig.runtime.before_return = mutate
    result = rig.bridge.handle_turn(qq_turn("接着说"))
    assert result.agent_status == "failed" and result.final_text != rig.runtime.text


def test_fast_context_policy_off_and_environment_bounds(tmp_path):
    rig = setup(tmp_path)
    record(rig.memory, "最近记录")
    rig.memory.policy = replace(rig.memory.policy, owner_continuity_seconds=0)
    assert shared(rig.memory) is None
    assert MemoryPolicy.from_environment({"SHINKU_MEMORY_OWNER_CONTINUITY_SECONDS": "99999"}).owner_continuity_seconds == 1800


def test_large_or_future_source_does_not_truncate_conditions_into_context(tmp_path):
    rig = setup(tmp_path)
    record(rig.memory, "长材料。" * 500 + "除非批准，否则绝不执行。")
    rig.clock[0] += 10
    record(rig.memory, "未来的记录", mid="future")
    rig.clock[0] -= 10
    result = shared(rig.memory)
    assert not result["handles"]
    assert "omitted_recent_sources" in result["rendered"]
    assert "除非批准" not in result["rendered"] and "未来的记录" not in result["rendered"]


def test_expression_state_machine_decay_hysteresis_temperament_and_transient_slot():
    from shinku.expression_state import (
        CharacterExpressionStateMachine,
        normalize_emotion_tag,
        normalize_turn_signal,
    )

    assert normalize_emotion_tag("傲娇") == "shy"
    assert normalize_emotion_tag("blush/warm") == "shy"
    assert normalize_emotion_tag("not_a_real_emotion") == ""

    # 通道 A（确定性宿主事件）优先级高于模型 emotion，防止失败回复误显开心。
    failed_sig = normalize_turn_signal(text="太好了！", model_emotion="happy", agent_status="failed")
    assert failed_sig.source == "host_event" and failed_sig.tag == "helpless"

    # 可插拔语义分类器槽：无模型 emotion 时生效，不依赖主回复 JSON 壳。
    extracted_sig = normalize_turn_signal(
        text="随便吧。",
        model_emotion="",
        semantic_extractor=lambda _text: "annoyed",
    )
    assert extracted_sig.source == "text_extractor" and extracted_sig.tag == "annoyed"

    now = [100.0]
    machine = CharacterExpressionStateMachine(clock=lambda: now[0])

    # 角色性格调制：初见正向先落 smile，连续正向互动后升格为 happy。
    first = machine.record_turn("conv:warm", text="真好", model_emotion="happy")
    assert first.expression == "smile"
    now[0] += 5.0
    second = machine.record_turn("conv:warm", text="真好", model_emotion="happy")
    assert second.expression == "happy"

    # 瞬时演出槽：thinking 覆盖不污染长期情绪，到期后回落到底色 happy。
    base_valence = second.valence
    thinking = machine.record_host_event("conv:warm", "thinking")
    assert thinking.expression == "thinking" and thinking.ttl_ms > 0
    now[0] += 5.0
    after_ttl = machine.snapshot("conv:warm")
    assert after_ttl.expression == "happy" and after_ttl.ttl_ms == 0
    assert after_ttl.valence < base_valence and after_ttl.valence > 0.4

    # 最小保持时间 + 迟滞防抖：生气后短时间平淡回复不瞬间跳回 neutral；长时衰减后自然回落。
    angry = machine.record_turn("conv:angry", text="知道了。", model_emotion="angry")
    assert angry.expression == "angry"
    now[0] += 1.0
    still_angry_dwell = machine.record_turn("conv:angry", text="嗯。", model_emotion="neutral")
    assert still_angry_dwell.expression == "angry"
    now[0] += 4.0
    still_angry_hysteresis = machine.record_turn("conv:angry", text="嗯。", model_emotion="neutral")
    assert still_angry_hysteresis.expression == "angry"
    now[0] += 600.0
    decayed = machine.snapshot("conv:angry")
    assert decayed.expression == "neutral"


def test_pet_chat_passes_model_emotion_and_keeps_presentation_contract(tmp_path):
    rig = setup(tmp_path)

    # 1. 模型透传 emotion（正文无任何情绪关键词），验证完整穿透链路与 presentation 协议。
    rig.runtime.text = "知道了。"
    rig.runtime.emotion = "angry"
    first = rig.client.post("/api/pet/chat", json={"text": "怎么了", "conversation_id": "expr-main"})
    assert first.status_code == 200
    body1 = first.json()
    assert body1["expression"] == "angry" and body1["motion"] == "Angry" and body1["emotion"] == "angry"
    assert body1["presentation"]["expression"] == "angry"
    assert body1["presentation"]["source"] == "model_emotion"
    assert body1["presentation"]["mood"] == "angry"

    # 2. 同会话紧接一条平淡回复，状态机迟滞防抖保持连续情绪不瞬间归零。
    rig.runtime.text = "嗯。"
    rig.runtime.emotion = "neutral"
    second = rig.client.post("/api/pet/chat", json={"text": "好吧", "conversation_id": "expr-main"})
    assert second.status_code == 200
    assert second.json()["expression"] == "angry"

    # 3. 隔离会话 + 无模型 emotion 时走文本兜底，不串味其他会话。
    rig.runtime.text = "笨蛋，才没有。"
    rig.runtime.emotion = None
    third = rig.client.post("/api/pet/chat", json={"text": "嘿", "conversation_id": "expr-other"})
    assert third.status_code == 200
    body3 = third.json()
    assert body3["expression"] == "shy" and body3["presentation"]["source"] == "text_fallback"

    # 4. 宿主拦截为失败回复时，宿主事件覆盖任何模型正面 emotion。
    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    rig_fail = setup(fail_dir)

    def mutate_memory():
        record(
            rig_fail.memory,
            "长材料。" * 500 + "但是旧约定取消了",
            mid="long-expr-fail",
            kind="private",
            conversation="owner",
        )

    rig_fail.runtime.text = "太好了，全部顺利完成！"
    rig_fail.runtime.emotion = "happy"
    rig_fail.runtime.before_return = mutate_memory
    fourth = rig_fail.client.post("/api/pet/chat", json={"text": "接着说", "conversation_id": "expr-fail"})
    assert fourth.status_code == 200
    body4 = fourth.json()
    assert body4["agent_status"] == "failed"
    assert body4["expression"] == "helpless"
    assert body4["presentation"]["source"] == "host_event"
