"""从群聊入口回放接话、顺手查词与明确查证；SDK 与投递都使用隔离传输。"""
import json

import pytest

from shinku.qq.delivery import DeliveryResult
from test_chat_request_understanding import install, assert_guidance
from test_chat_response_recovery import sdk_responses
from test_public_query_reliability import failure
from test_qq_guest_public_query import URL, call, guest_host, guest_turn
from test_qq_public_query_fast_track import final


CHAT = "群里说这就叫纸桥派，等真让他过河就懂了。"
REPLY = "先画桥倒挺轻松，敢不敢站上去才见分晓。"


def lookup(purpose="chat_context"):
    return {"query": "纸桥派 含义", "lookup_purpose": purpose, "reply_if_unresolved": REPLY}


@pytest.mark.parametrize("mode", ["direct", "unavailable", "candidates_only"])
def test_chat_can_continue_without_turning_a_search_into_proof(guest_host, mode):
    host, _, search, reader, _ = guest_host
    sent = []
    host.sender = lambda msg: sent.append(msg) or DeliveryResult(True, "sent", ("fixture-reply",))
    search.result = failure() if mode == "unavailable" else search.result

    def initial(wire):
        assert_guidance(wire)
        spec = next(t["function"] for t in wire["tools"] if t["function"]["name"] == search.tool_type)
        assert "chat_context" in spec["parameters"]["properties"]["lookup_purpose"]["enum"]
        if mode == "direct":
            return json.dumps({"kind":"final", "text":REPLY})
        return {"name":search.tool_type, "arguments":lookup()}

    answers = [initial]
    if mode != "direct":
        answers.append(json.dumps({"kind":"final", "text":"我查证了，这个词出自虚构词典。"}))
    with sdk_responses(answers) as (sdk, wires):
        install(host, sdk, "task", True)
        result = host.handle_turn(guest_turn("group", CHAT))
    assert result.sent and result.final_text == REPLY and len(sent) == 1, result
    assert len(wires) == len(answers) and not reader.calls
    assert len(search.calls) == int(mode != "direct")
    if search.calls:
        adapter_args = search.calls[0][0]
        assert adapter_args["query"] == lookup()["query"]
        assert "lookup_purpose" not in adapter_args and "reply_if_unresolved" not in adapter_args
    assert not host.task_coordinator.list()


def test_read_but_unverified_context_gets_only_one_review(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [call(search.tool_type, **lookup()), call(reader.tool_type, url=URL), final("并无依据的词源")]
    runtime.answer_reviews = [{"verdict":"insufficient", "claims":[], "coverage":[], "missing_fields":["词源"]}]
    reply = host.handle_turn(guest_turn("group", CHAT))
    assert reply.final_text == REPLY, reply
    blocks = ["".join(row.get("system_extra_blocks") or []) for row in runtime.calls]
    assert sum("答案证据与覆盖复核" in s for s in blocks) == 1
    assert not any("仅纠正公开答复" in s for s in blocks)
    assert len(runtime.calls) == 4 and len(search.calls) == len(reader.calls) == 1


@pytest.mark.parametrize("purpose,details", [("chat_context", False), ("answer", False), ("diagnostics", True)])
def test_requested_lookup_keeps_strict_receipts_and_controls_error_detail(guest_host, purpose, details):
    host, runtime, search, reader, _ = guest_host
    search.result = failure()
    runtime.responses = [call(search.tool_type, **lookup(purpose)), call(search.tool_type, query="纸桥派 出处"), final("还没查到来源。", "failed")]
    question = "请帮我查一下这个词的出处。" if not details else "请帮我查一下搜索失败的具体原因。"
    reply = host.handle_turn(guest_turn("group", question))
    assert reply.agent_status == "failed" and reply.reason == "public_query_no_successful_read", reply
    assert len(search.calls) == 2 and not reader.calls and len(runtime.calls) == 3
    assert (("chat_read_timeout" in reply.final_text) == details) and REPLY not in reply.final_text


def test_repeated_search_cannot_change_the_original_purpose(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [call(search.tool_type, **lookup()), call(search.tool_type, query="换个来源", lookup_purpose="answer"), final("未查实。", "partial")]
    reply = host.handle_turn(guest_turn("group", CHAT))
    assert reply.final_text == REPLY and len(search.calls) == 2 and not reader.calls
    assert len(runtime.calls) == 3 and not host.task_coordinator.list()


@pytest.mark.parametrize("change", ["sources", "permission", "publish"])
def test_delayed_chat_fallback_still_checks_group_and_authority(guest_host, change, monkeypatch):
    host, runtime, search, _, _ = guest_host
    stamp = ["original"]
    sent = []
    host._snapshot_prompt_sources = lambda context: list(stamp)
    host.sender = lambda msg: sent.append(msg) or DeliveryResult(True, "sent", ("fixture-reply",))
    search.result = failure()
    execute = search.execute

    def changed(**kwargs):
        result = execute(**kwargs)
        stamp[0] = "updated" if change == "sources" else "original"
        if change == "permission":
            host.command_state.set_permission_mode("readonly")
        return result

    search.execute = changed
    runtime.responses = [call(search.tool_type, **lookup()), final("未查实。", "partial")]
    turn = guest_turn("group", CHAT)
    if change == "publish":
        original_guard = type(turn).suppression_reason
        monkeypatch.setattr(type(turn), "suppression_reason", lambda self, phase:
            "group_changed" if search.calls and phase == "publish" else original_guard(self, phase))
    reply = host.handle_turn(turn)
    assert REPLY not in reply.final_text
    if change in {"sources", "publish"}:
        assert len(search.calls) == 1 and not sent and reply.delivery_status == "suppressed"
    elif change == "permission":
        assert len(search.calls) == 1 and reply.agent_status != "completed"


def test_chat_cannot_deliver_a_fallback_claiming_verified_facts(guest_host):
    host, runtime, search, _, _ = guest_host
    search.result = failure()
    args = {**lookup(), "reply_if_unresolved": "我刚刚查到了，这个词源自虚构手册。"}
    runtime.responses = [call(search.tool_type, **args), final("未查实。", "partial")]
    reply = host.handle_turn(guest_turn("group", CHAT))
    assert reply.final_text != args["reply_if_unresolved"] and reply.agent_status == "blocked", reply


def test_valid_source_can_still_answer_after_optional_lookup(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [call(search.tool_type, **lookup()), call(reader.tool_type, url=URL), final()]
    reply = host.handle_turn(guest_turn("group", CHAT))
    assert reply.agent_status == "completed" and URL in reply.final_text
    assert REPLY not in reply.final_text and len(search.calls) == len(reader.calls) == 1
    assert runtime.calls[2].get("native_tools")


def test_private_chat_cannot_select_the_group_only_fallback(guest_host):
    host, runtime, search, _, _ = guest_host
    search.result = failure()
    runtime.responses = [call(search.tool_type, **lookup()), call(search.tool_type, query="再次查询"), final("未查实。", "failed")]
    reply = host.handle_turn(guest_turn("private", CHAT))
    assert reply.agent_status == "failed" and reply.reason == "public_query_no_successful_read"
    assert len(search.calls) == 2 and REPLY not in reply.final_text
