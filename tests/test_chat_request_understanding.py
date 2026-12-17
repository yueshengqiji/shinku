"""请求理解引导进入真实SDK与QQ链路；材料、模型响应和发送器均为合成夹具。

模拟模型只验证提示装配、图片供给及原有直复/工具通路，不证明真实模型的语义判断。
"""
import json

import pytest

from shinku.qq.chat_intent import CHAT_INTENT_GUIDANCE
from shinku.qq.interaction_tools import InteractionRuntime
from test_agent_delegation import remote
from test_chat_response_recovery import sdk_responses
from test_lightweight_visual_selection import pipeline
from test_qq_independent_agent import turn
from test_qq_query_continuation import query_host
from test_qq_remote_delegation import bridge_for, close
from test_visual_selection_runtime import choice, image_count


def install(bridge, runtime, mode, streaming):
    bridge.tool_decision_mode = mode
    bridge.runtime = (InteractionRuntime(runtime, bridge.tool_host.registry,
        bridge.chat_read_capabilities, delegated=bridge.delegation is not None) if mode == "task" else runtime)
    bridge.command_state.set_stream_enabled(streaming)


def assert_guidance(wire):
    system = "\n".join(row["content"] for row in wire["messages"] if row["role"] == "system")
    assert system.count(CHAT_INTENT_GUIDANCE) == 1


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("question,answer", [
    ("解释这段便笺：错过公交还说wonderful。", "这里用反语表达对错过公交的不满。"),
    ("翻译这句话：The paper boat floated away.", "纸船漂走了。"),
    ("把这段话改得温和些：你迟到了，真有你的。", "你今天来晚了，下次早点出发吧。"),
])
def test_given_text_reaches_one_direct_reply_with_query_tools_still_offered(query_host, mode, streaming, question, answer):
    host = query_host
    with sdk_responses([json.dumps({"kind": "final", "text": answer})]) as (runtime, wires):
        install(host.bridge, runtime, mode, streaming)
        result = host.bridge(turn(question))
    assert result.agent_status == "completed" and result.final_text == answer
    assert len(wires) == len(host.sent) == 1
    assert_guidance(wires[0])
    assert question in str(wires[0]["messages"])
    assert wires[0].get("tools")  # 理解引导没有撤掉真实目录或强制禁用查询。
    assert not host.search.calls and not host.reader.calls and not host.execution.calls
    assert host.mutation.calls == 0
    assert not host.svc.task_store.candidates(requester="fixture", session="private:fixture")


@pytest.mark.parametrize("mode", ["legacy", "task"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("inherited", [False, True], ids=["direct-image", "selected-image"])
def test_image_interpretation_keeps_guidance_after_media_and_selection(pipeline, mode, streaming, inherited):
    p = pipeline
    p.dispatcher.handler = p.turns.append
    if inherited:
        p.send("source", "合成图像", image=True)
        p.send("question", "解释刚才图片里的内容。", directed=True)
    else:
        p.send("question", "解释这张图片里的内容。", image=True, directed=True)
    current = p.turns[-1]
    answer = "图中能确认的是一个白色像素，单凭它还无法判断作者想表达什么。"
    replies = ([json.dumps(choice(current))] if inherited else []) + [json.dumps({"kind": "final", "text": answer})]
    with sdk_responses(replies) as (runtime, wires):
        install(p.bridge, runtime, mode, streaming)
        result = p.bridge.handle_turn(current)
    assert result.sent and result.agent_status == "completed" and result.final_text == answer
    assert len(wires) == 1 + int(inherited)
    assert len(p.sent) == 1 and image_count(wires[-1]) == 1
    for wire in wires:
        assert_guidance(wire)
    assert not p.bridge.task_store.candidates(requester="owner", session="group:g")
    stages = p.bridge.trace_store.snapshot(limit=1)[0]["stages"]
    assert not any(row["name"] == "fast_public_query_tool" for row in stages)


@pytest.mark.parametrize("streaming", [False, True])
def test_delegation_guidance_does_not_replace_request_understanding(tmp_path, remote, streaming):
    bridge, _, sent, store, coordinator = bridge_for(tmp_path, remote, [])
    service, tool, execution, *_ = remote
    answer = "这句话是在用夸奖的语气表达不满。"
    try:
        with sdk_responses([json.dumps({"kind": "final", "text": answer})]) as (runtime, wires):
            install(bridge, runtime, "task", streaming)
            result = bridge(turn("解释‘又忘带伞了，真棒’这句话的语气。"))
        assert result.agent_status == "completed" and result.final_text == answer, (result.reason, len(wires))
        assert len(wires) == len(sent) == 1
        assert_guidance(wires[0])
        from shinku.qq.delegation import DELEGATION_GUIDANCE
        assert DELEGATION_GUIDANCE in str(wires[0]["messages"])
        assert tool.calls == 0 and not execution.calls
        assert not store.candidates(requester="fixture", session="private:fixture")
        assert not service.task_store.candidates(requester="fixture", session="private:fixture")
    finally:
        close(store, coordinator)
