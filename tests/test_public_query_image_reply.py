"""合成补图请求走真实提示、SDK 封包、查询收尾及表达发布，网络使用内存传输。"""
import json
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from shinku.api import create_app
from shinku.config import load_settings
from shinku.desktop_attachments import snapshot
from shinku.memory import MemoryPolicy, MemoryRouter, MemoryService, MemoryStore
from shinku.agent_runtime.contracts import AgentScope
from shinku.agent_runtime.results import image_query_failure_report, seal_result
from shinku.qq.napcat import NapCatVisualInput
from test_chat_response_recovery import sdk_responses
from test_qq_public_query_fast_track import bridge, call, close_coordinators, turn
from test_result_expression import Model, SCOPE, canonical, host as expression_store, service


def image_turn(*, ready=True, text="请查这张图的出处。"):
    source = turn(text)
    data = "data:image/png;base64," + attachment()["data"] if ready else ""
    picture = NapCatVisualInput("attachment", "fixture", data)
    return replace(source, visual_inputs=((source.primary_message_id, (picture,)),))


def wire_images(request):
    content = request["messages"][-1]["content"]
    return [p for p in content if p.get("type") == "image_url"] if isinstance(content, list) else []


def terminal_client(tmp_path, host):
    settings = load_settings({"SHINKU_DATA_ROOT": str(tmp_path / "data"),
        "SHINKU_CONFIG_ROOT": str(tmp_path / "config"), "SHINKU_LOG_ROOT": str(tmp_path / "logs")})
    app = create_app(settings, qq_agent_assembly=SimpleNamespace(bridge=host))
    return TestClient(app, base_url="http://127.0.0.1")


def attachment():
    image = BytesIO()
    Image.new("RGB", (3, 2), "green").save(image, format="PNG")
    return snapshot("测试.png", image.getvalue()).wire()


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("fault, reason, expected", [
    (httpx.ReadTimeout("private fixture"), "call_timeout", "超时"),
    (httpx.ConnectError("private fixture"), "call_failed", "没能"),
])
def test_received_picture_then_failed_answer_reaches_delivery(tmp_path, streaming, fault, reason, expected):
    url = "https://weather.example/source"
    answers = [json.dumps(call()), json.dumps(call("private_browser_open", {"url": url})),
        json.dumps(call("private_browser_open", {"url": url, "offset": 40})), fault]
    with sdk_responses(answers) as (runtime, requests):
        host, search, reader = bridge(runtime)
        expression = Model()
        host.result_expression = service(host.task_store, expression)
        host.command_state.set_stream_enabled(streaming)
        with terminal_client(tmp_path, host) as client:
            response = client.post("/api/pet/turn", headers={"X-Shinku-Turn": "7" * 32},
                json={"conversation_id": "terminal:fixture", "text": "请查这张图的出处。", "attachments": [attachment()]})
        assert response.status_code == 200
        reply = response.json()
        assert len(requests) == 4 and len(search.calls) == 1 and len(reader.calls) == 2
        assert requests[-1].get("tools")
        assert all(len(wire_images(request)) == 1 for request in requests)
        assert reply["agent_status"] == "failed" and reply["reason"] == "public_query_model_" + reason
        assert "图收到了" in reply["reply"] and expected in reply["reply"]
        assert "重发" not in reply["reply"] and "private fixture" not in reply["reply"]
        assert not expression.calls
        stages = host.trace_store.snapshot()[0]["stages"]
        record_id = next(s["expression_id"] for s in stages if s["name"] == "result_expression")
        result_turn = reader.calls[0][1]["qq_turn"]
        scope = AgentScope("master", "desktop:" + result_turn.conversation_id)
        record = host.result_expression.archive.get(record_id, scope=scope)
        source = record["canonical_result"]
        assert source["execution_report"]["model_image_count"] == 1
        assert source["execution_report"]["text"] == reply["reply"]
        assert source["verification"]["accepted"] is False and "verified_answer" not in source
        assert len(source["evidence"]) == 3
        assert record["delivery"]["status"] == "sent" and record["delivered_content"]["text"] == reply["reply"]


@pytest.mark.parametrize("with_expression", [True, False])
def test_attachment_metadata_alone_cannot_confirm_image_delivery(with_expression, monkeypatch):
    with sdk_responses([json.dumps(call()), httpx.ReadTimeout("fixture")]) as (runtime, requests):
        host, search, _ = bridge(runtime)
        model = Model()
        host.result_expression = service(host.task_store, model) if with_expression else None
        # 模拟载荷组装阶段过滤了附件；宿主必须以最终 SDK 请求为准。
        monkeypatch.setattr(runtime, "_coerce_image_items", lambda images: [])
        reply = host.handle_turn(image_turn())
        assert len(search.calls) == 1 and len(requests) == 2 and not any(map(wire_images, requests))
        assert reply.agent_status == "failed" and reply.final_text == "整理答案时超时了。"
        assert not model.calls


def test_terminal_followup_carries_previous_question_and_rejects_damaged_upload(tmp_path):
    goal = "请看看我接下来发的示意图，告诉我它的底色。"
    with sdk_responses(["好，把示意图发来吧。", "这页底色是绿色。"]) as (runtime, requests):
        host, search, reader = bridge(runtime)
        host.memory_service = MemoryService(store=MemoryStore(tmp_path / "memory.db"), router=MemoryRouter(),
            policy=MemoryPolicy(master_user_ids=("master",)))
        body = {"conversation_id": "terminal:fixture"}
        with terminal_client(tmp_path, host) as client:
            first = client.post("/api/pet/turn", headers={"X-Shinku-Turn": "1" * 32}, json={**body, "text": goal})
            assert first.status_code == 200 and "示意图" in first.json()["reply"]
            second = client.post("/api/pet/turn", headers={"X-Shinku-Turn": "2" * 32},
                json={**body, "text": "就是这一页。", "attachments": [attachment()]})
            bad = {**attachment(), "data": "bm90LWFuLWltYWdl"}
            broken = client.post("/api/pet/turn", headers={"X-Shinku-Turn": "3" * 32},
                json={**body, "text": "这一张呢？", "attachments": [bad]})
        assert second.status_code == 200 and second.json()["reply"] == "这页底色是绿色。"
        assert broken.status_code == 400 and broken.json()["reason"] == "invalid_attachment"
        assert len(requests) == 2 and not search.calls and not reader.calls
        assert [len(wire_images(req)) for req in requests] == [0, 1]
        assert goal in json.dumps(requests[1]["messages"], ensure_ascii=False)


@pytest.mark.parametrize("ready", [True, False])
def test_followup_image_prompt_and_unreadable_attachment(ready):
    with sdk_responses(["这次回答。"]) as (runtime, requests):
        host, search, _ = bridge(runtime)
        host.handle_turn(image_turn(ready=ready, text="这是剩下的一页。"))
        assert not search.calls and len(requests) == 1
        prompt = json.dumps(requests[0]["messages"], ensure_ascii=False)
        assert bool(wire_images(requests[0])) == ready
        if ready:
            assert "结合前文尚未答完的问题" in prompt and "对方要查出处" in prompt
        else:
            assert "已成功准备 0/1 张图片" in prompt
            assert "【当前图片输入】" not in prompt


@pytest.mark.parametrize("change", ["text", "reason", "negative", "revoked", "unverified_read"])
def test_image_failure_cannot_publish_model_draft_or_stale_result(expression_store, change):
    reason = "public_query_model_call_timeout"
    result = canonical("failed", accepted=False)
    result.update(task_id="", operation_id="fixture", route="public_query",
        execution_report=image_query_failure_report(reason, 1))
    result["execution"]["reason"] = reason
    if change == "text":
        result["execution_report"]["text"] = "图片没发过来。"
    elif change == "reason":
        result["execution"]["reason"] = "public_query_scope_guard"
    elif change == "negative":
        result["execution_report"]["model_image_count"] = -1
    elif change == "unverified_read":
        result["evidence"][0]["execution_status"] = "error"
    result.pop("result_hash")
    model = Model()
    svc = service(expression_store, model)
    record = svc.prepare(seal_result(result), scope=SCOPE, host_failure=True,
        check_current=lambda: "responses_disabled" if change == "revoked" else "")
    assert record["status"] == "discarded" and not record["text"] and not model.calls
