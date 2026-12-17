"""公开查询失败链：真实解析、适配器时限、无来源收尾与原表达发布守卫。"""
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from shinku.agent.request_scope import RequestScope
from shinku.agent.self_state import SelfStateTool
from shinku.agent_runtime.results import seal_result
from shinku.llm.request_ledger import bind_provider_calls
from shinku.llm.response_protocol import observe_response
from shinku.qq.interaction_tools import AuditedReadHandler
from shinku.qq.model_stream import call_reply_model
from shinku.qq.public_query_feedback import tool_failure
from shinku.tools.execution import execute_invocation
from shinku.tools.invocation import ToolInvocation
from test_chat_interface_recovery import runtime_for
from test_contract_c2_5 import FakeResponse
from test_qq_interaction_reads import state_capability
from test_qq_public_query_fast_track import bridge, call, final, SourceTool, Runtime, turn, close_coordinators
from test_result_expression import Model, SCOPE, canonical, host, service
from test_chat_response_recovery import sdk_responses


def failure(code="chat_read_timeout"):
    return {"tool_type": "private_web_search", "status": "error", "error_code": code,
            "state_updates": {"private_tool_error": True, "error_code": code}}


@pytest.mark.parametrize("content", ["这是没有来源的猜测。", '{"kind":"final","text":"未核实。","task_outcome":"completed"}'])
def test_real_parser_recovers_candidate_without_turning_it_into_verified_answer(content):
    runtime = runtime_for(FakeResponse(json.dumps(call())), FakeResponse(content))
    host, _, reader = bridge(runtime)
    rows = []
    try:
        with bind_provider_calls("synthetic-public", rows.append):
            reply = host.handle_turn(turn())
        assert reply.agent_status != "completed" and not reader.calls
        assert "猜测" not in reply.final_text
        assert len(runtime.chat.client.payloads) == 2
        stages = host.trace_store.snapshot()[0]["stages"]
        end = next(s for s in stages if s["name"] == "fast_public_query_finished")
        assert end["decision_calls"] == end["provider_requests"] == 1
        assert len([r for r in rows if r["status"] == "started"]) == 2
        assert any(s["name"] == "chat_response_protocol" and s.get("phase") == "public_query" for s in stages)
        assert 0 < runtime.chat.client.payloads[-1]["timeout"] <= 30
    finally:
        runtime.close()


@pytest.mark.parametrize("content", ['{"kind":', "", "```invalid```"])
def test_invalid_followup_has_no_hidden_json_rescue(content):
    runtime = runtime_for(FakeResponse(json.dumps(call())), FakeResponse(content))
    host, _, _ = bridge(runtime)
    try:
        reply = host.handle_turn(turn())
        assert reply.agent_status == "failed"
        assert len(runtime.chat.client.payloads) == 2
        assert reply.reason in {"public_query_model_output_invalid", "public_query_model_output_empty"}
    finally:
        runtime.close()


@pytest.mark.parametrize("streaming", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("body", [
    pytest.param("温度为 18°C [1]，详见[来源](https://weather.example/source)。", id="citation"),
    pytest.param("[1] 公告里有具体说明。", id="leading-reference"),
    pytest.param("[来源](https://weather.example/source) 列出了观测记录。", id="leading-link"),
    pytest.param("Python 的空字典写作 {}，列表下标可写成 `items[0]`。", id="inline-code"),
    pytest.param('{} 是空字典，[] 是空列表。', id="leading-object"),
    pytest.param('下面仅为示例。\n```json\n{"tool_call":{"name":"example","arguments":{}}}\n```', id="tool-example"),
    pytest.param('```json\n{"kind":"final","text":"示例"}\n```\n上面是文档里的例子。', id="leading-fence"),
    pytest.param('说明 [1]' + '。' * 3994, id="at-size-limit"),
])
def test_public_reply_keeps_complete_text(streaming, body):
    with sdk_responses([body]) as (runtime, requests):
        model = SimpleNamespace(runtime=runtime, effects=SimpleNamespace(trace=lambda *args, **kwargs: None),
                                stream_enabled=lambda: streaming)
        with observe_response(allow_plain_reply=True, allow_final_text_json=True) as observed:
            reply = call_reply_model(model, system_prompt="合成公开查询", user_prompt="查阅结果", fallback={})
        assert reply == {"kind": "final", "text": body}
        assert [e["stage"] for e in observed.events] == ["plain_reply_candidate"]
        assert len(requests) == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("fenced_decision", [False, True])
def test_cited_answer_passes_real_source_review(streaming, fenced_decision):
    url = "https://weather.example/source"
    answer = f"[1] 烟台多云，18°C。\n{url}"

    def review(wire):
        payload = json.loads(wire["messages"][-1]["content"])
        assert payload["answer"] == answer
        source = payload["read_sources"][0]
        assert source["url"] == url and "18°C" in source["text"]
        return json.dumps({"verdict": "supported", "claims": [{"source_id": source["id"],
            "answer_fragment": "烟台多云，18°C", "quote": source["text"], "date_kind": "unknown", "date_text": ""}],
            "coverage": [{"field": "原问题", "supported": True, "claim_indices": [0]}], "missing_fields": []})

    read = json.dumps(call("private_browser_open", {"url": url}))
    if fenced_decision:
        read = f"```json\n{read}\n```"
    with sdk_responses([json.dumps(call()), read, answer, review]) as (runtime, requests):
        host, search, reader = bridge(runtime)
        host.command_state.set_stream_enabled(streaming)
        reply = host.handle_turn(turn())
        assert reply.agent_status == "completed" and reply.final_text == answer
        assert len(search.calls) == len(reader.calls) == 1 and len(requests) == 4


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("content,reason", [
    ("完整但未经来源核实的答案 [1]。", None),
    ('{"kind":', "output_invalid"),
    ('{"kind":"tool","tool_call":{"name":"unoffered","arguments":{}}', "output_invalid"),
    ('[{"kind":"final","text":"数组内的对象"}]', "output_invalid"),
    ("[1]]", "output_invalid"),
    ('```json\n{"kind":"final","text":\n```', "output_invalid"),
    ('```json\n{"delimiter":"```","text":', "output_invalid"),
    (("截断答复 [1]", "length"), "output_length"),
    (("供应商只标记了工具调用 [1]", "tool_calls"), "output_invalid"),
    (("反代结束但上游截断 [1]", {"finish_reason": "stop", "native_finish_reason": "max_tokens"}), "output_length"),
    pytest.param("。" * 4001, "output_invalid", id="over-size-limit"),
])
def test_real_sdk_stream_and_json_share_bounded_candidate_policy(streaming, content, reason):
    with sdk_responses([json.dumps(call()), content]) as (runtime, requests):
        host, search, reader = bridge(runtime)
        host.command_state.set_stream_enabled(streaming)
        reply = host.handle_turn(turn())
        assert len(requests) == 2 and len(search.calls) == 1 and not reader.calls
        assert reply.agent_status != "completed" and "未经来源" not in reply.final_text
        if reason:
            assert reply.reason == "public_query_model_" + reason
        else:
            assert reply.reason != "public_query_model_output_invalid"
        end = next(s for s in host.trace_store.snapshot()[0]["stages"] if s["name"] == "fast_public_query_finished")
        assert end["decision_calls"] == end["provider_requests"] == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_search_failure_full_pipeline_archives_and_delivers_without_expression_model(streaming):
    from shinku.result_expression import ExpressionArchive, ExpressionProfile, ExpressionService
    with sdk_responses([json.dumps(call()), json.dumps(call(args={"query": "烟台 另一来源 天气"})), json.dumps(final("查不到。", "failed"))]) as (runtime, requests):
        host, search, reader = bridge(runtime, search=SourceTool("private_web_search", failure()))
        expression = Model()
        host.result_expression = ExpressionService(ExpressionArchive(host.task_store), ExpressionProfile(expression))
        host.command_state.set_stream_enabled(streaming)
        reply = host.handle_turn(turn())
        assert reply.reason == "public_query_no_successful_read" and reply.agent_status == "failed"
        assert len(requests) == 3 and len(search.calls) == 2 and not reader.calls and not expression.calls
        stages = host.trace_store.snapshot()[0]["stages"]
        assert any(s["name"] == "result_expression" and s["status"] == "fallback" for s in stages)
        assert "chat_read_timeout" in reply.final_text


def test_expired_query_stops_before_followup_model(monkeypatch):
    from shinku.qq import public_query_runner
    runtime = Runtime(call())
    host, search, _ = bridge(runtime)
    original = public_query_runner._prepare_query
    captured = []
    def prepare(*args, **kwargs):
        run = original(*args, **kwargs); captured.append(run); return run
    monkeypatch.setattr(public_query_runner, "_prepare_query", prepare)
    execute = search.execute
    def read(**kwargs):
        result = execute(**kwargs)
        captured[0].deadline = time.monotonic()-1
        return result
    search.execute = read
    reply = host.handle_turn(turn())
    assert reply.reason == "public_query_time_budget_exhausted" and len(runtime.calls) == 1
    assert len(search.calls) == 1 and reply.agent_status != "completed"


@pytest.mark.parametrize("change", ["authority", "sources"])
def test_followup_candidate_is_discarded_when_authority_or_sources_change(change):
    runtime = runtime_for(FakeResponse(json.dumps(call())), FakeResponse("不可发布的答复。"))
    host, _, _ = bridge(runtime)
    trace = host._trace
    def observe(trace_id, name, **details):
        trace(trace_id, name, **details)
        if name == "chat_response_protocol" and details.get("phase") == "public_query":
            if change == "authority": host.command_state.set_agent_enabled(False)
            else:
                # 通过模型的来源投影钩子模拟生成期间撤销；不修改任何真实记忆。
                changed[0] = True
    changed = [False]
    original = host._query_dependencies
    if change == "sources":
        # 在生成前后投影不同资料，走实际 QQModelCallDependencies 来源检查。
        count = [0]
        def projection(context):
            count[0] += 1
            return [count[0]]
        host._query_dependencies = lambda: replace(original(), model=replace(original().model, source_projection=projection))
    host._trace = observe
    try:
        reply = host.handle_turn(turn())
        assert reply.agent_status != "completed" and "不可发布" not in reply.final_text
        assert len(runtime.chat.client.payloads) == 2
    finally:
        runtime.close()


def test_model_can_stop_after_two_failed_searches_without_expression_request():
    runtime = Runtime(call(), call(args={"query": "烟台 天气 另一来源"}), final("查不到。", "failed"))
    search = SourceTool("private_web_search", failure())
    host, _, reader = bridge(runtime, search=search)
    expressed = []
    def express(*args, **kwargs):
        expressed.append(kwargs)
        from shinku.qq.reply_models import QQAgentReply
        return QQAgentReply(kwargs["status"], reason=kwargs["reason"], final_text=args[1])
    original = host._query_dependencies
    host._query_dependencies = lambda: replace(original(), express_query=express)
    reply = host.handle_turn(turn())
    assert reply.agent_status == "failed" and reply.reason == "public_query_no_successful_read"
    assert len(runtime.calls) == 3 and len(search.calls) == 2 and not reader.calls
    assert "chat_read_timeout" in reply.final_text
    assert expressed[0]["host_failure"] is True


def test_real_adapter_timeout_keeps_specific_code_and_discards_late_read():
    released = threading.Event()
    cap = state_capability(max_seconds=.02)
    adapter = AuditedReadHandler(SelfStateTool(provider=lambda: released.wait(2) or {}), cap)
    context = {"agent_request_scope": RequestScope("fixture", "private:fixture", "message", (("message", "check"),))}
    invocation = ToolInvocation(cap.name, {"scope": "runtime"})
    try:
        _, envelope = execute_invocation(invocation, handlers={cap.name: adapter}, context=context)
        error = tool_failure(invocation, envelope, adapter)
        assert error["code"] == "chat_read_timeout"
        assert "等待时限" in error["text"] and not context.get("_chat_read_receipts")
    finally:
        released.set()


def test_expired_query_deadline_never_starts_adapter():
    calls = []
    cap = state_capability()
    adapter = AuditedReadHandler(SelfStateTool(provider=lambda: calls.append(True) or {}), cap)
    context = {"agent_request_scope": RequestScope("fixture", "private:fixture", "message", (("message", "check"),)),
               "_public_query_deadline": time.monotonic()-1}
    _, envelope = execute_invocation(ToolInvocation(cap.name, {"scope": "runtime"}), handlers={cap.name: adapter}, context=context)
    assert not calls and envelope.status == "error" and envelope.data["code"] == "chat_read_timeout"


def failed_query_source():
    value = canonical(status="failed", accepted=False)
    value["evidence"][0]["execution_status"] = "error"
    value.update(task_id="", operation_id="synthetic-query", route="public_query",
        execution_report={"text": "这次没有取得来源，暂时不能确认答案。", "source": "host_query_failure", "is_fact_evidence": False})
    value.pop("result_hash")
    return seal_result(value)


@pytest.mark.parametrize("selective", [False, True])
def test_host_failure_uses_archive_and_publication_reservation_without_model(host, selective):
    model = Model()
    svc = service(host, model, **({"content_policy": "selective"} if selective else {}))
    source = failed_query_source()
    record = svc.prepare(source, scope=SCOPE, check_current=lambda: "", host_failure=True)
    assert record["status"] == "fallback" and record["text"] == source["execution_report"]["text"]
    assert not model.calls and not record["check"]["accepted"]
    assert svc.prepare(source, scope=SCOPE, check_current=lambda: "", host_failure=True) == record
    assert svc.reserve_publication(record, scope=SCOPE, check_current=lambda: "")
    assert not svc.reserve_publication(record, scope=SCOPE, check_current=lambda: "")
    assert not svc.reserve_publication(record, scope=SCOPE, check_current=lambda: "responses_disabled")


@pytest.mark.parametrize("change", ["completed", "task", "model_draft", "scope", "revoked", "successful_read", "malformed_report", "malformed_evidence"])
def test_host_failure_cannot_publish_success_or_model_draft(host, change):
    model = Model(); svc = service(host, model)
    source = failed_query_source()
    if change == "completed": source["execution"]["status"] = "completed"
    if change == "task": source["task_id"] = "synthetic-task"
    if change == "model_draft": source["execution_report"]["source"] = "unverified_query_draft"
    if change == "scope": source["scope"]["requester"] = "other"
    if change == "successful_read": source["evidence"][0]["execution_status"] = "ok"
    if change == "malformed_report": source["execution_report"] = []
    if change == "malformed_evidence": source["evidence"] = [None]
    source.pop("result_hash"); source = seal_result(source)
    record = svc.prepare(source, scope=SCOPE, check_current=lambda: "responses_disabled" if change == "revoked" else "", host_failure=True)
    assert record["status"] == "discarded" and not record["text"] and not model.calls


def test_query_counts_and_search_screening_counts_persist_without_private_details(tmp_path):
    from types import SimpleNamespace
    from shinku.qq.trace import TurnTraceStore
    path = tmp_path / "trace.json"
    store = TurnTraceStore(path=path)
    trace = store.begin(SimpleNamespace(conversation_type="private", conversation_id="synthetic", primary_message_id="synthetic", combined_text="private input"))
    store.stage(trace, "fast_public_query_finished", decision_calls=2, provider_requests=3)
    store.stage(trace, "fast_public_query_tool", error={"code": "search_relevance_unverified", "provider_attempts":[{
        "provider": "bing", "status":200, "outcome":"relevance_unverified", "relevance_discarded_count":4,
        "scope_discarded_count":0, "query":"PRIVATE_QUERY", "body":"PRIVATE_BODY"}]})
    stages = TurnTraceStore(path=path).snapshot()[0]["stages"]
    assert stages[0]["decision_calls"] == 2 and stages[0]["provider_requests"] == 3
    assert stages[1]["error"]["provider_attempts"][0]["relevance_discarded_count"] == 4
    assert "PRIVATE_QUERY" not in path.read_text() and "PRIVATE_BODY" not in path.read_text()


@pytest.mark.parametrize("timing", ["insufficient", "second_review_timeout"])
def test_review_timeout_publishes_read_receipts_without_expression_model(monkeypatch, timing):
    """取得正文后遇到 404；改写前时间不足或二审到期都只能报告真实进度。"""
    from shinku.qq import public_query_runner
    from shinku.qq.public_query_evidence import PublicQueryEvidence
    from shinku.result_expression import ExpressionArchive, ExpressionProfile, ExpressionService
    url = "https://weather.example/source"
    runtime = Runtime(call(), call("private_browser_open", {"url": url}),
        call("private_browser_open", {"url": "https://weather.example/forecast"}), final())
    runtime.answer_correction = final("这是未核实的新草稿。")
    host, _, reader = bridge(runtime)
    expression = Model()
    host.result_expression = ExpressionService(ExpressionArchive(host.task_store), ExpressionProfile(expression))
    original_prepare = public_query_runner._prepare_query
    runs, reviews = [], []
    def prepare(*args, **kwargs):
        run = original_prepare(*args, **kwargs)
        runs.append(run)
        return run
    monkeypatch.setattr(public_query_runner, "_prepare_query", prepare)
    execute = reader.execute
    def read(**kwargs):
        if not reader.calls:
            reader.result["state_updates"]["url"] = url
        else:
            reader.result = {"tool_type": reader.tool_type, "ok": False, "status": "error",
                "state_updates": {"site_access_ok": False, "http_status": 404}}
        return execute(**kwargs)
    reader.execute = read
    def review(self, answer, outcome):
        reviews.append(answer)
        if timing == "insufficient":
            # 余量仍为正，但不足以重复本次审核。仿真时钟避免依赖真实调度。
            runs[0].deadline = time.monotonic() + 0.5
            clock[0] += 1
        elif len(reviews) == 2:
            runs[0].deadline = time.monotonic() - 1
        return False, False
    clock = [0.]
    if timing == "insufficient":
        from types import SimpleNamespace
        from shinku.qq import public_query_evidence
        monkeypatch.setattr(public_query_evidence, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(PublicQueryEvidence, "review", review)
    reply = host.handle_turn(turn())
    assert [r.status for r in runs[0].envelopes] == ["ok", "ok", "error"]
    assert len(reviews) == (1 if timing == "insufficient" else 2)
    assert runs[0].evidence.correction_calls == (0 if timing == "insufficient" else 1)
    assert reply.agent_status == "partial" and "weather.example" in reply.final_text and "404" in reply.final_text
    assert "草稿" not in reply.final_text and not expression.calls
    result = runs[0].context["agent_query_result"]
    assert result["execution_report"]["source"] == "host_query_progress"
    assert not result["verification"]["accepted"] and "verified_answer" not in result
