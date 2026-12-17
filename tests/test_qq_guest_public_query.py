"""从 QQ 入口验证访客的自主公开查询、依据与任务隔离。"""
import pytest

from shinku.agent_runtime.demo import demo_service
from shinku.qq.daily_reads import GUEST_PUBLIC_READS, daily_read_capabilities
from shinku.qq.message import IncomingMessage
from shinku.qq.turns import QQTurn
from shinku.result_expression import ExpressionProfile
from test_qq_public_query_fast_track import PersistentReader, Runtime, SourceTool, final
from test_qq_tool_decision_boundary import boundary_bridge


URL = "https://weather.example/source"


def call(name, **arguments):
    return {"kind": "tool", "tool_call": {"name": name, "arguments": arguments}}


def guest_turn(kind, text="查一下烟台的天气。"):
    message = IncomingMessage.from_event({"post_type": "message", "message_type": kind,
        "user_id": "guest", "group_id": "group", "self_id": "bot", "message_id": "question",
        "message": [{"type": "text", "data": {"text": text}}]})
    return QQTurn(conversation_type=kind, conversation_id=message.conversation_id,
        primary_message_id=message.message_id, message_ids=(message.message_id,),
        combined_text=message.text, messages=(message,))


@pytest.fixture
def guest_host(tmp_path):
    service, mutation, _ = demo_service(tmp_path)
    runtime = Runtime()
    search, reader = SourceTool("private_web_search"), SourceTool("private_browser_open")
    reader.result["state_updates"].update(url=URL, source_links=[{"url": URL + "/more"}])
    processes = SourceTool("processes")
    for handler in (search, PersistentReader(reader), processes):
        service.executor.tool_host.registry.register(handler)
    caps = daily_read_capabilities(search=search.tool_type, page=reader.tool_type, clock="clock",
        browser_status="browser_status", processes="processes", network="network")
    host = boundary_bridge(service, mutation, runtime, master_user_ids=("owner",),
        chat_read_capabilities=caps, expression_profile=ExpressionProfile())
    try:
        yield host, runtime, search, reader, processes
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


@pytest.mark.parametrize("kind", ["private", "group"])
def test_guest_can_search_and_read_sources_with_three_calls(guest_host, kind):
    host, runtime, search, reader, processes = guest_host
    runtime.responses = [call(search.tool_type, query="烟台 天气"), call(reader.tool_type, url=URL),
        call(reader.tool_type, url=URL + "/more"), final()]
    result = host.handle_turn(guest_turn(kind))
    assert result.agent_status == "completed" and URL in result.final_text, result
    catalogs = [{item["function"]["name"] for item in (row.get("native_tools") or [])} for row in runtime.calls]
    assert all("主人已显式开启该权限档位" not in str(row.get("system_extra_blocks")) for row in runtime.calls)
    assert catalogs[0] == GUEST_PUBLIC_READS
    assert all(names <= GUEST_PUBLIC_READS for names in catalogs)
    assert len(search.calls) == 1 and len(reader.calls) == 2
    assert not processes.calls and not host.task_coordinator.list()


@pytest.mark.parametrize("denied", [call("agent_task_submit", goal="委托任务"), call("processes", limit=1),
    call("tool_shinku_journal", title="标题", content="正文"), call("private_browser_open", url="http://localhost/")])
def test_guest_cannot_request_other_tools_or_local_page(guest_host, denied):
    host, runtime, search, reader, processes = guest_host
    runtime.responses = [denied, {"kind": "final", "text": "这项操作无法执行。"}]
    host.handle_turn(guest_turn("private"))
    assert not search.calls and not reader.calls and not processes.calls and not host.task_coordinator.list()


@pytest.mark.parametrize("extra", [call("processes", limit=1), call("agent_task_submit", goal="继续查"),
    call("private_browser_open", url="http://127.0.0.1/fourth")])
def test_later_calls_cannot_expand_guest_permissions(guest_host, extra):
    host, runtime, search, reader, processes = guest_host
    runtime.responses = [call(search.tool_type, query="烟台 天气"), call(reader.tool_type, url=URL),
        call(reader.tool_type, url=URL + "/more"), extra]
    reply = host.handle_turn(guest_turn("private"))
    assert len(search.calls) + len(reader.calls) == 3 and not processes.calls
    assert {s["function"]["name"] for s in runtime.calls[-1]["native_tools"]} == GUEST_PUBLIC_READS
    assert not reply.background_task_id and not host.task_coordinator.list()


def test_guest_expression_rechecks_query_receipts_and_owner_operations(guest_host):
    from shinku.qq.result_expression import current_guard
    host, *_ = guest_host
    turn = guest_turn("private")
    source = {"operation_id": turn.primary_message_id, "route": "public_query",
        "evidence": [{"tool": "private_web_search"}]}
    _, check = current_guard(host, turn, {}, source, "")
    assert not check()
    assert not current_guard(host, turn, {}, {**source, "evidence": source["evidence"] * 4}, "")[1]()
    for override in ({"route": "perception"}, {"task_id": "task"}, {"evidence": [{"tool": "processes"}]},
                     {"evidence": []}, {"evidence": ["missing_tool_receipt"]}):
        _, check = current_guard(host, turn, {}, {**source, **override}, "")
        assert check() == "requester_unauthorized"
    host.command_state.set_permission_mode("confirm")
    _, check = current_guard(host, turn, {}, source, "")
    assert check() == "requester_unauthorized"


def test_guest_followup_cannot_switch_from_search_to_processes(guest_host):
    host, runtime, search, reader, processes = guest_host
    runtime.responses = [call(search.tool_type, query="烟台 天气"), call("processes", limit=1)]
    reply = host.handle_turn(guest_turn("private"))
    assert len(search.calls) == 1 and not reader.calls and not processes.calls
    assert reply.agent_status != "completed" and not host.task_coordinator.list()


def test_guest_needs_an_identified_requester_and_an_approved_read_mode(guest_host):
    from dataclasses import replace
    host, *_ = guest_host
    turn = guest_turn("group")
    assert not host._guest_public_query_names(replace(turn, primary_message_id="unknown"))
    host.command_state.set_permission_mode("confirm")
    assert not host._guest_public_query_names(turn)
    host.command_state.set_permission_mode("full")
    host.master_user_ids = frozenset()
    assert not host._guest_public_query_names(turn)


@pytest.mark.parametrize(("mode", "expected", "count"), [
    ("both", "这轮聊天我可以搜索公开资料、匿名读取公开网页，按问题需要继续查询或结束，受本轮时间和资源预算约束。", 2),
    ("search", "这轮聊天我可以搜索公开资料，按问题需要继续查询或结束，受本轮时间和资源预算约束。", 1),
    ("limited", "这轮聊天我可以搜索公开资料、匿名读取公开网页，每轮合计最多调用 1 次。", 2),
    ("denied", "这轮聊天没有开放前台联网查询。", 0),
])
def test_guest_capability_question_uses_only_current_offer(guest_host, mode, expected, count):
    from shinku.qq.query_continuation import ForegroundQueryPolicy
    host, runtime, search, reader, _ = guest_host
    if mode == "search":
        del host.chat_read_capabilities[reader.tool_type]
    if mode == "limited":
        host.foreground_query_policy = ForegroundQueryPolicy(enabled=True, max_tools=1)
    if mode == "denied":
        host.command_state.set_permission_mode("confirm")
    runtime.responses = [{"kind": "final", "text": expected}]
    reply = host.handle_turn(guest_turn("group", "我想问问你联网查询权限开通了吗，每轮的额度是多少？"))
    assert reply.final_text == expected
    assert len(runtime.calls) == 1
    options = runtime.calls[0]
    assert len(options.get("native_tools") or ()) == count
    assert expected in "\n".join(options["system_extra_blocks"])
    assert not search.calls and not reader.calls and not host.task_coordinator.list()


def test_permission_reply_does_not_discharge_requested_lookup(guest_host):
    host, runtime, search, reader, _ = guest_host
    offered = "这轮聊天我可以搜索公开资料、匿名读取公开网页，按问题需要继续查询或结束，受本轮时间和资源预算约束。"
    runtime.responses = [{"kind": "final", "text": offered}, call(search.tool_type, query="烟台天气"),
                         call(reader.tool_type, url=URL), final()]
    reply = host.handle_turn(guest_turn("private", "你能联网吗？能的话帮我查一下烟台的天气。"))
    assert reply.agent_status == "completed" and URL in reply.final_text
    assert len(search.calls) == len(reader.calls) == 1
    assert not host.task_coordinator.list()


@pytest.mark.parametrize("draft", ["这轮可以无限次查询。", "我不清楚这轮能不能查。"])
def test_freeform_capability_draft_is_grounded_without_retry(guest_host, draft):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [{"kind": "final", "text": draft}]
    reply = host.handle_turn(guest_turn("group", "有人让我问问你联网查询权限现在可用吗？"))
    assert reply.final_text == "这轮聊天我可以搜索公开资料、匿名读取公开网页，按问题需要继续查询或结束，受本轮时间和资源预算约束。"
    assert len(runtime.calls) == 1 and not search.calls and not reader.calls


def test_page_claim_cannot_use_capability_exemption(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [{"kind": "final", "text": text} for text in
                         ("这个网页能打开。", "我已经查过了。")]
    reply = host.handle_turn(guest_turn("private", "想问问你联网查询权限现在可用吗？"))
    assert reply.agent_status == "blocked"
    assert len(runtime.calls) == 2 and not search.calls and not reader.calls


def test_capability_reply_rechecks_permission_revision(guest_host, monkeypatch):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [{"kind": "final", "text": "这轮聊天我可以搜索公开资料、匿名读取公开网页，按问题需要继续查询或结束，受本轮时间和资源预算约束。"}]
    original = runtime.call_chat_json

    def revoke(**kwargs):
        result = original(**kwargs)
        host.command_state.set_permission_mode("confirm")
        return result

    monkeypatch.setattr(runtime, "call_chat_json", revoke)
    reply = host.handle_turn(guest_turn("private", "想问问你联网查询权限现在可用吗？"))
    assert reply.agent_status == "blocked" and "权限已经变化" in reply.final_text
    assert len(runtime.calls) == 1 and not search.calls and not reader.calls


def test_guest_greeting_keeps_one_main_call(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [{"kind": "final", "text": "晚上好。"}]
    reply = host.handle_turn(guest_turn("private", "晚上好。"))
    assert reply.final_text == "晚上好。" and len(runtime.calls) == 1
    assert not search.calls and not reader.calls


@pytest.mark.parametrize("next_step", ["read", "malformed", "finish", "third_search", "search_only"])
def test_model_keeps_search_and_read_options_after_two_searches(guest_host, monkeypatch, next_step):
    import json
    from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD

    host, runtime, search, reader, _ = guest_host
    if next_step == "search_only":
        del host.chat_read_capabilities[reader.tool_type]
    original = runtime.call_chat_json
    offers = []

    def respond(**kwargs):
        blocks = "\n".join(kwargs.get("system_extra_blocks", []))
        if "候选相关性复核" in blocks:
            rows = json.loads(kwargs["user_prompt"])["candidates"]
            return {"candidate_reviews": [{"candidate_id": row["id"], "relevance": "irrelevant",
                    "reason": "首批页面偏题", "recommended_read": False} for row in rows]}
        if len(search.calls) == 2 and not reader.calls and "【轻量公开查询】" in blocks:
            offers.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(runtime, "call_chat_json", respond)
    execute = search.execute

    def search_result(**kwargs):
        result = execute(**kwargs)
        url = URL if len(search.calls) == 2 else "https://other.example/unrelated"
        return {**result, "state_updates": {"results": [{"url": url}]}}

    monkeypatch.setattr(search, "execute", search_result)
    runtime.responses = [call(search.tool_type, query="烟台天气"), call(search.tool_type, query="烟台今日气温")]
    if next_step in {"read", "malformed"}:
        if next_step == "malformed":
            runtime.responses.append({NATIVE_TOOL_CALL_FIELD: {"_malformed": True}})
        runtime.responses += [call(reader.tool_type, url=URL), final()]
    elif next_step == "third_search":
        runtime.responses += [call(search.tool_type, query="烟台气温预报"), final("未核实。", "partial")]
    else:
        runtime.responses.append(final("还不能核实。", "partial"))

    reply = host.handle_turn(guest_turn("group"))
    assert len(search.calls) == (3 if next_step == "third_search" else 2) and not host.task_coordinator.list()
    assert offers
    names = [spec["function"]["name"] for spec in offers[0].get("native_tools") or []]
    assert set(names) == ({search.tool_type} if next_step == "search_only" else GUEST_PUBLIC_READS)
    if next_step in {"read", "malformed"}:
        assert len(reader.calls) == 1 and reader.calls[0][0]["url"] == URL
        assert reply.agent_status == "completed" and URL in reply.final_text
    else:
        assert not reader.calls and reply.agent_status != "completed"
    if next_step == "malformed":
        assert len(offers) == 2 and not offers[1]["native_tools"]
        repair_specs = json.loads(offers[1]["system_extra_blocks"][-1].split("完整只读工具规范：")[1])
        assert {spec["function"]["name"] for spec in repair_specs} == GUEST_PUBLIC_READS


def test_guest_can_try_official_page_outside_search_results_and_continue(guest_host):
    host, runtime, search, reader, processes = guest_host
    official = "https://docs.example/synthetic"
    reader.result["state_updates"]["url"] = official
    runtime.responses = [call(search.tool_type, query=q) for q in ("初始问题", "换个词", "换个来源")]
    runtime.responses += [call(reader.tool_type, url=official), call(reader.tool_type, url=official),
                          call(reader.tool_type, url=official, offset=256), final("烟台多云，18°C。来源：" + official)]
    reply = host.handle_turn(guest_turn("group"))
    assert reply.agent_status == "completed" and official in reply.final_text
    assert len(search.calls) == 3 and [args["url"] for args, _ in reader.calls] == [official, official]
    assert not processes.calls and not host.task_coordinator.list()
    assert any("复用本轮相同参数的成功回执" in row["user_prompt"] and row.get("native_tools") for row in runtime.calls)


def test_empty_search_can_be_followed_by_direct_read(guest_host):
    host, runtime, search, reader, _ = guest_host
    search.result["state_updates"]["results"] = []
    runtime.responses = [call(search.tool_type, query="烟台天气"), call(reader.tool_type, url=URL), final()]
    reply = host.handle_turn(guest_turn("group"))
    assert reply.agent_status == "completed" and len(search.calls) == len(reader.calls) == 1
    assert not host.task_coordinator.list()


def test_guest_can_retry_same_page_after_transient_failure(guest_host, monkeypatch):
    host, runtime, _, reader, _ = guest_host
    execute = reader.execute

    def read_page(**kwargs):
        result = execute(**kwargs)
        if len(reader.calls) == 1:
            return {"tool_type": reader.tool_type, "ok": False, "status": "error",
                    "error_code": "source_http_timeout", "state_updates": {"site_access_ok": False}}
        return result

    monkeypatch.setattr(reader, "execute", read_page)
    runtime.responses = [call(reader.tool_type, url=URL), call(reader.tool_type, url=URL), final()]
    reply = host.handle_turn(guest_turn("group"))
    assert reply.agent_status == "completed" and URL in reply.final_text
    assert len(reader.calls) == 2
