"""公开查询的整批准入、逐项执行，以及两条真实失败轨迹的合成回放。"""
import pytest

from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD
from test_qq_guest_public_query import URL, call, guest_host, guest_turn
from test_qq_public_query_fast_track import final


def native_batch(*steps):
    # SDK 把第一项的参数映射到兼容字段，完整工具序列保存在 tool_calls 中。
    rows = [{"name": name, "arguments": args, "id": f"batch-{i}", "source": "native_openai"}
            for i, (name, args) in enumerate(steps)]
    return {NATIVE_TOOL_CALL_FIELD: {"type": rows[0]["name"], **rows[0]["arguments"],
            "tool_calls": rows}, "tool_call": None}


@pytest.mark.parametrize("followup", ["read_search", "read_read"])
def test_failed_index_find_can_continue_with_two_public_reads(guest_host, monkeypatch, followup):
    host, runtime, search, reader, _ = guest_host
    index = "https://weather.example/index"
    read = reader.execute

    def open_page(**kwargs):
        result = read(**kwargs)
        if len(reader.calls) == 1:
            return {"tool_type": reader.tool_type, "ok": False, "status": "error",
                    "error_code": "source_find_text_not_found", "state_updates": {"http_status": 200}}
        return result

    monkeypatch.setattr(reader, "execute", open_page)
    first = call(reader.tool_type, url=index, find_text="城市编号")
    pair = [(reader.tool_type, {"url": URL}), (search.tool_type, {"query": "天气 城市编号"})]
    if followup == "read_read":
        pair = [(reader.tool_type, {"url": index, "find_text": "城市编号", "wait_ms": 2000}),
                (reader.tool_type, {"url": URL, "wait_ms": 2000})]
    runtime.responses = [first, native_batch(*pair), final()]
    answer = host.handle_turn(guest_turn("group"))
    assert answer.agent_status == "completed" and URL in answer.final_text
    events = host.trace_store.snapshot()[0]["stages"]
    assert [(e["tool"], e["status"]) for e in events if e["name"] == "fast_public_query_tool"] == [
        (reader.tool_type, "error"), *((name, "ok") for name, _ in pair)]
    options = [item for item in runtime.calls if "【轻量公开查询】" in str(item.get("system_extra_blocks"))]
    assert len(options) == 2 and options[-1]["user_prompt"].count("status=ok]") == 2
    assert not host.task_coordinator.list()


def test_initial_public_read_batch_uses_same_route(guest_host):
    host, runtime, search, reader, _ = guest_host
    runtime.responses = [native_batch((search.tool_type, {"query": "烟台天气"}),
                                      (reader.tool_type, {"url": URL})), final()]
    answer = host.handle_turn(guest_turn("private"))
    assert answer.agent_status == "completed" and URL in answer.final_text
    assert len(search.calls) == len(reader.calls) == 1


@pytest.mark.parametrize("second", [
    ("processes", {"limit": 1}), ("private_browser_open", {"url": "http://localhost/"}),
    ("agent_task_submit", {"goal": "新任务"}), ("private_browser_open", {"url": URL, "illegal": 1})])
def test_invalid_second_item_keeps_whole_followup_unexecuted(guest_host, second):
    host, runtime, search, reader, processes = guest_host
    runtime.responses = [call(search.tool_type, query="初次搜索"),
                         native_batch((reader.tool_type, {"url": URL}), second)]
    answer = host.handle_turn(guest_turn("group"))
    assert answer.agent_status != "completed" and len(search.calls) == 1
    assert not reader.calls and not processes.calls and not host.task_coordinator.list()


@pytest.mark.parametrize("stop", ["revoked", "tool_budget"])
def test_stop_between_public_reads(guest_host, monkeypatch, stop):
    host, runtime, search, reader, _ = guest_host
    if stop == "tool_budget":
        host.task_budget_limits["max_tools"] = 2
    read = reader.execute

    def open_page(**kwargs):
        result = read(**kwargs)
        if stop == "revoked":
            host.command_state.set_agent_enabled(False)
        return result

    monkeypatch.setattr(reader, "execute", open_page)
    runtime.responses = [call(search.tool_type, query="初次搜索"),
                         native_batch((reader.tool_type, {"url": URL}), (search.tool_type, {"query": "另一个问题"}))]
    answer = host.handle_turn(guest_turn("group"))
    assert len(reader.calls) == len(search.calls) == 1 and answer.agent_status != "completed"
    assert not host.task_coordinator.list()


def test_wide_public_batch_returns_every_receipt(guest_host):
    host, runtime, search, reader, _ = guest_host
    # 超过旧的单批宽度及最近四条回执窗口，仍可逐个读取并拿到全部结果。
    pages = [(reader.tool_type, {"url": URL, "offset": i * 256}) for i in range(5)]
    runtime.responses = [call(search.tool_type, query="初次搜索"), native_batch(*pages), final()]
    answer = host.handle_turn(guest_turn("group"))
    assert answer.agent_status == "completed"
    assert [args["offset"] for args, _ in reader.calls] == [args["offset"] for _, args in pages]
    options = [item for item in runtime.calls if "【轻量公开查询】" in str(item.get("system_extra_blocks"))]
    assert options[-1]["user_prompt"].count("[外部资料 tool=private_browser_open status=ok]") == len(pages)


@pytest.mark.parametrize("malformed", ["missing_name", "conflicting_envelope", "duplicate_id"])
def test_batch_is_never_partially_parsed(guest_host, malformed):
    host, runtime, search, reader, _ = guest_host
    steps = native_batch((reader.tool_type, {"url": URL}), (search.tool_type, {"query": "更多资料"}))
    rows = steps[NATIVE_TOOL_CALL_FIELD]["tool_calls"]
    if malformed == "missing_name":
        del rows[1]["name"]
    elif malformed == "conflicting_envelope":
        steps["tool_call"] = {"name": reader.tool_type, "arguments": {"url": URL}}
    else:
        rows[1]["id"] = rows[0]["id"]
    runtime.responses = [call(search.tool_type, query="初次搜索"), steps]
    answer = host.handle_turn(guest_turn("group"))
    assert answer.agent_status != "completed" and len(search.calls) == 1 and not reader.calls
