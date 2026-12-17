"""ShinkuJournalTool 单元测试：覆盖参数校验、Front Matter 生成、文件写入与路径安全。"""

from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from shinku.qq.commands import QQCommandState
from shinku.tools.execution import ExecutionPolicy

from shinku.tools.shinku_journal import ShinkuJournalTool, _format_front_matter, _safe_slug


def test_tool_metadata_and_protocol():
    tool = ShinkuJournalTool()
    assert tool.tool_type == "tool_shinku_journal"
    assert tool.agent_permission_class == "write"
    assert tool.agent_progress_class == "change"
    meta = tool.tool_metadata()
    assert "日记" in meta.description
    assert "title" in meta.input_schema["properties"]
    assert "content" in meta.input_schema["properties"]
    assert "title" in meta.input_schema["required"]
    assert "content" in meta.input_schema["required"]
    instruction = tool.build_prompt_instruction()
    assert "Hugo" in instruction


def test_safe_slug():
    assert _safe_slug("hello world", "fallback") == "hello-world"
    assert _safe_slug("今天天气真好", "fallback") == "fallback"
    assert _safe_slug("Shinku 2026! @tea", "fallback") == "Shinku-2026-tea"
    assert _safe_slug("---", "fallback") == "fallback"
    assert len(_safe_slug("a" * 200, "fallback")) <= 80


def test_format_front_matter():
    tz = timezone(timedelta(hours=8))
    dt_str = datetime(2026, 11, 17, 10, 0, 0, tzinfo=tz).isoformat()
    fm = _format_front_matter("真红的下午茶", dt_str, ["日常", "红茶"])
    expected = (
        '---\n'
        'title: "真红的下午茶"\n'
        f'date: {dt_str}\n'
        'draft: false\n'
        'tags: ["日常", "红茶"]\n'
        '---'
    )
    assert fm == expected

    fm_no_tags = _format_front_matter("纯标题", dt_str, [])
    assert "tags:" not in fm_no_tags


def test_normalize_call_valid():
    tool = ShinkuJournalTool()
    call = {
        "title": "测试日记",
        "content": "# 今天的事情\n泡了一壶大吉岭红茶。",
        "date": "2026-11-17T12:00:00+08:00",
        "tags": ["红茶", "日常"],
    }
    normalized = tool.normalize_call(call)
    assert normalized is not None
    assert normalized["title"] == "测试日记"
    assert "大吉岭" in normalized["content"]
    assert normalized["date"] == "2026-11-17T12:00:00+08:00"
    assert normalized["tags"] == ["红茶", "日常"]


def test_normalize_call_invalid():
    tool = ShinkuJournalTool()

    # 缺少 content
    assert tool.normalize_call({"title": "只给标题"}) is None
    # 缺少 title
    assert tool.normalize_call({"content": "只给正文"}) is None
    # 空白 title
    assert tool.normalize_call({"title": "   ", "content": "正文"}) is None
    # 包含控制字符的 title
    assert tool.normalize_call({"title": "标题\n换行", "content": "正文"}) is None
    # 非法日期格式
    assert tool.normalize_call({"title": "日记", "content": "正文", "date": "not-a-date"}) is None
    # tags 格式错误（不是列表）
    assert tool.normalize_call({"title": "日记", "content": "正文", "tags": "invalid"}) is None
    # 存在未知字段
    assert tool.normalize_call({"title": "日记", "content": "正文", "extra_attack": "bad"}) is None


def test_execute_writes_markdown(tmp_path: Path):
    tool = ShinkuJournalTool(journal_dir=str(tmp_path))
    call = {
        "title": "下午茶时光",
        "content": "今天和主人一起喝了红茶，非常愉快。",
        "tags": ["下午茶", "日常"],
    }
    result = tool.execute(call=call, context=None)
    assert result["tool_type"] == "tool_shinku_journal"
    data = result["state_updates"]
    assert data["ok"] is True
    assert "下午茶时光" in data["title"]
    created_file = Path(data["path"])
    assert created_file.exists()
    assert created_file.parent == tmp_path

    file_text = created_file.read_text(encoding="utf-8")
    assert 'title: "下午茶时光"' in file_text
    assert "今天和主人一起喝了红茶" in file_text
    assert 'tags: ["下午茶", "日常"]' in file_text


def test_execute_collision_increments_counter(tmp_path: Path):
    tool = ShinkuJournalTool(journal_dir=str(tmp_path))
    call = {
        "title": "同一篇日记",
        "content": "第一次写。",
        "date": "2026-11-17T12:00:00+08:00",
    }
    res1 = tool.execute(call=call, context=None)
    assert res1["state_updates"]["ok"] is True
    path1 = Path(res1["state_updates"]["path"])

    # 再次以相同标题和时间写入，文件名应加上递增编号，不覆盖原文件
    res2 = tool.execute(call=call, context=None)
    assert res2["state_updates"]["ok"] is True
    path2 = Path(res2["state_updates"]["path"])

    assert path1 != path2
    assert path1.exists()
    assert path2.exists()
    assert "-1.md" in path2.name


def test_assembly_registers_journal_tool(tmp_path: Path):
    from types import SimpleNamespace
    from shinku.qq.assembly import assemble_qq_agent, QQAgentConfig

    persona = tmp_path / "persona.md"
    persona.write_text("Fixture persona.", encoding="utf-8")
    config = QQAgentConfig(
        enabled=True,
        send_enabled=False,
        memory_enabled=False,
        persona_file=str(persona),
        chat_api_key="fixture-key",
        chat_base_url="https://example.invalid/v1",
        chat_model_name="fixture",
        agent_state_store_path=str(tmp_path / "tasks.sqlite"),
        trace_store_path=str(tmp_path / "trace.json"),
        conversation_state_store_path=str(tmp_path / "conversation.sqlite"),
    )
    assembly = assemble_qq_agent(
        config,
        runtime=SimpleNamespace(call_chat_json=lambda **kw: {"speech": "fixture"}),
    )
    bridge = assembly.bridge
    registry = bridge.tool_host.registry
    assert registry.get("tool_shinku_journal") is not None
    assert "tool_shinku_journal" in bridge._configured_tools_for_mode()


def test_offered_tools_follow_permissions_and_general_action_policy():
    from types import SimpleNamespace
    from shinku.qq.task_interaction import _offer
    from shinku.qq.turns import QQTurn
    from shinku.qq.interaction_tools import ChatReadCapability

    mock_cap = ChatReadCapability(
        name="memory_search",
        description="test memory read",
        parameters={
            "type": "object",
            "properties": {"q": {"type": "string", "maxLength": 100}},
            "additionalProperties": False,
            "required": [],
        },
        route="perception",
    )
    deps = SimpleNamespace(
        tool_names=lambda ctx: {"memory_search"},
        command_state=SimpleNamespace(is_agent_enabled=lambda: True),
        no_tools_for_non_master="none",
        tool_host=SimpleNamespace(
            registry=SimpleNamespace(
                view=lambda: {
                    "memory_search": SimpleNamespace(
                        tool_type="memory_search",
                        agent_permission_class="read",
                        agent_progress_class="observe",
                        capability=mock_cap,
                    )
                }
            )
        ),
        read_capabilities={"memory_search": mock_cap},
        read_policy=lambda: SimpleNamespace(
            accepts=lambda n: True, requires_approval=lambda n: False
        ),
        model=SimpleNamespace(
            primary_request=lambda turn: getattr(turn, "combined_text", "")
        ),
    )

    def make_turn(text: str) -> QQTurn:
        return QQTurn(
            conversation_id="c1",
            conversation_type="private",
            primary_message_id="m1",
            message_ids=("m1",),
            combined_text=text,
            messages=(),
        )

    # 向同一主人展示相同工具。是否写入由模型决定，提问和否定都能保留记忆读取。
    registry = deps.tool_host.registry.view()
    registry["tool_shinku_journal"] = ShinkuJournalTool()
    deps.tool_host.registry.view = lambda: registry
    deps.tool_names = lambda ctx: set(registry)
    for phrase in ("真红，写一篇日记吧", "上次那篇日记讲了什么？", "今天别写日记", "journal",
                   "把刚才聊的那件事收进今天那一篇吧"):
        ctx = {"qq_turn": make_turn(phrase), "audience_context": {"is_master": True}}
        names = {spec["function"]["name"] for spec in _offer(deps, ctx)}
        assert {"memory_search", "tool_shinku_journal", "agent_task_submit"} <= names
        ctx["audience_context"]["is_master"] = False
        assert "tool_shinku_journal" not in {spec["function"]["name"] for spec in _offer(deps, ctx)}

    # 通用显式修改仍使用已有动作准入。
    action_turn = make_turn("帮我修改配置文件")
    tools_action = _offer(deps, {"qq_turn": action_turn, "audience_context":{"is_master":True}})
    action_names = {t["function"]["name"] for t in tools_action}
    assert "memory_search" not in action_names
    assert "agent_task_submit" in action_names

    # 2. Non-action turn (普通寒暄) -> specs 正常包含 memory_search
    inquiry_turn = make_turn("今天过得怎么样？")
    tools_inquiry = _offer(deps, {"qq_turn": inquiry_turn, "audience_context":{"is_master":True}})
    inquiry_names = {t["function"]["name"] for t in tools_inquiry}
    assert "memory_search" in inquiry_names
    assert "agent_task_submit" in inquiry_names


def test_validate_interaction_response_admits_shinku_journal():
    from shinku.qq.interaction_tools import validate_interaction_response

    response = {
        "kind": "tool",
        "tool_call": {
            "name": "tool_shinku_journal",
            "arguments": {
                "title": "今日红茶心得",
                "content": "今天的大吉岭红茶口感非常醇厚。",
                "tags": ["红茶", "日常"],
            },
        },
    }
    decision = validate_interaction_response(response, {}, {})
    assert decision.kind == "tool"
    call = decision.invocations[0]
    assert call.name == "tool_shinku_journal"
    assert call.arguments["title"] == "今日红茶心得"


def test_dispatch_task_interface_executes_shinku_journal(tmp_path):
    from types import SimpleNamespace
    from shinku.qq.task_interaction import dispatch_task_interface
    from shinku.qq.turns import QQTurn
    from shinku.tools.shinku_journal import ShinkuJournalTool
    from shinku.agent.loop import AgentDecision
    from shinku.tools.invocation import ToolInvocation

    journal_tool = ShinkuJournalTool(journal_dir=str(tmp_path))
    turn = QQTurn(
        conversation_id="c1",
        conversation_type="private",
        primary_message_id="m100",
        message_ids=("m100",),
        combined_text="写篇日记",
        messages=(),
    )

    delivered = []
    traces = []
    mock_bridge = SimpleNamespace(
        _trace=lambda *args, **kwargs: traces.append((args, kwargs)),
        _deliver_text=lambda turn, text, **kwargs: SimpleNamespace(
            text=text, kwargs=kwargs, status=kwargs.get("agent_status")
        ),
        _is_master_turn=lambda t: True,
        _policy_for_permission_mode=lambda mode: ExecutionPolicy(approval_required_by_risk=frozenset()),
        _chat_tool_names_for_context=lambda ctx: {"tool_shinku_journal"},
        command_state=QQCommandState(permission_mode="full"),
        tool_host=SimpleNamespace(
            registry=SimpleNamespace(
                get=lambda name: journal_tool if name == "tool_shinku_journal" else None
            )
        ),
        chat_read_capabilities={},
        system_prompt="真红人设",
        runtime=SimpleNamespace(
            call_chat_json=lambda **kwargs: {"kind": "final", "text": "我已经把日记好生收在博客里了。"}
        ),
    )

    decision = AgentDecision(
        kind="tool",
        invocations=(
            ToolInvocation(
                name="tool_shinku_journal",
                arguments={"title": "测试日记", "content": "日记正文测试内容"},
            ),
        ),
    )

    selection = SimpleNamespace(
        decision=decision,
        context={"qq_turn": turn, "audience_context": {"is_master": True}},
        turn=turn,
        trace_id="trace_test_01",
        initial_transcript=[],
    )

    selection.context["agent_authority_revision"] = mock_bridge.command_state.authority_revision()
    selection.available_tool_names = {"tool_shinku_journal"}
    reply = dispatch_task_interface(mock_bridge, selection)
    assert reply.status == "completed"
    assert "日记" in reply.text

    # 验证本地文件确实写入
    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1
    content = files[0].read_text(encoding="utf-8")
    assert "title: \"测试日记\"" in content
    assert "日记正文测试内容" in content


@pytest.mark.parametrize(("request_text", "write"), [
    ("把刚才聊的那件事收进今天那一篇吧", True),
    ("今天别写日记", False),
    ("你喜欢写日记吗？", False),
])
def test_run_task_chat_decision_accepts_shinku_journal(tmp_path, request_text, write):
    """验证 run_task_chat_decision 放行 tool_shinku_journal，不抛出 chat_read_route_rejected。"""
    from types import SimpleNamespace
    from shinku.qq.task_interaction import run_task_chat_decision
    from shinku.qq.turns import QQTurn
    from shinku.tools.shinku_journal import ShinkuJournalTool
    from shinku.agent.loop import AgentDecision
    from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD

    journal_tool = ShinkuJournalTool(journal_dir=str(tmp_path))
    turn = QQTurn(
        conversation_id="c1",
        conversation_type="private",
        primary_message_id="m100",
        message_ids=("m100",),
        combined_text=request_text,
        messages=(),
    )

    traces = []
    fake_effects = SimpleNamespace(
        trace=lambda *args, **kwargs: traces.append((args, kwargs)),
    )
    fake_model = SimpleNamespace(
        effects=fake_effects,
        system_prompt_for=lambda t: "真红人设",
        build_prompt=lambda *args, **kwargs: SimpleNamespace(user_prompt="用户提示词", system_extra_blocks=[]),
        user_images=lambda ctx: None,
        temperature=0.7,
        prompt_cache_key=None,
        history_turns=5,
        call_json=lambda **kwargs: {
            "kind": "tool",
            NATIVE_TOOL_CALL_FIELD: {
                "tool_calls": [
                    {
                        "name": "tool_shinku_journal",
                        "arguments": {
                            "title": "2026年11月17日",
                            "content": "今天又是平静的一天。",
                        },
                    }
                ]
            },
        },
    )

    if not write:
        fake_model.call_json = lambda **kwargs: {"kind": "final", "text": "好，我们聊聊。"}

    deps = SimpleNamespace(
        model=fake_model, public_query_limit=3,
        read_capabilities={},
        tool_names=lambda ctx: ["tool_shinku_journal"],
        no_tools_for_non_master="NO_TOOLS",
        read_policy=lambda: ExecutionPolicy(approval_required_by_risk=frozenset()),
        tool_host=SimpleNamespace(
            registry=SimpleNamespace(
                get=lambda name: journal_tool if name == "tool_shinku_journal" else None,
                names=lambda: ["tool_shinku_journal"],
                view=lambda: {"tool_shinku_journal": journal_tool},
            )
        ),
        is_master_turn=lambda t: True,
        is_public_query=lambda *args, **kwargs: False,
        is_bounded_observation=lambda *args, **kwargs: False,  # 故意设为 False，证明不会走到这里被拦截！
        can_silence=lambda t: False,
        command_state=QQCommandState(permission_mode="full"),
    )

    context = {
        "qq_turn": turn,
        "audience_context": {"is_master": True},
    }

    decision, available = run_task_chat_decision(
        task_id="task_test_01",
        context=context,
        initial_transcript=[],
        trace_id="trace_test_journal_route",
        deps=deps,
    )

    if not write:
        assert "tool_shinku_journal" in available
        assert decision.kind == "final"
        assert not list(tmp_path.glob("*.md"))
        return
    assert decision.kind == "tool"
    calls = decision.invocations or ((decision.invocation,) if decision.invocation else ())
    assert len(calls) == 1
    assert calls[0].name == "tool_shinku_journal"
    assert calls[0].arguments["title"] == "2026年11月17日"
    assert "tool_shinku_journal" in available
    # 验证没有触发 chat_read_route_rejected 的 trace
    rejections = [kw for args, kw in traces if kw.get("reason") == "chat_read_route_rejected"]
    assert len(rejections) == 0

    # 验证 downstream dispatch_task_interface 能够顺利处理并落盘日记
    from shinku.qq.task_interaction import dispatch_task_interface
    mock_bridge = SimpleNamespace(
        _trace=lambda *args, **kwargs: traces.append((args, kwargs)),
        _deliver_text=lambda turn, text, **kwargs: SimpleNamespace(
            text=text, kwargs=kwargs, status=kwargs.get("agent_status")
        ),
        _is_master_turn=lambda t: True,
        _policy_for_permission_mode=lambda mode: ExecutionPolicy(approval_required_by_risk=frozenset()),
        _chat_tool_names_for_context=lambda ctx: {"tool_shinku_journal"},
        command_state=deps.command_state,
        tool_host=deps.tool_host,
        chat_read_capabilities={},
    )
    selection = SimpleNamespace(
        decision=decision,
        context=context,
        turn=turn,
        trace_id="trace_test_journal_route",
        initial_transcript=[],
    )
    selection.context["agent_authority_revision"] = mock_bridge.command_state.authority_revision()
    selection.available_tool_names = {"tool_shinku_journal"}
    reply = dispatch_task_interface(mock_bridge, selection)
    assert reply.status == "completed"
    assert "日记" in reply.text

    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1
    content = files[0].read_text(encoding="utf-8")
    assert "2026年11月17日" in content
    assert "今天又是平静的一天。" in content
