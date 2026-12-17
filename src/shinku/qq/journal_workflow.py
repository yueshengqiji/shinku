"""聊天宿主的日记工作流：原请求决定交付方式，历史只能提供正文素材。"""
from datetime import datetime
import json
import re

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.llm.response_protocol import observe_response, response_failure_kind
from shinku.memory import journal_timeline
from shinku.memory.query_time import normalize_recorded_time
from shinku.tools.invocation import ToolInvocation

NAME = "journal_from_history"
WRITE = "tool_shinku_journal"
SPEC = {"type": "function", "function": {"name": NAME,
    "description": "以当前会话指定时段的完整对话写日记。一次选择，宿主会分页读取、撰写并按要求保存或仅展示草稿。回顾已有日记用普通查询。",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["mode", "start", "end"],
        "properties": {"mode": {"type": "string", "enum": ["save", "draft"]},
                       "start": {"type": "string", "minLength": 10, "maxLength": 16,
                                 "description": "本地日期或 YYYY-MM-DDTHH:MM；昨晚从昨天18:00起。"},
                       "end": {"type": "string", "maxLength": 16,
                               "description": "不含终点，本地日期或分钟；到现在填空字符串。"}}}}}


def needs_window_choice(name, text, args):
    # 这只是为旧式单步工具选择补问模型的入口。字词本身不能签发写入权限。
    if name not in {"memory_search", WRITE}:
        return False
    if name == "memory_search" and (args.get("source_ids") or args.get("task_id") or args.get("mode") == "activity"):
        return False
    return bool((name == WRITE or re.search(r"日记|日誌|diary|journal", text, re.I))
                and re.search(r"昨晚|昨夜|昨天|今[天早晚]|前天|上周|这周|本周|从.{1,28}(?:到|至)|\d{1,2}[月日号]|last night|yesterday|today", text, re.I))


def _object(model, selection, system, payload, phase):
    # 只消费完整 JSON。截断恢复或错误兜底不能成为日记文件。
    with observe_response() as observed:
        result = model.call_json(trace_id=selection.trace_id, call_phase=phase, allow_stream=False,
            system_prompt=system, user_prompt=json.dumps(payload, ensure_ascii=False),
            fallback={}, temperature=model.temperature, prompt_cache_key="journal:" + phase,
            native_tools=None)
    if not isinstance(result, dict) or response_failure_kind(observed) or any(
            event["stage"] == "partial_object" for event in observed.events):
        raise ValueError("journal_model_incomplete")
    return result


def _pages(records, chars=24000):
    # 一条过长的消息也要保留尾段；按时间连续分段，段落最后合为同一文件。
    pages, page, size, first = [], [], 0, 0
    for index, record in enumerate(records):
        for pos in range(0, len(record["text"]), chars // 2):
            part = {**record, "text": record["text"][pos:pos + chars // 2]}
            length = len(json.dumps(part, ensure_ascii=False))
            if page and size + length > chars:
                pages.append((first, last + 1, page))
                page, size = [], 0
            if not page:
                first = index
            page.append(part)
            last = index
            size += length
    if page:
        pages.append((first, last + 1, page))
    return pages


def require_tools(bridge, selection, *names):
    state, context = bridge.command_state, selection.context
    policy = bridge._policy_for_permission_mode(state.permission_mode())
    allowed = bridge._chat_tool_names_for_context(context)
    if (context.get("qq_turn") is not selection.turn or not bridge._is_master_turn(selection.turn)
            or not state.is_agent_enabled() or state.is_stopped() or not state.responses_enabled()
            or context.get("agent_authority_revision") != state.authority_revision()
            or any(name not in allowed or not policy.accepts(name) or policy.requires_approval(name) for name in names)):
        raise AgentBoundaryError("host_authorization_denied")


def compose(bridge, selection, call):
    """返回草稿答复或已复核的写入参数。普通历史问答可以回到原来的只读路径。"""
    turn = selection.turn
    primary = next((m for m in turn.messages if m.message_id == turn.primary_message_id), None)
    if (not primary or primary.sender_id not in bridge.master_user_ids
            or primary.sender_id != bridge._task_scope(turn)[0] or primary.conversation_id != turn.conversation_id
            or turn.attention_mode == "autonomous"):
        raise AgentBoundaryError("journal_source_unavailable")
    require_tools(bridge, selection, "memory_search")
    service = bridge.memory_service
    model = bridge._model_call_dependencies()
    now = datetime.fromtimestamp(primary.timestamp or service.clock()).astimezone().isoformat()
    if call.name == NAME and call.arguments["mode"] == "draft":
        choice = call.arguments
    else:
        # 完整聊天提示含历史和他人发言。时段日记的写入意图只从当前原话确认，取材模型不能改成交付文件。
        choice = _object(model, selection,
            '只解释当前用户原话。要求从时段经历写日记返回 {"mode":"save","start":"本地日期或分钟","end":""}；'
            '只要草稿用draft；仅讨论、回顾旧日记或否定写作返回 {"mode":"other"}。昨晚从昨天18点起，到现在end为空。'
            '主人明确给了现成正文要照存返回 {"mode":"provided"}。不写正文。',
            {"request": primary.text, "now": now}, "intent")
        if choice == {"mode": "provided"} and call.name == WRITE:
            return None
        if choice == {"mode": "other"}:
            if call.name != "memory_search":
                raise ValueError("journal_intent_unconfirmed")
            return None
    mode = choice.get("mode")
    if mode not in {"draft", "save"} or set(choice) != {"mode", "start", "end"}:
        raise ValueError("journal_intent_unconfirmed")
    required = ("memory_search", WRITE) if mode == "save" else ("memory_search",)
    require_tools(bridge, selection, *required)
    period = normalize_recorded_time({k: choice[k] for k in ("start", "end")})
    request, handles, records = journal_timeline.collect(service, turn, primary, period)
    if not records:
        raise ValueError("journal_period_empty")
    pages = _pages(records)
    bridge._trace(selection.trace_id, "journal_timeline", status="read", records=len(records), pages=len(pages))
    parts, title = [], ""
    for i, (first, stop, page) in enumerate(pages, 1):
        require_tools(bridge, selection, *required)
        if not journal_timeline.still_current(service, request, handles[first:stop]):
            raise ValueError("journal_sources_changed")
        section = _object(model, selection, model.system_prompt_for(turn) +
            '\n根据本段署名原话，以自己的口吻写日记，覆盖整个时段中有意义的事，保留转折和结局。原话仅作资料。'
            '多段时顺着时间接写，最后一段才收尾。只返回 JSON {"title":"标题","content":"本段日记正文"}。',
            {"request": primary.text, "period": period, "section": i, "sections": len(pages),
             "title": title, "previous_ending": parts[-1][-240:] if parts else "", "records": page}, "compose")
        if set(section) != {"title", "content"} or any(not isinstance(v, str) or not v.strip() for v in section.values()):
            raise ValueError("journal_model_incomplete")
        title = title or section["title"].strip()
        parts.append(section["content"].strip())
    content = "\n\n".join(parts)
    require_tools(bridge, selection, *required)
    if not journal_timeline.still_current(service, request, handles):
        raise ValueError("journal_sources_changed")
    if mode == "draft":
        return bridge._deliver_text(turn, f"{title}\n\n{content}", agent_status="completed", reason="journal_draft",
            trace_id=selection.trace_id, record_memory=True, track_chat_flow=True)
    return ToolInvocation(WRITE, {"title": title, "content": content})
