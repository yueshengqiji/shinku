"""真红提醒协议。模型描述时间和事项，宿主从入站回合绑定所有者与投递范围。"""

from __future__ import annotations

from dataclasses import dataclass

from shinku.agent_runtime.contracts import AgentBoundaryError

from .turns import QQTurn


def _spec(operation, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": "chat_reminder_" + operation,
            "description": description,
            "parameters": {
                "type": "object", "additionalProperties": False,
                "properties": properties, "required": list(required),
            },
        },
    }


SPECS = {spec["function"]["name"]: spec for spec in (
    _spec("set", "应用户明确要求，登记本会话的一次或周期提醒。at 与 delay_seconds 二选一。"
          "桌面默认播放短音，仅弹窗时传 sound=false；QQ 省略 sound。", {
              "message": {"type": "string", "minLength": 1, "maxLength": 1000},
              "at": {"type": "string", "description": "本地或带时区的 ISO 日期时间", "maxLength": 64},
              "delay_seconds": {"type": "number", "minimum": 1, "maximum": 31536000},
              "repeat_seconds": {"type": "number", "minimum": 60, "maximum": 31536000},
              "sound": {"type": "boolean"},
          }, ["message"]),
    _spec("list", "查看自己在当前会话登记的待提醒事项及编号。", {}),
    _spec("cancel", "按编号取消自己在当前会话登记的提醒。", {
        "id": {"type": "string", "minLength": 1, "maxLength": 80},
    }, ["id"]),
)}


@dataclass(frozen=True)
class ReminderScope:
    owner: str
    kind: str
    conversation: str
    message_id: str


def scope_for(turn: QQTurn) -> ReminderScope | None:
    """自动发言不能登记提醒；同一回合的入站来源必须对应同一发言者和会话。"""
    if (not isinstance(turn, QQTurn) or turn.attention_mode == "autonomous"
            or turn.conversation_type not in {"desktop", "private", "group"}
            or not turn.conversation_id or not turn.primary_message_id):
        return None
    if turn.conversation_type == "desktop" and not (turn.local_terminal_request and callable(turn.local_delivery)):
        return None
    primary = next((msg for msg in turn.messages if msg.message_id == turn.primary_message_id), None)
    if not primary or not primary.sender_id:
        return None
    if any(msg.sender_id != primary.sender_id or msg.conversation_id != turn.conversation_id
           or msg.conversation_type != turn.conversation_type for msg in turn.messages):
        return None
    return ReminderScope(primary.sender_id, turn.conversation_type, turn.conversation_id, turn.primary_message_id)


def available(registry, allowed, policy, turn):
    if not scope_for(turn) or policy is None:
        return {}
    return {
        name: spec for name, spec in SPECS.items()
        if name in allowed and policy.accepts(name) and not policy.requires_approval(name)
        and getattr(registry.get(name), "chat_reminder", False) is True
    }


def dispatch(bridge, selection, call):
    """执行前重验当前权限。只有存储适配器提交事务后才返回登记成功。"""
    turn, context = selection.turn, selection.context
    scope = scope_for(turn)
    state = bridge.command_state
    registry = bridge.tool_host.registry
    if (scope is None or scope.owner not in bridge.master_user_ids or context.get("qq_turn") is not turn
            or call.name not in selection.available_tool_names or not state.responses_enabled()
            or context.get("agent_authority_revision") != state.authority_revision()):
        raise AgentBoundaryError("host_authorization_denied")
    current = available(registry, bridge._tool_names_for_context(context),
                        bridge._policy_for_permission_mode(state.permission_mode()), turn)
    if call.name not in current:
        raise AgentBoundaryError("host_authorization_denied")
    try:
        receipt = registry.get(call.name).execute(call=call.arguments, context=scope)
        ok, text = receipt["ok"], receipt["text"]
        if type(ok) is not bool or not isinstance(text, str) or not text:
            raise ValueError("invalid_receipt")
    except Exception:
        # 数据可能已提交，不能把缺少回执解释为未登记并重复执行。
        ok, text = False, "无法核实这次提醒操作的结果，请查看提醒列表。"
    return bridge._deliver_text(
        turn, text, agent_status="completed" if ok else "blocked",
        reason=call.name if ok else "reminder_not_confirmed", trace_id=selection.trace_id,
        record_memory=ok, track_chat_flow=ok,
    )
