"""私用桌面宠物专属 API 路由。

负责为独立桌宠提供：
1. 状态与角色信息查询（/api/pet/status，包含 Live2D 模型识别）
2. Live2D 资产安全托管（/api/pet/live2d/{asset_path}）
3. 本机桌面会话交互（/api/pet/chat），直接复用后端的 AgentLoop、工具集与长期记忆，
   并为桌宠返回 Live2D 表情（expression）与动作（motion）指令。
"""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
import logging
import re
import hashlib
import sqlite3
import unicodedata
from pathlib import Path
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.background import BackgroundTask

from ..qq.message import IncomingMessage, MessageSegment
from ..character import SHINKU_CHARACTER
from ..expression_state import (
    CharacterExpressionStateMachine,
    ExpressionPresentation,
    resolve_legacy_live2d_state,
)
from ..qq.turns import QQTurn

logger = logging.getLogger(__name__)

__all__ = ["build_pet_router"]

# 定位工程根目录与私用资源目录
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PRIVATE_ROOT = _PROJECT_ROOT / "private"
_CHARACTER_JSON_PATH = _PRIVATE_ROOT / "profile" / "shinku" / "character.json"
_LIVE2D_DIR = _PRIVATE_ROOT / "assets" / "live2d" / "shinku"


class _DesktopChatResponse(JSONResponse):
    """成功写出后执行送达回调；异常立即终结本轮，避免留下运行中的假状态。"""
    def __init__(self, *args, delivery, **kwargs):
        super().__init__(*args, **kwargs)
        self.delivery = delivery

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        except BaseException:
            self.delivery.fail()
            raise


def _guard(request: Request) -> JSONResponse | None:
    client = getattr(request, "client", None)
    host = str(getattr(client, "host", "") or "").strip().lower()
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        return JSONResponse({"ok": False, "reason": "local_request_required"}, status_code=403)
    return None


def _desktop_conversation(owner: str, locator: str) -> str:
    return "desktop:" + hashlib.sha256((owner + "\0" + locator).encode("utf-8")).hexdigest()[:32]


def _terminal_only(request):
    return (request.url.hostname in {"127.0.0.1", "::1", "localhost"}
            and "origin" not in request.headers and "sec-fetch-site" not in request.headers)


def _message_id(conversation, request_id):
    return "desktop_" + hashlib.sha256((conversation + "\0" + request_id).encode()).hexdigest()


def _claim_terminal(data_root, message_id):
    """以主键原子占位，即使重复 POST 或服务重启也不重复驱动模型。不保存消息或附件。"""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "terminal_requests.sqlite3", timeout=3)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS requests (message TEXT PRIMARY KEY) WITHOUT ROWID")
        return db.execute("INSERT OR IGNORE INTO requests VALUES (?)", (message_id,)).rowcount == 1


async def _terminal_body(request):
    from ..desktop_attachments import MAX_BODY
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BODY:
            raise ValueError("消息和附件超出总大小限制")
        raw.extend(chunk)
    return json.loads(raw)


def _load_character_data() -> dict[str, Any]:
    if _CHARACTER_JSON_PATH.is_file():
        try:
            return json.loads(_CHARACTER_JSON_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load character.json: %s", exc)
    return {
        "identity": {
            "name": "真红",
            "relationship": "你叫真红，全名二阶堂真红，生活在风之滨。主人是你的伴侣。",
        },
        "dialogue": {
            "input_placeholder": "和真红说点什么……",
            "local_click_lines": [
                {"emotion": "normal", "text": "嗯？怎么了。"},
                {"emotion": "normal", "text": "别戳了，我在看书呢。"},
                {"emotion": "happy", "text": "风之滨今天天气还不错。"},
                {"emotion": "thinking", "text": "……嗯？有什么事要跟我说吗？"},
            ],
        },
        "layout": {
            "outfits": {
                "default": {
                    "window": {"width": 340, "height": 560},
                    "bubble": {"anchor_x": 0.5, "anchor_y": 0.12, "max_width": 300},
                }
            }
        },
    }


def _detect_live2d_model() -> dict[str, Any]:
    """检测本地是否有可用的 Live2D 模型文件。"""
    if not _LIVE2D_DIR.is_dir():
        return {"loaded": False, "version": None, "model_url": None, "filename": None}

    # 优先检测 Cubism 4/5 (.model3.json)
    for model_file in _LIVE2D_DIR.rglob("*.model3.json"):
        rel_path = model_file.relative_to(_LIVE2D_DIR).as_posix()
        return {
            "loaded": True,
            "version": "cubism4",
            "model_url": f"/api/pet/live2d/{rel_path}",
            "filename": model_file.name,
        }

    # 其次检测 Cubism 2 (.model.json)
    for model_file in _LIVE2D_DIR.rglob("*.model.json"):
        rel_path = model_file.relative_to(_LIVE2D_DIR).as_posix()
        return {
            "loaded": True,
            "version": "cubism2",
            "model_url": f"/api/pet/live2d/{rel_path}",
            "filename": model_file.name,
        }

    return {"loaded": False, "version": None, "model_url": None, "filename": None}


def _resolve_live2d_state(text: str) -> dict[str, str]:
    """兼容旧调用方的无状态关键词表情推断入口；在线路由改由三层表情状态机驱动。"""
    return resolve_legacy_live2d_state(text)


def build_pet_router(
    settings: Any = None,
    *,
    assembly: Any = None,
    expression_state: CharacterExpressionStateMachine | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/pet")
    # 宿主侧按会话持有的连续情绪状态机：隔离在当前路由实例内，避免跨测试或跨实例串态。
    expression_machine = expression_state or CharacterExpressionStateMachine()
    router.expression_state = expression_machine  # type: ignore[attr-defined]
    initial_bridge = getattr(assembly, "bridge", None)
    character = getattr(initial_bridge, "character", SHINKU_CHARACTER)
    terminal_image_store = None
    memory = getattr(initial_bridge, "memory_service", None)
    if (character.character_id == SHINKU_CHARACTER.character_id and settings is not None
            and callable(getattr(getattr(memory, "store", None), "on_forget", None))):
        from ..terminal_images import TerminalImageStore
        # 先绑定遗忘通知；刚重启还没收到第一条终端消息时也能删除旧附件。
        terminal_image_store = TerminalImageStore(settings.data_root, memory)
    # 桌面聊天仍复用本实例桥接；没有配置角色资产时不读默认真红的私用文件。
    explicit = not character.legacy_audience
    workbench_enabled = (character.character_id == SHINKU_CHARACTER.character_id
                         and getattr(getattr(assembly, "bridge", None), "tool_decision_mode", "") == "task")

    @router.options("/{rest_of_path:path}")
    def options_handler(rest_of_path: str) -> Response:
        return Response(
            status_code=200,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            },
        )

    @router.get("/status")
    def pet_status(request: Request) -> JSONResponse:
        denied = _guard(request)
        if denied is not None:
            return denied

        char_data = ({"identity": {"name": character.name}, "dialogue": {
            "input_placeholder": f"和{character.name}说点什么……", "local_click_lines": []}}
            if explicit else _load_character_data())
        bridge = getattr(assembly, "bridge", None)
        model_info = {"loaded": False, "version": None, "model_url": None, "filename": None} if explicit else _detect_live2d_model()

        layout_outfit = char_data.get("layout", {}).get("outfits", {}).get("default", {})
        window_cfg = layout_outfit.get("window", {"width": 340, "height": 560})
        bubble_cfg = layout_outfit.get("bubble", {"anchor_x": 0.5, "anchor_y": 0.12, "max_width": 300})

        dialogue = char_data.get("dialogue", {})
        local_lines = dialogue.get("local_click_lines", [
            {"emotion": "normal", "text": "嗯？怎么了。"},
            {"emotion": "normal", "text": "别戳了，我在看书呢。"},
            {"emotion": "happy", "text": "风之滨今天天气还不错。"},
            {"emotion": "thinking", "text": "……嗯？有什么事要跟我说吗？"},
        ])

        return JSONResponse(
            {
                "ok": True,
                "status": "online",
                "agent_ready": bridge is not None,
                "terminal_turn_protocol": 1,
                "terminal_workbench_protocol": int(workbench_enabled),
                "character": {
                    "name": char_data.get("identity", {}).get("name", "真红"),
                    "relationship": char_data.get("identity", {}).get("relationship", ""),
                    "dialogue": {
                        "input_placeholder": dialogue.get("input_placeholder", "和真红说点什么……"),
                        "local_click_lines": local_lines,
                    },
                    "window": window_cfg,
                    "bubble": bubble_cfg,
                    "live2d": model_info,
                },
            },
            headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
        )

    @router.get("/live2d/{asset_path:path}")
    def get_live2d_asset(asset_path: str, request: Request) -> Response:
        denied = _guard(request)
        if denied is not None:
            return denied

        if explicit:
            return JSONResponse({"ok": False, "reason": "instance_pet_not_configured"}, status_code=404)
        clean_path = asset_path.strip().lstrip("/\\")
        target_file = (_LIVE2D_DIR / clean_path).resolve()

        try:
            target_file.relative_to(_LIVE2D_DIR.resolve())
        except ValueError:
            return JSONResponse({"ok": False, "reason": "access_denied"}, status_code=403)

        if not target_file.is_file():
            return JSONResponse({"ok": False, "reason": "asset_not_found"}, status_code=404)

        return FileResponse(
            target_file,
            headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "public, max-age=3600"},
        )

    @router.get("/workbench-scope")
    def terminal_scope(request: Request, session: str):
        owners = tuple(getattr(getattr(assembly, "bridge", None), "master_user_ids", ()))
        if (not workbench_enabled or _guard(request) is not None or not _terminal_only(request)
                or len(owners) != 1 or not 0 < len(session) <= 128):
            return JSONResponse({"ok": False}, status_code=403)
        return JSONResponse({"ok": True, "scope": _desktop_conversation(owners[0], "terminal:" + session)},
                            headers={"Cache-Control": "no-store"})

    @router.get("/history")
    def terminal_history(request: Request, session: str, before: int | None = None) -> JSONResponse:
        from ..memory.terminal_history import history_page
        headers = {"Cache-Control": "no-store"}
        denied = _guard(request)
        if denied is not None:
            return denied
        # 只接受本机终端请求；不允许网页来源或非本机 Host 读取私聊原文。
        if not _terminal_only(request):
            return JSONResponse({"ok": False, "reason": "terminal_only"}, status_code=403, headers=headers)
        if (not session.strip() or len(session) > 128 or any(unicodedata.category(c) == "Cc" for c in session)
                or before is not None and not 0 < before < 2**63):
            return JSONResponse({"ok": False, "reason": "invalid_history_page"}, status_code=400, headers=headers)
        bridge = getattr(assembly, "bridge", None)
        owners = tuple(getattr(bridge, "master_user_ids", ()))
        memory = getattr(bridge, "memory_service", None)
        if len(owners) != 1 or memory is None:
            return JSONResponse({"ok": False, "reason": "history_unavailable"}, status_code=503, headers=headers)
        owner = owners[0]
        try:
            page = history_page(memory, _desktop_conversation(owner, "terminal:" + session.strip()), owner, before)
        except (sqlite3.Error, ValueError, OSError):
            return JSONResponse({"ok": False, "reason": "history_unavailable"}, status_code=503, headers=headers)
        return JSONResponse({"ok": True, **page}, headers=headers)

    @router.get("/turn/{request_id}/progress")
    def terminal_progress(request: Request, request_id: str, session: str) -> JSONResponse:
        headers = {"Cache-Control": "no-store"}
        if _guard(request) is not None or not _terminal_only(request):
            return JSONResponse({"ok": False}, status_code=403, headers=headers)
        bridge = getattr(assembly, "bridge", None)
        owners = tuple(getattr(bridge, "master_user_ids", ()))
        if len(owners) != 1 or not re.fullmatch("[0-9a-f]{32}", request_id) or not 0 < len(session) <= 128:
            return JSONResponse({"ok": False}, status_code=400, headers=headers)
        scope = _desktop_conversation(owners[0], "terminal:" + session)
        label = bridge.trace_store.desktop_progress(scope, _message_id(scope, request_id))
        return JSONResponse({"ok": True, "label": label}, headers=headers)

    @router.post("/turn")
    @router.post("/chat")
    async def pet_chat(request: Request) -> JSONResponse:
        denied = _guard(request)
        if denied is not None:
            return denied

        terminal = request.url.path.endswith("/turn")
        if terminal and not _terminal_only(request):
            return JSONResponse({"ok": False, "reason": "terminal_only"}, status_code=403)
        try:
            body = await _terminal_body(request) if terminal else await request.json()
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return JSONResponse({"ok": False, "reason": "invalid_json_body"}, status_code=400)

        text = str(body.get("text", "")).strip()
        conversation_id = str(body.get("conversation_id", "desktop_pet")).strip() or "desktop_pet"

        branch_catalogue = None
        attachments = ()
        if terminal:
            from ..desktop_attachments import decode_attachments
            request_id = request.headers.get("X-Shinku-Turn", "")
            session = conversation_id.removeprefix("terminal:")
            if (not re.fullmatch("[0-9a-f]{32}", request_id) or session == conversation_id
                    or not 1 <= len(session) <= 128 or any(unicodedata.category(c) == "Cc" for c in session)
                    or not isinstance(body.get("text", ""), str) or len(text) > 12000):
                return JSONResponse({"ok": False, "reason": "invalid_terminal_turn"}, status_code=400)
            if workbench_enabled and "workbench" in body and not body.get("attachments"):
                from ..terminal_branch_protocol import catalogue
                try:
                    branch_catalogue = tuple(catalogue(body["workbench"]))
                except ValueError:
                    return JSONResponse({"ok": False, "reason": "invalid_branch_catalogue"}, status_code=400)
            try:
                attachments = await asyncio.to_thread(decode_attachments, body.get("attachments", []))
            except ValueError as exc:
                return JSONResponse({"ok": False, "reason": "invalid_attachment", "detail": str(exc)}, status_code=400)
            if attachments and not text:
                text = "请看看附件：" + "、".join(item.name for item in attachments)
        if not text:
            return JSONResponse({"ok": False, "reason": "empty_text"}, status_code=400)

        bridge = getattr(assembly, "bridge", None)
        if bridge is None:
            not_ready_presentation = ExpressionPresentation(
                mood="flat",
                expression="blank",
                intensity=0.25,
                motion="Idle",
                ttl_ms=0,
                source="host_event",
                valence=-0.08,
                arousal=0.12,
            )
            return JSONResponse(
                {
                    "ok": False,
                    "reason": "agent_not_ready",
                    "reply": "……我现在还没完全连上，稍等我一下哦。",
                    "expression": "blank",
                    "motion": "Idle",
                    "emotion": "normal",
                    "presentation": not_ready_presentation.as_dict(),
                },
                headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
            )

        owners = tuple(getattr(bridge, "master_user_ids", ()))
        if len(owners) != 1:
            return JSONResponse({"ok": False, "reason": "desktop_owner_identity_ambiguous"}, status_code=409)
        master_id = owners[0]
        # 客户端只能选择桌面会话定位符，不能命名 QQ 私聊、群聊或其他主人的范围。
        conversation_id = _desktop_conversation(master_id, conversation_id)
        bot_ids = tuple(getattr(bridge, "bot_ids", ()))
        self_id = bot_ids[0] if len(bot_ids) == 1 else "shinku:desktop"
        from ..qq.local_delivery import DesktopReplyDelivery
        local_delivery = DesktopReplyDelivery(bridge, requester=master_id)

        if branch_catalogue is not None and body.get("workbench_scope") != conversation_id:
            return JSONResponse({"ok": False, "reason": "terminal_scope_changed"}, status_code=409)
        turn_id = _message_id(conversation_id, request_id) if terminal else "desktop_" + uuid.uuid4().hex
        if terminal:
            try:
                claimed = await asyncio.to_thread(_claim_terminal, settings.data_root, turn_id)
            except (OSError, sqlite3.Error):
                return JSONResponse({"ok": False, "reason": "terminal_store_unavailable"}, status_code=503)
            if not claimed:
                return JSONResponse({"ok": False, "reason": "terminal_duplicate"}, status_code=409)
        from ..qq.napcat import NapCatVisualInput
        history = None
        if terminal and terminal_image_store is not None and terminal_image_store.memory is getattr(bridge, "memory_service", None):
            history = terminal_image_store.bind(conversation_id, master_id, turn_id,
                owner_valid=lambda: tuple(bridge.master_user_ids) == (master_id,))
        images = tuple(NapCatVisualInput("terminal", item.name, item.content, turn_id, master_id)
                       for item in attachments if item.dimensions)
        incoming_message = IncomingMessage(
            message_id=turn_id,
            sender_id=master_id,
            conversation_id=conversation_id,
            conversation_type="desktop",
            segments=(MessageSegment(kind="text", text=text),),
            timestamp=time.time(),
            raw_event={"self_id": self_id},
        )
        turn = QQTurn(
            conversation_id=conversation_id,
            conversation_type="desktop",
            primary_message_id=turn_id,
            message_ids=(turn_id,),
            combined_text=text,
            messages=(incoming_message,),
            visual_inputs=((turn_id, images),) if images else (),
            desktop_files=tuple(item for item in attachments if not item.dimensions),
            local_delivery=local_delivery.prepare,
            terminal_branches=branch_catalogue,
            local_terminal_request=terminal,
            terminal_image_history=history,
        )

        # 请求进入桥接前写入瞬时 thinking 事件，不污染长期情绪底色。
        expression_machine.record_host_event(conversation_id, "thinking")
        try:
            reply = await asyncio.to_thread(bridge.handle_turn, turn)
            if getattr(reply, "background_task_id", "") and reply.delivery_status == "queued":
                # queued 只是接单。等同一个工作线程交接最终稿，响应写出后才产生送达回执。
                while True:
                    if await request.is_disconnected():
                        local_delivery.fail()
                        return JSONResponse({"ok": False, "reason": "client_disconnected"}, status_code=499)
                    state = bridge.task_coordinator.get(reply.background_task_id)
                    if not state or (not state["worker_active"] and state["status"] != "queued"):
                        reply = local_delivery.pending_reply()
                        if reply is None:
                            return JSONResponse({"ok": False, "reason": "worker_finished_without_reply",
                                                 "worker_status": (state or {}).get("status")}, status_code=503)
                        break
                    await asyncio.sleep(.2)
        except asyncio.CancelledError:
            local_delivery.fail()
            raise
        except Exception as exc:
            local_delivery.fail()
            logger.exception("Desktop pet turn failed: %s", exc)
            error_presentation = expression_machine.record_host_event(conversation_id, "bridge_error")
            return JSONResponse(
                {
                    "ok": False,
                    "reason": f"bridge_error:{type(exc).__name__}",
                    "reply": "……刚才有点走神了，你再说一遍？",
                    "expression": error_presentation.expression,
                    "motion": error_presentation.motion,
                    "emotion": "confused",
                    "presentation": error_presentation.as_dict(),
                },
                status_code=500,
                headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
            )

        if history and history.selected and (reason := await asyncio.to_thread(history.guard)):
            local_delivery.fail()
            return JSONResponse({"ok": False, "reason": reason, "reply": "先前选中的图片已不可用，请重新附上需要的图片。"},
                                status_code=409)
        final_text = str(getattr(reply, "final_text", "") or "").strip()
        agent_status = str(getattr(reply, "agent_status", "completed") or "completed")
        reply_reason = str(getattr(reply, "reason", "") or "")
        if not final_text:
            final_text = "……" if agent_status == "completed" else "……刚才这句没接上。"

        # 三层表情映射：宿主状态事件 > 模型透传 emotion > 文本兜底，经连续状态机输出统一表现指令。
        presentation = expression_machine.record_turn(
            conversation_id,
            text=final_text,
            model_emotion=str(getattr(reply, "emotion", "") or ""),
            agent_status=agent_status,
            reason=reply_reason,
        )

        return _DesktopChatResponse(
            {
                "ok": True,
                "reply": final_text,
                "agent_status": agent_status,
                **({"reason": reply_reason} if terminal and re.fullmatch(
                    r"[A-Za-z0-9_.:-]{1,100}", reply_reason) else {}),
                "expression": presentation.expression,
                "motion": presentation.motion,
                "emotion": presentation.expression,
                "presentation": presentation.as_dict(),
                "trace_id": turn_id,
                **({"terminal_action": reply.terminal_action, "request_id": request_id}
                   if branch_catalogue is not None and getattr(reply, "terminal_action", None) else {}),
            },
            headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
            background=BackgroundTask(local_delivery.confirm, final_text),
            delivery=local_delivery,
        )

    return router
