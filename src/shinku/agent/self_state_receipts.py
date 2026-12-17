"""Bind a state answer to this turn's actual, bounded host observation.

The reply is rendered by the host from the observed snapshot. Chat prose cannot
mint evidence. These receipts certify a read at its recorded time, not service
health, deployment, delivery, or completeness outside the selected scope.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _binding(context):
    from .request_scope import RequestScope
    scope = context.get("agent_request_scope") if isinstance(context, Mapping) else None
    return (scope.requester, scope.session, scope.primary_message_id, scope.requests) if isinstance(scope, RequestScope) else None


class StateObservationStore:
    def __init__(self, *, clock=time.time):
        self.clock = clock
        self._reads = OrderedDict()
        self._lock = threading.Lock()

    def record(self, *, snapshot, scope, source, gaps, context):
        available = bool(snapshot) and snapshot.get("status") != "unavailable"
        complete = available and not gaps
        fresh = source in {"fresh_provider", "provider"}
        receipt = {"schema_version": 1, "read_id": uuid.uuid4().hex,
            "scope": scope, "source": source, "observed_at": self.clock(),
            "fresh": fresh, "complete": complete, "gaps": list(dict.fromkeys(gaps)),
            "snapshot_sha256": _digest(snapshot)}
        rendered = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2)
        limit = "本次只说明宿主提供的安全快照在读取时的内容；未核验其他范围、实际部署或消息送达。"
        tools = snapshot.get("tools")
        if scope == "agent":
            limit += "本次只核对本地运行参数，未核对委托连接与具体任务权限。"
        if fresh and complete and isinstance(tools, Mapping) and type(tools.get("delegation_configured")) is bool:
            configured = "已配置" if tools["delegation_configured"] else "未配置"
            limit += f"真红到 Angelos 的委托连接{configured}。具体任务的操作权限须按任务核对。"
        if fresh and complete:
            answer = f"本次读取范围：{scope}。\n宿主状态快照如下：\n{rendered}\n{limit}"
        else:
            answer = f"本次读取范围：{scope}，尚未取得新鲜且完整的宿主状态快照，不能确认完整答案。\n{rendered[:8000]}\n{limit}"
        facts = [{"label": f"宿主状态快照（{scope}）", "value": snapshot,
            "condition": limit, "reference": "self_state:" + receipt["read_id"]}] if available and len(rendered) <= 8000 else []
        updates = {"self_state": snapshot, "self_state_receipt": receipt,
            "result_valid": fresh and complete, "result_facts": facts}
        if len(rendered) <= 8000:
            with self._lock:
                self._reads[receipt["read_id"]] = {"updates": copy.deepcopy(updates),
                    "binding": _binding(context), "answer": answer}
                while len(self._reads) > 128:
                    self._reads.popitem(last=False)
        return updates

    def resolve(self, *, updates, arguments, context):
        """No second IO: validate the original observation and its turn binding."""
        if not isinstance(updates, Mapping):
            return None
        receipt = updates.get("self_state_receipt")
        if not isinstance(receipt, Mapping):
            return None
        with self._lock:
            original = copy.deepcopy(self._reads.get(receipt.get("read_id")))
        if original is None or original["binding"] is None or original["binding"] != _binding(context):
            return None
        if receipt.get("scope") != str(arguments.get("scope") or "all").strip().casefold():
            return None
        try:
            # 委托连接是布尔观测；Python 的相等比较会把 False 和 0 当成同一份回执。
            if _digest(original["updates"]) != _digest(updates):
                return None
        except (ValueError, TypeError):
            return None
        age = self.clock() - receipt["observed_at"]
        if not math.isfinite(age) or not 0 <= age <= 180:
            return None
        return {"answer": original["answer"], "valid": original["updates"].get("result_valid") is True,
                "snapshot": original["updates"]["self_state"]}


# 只约束已发起的本地状态自查，不据此选工具、转交任务或授予权限。
# 原问题明确把授权与使用 Angelos 联系起来时，即使作答模型漏列字段，也不能以轮数代证。
_DELEGATION_ACCESS = re.compile(
    r"(?:使用|调用|委托给?|连接|接入|交给|让你用)\s*angelos(?![a-z0-9_])"
    r"|(?<![a-z0-9_])angelos\s*的?(?:委托|连接|接入)", re.I)
_DELEGATION_FIELD = "tools.delegation_configured"


def asks_delegation_access(context):
    from .request_intent import assertion_text, is_reply_composition, positive_request_text
    from .request_scope import RequestScope
    scope = context.get("agent_request_scope")
    if not isinstance(scope, RequestScope):
        return False
    primary = next((text for key, text in scope.requests if key == scope.primary_message_id), "")
    if is_reply_composition(primary):
        return False
    for sentence in re.split(r"[。！？!?；;\n]", assertion_text(primary)):
        if ("权限" in sentence or "授权" in sentence) and _DELEGATION_ACCESS.search(sentence):
            # “要不要”“需不需要”是正反问，不能作为否定要求遮蔽后面的委托对象。
            question = re.sub(r"([\u4e00-\u9fff]{1,2})不\1", r"\1", sentence)
            if _DELEGATION_ACCESS.search(positive_request_text(question)):
                return True
    return False


def _required_state_gap(fields, snapshots):
    """所需字段由本轮作答模型按原问题提出；只以已经绑定的宿主回执核对，无额外读取。"""
    if not isinstance(fields, list) or not 1 <= len(fields) <= 12:
        return "已读取所选范围，但尚未确认这些状态项足以回答原问题。"
    for field in fields:
        if not isinstance(field, str) or len(field) > 120 or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,4}", field):
            return "原问题所需的信息超出了这次自查能核实的范围。"
        for snapshot in snapshots:
            value = snapshot
            for key in field.split("."):
                value = value.get(key) if isinstance(value, Mapping) else None
            if field == _DELEGATION_FIELD and type(value) is not bool:
                continue
            if value is not None and value not in ("<redacted>", "<unavailable>"):
                break
        else:
            if field == _DELEGATION_FIELD:
                return "本次没有查到真红与 Angelos 的委托连接配置，是否需要额外授权仍待确认。"
            return "本次读取的状态没有覆盖回答原问题所需的全部信息。"
    return ""


def state_receipt_reply(invocations, envelopes, handlers, context, *, required_fields=None, answer_complete=True):
    """Handle a pure state read; mixed observations require their own verifier."""
    from shinku.conversation import AnswerEvidence
    from shinku.conversation.models import text_digest
    if not invocations or len(invocations) != len(envelopes):
        return None
    sources = []
    snapshots = []
    for invocation, envelope in zip(invocations, envelopes):
        handler = handlers.get(invocation.name)
        if getattr(handler, "agent_self_state_answer_source", False) is not True:
            return None
        resolve = getattr(handler, "resolve_state_observation", None)
        result = resolve(updates=(envelope.data or {}).get("state_updates", {}),
            arguments=invocation.arguments, context=context) if (envelope.status == "ok"
                and envelope.invocation_id == invocation.id and callable(resolve)) else None
        if result is None:
            return ("未取得可核验的本回合宿主状态读取凭据，尚不能确认答案。", "partial",
                AnswerEvidence("state", "unverified", query_count=min(128, len(invocations))))
        sources.append(result)
        snapshots.append(result.get("snapshot", {}))
    answer = "\n\n".join(row["answer"] for row in sources)
    valid = all(row["valid"] for row in sources)
    if valid:
        # 先核对明确的委托对象，再核对模型按问题声明的其余必要事实。
        gap = _required_state_gap([_DELEGATION_FIELD], snapshots) if asks_delegation_access(context) else ""
        gap = gap or _required_state_gap(required_fields, snapshots)
        if not gap and not answer_complete:
            gap = "已核对本次读取的状态，但原问题还有未确认的部分。"
        if gap:
            context["self_state_answer_gap"] = gap
            answer = f"{answer}\n{gap}"
            valid = False
    evidence = AnswerEvidence("state", "verified" if valid else "unverified", valid,
        min(128, len(invocations)), min(128, len(sources)), text_digest(answer) if valid else "")
    return answer, "completed" if valid else "partial", evidence
