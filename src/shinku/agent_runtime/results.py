"""Canonical results come from executor and verifier records, not model JSON."""

from __future__ import annotations

import copy
from collections.abc import Mapping

from shinku.agent.task_state import redact
from .contracts import canonical_hash
from .information import bounded_projection
from shinku.agent.analysis_acceptance import advisory_ids
from shinku.agent.answer_protocol import current_answer_draft


_INTERNAL = {"reasoning", "reasoning_content", "analysis", "chain_of_thought", "transcript",
             "system_prompt", "file_text", "page_text", "stdout", "stderr", "raw_response"}
_RECEIPTS = {"verified_effects", "completion_targets", "artifact_receipts", "sha256", "bytes",
             "url", "http_status", "sources", "delivery_receipt", "result_valid", "result_facts", "self_state_receipt"}


def result_data(value, depth=0, path=()):
    return bounded_projection(value, excluded=_INTERNAL,
        protected_text_paths=("original_requests", "verified_answer", "execution_report", "answer_draft", "delivery_brief"))[0]


def seal_result(payload):
    projected, projection = bounded_projection(payload, excluded=_INTERNAL,
        # 答复正文沿用受保护文本的有界额度，避免导出将分析尾部变成 excerpt 对象。
        # 保留草稿不授予 verified_answer 或完成状态；核验事实仍由独立回执决定。
        protected_text_paths=("original_requests", "verified_answer", "execution_report", "answer_draft", "delivery_brief"))
    safe = redact(projected)
    if "information" in safe or projection["gap_count"]:
        information = safe.get("information") if isinstance(safe.get("information"), dict) else {}
        safe["information"] = {**information, "schema_version": 1, "projection": projection}
        if projection["gap_count"]:
            safe["information"]["status"] = "incomplete"
    safe["result_hash"] = canonical_hash(safe)
    return safe


def export_task_result(task, *, status=None, reason="", report="", available=True):
    completion = copy.deepcopy(task.get("completion", {}))
    state = status or str(task.get("status") or "unverified")
    if ("completion_attempt" in task
            and task.get("completion_attempt") != task.get("execution_attempt", 0)):
        completion = {"accepted": False, "reason": "completion_attempt_stale"}
    if state == "completed" and completion.get("accepted") is not True:
        state, reason = "unverified", "completion_receipt_missing"
    from .reply_delivery import is_reply_delivery
    reply_only = is_reply_delivery(completion)
    evidence, artifacts, facts = [], [], []
    selection_gaps = []
    calls = task.get("tool_calls", [])
    if len(calls) > 128:
        selection_gaps.append({"path": "/evidence", "kind": "list", "total": len(calls), "retained": 128,
            "omitted": len(calls) - 128, "reason": "latest_receipt_limit", "retrieval": "task_ledger_or_material_reference"})
    for call in calls[-128:]:
        receipt = (call.get("data") or {}).get("state_updates", {})
        if not isinstance(receipt, Mapping):
            receipt = {}
        fields = {key: copy.deepcopy(value) for key, value in receipt.items() if key in _RECEIPTS}
        evidence.append({"invocation_id": call.get("id", call.get("invocation_id", "")),
            "tool": call.get("name", ""), "execution_status": call.get("status", "unknown"),
            "source": "executor_receipt", "receipt": fields})
        if call.get("status") == "ok":
            for source_index, row in enumerate(receipt.get("result_facts", [])):
                if isinstance(row, Mapping):
                    facts.append({**{k: copy.deepcopy(row[k]) for k in (
                        "label", "value", "unit", "condition", "reference") if k in row},
                        "source": "executor_receipt", "invocation_id": call.get("id", ""),
                        **({"source_index": source_index} if task.get("material_package") else {})})
        for artifact in receipt.get("artifact_receipts", []):
            if isinstance(artifact, Mapping):
                artifacts.append({**dict(artifact), "source": "executor_receipt",
                    "result_version": task.get("revision", 0),
                    "verification": "task_passed" if not reply_only and state == "completed" and completion.get("accepted") is True else "unconfirmed"})
    required = [row["id"] for row in (task.get("contract") or {}).get("requirements", [])]
    if reply_only:
        required = []  # 历史模型条件仍保留原件，但不再伪装为本轮用户缺项。
    satisfied = completion.get("satisfied", [])
    missing = completion.get("missing", []) or [v for v in required if v not in satisfied and v not in advisory_ids(completion)]
    payload = {"schema_version": 1, "task_id": task.get("task_id", ""),
        "attempt": task.get("execution_attempt", 0), "version": task.get("revision", 0),
        "updated": task.get("updated", 0), "scope": {"requester": task["requester"], "session": task["session"]},
        "original_requests": task.get("requests", []), "constraints": task.get("confirmed_constraints", []),
        "contract": task.get("contract"), "execution": {"status": state, "reason": reason,
            "source": "agent_executor", "result_available": available},
        "verification": {**completion, "source": "completion_verifier"}, "evidence": evidence, "facts": facts,
        "artifacts": artifacts, "remaining": missing,
        "uncertainties": task.get("uncertain_attempts", []), "budget": task.get("budget", {}),
        "execution_report": {"text": report, "source": "execution_model", "is_fact_evidence": False},
        "delivery": {"status": "not_recorded", "sent": False, "source": "delivery_not_attached"}}
    # 原稿属于模型资料，不能变成 verified_answer；展示须由当前宿主失败路径
    # 重验来源后显式允许。取消、撤权和新轮次不从旧 progress 自动恢复正文。
    progress = task.get("progress", {})
    progress = progress if isinstance(progress, Mapping) else {}
    presentation = progress.get("answer_draft_presentation", {})
    presentation = presentation if isinstance(presentation, Mapping) else {}
    draft = current_answer_draft(progress, task)
    if (state in {"partial", "failed"} and presentation.get("allowed") is True and draft
            and draft["sha256"] == presentation.get("sha256")
            and reason == presentation.get("reason")):
        payload["answer_draft"] = {**draft, "retained_full": True, "source": "unverified_model_draft"}
        payload["execution_report"]["source"] = "host_failure_with_model_draft"
    material_information = task.get("material_information")
    payload["information"] = {"schema_version": 1, "status": "unknown", "required_status": "unknown",
        "reason": "legacy_source_completeness_unknown", "upstream_completeness": "unknown"}
    if isinstance(material_information, Mapping):
        payload["information"].update(copy.deepcopy(material_information))
        payload["information"].pop("read_usage", None)
        payload["information"].pop("read_receipts", None)
    payload["information"]["export_gaps"] = selection_gaps
    if task.get("snapshot_information"):
        payload["information"]["snapshot"] = copy.deepcopy(task["snapshot_information"])
    if selection_gaps or task.get("snapshot_information", {}).get("gap_count"):
        payload["information"]["status"] = "incomplete"
    payload["presentation"] = {"schema_version": 1, "optional_success_receipts": bool(facts or artifacts),
        "policy_source": "host_export", "detail_policy_version": 2,
        "material_recovery": task.get("material_package", {}).get("schema_version") == 1,
        "required": "goals_constraints_facts_conditions_artifacts_limits"}
    answer = task.get("result_answer_evidence")
    layers = completion.get("layers", {})
    # 同一任务的旧答案缓存不能越过当前普通分析的质量结论；交付成功不授予事实标记。
    quality_allows_verified = not (layers.get("policy") in {"ordinary_readonly_analysis", "ordinary_analysis"}
        and layers.get("answer_evidence") != "verified")
    if isinstance(answer, Mapping) and quality_allows_verified and not reply_only:
        from shinku.conversation.models import AnswerEvidence
        try:
            bound = AnswerEvidence(**dict(answer)).bound_to(report)
            if bound.kind in {"public", "history", "local", "state"} and bound.resolved:
                payload["verified_answer"] = {"text": report, "validated": True,
                    "answer_sha256": bound.answer_sha256, "source": "answer_verifier"}
                # The verified answer carries the useful result and sources;
                # retain successful tool receipts in the existing audit tier.
                if state == "completed" and completion.get("accepted") is True:
                    payload["presentation"]["optional_success_receipts"] = True
        except (TypeError, ValueError):
            pass
    from .delivery_brief import export_brief
    brief = export_brief(task, report)
    if brief is not None:
        payload['delivery_brief'] = brief
    return seal_result(payload)


def export_query_result(*, scope, request, route, status, completion, calls=(),
                        delivery_status="not_sent", sent=False, reason="", operation_id="", verified_answer=None):
    """Adapt an already-executed fast query without creating/running a task."""
    task = {"task_id": "", "requester": scope.requester, "session": scope.session,
        "requests": [{"message_id": "", "text": request}], "status": status,
        "completion": completion, "tool_calls": list(calls), "revision": 0}
    payload = export_task_result(task, status=status, reason=reason)
    payload.pop("result_hash", None)
    payload.update({"route": route, "task_identity_missing": True, "operation_id": operation_id})
    if verified_answer is not None:
        # Callers pass a text/evidence tuple; a model label is never enough.
        if isinstance(verified_answer, tuple) and len(verified_answer) == 2:
            text, answer = verified_answer
            bound = answer.bound_to(text)
            if bound.kind in {"public", "history", "local", "state"} and bound.resolved:
                payload["verified_answer"] = {"text": text, "validated": True,
                    "answer_sha256": bound.answer_sha256, "source": "answer_verifier"}
    payload["delivery"] = {"status": delivery_status, "sent": sent, "source": "host_delivery_receipt"}
    if route in {"public_query", "perception"}:
        # This describes the exported host receipts and current answer gate,
        # never completeness of all upstream pages or a model's call count.
        answer_ready = bool(payload["verification"].get("accepted") is True and payload.get("verified_answer"))
        gaps = payload["information"].get("export_gaps", [])
        payload["information"].update(query_scope="current_operation_export",
            status="incomplete" if gaps else "complete" if payload["evidence"] else "unknown",
            required_status="complete" if answer_ready else "incomplete",
            reason="query_receipt_and_answer_scope", upstream_completeness="unknown")
        payload["presentation"].update(query_receipt_scope="current_operation_export",
            optional_success_receipts=True)
        if not answer_ready and not payload["remaining"]:
            payload["remaining"] = ["原问题的答案尚未通过证据核验"]
    return seal_result(payload)


def capture_query_result(context, turn, reply, envelopes, *, route, answer_evidence=None, partial_answer_hash="",
                         failed_image_count=None):
    """Export existing read-only receipts after actual host delivery."""
    context["agent_query_result"] = build_query_result(context, turn, envelopes, route=route,
        status=reply.agent_status, reason=reply.reason, text=reply.final_text,
        answer_evidence=answer_evidence, delivery_status=reply.delivery_status, sent=reply.sent,
        partial_answer_hash=partial_answer_hash, failed_image_count=failed_image_count)


def image_query_failure_report(reason, image_count):
    """根据本次请求和传输回执生成可直接送达的说明；收图不代表识别或答题成功。"""
    if type(image_count) is not int or image_count < 0:
        return None
    if reason == "public_query_model_call_timeout":
        message = "整理答案时超时了。"
    elif reason in {"public_query_model_call_failed", "public_query_model_error"}:
        message = "这次没能整理出答案。"
    else:
        return None
    if image_count:
        message = "图收到了，" + message
    return {"source": "host_image_query_failure", "text": message,
            "model_image_count": image_count, "is_fact_evidence": False}


def query_progress_text(reason, envelopes):
    """仅从本轮成功的公开正文和 HTTP 错误回执生成进展；网址只展示站名，避免泄露参数。"""
    from urllib.parse import urlsplit
    import re
    if reason not in {"public_query_time_budget_exhausted", "public_query_review_time_insufficient"}:
        return ""
    hosts, errors = [], []
    read = False
    for envelope in envelopes:
        data = envelope.data if isinstance(envelope.data, Mapping) else {}
        updates = data.get("state_updates")
        updates = updates if isinstance(updates, Mapping) else {}
        if (envelope.status == "ok" and updates.get("site_access_ok") is True
                and isinstance(updates.get("page_text"), str) and updates["page_text"].strip()):
            read = True
            try:
                domain = urlsplit(str(updates.get("url") or "")).hostname or ""
            except ValueError:
                domain = ""
            if domain and len(domain) <= 253 and re.fullmatch(r"[a-z0-9.-]+", domain) and domain not in hosts:
                hosts.append(domain)
        elif envelope.status != "ok":
            error = data.get("public_query_error") or {}
            if not isinstance(error, Mapping):
                continue
            status = error.get("http_status")
            if error.get("code") == "source_http_error" and type(status) is int and 400 <= status <= 599:
                errors.append(str(status))
    if not read:
        return ""
    source = " " + "、".join(hosts) + " 的网页正文" if hosts else "网页正文"
    failure = "另一次读取返回了 HTTP " + "、".join(dict.fromkeys(errors)) + "。" if errors else ""
    return f"我读到了{source}。{failure}这次没能在时限内核实答案。"


def build_query_result(context, turn, envelopes, *, route, status, reason="", text="",
                       answer_evidence=None, delivery_status="not_sent", sent=False, partial_answer_hash="",
                       failed_image_count=None):
    """Capture before expression/delivery without adding any query or task."""
    from .contracts import AgentScope
    from shinku.agent.request_scope import RequestScope
    from shinku.conversation.models import text_digest
    scope = context.get("agent_request_scope")
    if not isinstance(scope, RequestScope):
        primary = next((v for v in turn.messages if str(getattr(v, "message_id", "")) == turn.primary_message_id), None)
        requester = str(getattr(primary, "sender_id", "") or "")
        if not requester:
            return None
        actor = AgentScope(requester, f"{turn.conversation_type.casefold()}:{turn.conversation_id}")
        request = str(getattr(primary, "text", "") or "")
    else:
        actor, request = AgentScope(scope.requester, scope.session), "\n".join(scope.user_messages())
    calls = [{"id": envelope.invocation_id, "name": (envelope.data or {}).get("tool_type", ""),
              "status": envelope.status, "data": envelope.data or {}} for envelope in envelopes]
    bound = answer_evidence.bound_to(text) if answer_evidence is not None else None
    evidence = bound.as_dict() if bound is not None else {}
    completion = {"accepted": bool(bound and bound.kind in {"public", "history", "local", "state"} and bound.resolved),
                  "status": status, "answer_evidence": evidence}
    result = export_query_result(scope=actor, request=request, route=route,
        status=status, completion=completion, calls=calls, reason=reason, operation_id=turn.primary_message_id,
        delivery_status=delivery_status, sent=sent,
        verified_answer=(text, answer_evidence) if answer_evidence is not None else None)
    if route == "public_query" and status == "failed" and not completion["accepted"]:
        report = image_query_failure_report(reason, failed_image_count)
        if report and any(row.status == "ok" for row in envelopes):
            result.pop("result_hash", None)
            result["execution_report"] = report
            result = seal_result(result)
    if (route == "perception" and status == "partial" and bound is not None and bound.kind == "state"
            and not bound.resolved and context.get("self_state_answer_gap")):
        # 送给表达层和归档的是宿主核对出的缺口，已读基础设置不能盖过未读的目标字段。
        result.pop("result_hash", None)
        result["remaining"] = [context["self_state_answer_gap"]]
        result = seal_result(result)
    if route == "public_query" and status == "partial" and not completion["accepted"]:
        progress = query_progress_text(reason, envelopes)
        if partial_answer_hash and partial_answer_hash == text_digest(text):
            # 完整问题仍未解决，已逐条核对的部分答案可原样展示，不能升级为 verified_answer。
            result.pop("result_hash", None)
            result["execution_report"] = {"text": text, "source": "reviewed_partial_answer",
                                          "answer_sha256": partial_answer_hash, "is_fact_evidence": False}
            result = seal_result(result)
        elif progress:
            # 只归档重新从回执生成的正文，不接受调用方提供的草稿作为进展。
            result.pop("result_hash", None)
            result["execution_report"] = {"text": progress, "source": "host_query_progress", "is_fact_evidence": False}
            result = seal_result(result)
    # 历史原话是“读到了什么”，模型答复是未认证草稿。二者都须跨过表达边界，
    # 但不能因为读取成功就成为 result_facts、verified_answer 或完成认证。
    if (route == "perception" and bound is not None and bound.kind == "history"
            and not context.get("bot_history_sources_invalid")
            and not context.get("qq_dialogue_sources_changed")):
        from shinku.memory.read_contract import read_observation
        observations = []
        for call in calls:
            observation = read_observation(call["data"], status=call["status"], invocation_id=call["id"])
            if observation is not None:
                observations.append(observation)
        # 两次确实未命中时，由宿主保留负面回执；缺少哪项事实仍可随结果交给表达层。
        if bound.disposition == "not_found" and context.get("history_detail_sought"):
            result["uncertainties"] = [*result.get("uncertainties", []), context["history_detail_sought"]]
            result.pop("result_hash", None)
            result = seal_result(result)
        gap = context.get("history_answer_gap")
        if observations:
            result.pop("result_hash", None)
            result["read_observations"] = observations
            # 已在对话提示内展示的原话单独署源；不计入工具读取次数或已验证事实。
            seen = {(r["record_id"], r["text"]) for group in observations for r in group["records"]}
            dialogue = [r for r in context.get("history_expression_dialogue", ()) if (r["record_id"], r["text"]) not in seen]
            if dialogue:
                result["current_dialogue"] = dialogue
            result["presentation"]["history_read_material"] = 1
            if isinstance(gap, str):
                # 语义未认证仍完整保存在 verification；表达只拿到真正影响当前答复的缺项。
                if result["remaining"] == ["原问题的答案尚未通过证据核验"]:
                    result["remaining"] = []
                if gap:
                    result["uncertainties"] = [*result.get("uncertainties", []), gap]

            if isinstance(text, str) and text.strip() and not result.get("verified_answer"):
                result["execution_report"] = {"text": text, "source": "unverified_query_draft",
                                              "is_fact_evidence": False}
        # 就算查无旧原话，也可交付本轮真正带图生成的答复；收图和读取回执均不认证答案内容。
        image_answer = context.get("current_image_answer")
        if (status in {"completed", "partial"} and bound.disposition == "unverified" and bound.query_count
                and isinstance(image_answer, tuple) and len(image_answer) == 2
                and image_answer[0] == bound.answer_sha256 == text_digest(text)
                and type(image_answer[1]) is int and image_answer[1] > 0 and calls
                and all(call["name"] == "memory_search" and call["status"] == "ok" for call in calls)):
            result.pop("result_hash", None)
            result["execution_report"] = {"text": text, "source": "current_image_answer", "is_fact_evidence": False,
                "model_image_count": image_answer[1], "answer_sha256": bound.answer_sha256}
        if "result_hash" not in result:
            result = seal_result(result)
    return result
