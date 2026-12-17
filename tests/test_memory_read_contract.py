"""历史读取契约跨真实工具适配器与表达出口的合成回归。"""
import copy
from dataclasses import replace
import json
import sqlite3

import pytest

from shinku.agent.request_scope import RequestScope
from shinku.agent_runtime.results import build_query_result
from shinku.conversation import AnswerEvidence
from shinku.memory import MemorySearchTool
from shinku.memory.read_contract import read_observation
from shinku.qq.interaction_tools import AuditedReadHandler
from shinku.result_expression.selective import materials
from shinku.tools.execution import execute_invocation
from shinku.tools.invocation import ToolInvocation
from test_context_projection import put
from test_memory_model_retrieval import memory
from test_memory_read_acceptance import bridge_factory, QUERY
from test_private_dialogue_continuity import turn


def execute(memory, *, audited=False, arguments=None, context=None):
    handler = MemorySearchTool(memory)
    if audited:
        handler = AuditedReadHandler(handler, handler.chat_read_capability())
    context = context if context is not None else {
        "qq_turn": turn("核对旧安排", mid="read-contract"),
        "agent_request_scope": RequestScope("owner", "private:owner", "read-contract",
                                           (("read-contract", "核对旧安排"),)),
    }
    invocation = ToolInvocation("memory_search", arguments or {
        "query": "旧安排", "mode": "retrieve", "recorded_time": {"start": "", "end": ""}}, id="contract-read")
    _, envelope = execute_invocation(invocation, handlers={"memory_search": handler}, context=context)
    return envelope, context


@pytest.mark.parametrize("audited", [False, True])
@pytest.mark.parametrize("error,code", [(TimeoutError, "retrieval_budget_exhausted"),
                                       (sqlite3.OperationalError, "source_read_failed"),
                                       (RuntimeError, "memory_inspection_failed")])
def test_reader_failure_is_an_error_in_real_tool_and_audit_receipts(memory, monkeypatch, audited, error, code):
    def fail(*args, **kwargs):
        raise error("synthetic reader failure")
    monkeypatch.setattr(memory.projection.archive, "discover", fail)
    envelope, context = execute(memory, audited=audited)
    lookup = envelope.data["state_updates"]["memory_lookup"]
    assert lookup["status"] == "read_failed" and lookup["query_completed"] is False
    assert envelope.status == "error"
    assert envelope.data["code"] == code
    assert not context.get("_chat_read_receipts")


@pytest.mark.parametrize("audited", [False, True])
def test_empty_read_is_completed_but_not_exhaustive(memory, audited):
    envelope, _ = execute(memory, audited=audited)
    lookup = envelope.data["state_updates"]["memory_lookup"]
    assert envelope.status == "ok" and lookup["status"] == "not_found"
    assert lookup["query_completed"] is True
    assert lookup["coverage"]["complete"] is False
    assert lookup["coverage"]["absence_means"] == "unknown"


@pytest.mark.parametrize("audited", [False, True])
def test_scope_missing_uses_same_error_boundary(memory, audited):
    envelope, _ = execute(memory, audited=audited, context={
        "agent_request_scope": RequestScope("owner", "private:owner", "missing", ())})
    assert envelope.status == "error" and envelope.data["code"] == "conversation_scope_missing"
    lookup = envelope.data["state_updates"]["memory_lookup"]
    assert lookup["status"] == "scope_missing" and lookup["query_completed"] is False
    assert lookup["read_at"] is None and lookup["coverage"]["absence_means"] == "unknown"


@pytest.mark.parametrize("audited", [False, True])
def test_scope_limited_does_not_grant_requested_group(memory, audited):
    put(memory.store, "private", "旧安排只能在样品验证阶段使用。")
    put(memory.store, "unrelated", "旧安排的群聊私有内容。", scope="group:123456", sender="other")
    envelope, _ = execute(memory, audited=audited, arguments={"query": "123456群 旧安排",
        "recorded_time": {"start": "", "end": ""}})
    lookup = envelope.data["state_updates"]["memory_lookup"]
    assert envelope.status == "ok" and lookup["status"] == "scope_limited"
    assert lookup["query_completed"] is True and lookup["requested_scope_supported"] is False
    assert "group:123456" not in lookup["retrieval_scopes"]
    assert "群聊私有内容" not in json.dumps(envelope.data, ensure_ascii=False)


@pytest.mark.parametrize("audited", [False, True])
def test_failed_historical_task_is_still_a_successful_read_and_non_owner_cannot_open(memory, audited):
    memory.policy = replace(memory.policy, master_user_ids=("owner",))
    assert memory.record_agent_task_summary(conversation_id="owner", conversation_type="private",
        requester_id="owner", task_id="synthetic-task", goal="检查样品配置", status="failed",
        outcome="读取失败，未改变配置。", metadata={"sender_id": "owner", "shinku_involved": True})
    args = {"task_id": "synthetic-task", "recorded_time": {"start": "", "end": ""}}
    envelope, _ = execute(memory, audited=audited, arguments=args)
    updates = envelope.data["state_updates"]
    assert envelope.status == "ok" and updates["memory_lookup"]["status"] == "candidates"
    assert updates["memory_inspection"]["status"] == "failed"
    observation = read_observation(envelope.data, status=envelope.status, invocation_id=envelope.invocation_id)
    assert "未改变配置" in observation["records"][0]["text"]
    denied, _ = execute(memory, audited=audited, arguments=args, context={
        "qq_turn": turn("打开任务", sender="other", conversation="other"),
        "agent_request_scope": RequestScope("other", "private:other", "denied", ())})
    assert denied.data["state_updates"]["memory_lookup"]["status"] == "not_found"
    assert denied.data["state_updates"]["memory_inspection"]["records"] == []
    assert "检查样品配置" not in denied.model_feedback


@pytest.mark.parametrize("audited", [False, True])
def test_task_reader_exception_keeps_failure_code(memory, monkeypatch, audited):
    def fail(**kwargs):
        raise RuntimeError("synthetic task reader failure")
    monkeypatch.setattr(memory, "inspect_agent_task", fail)
    envelope, _ = execute(memory, audited=audited, arguments={
        "task_id": "synthetic-task", "recorded_time": {"start": "", "end": ""}})
    assert envelope.status == "error" and envelope.data["code"] == "memory_inspection_failed"
    assert envelope.data["state_updates"]["memory_lookup"]["query_completed"] is False


@pytest.mark.parametrize("entry", ["legacy", "task"])
def test_bridge_failed_read_has_no_followup_generation_or_task(bridge_factory, monkeypatch, entry):
    bridge, chat, memory, coordinator = bridge_factory(entry, "unused")
    def fail(*args, **kwargs):
        raise TimeoutError("synthetic read timeout")
    monkeypatch.setattr(memory.projection.archive, "discover", fail)
    reply = bridge(turn(QUERY, mid="failed-contract"))
    assert reply.agent_status == "failed" and "不能当作没有记录" in reply.final_text
    assert all(internal not in reply.final_text for internal in (
        "memory_search", "tool_use_error", "retrieval_budget_exhausted", "execution_authority"))
    assert len(chat.calls) == 1 and not reply.sent and not reply.background_task_id
    assert coordinator is None or not coordinator.list()


@pytest.mark.parametrize("contradiction", ["inspection_error", "incomplete", "read_failed", "scope_missing", "not_found"])
def test_old_contradictory_ok_receipt_cannot_export_history_material(memory, contradiction):
    put(memory.store, "old", "旧安排：仅写长篇时需要安静，休息时不限制。")
    envelope, _ = execute(memory)
    assert envelope.status == "ok" and envelope.data["state_updates"]["memory_inspection"]["records"]
    updates = envelope.data["state_updates"]
    if contradiction == "inspection_error":
        updates["memory_inspection"]["error"] = "source_read_failed"
    elif contradiction == "incomplete":
        updates["memory_lookup"]["query_completed"] = False
    else:
        updates["memory_lookup"]["status"] = contradiction
    before = copy.deepcopy(envelope.data)
    assert read_observation(envelope.data, status="ok", invocation_id="old") is None
    result = build_query_result({}, turn("核对旧安排", mid="export"), [envelope], route="perception",
        status="partial", text="不应导出的草稿", answer_evidence=AnswerEvidence("history", "unverified", False, 1, 1))
    assert "read_observations" not in result and "verified_answer" not in result
    assert "不应导出的草稿" not in json.dumps(materials(result, "a" * 64, 20000), ensure_ascii=False)
    assert envelope.data == before


def test_observation_preserves_authorship_time_and_conditions_without_hidden_fields_or_aliasing(memory):
    text = "旧安排：仅写长篇时需要安静，休息时不限制；是否长期适用还没确定。"
    target = put(memory.store, "old:assistant", text, role="assistant", sender="bot",
        requester_id="owner", delivery_status="sent", delivery_message_ids=["synthetic"],
        delivery_content_complete=True)
    envelope, _ = execute(memory)
    inspection = envelope.data["state_updates"]["memory_inspection"]
    row = next(row for row in inspection["records"] if row["record_id"] == target.record_id)
    row["internal_future_field"] = "excluded"
    row["metadata"]["internal_future_field"] = "excluded"
    before = copy.deepcopy(envelope.data)
    observation = read_observation(envelope.data, status="ok", invocation_id="export")
    source = next(row for row in observation["records"] if row["record_id"] == target.record_id)
    assert source["text"] == text and source["created_at"] == target.created_at
    assert source["metadata"]["role"] == "assistant" and source["metadata"]["requester_id"] == "owner"
    assert source["metadata"]["source_version"]
    assert "internal_future_field" not in json.dumps(observation)
    source["metadata"]["role"] = "changed"
    observation["lookup"]["coverage"]["requested_time_window"].append("changed")
    assert envelope.data == before
