"""以任务工具和真实 SQLite 验证材料搜索、续读与原件覆盖度。"""
from dataclasses import replace
import json


from shinku.agent.progress import ProgressLedger
from shinku.agent_runtime.material_session import MaterialReadTool, TaskMaterialSession
from shinku.agent_runtime.materials import MaterialSource, TaskMaterialStore
from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope
from test_task_materials import host, session


def lookup(active, ref, **args):
    tool = MaterialReadTool(active)
    reply = tool.execute(call={"type": tool.tool_type, "reference": ref, **args}, context={})
    assert reply["status"] == "ok", reply
    return json.loads(reply["followup_context"])


def test_search_long_history_returns_exact_turn_then_resumes_across_fields(host):
    turns = [{"user": "无关" * 60000},
             {"turn_id": "older", "user": "P1-2 旧要求"},
             {"turn_id": "newer", "user": "确认 P1-2\n先测 CLI", "supplements": ["P1-2 优先"],
              "assistant": 'P1-2 "答复"', "assistant_excerpt_only": True},
             {"turn_id": "withdrawn", "user": "P1-2 私有", "memory_withdrawn": True}]
    doc = json.dumps({"messages": turns}, ensure_ascii=False)
    active = session(host, [MaterialSource("conversation-history", "related_message", doc)])
    item = active.prompt_package()["items"][0]
    ref = item["reference"]
    page = lookup(active, ref, find="P1-2", version=item["version"], limit=2)
    assert page["content"] == turns[2]["user"]
    assert page["matches"] == [{"field": "messages.2.user", "offset": 3, "turn_id": "newer"},
                               {"field": "messages.2.supplements.0", "offset": 0, "turn_id": "newer"}]
    cursor = page["next_match"]
    more = lookup(active, ref, find="P1-2", field=cursor["field"], offset=cursor["offset"])
    assert more["content"] == turns[2]["assistant"]
    assert more["matches"][0]["representation"] == "excerpt"
    assert more["matches"][-1]["turn_id"] == "older" and more["next_match"] is None
    active.mark_model_input(json.dumps(page, ensure_ascii=False))
    assert active.information()["required_status"] == "incomplete"
    response = MaterialReadTool(active).execute(call={"reference": ref, "field": "messages.3.user"}, context={})
    assert response["code"] == "material_field_unavailable"


def test_no_hit_shares_budget_and_does_not_advance_task(host):
    _, store, _, _ = host
    store.policy = replace(store.policy, max_reads=1)
    active = session(host, [MaterialSource("doc", "document", "old line\n" * 30)])
    ref = active.prompt_package()["items"][0]["reference"]
    tool = MaterialReadTool(active)
    args = {"reference": ref, "find": "no such line"}
    reply = tool.execute(call=args, context={})
    page = json.loads(reply["followup_context"])
    assert page["matches"] == [] and page["returned_chars"] == 0
    assert lookup(active, ref, find=args["find"])["read_id"] == page["read_id"]
    ledger = ProgressLedger()
    ledger.observe(ToolInvocation(tool.tool_type, args), ToolResultEnvelope("one", "ok",
                   reply["followup_context"], {"state_updates": reply["state_updates"]}), progress_class="observe")
    assert not ledger.events[-1]["progress"]
    assert active.information()["read_usage"]["reads"] == 1
    assert tool.execute(call={"reference": ref, "find": "old"}, context={})["code"] == "material_read_budget_exhausted"


def test_required_file_search_remains_version_bound_and_checks_permission(host, tmp_path):
    allowed = [True]
    path = tmp_path / "plan.md"
    path.write_text("setup\n" * 20 + "P1-2 已登记\n")
    active = session(host, [MaterialSource("plan", "document", local_path=path)], authorized=lambda: allowed[0])
    item = active.prompt_package()["items"][0]
    args = {"reference": item["reference"], "find": "P1-2", "version": item["version"]}
    assert "P1-2 已登记" in lookup(active, item["reference"], find="P1-2")["content"]
    reader = MaterialReadTool(active)
    assert reader.execute(call={**args, "version": "wrong"}, context={})["code"] == "material_version_conflict"
    allowed[0] = False
    assert reader.execute(call=args, context={})["code"] == "material_authorization_denied"
    allowed[0] = True
    path.write_text("P1-2 已完成")
    assert reader.execute(call=args, context={})["code"] == "material_version_conflict"


def test_retained_reference_after_history_compaction(host, tmp_path, monkeypatch):
    from shinku.llm.context_compaction import ContextCompactor
    from test_context_compaction import Summarizer, bundle, payload, window
    plan = "旧背景\n" * 9000 + "P1-2 验收条件：保留退出键\n"
    active = session(host, [MaterialSource("plan", "document", plan, version="plan-v1")])
    item = active.prompt_package()["items"][0]
    request = payload()
    request["messages"][1]["content"] = plan
    request["messages"][-1]["content"] = json.dumps({"reference": item["reference"], "version": item["version"]})
    window(monkeypatch, 2400)
    manager = ContextCompactor(Summarizer(), tmp_path / "compactions.sqlite")
    compacted = manager.project(request, bundle(), 2, "lookup-fixture")
    assert "保留退出键" not in str(compacted)
    saved = host[0].get(active.task["task_id"], requester=active.task["requester"], session=active.task["session"])
    resumed = TaskMaterialSession(TaskMaterialStore(host[0], policy=host[1].policy), saved, still_authorized=lambda: True)
    args = json.loads(compacted["messages"][-1]["content"])
    page = lookup(resumed, args["reference"], version=args["version"], find="P1-2")
    assert "P1-2 验收条件：保留退出键" in page["content"]
    assert page["content"] == plan[page["offset"]:page["offset"] + page["returned_chars"]]


def test_field_offsets_never_fill_missing_canonical_page(host):
    from shinku.agent_runtime.capability_answer import capability_input_complete
    active = session(host, [MaterialSource("sample", "executor_result", {"state_updates": {"text": "x" * 100}})])
    ref = active.prompt_package()["items"][0]["reference"]
    for offset in (64, 128):
        if offset < active.prompt_package()["items"][0]["content_chars"]:
            active.read(ref, offset=offset, length=64)
    reader = MaterialReadTool(active)
    wire = reader.execute(call={"reference": ref, "field": "text", "length": 64}, context={})["followup_context"]
    assert not capability_input_complete(active, {"user_prompt": wire})
    active.mark_model_input(wire)
    assert active.information()["required_status"] == "incomplete"
    active.read(ref, offset=32, length=32)
    assert active.information()["required_status"] == "complete"
