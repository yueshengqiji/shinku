"""Per-execution material adapters; cumulative reads remain in the task DB."""
from __future__ import annotations

from collections.abc import Mapping
import copy
import json

from shinku.agent.completion import CompletionVerdict
from shinku.hosts.tool_host import ToolHost
from shinku.tools.execution import ExecutionPolicy
from shinku.tools.registry import ToolRegistry
from .contracts import AgentBoundaryError
from shinku.phase_timing import timed


class TaskMaterialSession:
    def __init__(self, store, task, *, still_authorized, initialize_limits=True, worker_budget=None):
        self.store, self.task = store, task
        self.still_authorized = still_authorized
        self.worker_budget = worker_budget
        self.attempt = task.get("execution_attempt", 0)
        # 恢复审查复用工具注册来核对回执，额度初始化仍由实际执行负责。
        if initialize_limits:
            self.store.limits(task)
        self._media_provided = set()
        self._feedback_reader_allowed = False
        self.shared_lookup = None

    def _bound_task(self):
        return {**self.task, "execution_attempt": self.attempt}

    def _read_limits(self):
        """仅当前 Angelos worker 可在同一次执行中续期；计数与来源有效期由材料库独立核对。"""
        from shinku.agent.budget import current_task_budget
        task = self._bound_task()
        limits = self.store.limits(task)
        if (self.worker_budget is not None and current_task_budget() is self.worker_budget
                and self.store.store.clock() > limits['deadline'] and self.still_authorized()):
            return self.store.start_read_window(task, active_worker=True)
        return limits

    def prompt_package(self):
        package = copy.deepcopy(self.task.get("material_package", {}))
        # 归档身份用于宿主校验；旧工具消息已有引用，不将整份索引重复塞入模型上下文。
        package.pop("archived_tool_refs", None)
        return {**package, "data_is_not_authority": True,
            "read_limits": {"page_chars": self.feedback_page_chars(), "max_reads": self.store.policy.max_reads,
                "max_read_chars": self.store.policy.max_read_chars,
                "deadline": self._read_limits()["deadline"]}}

    def read(self, reference, *, offset=0, length=6000, for_model=False, **lookup):
        if for_model:
            self._read_limits()
        return self.store.read(reference, task=self._bound_task(), still_authorized=self.still_authorized,
                               offset=offset, length=length, provided=not for_model,
                               shared_lookup=self.shared_lookup if for_model else None, **lookup)

    def mark_model_input(self, prompt):
        for receipt in self.store.read_receipts(self._bound_task()):
            if receipt.get("provided", True):
                continue
            if json.dumps(receipt, ensure_ascii=False) in prompt:
                self.store.mark_provided(receipt, task=self._bound_task(), still_authorized=self.still_authorized,
                                         shared_lookup=self.shared_lookup)

    def feedback_page_chars(self):
        from shinku.llm.context_budget import ContextBudgetPolicy
        budget = ContextBudgetPolicy.from_environment()
        if budget.mode != "enforce":
            return self.store.policy.page_chars
        # JSON control characters can expand sixfold. Leave room for receipt
        # IDs/metadata so a page can survive the existing feedback renderer.
        return max(0, min(self.store.policy.page_chars,
                         (min(budget.tool_result_max_chars, budget.agent_feedback_max_chars) - 1400) // 6))

    def information(self, *, revalidate=True, resolved=None, include_tool_outputs=False):
        task = self._bound_task()
        package = self.task.get("material_package", {})
        gaps = copy.deepcopy(package.get("gaps", []))
        receipts = self.store.read_receipts(task)
        sources = []
        omitted = package.get("omitted_gap_records", 0)
        if omitted:
            required = package.get("omitted_required_gap_records", omitted)
            gaps.append({"source_id": "gap_records", "required": bool(required),
                         "reason": "material_gap_records_omitted", "omitted": omitted})
        for row in package.get("items", []):
            error = ""
            if revalidate:
                try:
                    value = self.store.resolve(row["reference"], task=task, still_authorized=self.still_authorized)
                    if resolved is not None and (row.get('source_id', '').startswith('prior-agent-report:')
                            or include_tool_outputs and row.get('kind') == 'executor_result'):
                        resolved[row['reference']] = value
                except AgentBoundaryError as exc:
                    error = exc.code
            if row.get("complete") is not True:
                error = error or "material_upstream_incomplete"
            ranges = [(0, row["content_chars"] - row["omitted_chars"])]
            ranges.extend((r["offset"], r["offset"] + r["returned_chars"])
                          for r in receipts if r["reference"] == row["reference"] and r.get("provided", True)
                          and r.get("source") != "host_material_field_reader")
            end = 0
            for start, stop in sorted(ranges):
                if start > end:
                    break
                end = max(end, stop)
            provided = end >= row["content_chars"] if row["kind"] != "image" else row["reference"] in self._media_provided
            if not provided:
                error = error or ("material_read_pending" if row["kind"] != "image" else "material_media_input_pending")
            if error:
                gaps.append({"source_id": row["source_id"], "reference": row["reference"],
                    "required": row["required"], "reason": error,
                    "remaining_chars": max(0, row["content_chars"] - end)})
            sources.append({"reference": row["reference"], "content_sha256": row["content_sha256"],
                "version": row["version"], "kind": row["kind"], "required": row["required"],
                "retained_complete": row["complete"], "provided_complete": provided and not bool(error),
                "source_representation": "retained_safe_provided_value", "upstream_completeness": "unknown",
                "media": row.get("media"), "provenance": row["provenance"]})
        return {"schema_version": 1, "required_status": "incomplete" if any(g.get("required", True) for g in gaps) else "complete",
            "status": "incomplete" if gaps else "complete", "sources": sources, "gaps": gaps,
            "read_usage": self.store.limits(task), "read_receipts": [
                {k: r[k] for k in ("read_id", "reference", "version", "offset", "returned_chars", "page_sha256", "field",
                    "source_task_id", "consumer_task_id", "source_call_id", "historical_only") if k in r}
                for r in receipts], "model_comprehension": "not_certified"}

    @timed('material_check')
    def checkpoint(self):
        self.task["material_information"] = self.information()

    def media(self, *, supported):
        image_rows = [row for row in self.task.get("material_package", {}).get("items", []) if row["kind"] == "image"]
        if image_rows and supported is not True:
            reason = "execution_images_unsupported" if supported is False else "execution_image_capability_unknown"
            self.task["material_package"]["gaps"] = [*self.task["material_package"].get("gaps", []), *(
                {"source_id": row["source_id"], "required": row["required"], "reason": reason} for row in image_rows)]
            self.checkpoint()
            raise AgentBoundaryError(reason)
        images = []
        if supported is True and image_rows:
            ids = {row["source_id"] for row in image_rows}
            self.task["material_package"]["gaps"] = [row for row in self.task["material_package"].get("gaps", [])
                if not (row["source_id"] in ids and row["reason"] in {
                    "execution_images_unsupported", "execution_image_capability_unknown"})]
        for row in image_rows:
            value = self.store.resolve(row["reference"], task=self._bound_task(), still_authorized=self.still_authorized)
            images.append({"data_url": value["data_url"], "material_reference": row["reference"],
                           "content_sha256": row["media"]["sha256"], **row["provenance"]})
            self._media_provided.add(row["reference"])
        self.checkpoint()
        return images

    def unavailable_reason(self):
        info = self.information()
        # Retained large text can still be obtained by the admitted read tool.
        return next((row["reason"] for row in info["gaps"] if row.get("required", True)
                     and row["reason"] not in {"material_read_pending", "material_media_input_pending"}), "")

    def guard_tool(self, handler):
        self.store.current(self._bound_task(), self.still_authorized)
        effects = set(getattr(handler, "agent_completion_effects", ()) or ())
        reads = getattr(handler, "agent_permission_class", "") == "read"
        harmless = reads and not effects.intersection({"write", "delete", "send", "process_stop", "command_run"})
        if not harmless and self.information()["required_status"] != "complete":
            raise AgentBoundaryError("material_required_information_pending")

    def tool_host(self, original, allowed, policy):
        handlers = {name: _GuardedHandler(handler, self) for name, handler in original.registry.view().items()}
        reader = MaterialReadTool(self)
        if reader.tool_type not in policy.blocked:
            handlers[reader.tool_type] = reader
            allowed = set(allowed) | {reader.tool_type}
        # 原文已保存仍不等于模型获准补读；视图必须服从当前实际工具目录。
        self._feedback_reader_allowed = reader.tool_type not in policy.blocked
        adjusted = ExecutionPolicy(allowed=frozenset(allowed), blocked=policy.blocked,
            risk_by_tool={**policy.risk_by_tool, reader.tool_type: "low"},
            approval_required_by_risk=policy.approval_required_by_risk, default_risk=policy.default_risk)
        return _MaterialToolHost(ToolRegistry(handlers), host_id=original.host_id, session=self), allowed, adjusted

    def completion_gate(self, original):
        from shinku.agent.verification import SmartCompletionVerifier
        active = self
        class Gate:
            # Explicitly preserve the verifier capability through this gate.
            supports_stage_evidence = isinstance(original, SmartCompletionVerifier)
            def __getattr__(self, name):
                return getattr(original, name)

            def evaluate(self, state, text, *, outcome=""):
                active.checkpoint()
                active._attest_file_reads(state)
                evaluator = getattr(original, "evaluate", None)
                verdict = evaluator(state, text, outcome=outcome) if callable(evaluator) else original(state, text)
                if active.information()["required_status"] != "complete" and outcome not in {"failed", "blocked"}:
                    missing = tuple(row["source_id"] for row in active.information()["gaps"] if row.get("required", True))
                    satisfied = verdict.satisfied if isinstance(verdict, CompletionVerdict) else ()
                    return CompletionVerdict(True, "partial", "task_material_incomplete", satisfied=satisfied,
                                             missing=tuple(dict.fromkeys(missing)))
                return verdict
        return Gate()

    def _attest_file_reads(self, state):
        reader = MaterialReadTool(self)
        seen = set()
        for call in reversed(state.tool_calls):
            if (call.get("name") != reader.tool_type or call.get("status") != "ok"
                    or call.get("executed") is False):
                continue
            data = call.get("data", {})
            updates = data.get("state_updates", {}) if isinstance(data, Mapping) else {}
            if not isinstance(updates, Mapping):
                continue
            metadata = updates.get("material_read_receipt", {})
            reference = metadata.get("reference") if isinstance(metadata, Mapping) else None
            if not isinstance(reference, str) or reference in seen:
                continue
            seen.add(reference)
            proof = reader._file_read_receipt(updates)
            if proof:
                # Full source text stays in the existing material store. Only
                # the verifier refresh consumes it; checkpoints keep identity.
                retained = {key: value for key, value in proof.items() if key != "file_text"}
                call["data"] = {**data, "state_updates": {**updates, **retained}}

    def capture_tool_output(self, invocation, envelope):
        if invocation.name == MaterialReadTool.tool_type:
            return None
        from .materials import MaterialSource
        updates = (envelope.data or {}).get("state_updates", {})
        value = {"feedback": envelope.model_feedback, "execution_status": envelope.status,
                 "state_updates": dict(updates) if isinstance(updates, Mapping) else {}}
        full = not any(updates.get(k) is True for k in ("content_truncated", "output_truncated", "has_more", "truncated", "raw_detail_unavailable"))
        source = MaterialSource("tool:" + invocation.id, "executor_result", value,
            provenance={"invocation_id": invocation.id}, required=False, complete=full)
        package = self.store.package(self._bound_task(), [source], authorization_ref="executor-return",
            previous=self.task.get("material_package"), gaps=self.task.get("material_package", {}).get("gaps", []))
        self.task["material_package"] = package
        self.checkpoint()
        item = next((row for row in package["items"] if row["source_id"] == source.source_id), None)
        return {k: item[k] for k in ("reference", "content_sha256", "version", "complete", "content_chars", "omitted_chars")} if item else {
            "retrieval": "unavailable", "reason": next((row["reason"] for row in package["gaps"]
                                                        if row["source_id"] == source.source_id), "material_capture_failed")}


    def retained_tool_output(self, envelope, reference):
        """确认回执原件和当前分页能力；仅供宿主投影，不生成模型已读记录。

        引用必须绑定本次调用且与实际回执逐字段相同。资料过期、撤权、保存失败
        或读取额度耗尽时回退完整反馈；上游截断仍保留标记，不能宣称日志完整。
        """
        from .information import content_hash, source_text
        if not self._feedback_reader_allowed or not isinstance(reference, Mapping):
            return None
        item = next((row for row in self.task.get('material_package', {}).get('items', [])
                     if row.get('reference') == reference.get('reference')), None)
        if (not item or item.get('kind') != 'executor_result' or item.get('required') is not False
                or item.get('source_id') != 'tool:' + envelope.invocation_id
                or item.get('provenance', {}).get('invocation_id') != envelope.invocation_id
                or any(item.get(k) != reference.get(k) for k in ('content_sha256', 'version'))):
            return None
        task = self._bound_task()
        value = self.store.resolve(item['reference'], task=task, still_authorized=self.still_authorized)
        expected = {'feedback': envelope.model_feedback, 'execution_status': envelope.status,
                    'state_updates': dict((envelope.data or {}).get('state_updates', {}))}
        if value != expected or content_hash(value) != reference.get('content_sha256'):
            return None
        budget = self._read_limits()
        page_chars = min(self.feedback_page_chars(), budget.get('page_chars', self.store.policy.page_chars))
        if (page_chars < 1 or self.store.store.clock() > budget['deadline']
                or budget['reads'] >= min(self.store.policy.max_reads, budget.get('max_reads', self.store.policy.max_reads))
                or budget['chars'] >= min(self.store.policy.max_read_chars, budget.get('max_read_chars', self.store.policy.max_read_chars))):
            return None
        return {'reference': dict(reference), 'text': source_text(value), 'page_chars': page_chars,
            'remaining_reads': min(self.store.policy.max_reads, budget.get('max_reads', self.store.policy.max_reads)) - budget['reads'],
            'remaining_chars': min(self.store.policy.max_read_chars, budget.get('max_read_chars', self.store.policy.max_read_chars)) - budget['chars']}


class _GuardedHandler:
    def __init__(self, handler, session):
        self.handler, self.session = handler, session

    def __getattr__(self, name):
        return getattr(self.handler, name)

    def execute(self, *, call, context):
        try:
            self.session.guard_tool(self.handler)
        except AgentBoundaryError as exc:
            return {"status": "blocked", "code": exc.code,
                "followup_context": "必要任务资料尚未完整交接，该操作没有执行；先补读资料或向用户澄清。",
                "state_updates": {"information_gap": exc.code, "executed": False}}
        return self.handler.execute(call=call, context=context)


class _MaterialToolHost(ToolHost):
    def __init__(self, registry, *, host_id, session):
        super().__init__(registry, host_id=host_id)
        self.session = session

    def build_loop(self, **kwargs):
        loop = super().build_loop(**kwargs)
        # Preserve ToolHost's real capability-derived verifier before adding
        # the separate information gate, including legacy callers with None.
        loop.completion_gate = self.session.completion_gate(loop.completion_gate)
        return loop


class MaterialReadTool:
    tool_type = "task_material_read"
    agent_permission_class = "read"
    agent_progress_class = "observe"
    agent_observation_receipt_fields = ("material_read_receipt", "material_read_error")
    agent_completion_effects = ("read",)

    def __init__(self, session):
        self.session = session

    def build_prompt_instruction(self):
        return ("按宿主提供的引用读取保留版本。跨轮结果仅作历史观察。找已知原词用 find，首个命中直接返回原文，其余给位置。"
                "历史搜索问答，文件或命令回执搜索正文。用 field、next_offset 续读；继续搜索时沿用 find 和 next_match 的 field、offset。"
                "完整材料仍用 reference、offset、length 分页。")

    def tool_metadata(self):
        from types import SimpleNamespace
        return SimpleNamespace(input_schema={"type": "object", "additionalProperties": False,
            "properties": {"reference": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
                "length": {"type": "integer", "minimum": 1, "maximum": max(1, self.session.feedback_page_chars())},
                "find": {"type": "string", "minLength": 1, "maxLength": 256},
                "limit": {"type": "integer", "minimum": 1, "maximum": 3},
                "field": {"type": "string", "minLength": 1, "maxLength": 128},
                "version": {"type": "string", "minLength": 1, "maxLength": 256}},
            "required": ["reference"]})

    def normalize_call(self, call):
        if isinstance(call, Mapping):
            call = {k: v for k, v in call.items() if not str(k).startswith("_tool_") and k != "_native_tool_call"}
        allowed = {"type", "reference", "offset", "length", "permission_mode", "find", "limit", "field", "version"}
        if not isinstance(call, Mapping) or set(call) - allowed or not isinstance(call.get("reference"), str):
            return None
        for key, maximum in (("find", 256), ("field", 128), ("version", 256)):
            if key in call and (not isinstance(call[key], str) or not 1 <= len(call[key]) <= maximum):
                return None
        if "limit" in call and ("find" not in call or type(call["limit"]) is not int or not 1 <= call["limit"] <= 3):
            return None
        default = self.session.feedback_page_chars()
        if "find" in call or "field" in call:
            default = min(default, 1200)
        offset, length = call.get("offset", 0), call.get("length", default)
        if type(offset) is not int or offset < 0 or type(length) is not int or not 1 <= length <= self.session.store.policy.page_chars:
            return None
        if "find" in call and len(call["find"]) > length:
            return None
        return {"type": self.tool_type, "reference": call["reference"], "offset": offset, "length": length,
                **{key: call[key] for key in ("find", "limit", "field", "version") if key in call}}

    def execute(self, *, call, context):
        normalized = self.normalize_call(call)
        if normalized is None:
            return {"status": "error", "code": "material_read_range_invalid", "message": "补读参数无效。"}
        try:
            if normalized["length"] > self.session.feedback_page_chars():
                raise AgentBoundaryError("material_read_feedback_budget")
            receipt = self.session.read(**{k: v for k, v in normalized.items() if k != "type"}, for_model=True)
            self.session.checkpoint()
            return {"status": "ok", "followup_context": json.dumps(receipt, ensure_ascii=False),
                    "state_updates": {"material_read_receipt": {k: v for k, v in receipt.items() if k != "content"}}}
        except AgentBoundaryError as exc:
            return {"status": "error", "code": exc.code,
                "state_updates": {"material_read_error": exc.code},
                "followup_context": "该资料当前不可补读（" + exc.code + "）。可选资料可沿用已取得的回执；必需原文缺失时说明缺口。"}

    def _file_read_receipt(self, receipt):
        try:
            return self.session.store.verified_file_read(receipt.get("material_read_receipt"),
                task=self.session._bound_task(), still_authorized=self.session.still_authorized)
        except AgentBoundaryError:
            return {}

    def agent_verify_result(self, *, receipt, context):
        proof = self._file_read_receipt(receipt)
        if not proof or any(receipt.get(key) != proof[key] for key in
                            ("sha256", "bytes", "completion_targets", "read_complete")):
            return {"result_valid": False}
        return proof
