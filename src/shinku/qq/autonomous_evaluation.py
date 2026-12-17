"""普通自主插话的单轮调用预算，不改变明确请求和已确认的连续互动。

预算仍由现有 TaskBudget 在 SDK create 前执行；本模块只收紧可选插话的档位。
普通插话一次主生成和一次归属审查共享两次请求。选图是宿主声明的独立过渡；
只有来源核验后确需附图答复，才在原显式额度内增加一次请求，整轮最多三次。
注意力状态由入站跟踪器持有，桥接器只通过宿主绑定的回执通知开始和结束。
"""

from contextlib import contextmanager, nullcontext
from typing import Any

from shinku.agent.budget import TaskBudget, current_task_budget


_CONTINUATION_SIGNALS = frozenset({
    "bot_thread", "reply_chain", "participating_followup", "own_image_question",
})
_CONTINUATION_REASONS = frozenset({
    "bot_thread_followup", "reply_to_delivered_bot_message", "participating_followup", "own_image_followup",
})


def is_optional_interjection(turn: Any) -> bool:
    """参与/引用证据沿用既有宿主信号；模型正文不能将自己升级为明确受话。"""
    # 整批 signals 可能来自另一位成员，调度器以主消息的准入理由绑定豁免。
    # 保留旧受信适配器只提供 signals 时的兼容；标准调度器总会提供 reason。
    reason = str(getattr(turn, "attention_reason", "") or "")
    continuing = reason in _CONTINUATION_REASONS if reason else bool(
        _CONTINUATION_SIGNALS.intersection(getattr(turn, "attention_signals", ())))
    return (
        getattr(turn, "conversation_type", "") in {"group", "guild"}
        and getattr(turn, "attention_mode", "") == "autonomous"
        and not continuing
    )


class AutonomousModelBudget(TaskBudget):
    """共享原计量边界，额外限制每种逻辑调用只进入一次、每次只派发一次。"""

    def __init__(self, limits=None):
        values = dict(limits or {})
        maximum = values.get("max_requests")
        if maximum is not None and (type(maximum) is not int or maximum < 1):
            raise ValueError("invalid_task_budget")
        values["max_requests"] = min(2, maximum) if maximum is not None else 2
        # 只计量的任务档位不能混入有限档位；可选插话使用原有限默认值补齐。
        for key, default in (("max_tokens", 4000000), ("max_tools", 256),
                             ("max_active_seconds", 7200.0)):
            if values.get(key) is None:
                values[key] = default
        super().__init__(**values)
        self.logical_calls = {"main": 0, "review": 0}
        self.blocked_calls = 0
        self.sdk_requests = 0
        self.requests_by_kind = {"main": 0, "review": 0, "other": 0}
        self._call_kind = "other"
        self._call_start = 0
        self._call_sdk_start = 0
        self._call_active = False
        self._host_request_limit = maximum
        self._visual_enabled = False
        self.visual_calls = 0
        self.visual_requests = 0
        self._visual_answer_admitted = False

    def prepare_visual_selection(self):
        """仅宿主在有合法候选时声明过渡；重复进入不能重置调用或派发计数。"""
        with self._lock:
            if self.logical_calls["main"] or self._call_active:
                self._deny("autonomous_model_call_limit")
            self._visual_enabled = True

    def admit_visual_answer(self):
        """来源与图片已就绪后允许一次主答复，仍保留归属审查和更小的外层上限。"""
        with self._lock:
            if not self._visual_enabled or self.visual_calls != 1 or self._visual_answer_admitted or self.reason:
                self._deny("autonomous_model_call_limit")
            self._visual_answer_admitted = True
            self.max_requests = min(3, self._host_request_limit) if self._host_request_limit is not None else 3

    @contextmanager
    def model_call(self, options, *, phase=""):
        key = str(options.get("prompt_cache_key") or "")
        kind = "visual" if phase == "visual_selection" else "review" if key.endswith(":group-attribution:v1") else "main"
        with self._lock:
            used = self.visual_calls if kind == "visual" else self.logical_calls[kind]
            if used or self.reason or kind == "visual" and not self._visual_enabled:
                self.blocked_calls += 1
                self._deny("autonomous_model_call_limit")
            if kind == "visual":
                self.visual_calls += 1
            else:
                self.logical_calls[kind] += 1
            self._call_start = self.requests
            self._call_sdk_start = self.sdk_requests
            self._call_active = True
            self._call_kind = kind
        try:
            yield
        finally:
            with self._lock:
                self._call_active = False
                self._call_kind = "other"

    def reserve_request(self, payload):
        with self._lock:
            if self._call_active and self.requests > self._call_start:
                self.blocked_calls += 1
                self._deny("autonomous_model_attempt_limit")
            return super().reserve_request(payload)

    def reserve_sdk_attempt(self):
        """最终派发门覆盖解除任务预算的附加调用；只计真正走到 SDK create 的尝试。"""
        with self._lock:
            if (self.reason or self.sdk_requests >= self.max_requests or
                    self._call_active and self.sdk_requests > self._call_sdk_start):
                self.blocked_calls += 1
                self._deny("autonomous_model_attempt_limit")
            self.sdk_requests += 1
            if self._call_kind == "visual":
                self.visual_requests += 1
            else:
                self.requests_by_kind[self._call_kind] += 1


def model_call_scope(options, *, phase=""):
    budget = current_task_budget()
    return budget.model_call(options, phase=phase) if isinstance(budget, AutonomousModelBudget) else nullcontext()


def evaluation_feedback(turn, phase, **details):
    """只调用受信调度器装配的回执；开始回执故障时拒绝本次可选消耗。"""
    observer = getattr(turn, "evaluation_observer", None)
    if not callable(observer):
        return ""
    try:
        return str(observer(phase, **details) or "")
    except Exception:
        return "autonomous_evaluation_unavailable"
