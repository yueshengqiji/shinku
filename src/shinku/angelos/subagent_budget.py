"""子代理独立计数并同步扣减父任务预算；不把新子任务当成新的总额度。"""
import time

from shinku.agent.budget import TaskBudget


class Reservation(int):
    """两个预算可有不同保守预留；回执分别冲销各自的预留数。"""


class LinkedBudget(TaskBudget):
    def __init__(self, own, parent, persist):
        super().__init__(**{k: getattr(own, k) for k in
            ('max_requests', 'max_tokens', 'max_tools', 'max_active_seconds')}, managed=True, profile='subagent')
        self.absorb_prior(own.snapshot())
        self.parent, self.persist = parent, persist
        self.charged_seconds = self.active_seconds

    def charge_time(self):
        if not hasattr(self, 'parent'):
            return
        with self._lock:
            elapsed = self.active_seconds + (time.monotonic() - self._started if self._depth else 0)
            delta = max(0, elapsed - self.charged_seconds)
            self.charged_seconds = elapsed
        with self.parent._lock:
            self.parent.active_seconds += delta

    def stop_reason(self):
        self.charge_time()
        return super().stop_reason() or (self.parent.stop_reason() if hasattr(self, 'parent') else '')

    def reserve_request(self, payload):
        # 不足时保留保守预留但不执行 SDK；父预算和各子预算分别核验。
        own = super().reserve_request(payload)
        try:
            parent = self.parent.reserve_request(payload)
        finally:
            self.persist()
        reservation = Reservation(own)
        reservation.parent = parent
        return reservation

    def reconcile(self, reservation, response):
        super().reconcile(reservation, response)
        self.parent.reconcile(reservation.parent, response)
        self.persist()

    def use_tool(self):
        super().use_tool()
        try:
            self.parent.use_tool()
        finally:
            self.persist()

    def tool_remaining(self):
        own = super().tool_remaining()
        parent = self.parent.tool_remaining() if hasattr(self, 'parent') else None
        return min(v for v in (own, parent) if v is not None)

    def snapshot(self):
        self.charge_time()
        return super().snapshot()
