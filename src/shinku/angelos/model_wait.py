"""工作台监视线程唤醒等待同一模型决定的任务。取消、权限、预算仍由原服务持有。"""
import logging
import time

from shinku.agent_runtime.contracts import AgentScope, AgentBoundaryError
from shinku.llm.model_wait import reachable


class ModelWaitMonitor:
    def __init__(self, service, *, clock=time.time):
        self.service = service
        self.clock = clock
        self.probes = {}

    def tick(self):
        service = self.service
        now = self.clock()
        waits = service.coordinator.parked_model_tasks()
        keys = {(task_id, attempt) for task_id, _, _, attempt, _ in waits}
        self.probes = {key: value for key, value in self.probes.items() if key in keys}
        endpoints = {}
        for task_id, owner, session, attempt, wait in waits:
            try:
                self._poll(task_id, owner, session, attempt, wait, now, endpoints)
            except Exception:
                logging.getLogger(__name__).exception('模型等待检查失败，下次轮询继续')

    def _poll(self, task_id, owner, session, attempt, wait, now, endpoints):
        service = self.service
        key = task_id, attempt
        due, delay = self.probes.get(key, (wait['due'], 2))
        if now < due:
            return
        if wait['kind'] == 'network':
            endpoint = tuple(wait['endpoint'])
            if endpoint not in endpoints:
                endpoints[endpoint] = reachable(endpoint)
            if not endpoints[endpoint]:
                delay = min(60, 2 * delay)
                self.probes[key] = now + delay, delay
                return
        scope = AgentScope(owner, session)
        with service._lock:
            task = service.task_store.read_current(task_id, requester=owner, session=session)
            if (not task or task['execution_attempt'] != attempt or task.get('cancel_requested')
                    or task['status'] != 'waiting_background' or task.get('progress', {}).get('model_wait') != wait):
                service.coordinator.stop_model_wait(task_id, attempt, 'model_wait_checkpoint_changed')
                return
            if service.coordinator.wake_model_task(task_id, attempt):
                return
            # 重启只恢复此宿主已登记的决策。原接续门核验效果/授权；拒绝后留下明确的阻塞原因。
            try:
                service._resume(scope, service._handle(task), f'model-wait:{attempt}:{task["revision"]}', model_wait=wait)
            except AgentBoundaryError as exc:
                current = service._get(scope, task_id)
                if current['execution_attempt'] == attempt and current['status'] == 'waiting_background':
                    service._write(scope, task_id, attempt, lambda t: t.update(status='blocked', stop_reason=exc.code))
                    service.coordinator.stop_model_wait(task_id, attempt, exc.code)
