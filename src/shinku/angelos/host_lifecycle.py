"""独立宿主的停止/排空协议，不接管任务调度、取消、重试或业务结果。

阅读顺序：HostActivity 只守住停机时的新提交与准备观察；RequestGate 等 HTTP
使用者离开；HostLifetime 按 Workbench 公共协议排空后才逆序关闭自有资源。
超时保留全部借用中的资源，允许原所有者重试；清理错误不能覆盖调用者异常。
"""
from contextlib import contextmanager, ExitStack
from concurrent.futures import Future, wait
import asyncio
import contextvars
from dataclasses import dataclass
import logging
import math
import threading
import time

from .host_assembly import HostResources


class HostShutdownError(RuntimeError):
    def __init__(self, phase, failures=()):
        self.phase, self.failures = phase, tuple(failures)
        super().__init__('host_shutdown_' + phase)


def deadline_for(timeout):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 <= timeout <= 3600:
        raise ValueError('invalid_host_shutdown_timeout')
    return time.monotonic() + timeout


def remaining(deadline):
    return max(0., deadline - time.monotonic())


class HostActivity:
    """只在停止提交后拒绝新业务；在途 run/inspect/cancel 仍走原授权。

    与 Service._submit 同持 service._lock，先完成已取得锁的派发，再封住新派发。
    不把停止标记写到持久化权限，也不使既有 grant.still_authorized 失效。
    """
    def __init__(self, host):
        self.host = host
        self.stopping = False
        self.condition = threading.Condition()
        self.observations = 0
        self.read_jobs = set()
        self.reads_closed = False

    def submit_read(self, pool, *args):
        """登记与入队共用排空锁。取消排队项或线程实际退出时，Future 都会触发销账。"""
        with self.condition:
            if self.reads_closed:
                raise HostShutdownError('stopping')
            future = pool.submit(*args)
            self.read_jobs.add(future)
            future.add_done_callback(self._finish_read)
            return future

    def _finish_read(self, future):
        with self.condition:
            self.read_jobs.discard(future)
            self.condition.notify_all()

    def authorizer(self, original):
        return AdmissionAuthorization(self, original)

    def stop_submissions(self):
        with self.host.service._lock:
            self.stopping = True

    @contextmanager
    def observation(self, runtime, binding):
        with self.host.service._lock, self.condition:
            if self.stopping or self.host.resources.closed:
                raise HostShutdownError('stopping')
            self.observations += 1
        try:
            with runtime.bind_task(binding):
                yield
        finally:
            with self.condition:
                self.observations -= 1
                self.condition.notify_all()

    def idle(self, deadline):
        service = self.host.service
        # get() 的内部锁和观察器锁也计入期限；只取原状态快照，不改调度记录。
        with ExitStack() as locks:
            for lock in (service._lock, self.condition, self.host.reasoning_view.lock, service.coordinator._lock):
                if not lock.acquire(timeout=remaining(deadline)):
                    return False
                locks.callback(lock.release)
            rows = [service.coordinator.get(tid) or {} for tid in service._sessions]
            idle = not (self.read_jobs or self.observations or self.host.reasoning_view.active_calls or any(
                row.get('worker_active') or row.get('status') in {'queued', 'running', 'waiting_background'}
                for row in rows))
            if idle and self.stopping:
                self.reads_closed = True
            return idle

    def drain(self, deadline):
        # 提交可能正持有服务锁；等待锁也必须计入同一关闭期限。
        lock = self.host.service._lock
        if not lock.acquire(timeout=remaining(deadline)):
            return False
        try:
            self.stopping = True
        finally:
            lock.release()
        while not self.idle(deadline):
            if not remaining(deadline):
                return False
            with self.condition:
                self.condition.wait(min(.02, remaining(deadline)))
        return True


@dataclass(frozen=True)
class AdmissionAuthorization:
    """可审查的单层停机门；original 保留原能力/四档/委托链，平时逐次原样转交。"""
    activity: HostActivity
    original: object

    def __call__(self, scope, task, operation):
        if self.activity.host.resources.closed or self.activity.host.resources.closing or (
                self.activity.stopping and operation in {'submit', 'resume', 'supplement'}):
            return None
        return self.original(scope, task, operation)


class RequestWork:
    """一次已准入请求的线程作业所有者；HTTP退出只封住新登记，不释放旧作业。

    登记先于executor入队，覆盖排队尚未开始的窗口；仅真实同步函数的finally撤销
    登记。取消await不会取消executor Future，也不会把仍借用数据库的线程算作完成。
    """
    def __init__(self, gate):
        self.gate, self.closed = gate, False

    async def run(self, function, *args, **kwargs):
        gate, token = self.gate, object()
        with gate.condition:
            if self.closed:
                raise HostShutdownError('request_closed')
            gate._jobs[token] = None

        def finished():
            with gate.condition:
                gate._jobs.pop(token, None)
                gate.condition.notify_all()

        try:
            context = contextvars.copy_context()
            def invoke():
                try:
                    return context.run(function, *args, **kwargs)
                except BaseException as exc:
                    # 已断开的调用者无法接收结果，仍记录故障类型；连接尚在时原异常
                    # 继续经Future抛给原调用方，不将读取失败伪装为成功或触发业务重试。
                    logging.getLogger(__name__).warning('request_thread_failed:%s', type(exc).__name__)
                    raise
                finally:
                    finished()
            future = asyncio.get_running_loop().run_in_executor(None, invoke)
        except BaseException:
            # executor拒绝提交时没有工作线程负责finally，幂等撤销预登记。
            finished()
            raise
        with gate.condition:
            if token in gate._jobs:
                gate._jobs[token] = future
        # 请求取消后仍取走完成Future的异常，避免无人领取警告；上方已记录类型，
        # 这不改变正常await的异常，也不提前释放作业登记。
        future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await asyncio.shield(future)


async def request_thread(request, function, *args, **kwargs):
    """显式接入请求所属同步作业；没有本宿主scope的旧调用方保持to_thread行为。"""
    work = getattr(request, 'scope', {}).get('angelos_request_work')
    if work is None:
        return await asyncio.to_thread(function, *args, **kwargs)
    if not isinstance(work, RequestWork):
        raise TypeError('host_request_work_required')
    return await work.run(function, *args, **kwargs)


class RequestGate:
    """同时排空HTTP及显式登记的线程作业；自然断线不代表同步I/O已经退出。"""
    def __init__(self):
        self.condition = threading.Condition()
        self.stopping = False
        self.closed = False
        self.allow_delegation = False
        self.stop_event = threading.Event()
        self.active = 0
        self._jobs = {}

    @property
    def pending_jobs(self):
        with self.condition:
            return len(self._jobs)

    def stop(self, *, final=True):
        with self.condition:
            self.stopping = True
            self.stop_event.set()
            self.closed = self.closed or final

    def drain(self, deadline, *, final=True):
        self.stop(final=final)
        with self.condition:
            return self.condition.wait_for(lambda: self.active == 0 and not self._jobs, remaining(deadline))

    async def serve(self, app, scope, receive, send):
        if scope['type'] != 'http':
            return await app(scope, receive, send)
        with self.condition:
            admitted = not self.stopping or (not self.closed and self.allow_delegation
                                             and scope.get('path') == '/angelos/host/v1')
            if admitted:
                self.active += 1
                work = RequestWork(self)
        if not admitted:
            from starlette.responses import JSONResponse
            return await JSONResponse({'ok': False, 'reason': 'host_stopping'}, status_code=503)(scope, receive, send)
        try:
            # 该字段由可信 ASGI 装配提供，不由 HTTP 头/查询参数或模型控制。
            await app(dict(scope, angelos_shutdown=self.stop_event, angelos_request_work=work), receive, send)
        finally:
            with self.condition:
                work.closed = True
                self.active -= 1
                self.condition.notify_all()


class RequestGateMiddleware:
    def __init__(self, app, *, gate):
        self.app, self.gate = app, gate

    async def __call__(self, scope, receive, send):
        await self.gate.serve(self.app, scope, receive, send)


class DelegationIngress:
    """排空期间保留原任务续租/回执通道；认证、签名、租约与权限仍归原 Gateway。

    新业务在进入原 dispatch 前拒绝，不能写入新委托输入。任务排空后 HTTP 门
    再整体关闭，等待已经进入的只读/回执请求离开，才可释放借用中的数据库。
    """
    _continuing = frozenset({'renew', 'status', 'result', 'cancel', 'revoke',
        'file_deliveries', 'file_payload', 'file_receipt', 'context', 'handoff', 'details', 'messages', 'summary'})

    def __init__(self, original, gate):
        self.original, self.gate = original, gate

    def authenticate(self, host, credential):
        return self.original.authenticate(host, credential)

    def dispatch(self, host, payload):
        if self.gate.stopping and (not isinstance(payload, dict) or payload.get('operation') not in self._continuing):
            from shinku.agent_runtime.contracts import AgentBoundaryError
            raise AgentBoundaryError('host_stopping')
        return self.original.dispatch(host, payload)


class HostLifetime:
    """工厂唯一关闭者；资源通过 own 显式转交，传入 host 默认仅借用。

    app lifespan 只排空并关闭工作台，外层 factory/CLI 才释放自有资源。旧工厂
    没有交出 runtime/任务库所有权时，本类不会猜测或关闭这些对象。
    """
    def __init__(self, host=None, *, timeout=60.):
        deadline_for(timeout)
        self.host, self.timeout = None, timeout
        self.resources = HostResources()
        self.gate = RequestGate()
        self.workbench = None
        self._lock = threading.RLock()
        self._drained = False
        self.phase = 'open'
        self.last_error = None
        self._stages = {}
        self.original_exception = None
        self._exit_error = None
        if host is not None:
            self.attach_host(host)

    def own(self, name, resource, close=None):
        return self.resources.own(name, resource, close)

    def attach_host(self, host, *, owned=False):
        if self.host is not None and self.host is not host:
            raise ValueError('host_lifetime_conflict')
        self.host = host
        # 在途 service 的授权链仍持有 host；即使调用者丢弃超时异常，原上下文
        # 工厂也不能因 GC 提前执行 finally。完成关闭后才撤掉这个所有权引用。
        host.__dict__.setdefault('_lifetime_owners', set()).add(self)
        if owned:
            def close_host():
                failures = host.close()
                if failures:
                    raise HostShutdownError('host_resources', failures)
            self.own('host', host, close_host)
        return host

    def attach_workbench(self, workbench):
        if self.workbench is not None and self.workbench is not workbench:
            raise ValueError('host_workbench_lifetime_conflict')
        self.workbench = workbench

    def _wait(self, phase, action):
        self.phase = phase
        if action() is not True:
            raise HostShutdownError(phase)

    def _once(self, phase, action, deadline):
        """有界等待不可取消的同步阶段；超时保留唯一 Future 和所有借用资源。

        最后刷新、maintenance.stop 和 SDK close 可能等待磁盘/外部内部锁。这里
        不取消后台调用、不重复启动同一步；下一次 shutdown 等待同一 Future。
        成功的最后观察即使后续归档超时也不重做；明确失败才允许显式重试。
        """
        self.phase = phase
        future = self._stages.get(phase)
        if future is None:
            future = self._stages[phase] = Future()
            def run():
                try:
                    future.set_result(action())
                except BaseException as exc:
                    future.set_exception(exc)
            # 非daemon线程保留资源所有者；调用方超时返回不等于强杀这个阶段。
            try:
                threading.Thread(target=run, name='angelos-close-' + phase, daemon=False).start()
            except BaseException:
                self._stages.pop(phase, None)
                raise
        done, _ = wait((future,), timeout=remaining(deadline))
        if not done:
            raise HostShutdownError(phase)
        try:
            return future.result()
        except BaseException:
            self._stages.pop(phase, None)
            raise

    def shutdown(self, *, timeout=None, close_resources=True):
        """同一 deadline 贯穿排空；失败不进入最终 close，可由所有者显式重试。"""
        deadline = deadline_for(self.timeout if timeout is None else timeout)
        if not self._lock.acquire(timeout=remaining(deadline)):
            raise HostShutdownError('concurrent_close')
        try:
            try:
                if not self._drained:
                    self._wait('requests', lambda: self.gate.drain(deadline, final=False))
                    maintenance = getattr(self.host, 'maintenance', None)
                    if maintenance is not None:
                        stopped = self._once('maintenance', maintenance.stop, deadline)
                        if stopped is False:
                            self._stages.pop('maintenance', None)
                            raise HostShutdownError('maintenance')
                    workbench = self.workbench
                    if workbench is not None:
                        self.phase = 'workbench_protocol'
                        required = ('stop_inputs', 'drain_inputs', 'drain_observers', 'observe_final', 'drain_archives')
                        if any(not callable(getattr(workbench, method, None)) for method in required):
                            raise HostShutdownError('workbench_protocol')
                        workbench.stop_inputs()
                        self._wait('inputs', lambda: workbench.drain_inputs(remaining(deadline)))
                    activity = getattr(self.host, 'activity', None)
                    if activity is not None:
                        self._wait('tasks', lambda: activity.drain(deadline))
                    self._wait('final_requests', lambda: self.gate.drain(deadline))
                    if workbench is not None:
                        self._wait('observers', lambda: workbench.drain_observers(remaining(deadline)))
                        self._once('final_observation', workbench.observe_final, deadline)
                        self._wait('archives', lambda: workbench.drain_archives(remaining(deadline)))
                        self.phase = 'workbench_close'
                        workbench.close()
                    self._drained = True
                if close_resources:
                    failures = self._once('resources', self.resources.close, deadline)
                    if failures:
                        raise HostShutdownError('resources', failures)
                self.phase = 'closed' if close_resources else 'drained'
                self.last_error = None
                self._exit_error = None
                if close_resources and self.host is not None:
                    self.host._lifetime_owners.discard(self)
                if close_resources:
                    self.original_exception = None
            except BaseException as exc:
                self.last_error = (self.phase, type(exc).__name__)
                exc.host_lifetime = self
                raise
        finally:
            self._lock.release()

    def finish(self, original=None, *, close_resources=True):
        if original is not None and self.original_exception is None:
            self.original_exception = original
        try:
            # ASGI、CLI、原工厂可能依次退出；自动收尾的第一次失败不能变成
            # 多轮完整期限重试。只有显式 shutdown 才继续等待已保留的所有者。
            if self._exit_error is not None:
                raise self._exit_error
            self.shutdown(close_resources=close_resources)
        except BaseException as exc:
            self._exit_error = exc
            exc.host_lifetime = self
            if original is None:
                raise
            if original is exc:
                return
            note = 'host_cleanup_failed:' + self.phase + ':' + type(exc).__name__
            original.add_note(note)
            original.host_lifetime = self
            logging.getLogger(__name__).warning('%s', note)

    def enter_factory(self, context):
        """上下文工厂的退出也受成功排空门控制，不能让外层 ExitStack 提前关库。

        原调用异常作为 __exit__ 参数保留；返回值不吞掉调用者异常。排空失败时
        上下文仍由 resources 持有，异常上的 host_lifetime 允许原所有者继续排空。
        """
        host = context.__enter__()
        def close():
            original = self.original_exception
            context.__exit__(type(original) if original is not None else None, original,
                             original.__traceback__ if original is not None else None)
        self.own('factory_context', context, close)
        return host

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.finish(value)
        return False
