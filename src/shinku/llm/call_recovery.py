"""一次模型决策的有界请求恢复；不运行工具、不重建主循环或重新开始任务。

planner_protocol提供响应观察选项、取消检查和进度接收器；原传输层在当前
作用域使用同一份物理请求额度。每次重试仍由原TaskBudget与请求账本计量。
摘要的每个分段独立计量与退避，外层决策的剩余额度和输入不随摘要重试改变。
"""
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
import time

from .native_messages import NativeProtocolError
from .response_protocol import observe_response, response_failure_kind


@dataclass(frozen=True)
class ModelRecoveryPolicy:
    max_attempts: int = 5
    recovery_seconds: float | None = None
    empty_delays: tuple = (1.0, 3.0, 6.0, 10.0)
    transient_delays: tuple = (2.0, 5.0, 10.0, 20.0)
    prompt_jitter: bool = True
    allow_fallback_model: bool = True

    def __post_init__(self):
        import math
        if (type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 8
                or (self.recovery_seconds is not None and (not math.isfinite(self.recovery_seconds)
                    or not 0 < self.recovery_seconds <= 300))
                or any(not values or any(not math.isfinite(v) or v < 0 for v in values)
                       for values in (self.empty_delays, self.transient_delays))):
            raise ValueError('invalid_model_recovery_policy')


class RecoveryInterrupted(NativeProtocolError):
    """让宿主取消/预算异常穿过SDK解析层，再恢复原异常供原执行器处理。"""


_active = ContextVar('model_decision_recovery', default=None)


def active_recovery():
    from .context_compaction import is_summary_call
    session = _active.get()
    return session if session is not None and session.summary == is_summary_call() else None


class RecoverySession:
    """只持有本步的请求次数和截止时间；不保存权限、模型正文或任务副作用。"""
    def __init__(self, policy, check, notify, *, clock=None, sleep=None):
        from .context_compaction import is_summary_call
        self.summary = is_summary_call()
        self.policy, self.check, self.notify = policy, check, notify
        self.clock, self.sleep = clock or time.monotonic, sleep or time.sleep
        self.attempt_budget = {'remaining': policy.max_attempts}
        self.deadline = None
        self.last_failure = None
        self.empty_retry_count = 0
        self.can_park = False
        self.model = ''
        self.failures = []

    @property
    def used(self):
        return self.policy.max_attempts - self.attempt_budget['remaining']

    @property
    def prompt_jitter(self) -> bool:
        """是否在空返回重试时启用提示词扰动。"""
        return bool(getattr(self.policy, 'prompt_jitter', True))

    @property
    def use_fallback_model(self) -> bool:
        """当同模型经历过空返回重试后仍返回空白，或尝试预算已近耗尽时，切换备选模型代跑。"""
        if not getattr(self.policy, 'allow_fallback_model', True):
            return False
        retries = getattr(self, 'empty_retry_count', 0)
        if retries >= 2:
            return True
        if retries >= 1 and self.attempt_budget.get('remaining', 0) <= 1:
            return True
        return False

    def check_active(self):
        if self.check:
            try:
                self.check()
            except Exception as exc:
                raise RecoveryInterrupted('model_recovery_interrupted') from exc

    def emit(self, status, **values):
        if self.notify:
            try:
                self.notify({'status': status, 'attempt': self.used,
                             'maximum': self.policy.max_attempts, 'model': self.model, **values})
            except Exception:
                pass  # 展示异常不能把有效模型结果变成失败或额外重试。

    def check_route(self, bundle):
        if self.can_park and bundle is not None:
            self.model = bundle.model
            from .model_wait import local_endpoint, reachable, parked
            endpoint = local_endpoint(bundle.client)
            if endpoint and not reachable(endpoint):
                raise parked(self, 'network', 2, endpoint)

    def before_send(self):
        self.check_active()
        if self.deadline is not None and self.clock() >= self.deadline:
            raise TimeoutError('model_recovery_deadline')

    def wait(self, observation):
        failure = response_failure_kind(observation)
        self.last_failure = failure
        if failure == 'output_empty':
            self.empty_retry_count += 1
        metadata = observation.call_failure
        category = metadata.get('category', '')
        connection = {'ConnectionError', 'APIConnectionError', 'ConnectError', 'ReadError',
                      'WriteError', 'NetworkError', 'RemoteProtocolError', 'ProxyError'}
        retry = ((failure == 'output_empty' and not self.summary) or failure in {'call_timeout', 'call_failed'}
                 and (category in {'request_timeout', 'rate_limit', 'service_unavailable', 'stream_interrupted'}
                    or not category and (failure == 'call_timeout'
                        or connection.intersection(metadata.get('exception_types', [])))))
        if failure and self.used:
            self.failures.append({'attempt': self.used, 'model': self.model, 'reason': category or failure})
        if not retry or not self.used:
            if self.failures:
                self.emit('stopped', reason=failure, category=category, failures=self.failures)
            return False
        window = self.policy.recovery_seconds
        # 无工作台的同步调用不能持有线程等待很长的 Retry-After，保留原同步窗口。
        # 单个摘要请求本身就可能耗尽 120 秒；分段按物理次数与原任务预算收口。
        if window is None and not self.can_park and not self.summary:
            window = 60.
        if self.deadline is None and window is not None:
            self.deadline = self.clock() + window
        delays = self.policy.empty_delays if failure == 'output_empty' else self.policy.transient_delays
        delay = delays[min(self.used - 1, len(delays) - 1)]
        delay = max(delay, metadata.get('retry_after_seconds', 0))
        if self.attempt_budget['remaining'] <= 0 or (self.deadline is not None and self.clock() + delay >= self.deadline):
            self.emit('exhausted', reason=failure, category=category, failures=self.failures)
            return False
        self.emit('waiting', reason=failure, category=category,
                  next_attempt=self.used + 1, delay_seconds=delay,
                  jitter=failure == 'output_empty', empty_retries=self.empty_retry_count)
        if self.can_park and delay > 0 and self.deadline is None:
            from .model_wait import parked
            raise parked(self, 'backoff', delay)
        until = self.clock() + delay
        while True:
            self.check_active()
            # 检查可能包含数据库/权限读取；返回时须重新取时钟，不能休眠负值。
            remaining = until - self.clock()
            if remaining <= 0:
                break
            if self.deadline is not None and self.clock() >= self.deadline:
                self.emit('exhausted', reason=failure, category=category, failures=self.failures)
                return False
            self.sleep(min(.25, remaining))
        if self.deadline is not None and self.clock() >= self.deadline:
            self.emit('exhausted', reason=failure, category=category, failures=self.failures)
            return False
        return True


def invoke_observed(call, *, options, policy=None, check=None, notify=None, clock=None, sleep=None, can_park=False, prior=None):
    """每次尝试独立观察；只把最终结果交回原解析流程，失败输出不追加工具历史。"""
    if policy is None:
        with observe_response(**options) as observation:
            return call(), observation
    if prior:
        # 同一步跨重启仍使用最初登记的物理额度，热更新的策略留给下一步。
        policy = replace(policy, max_attempts=prior['maximum'])
    session = RecoverySession(policy, check, notify, clock=clock, sleep=sleep)
    session.can_park = can_park
    if prior:
        session.attempt_budget['remaining'] -= prior['used']
        session.empty_retry_count = prior['empty_count']
        session.last_failure = prior['reason']
        session.failures = list(prior['failures'])
    token = _active.set(session)
    try:
        while True:
            session.check_active()
            # 第一次请求保持原超时；首次失败后才开始额外恢复窗口。
            from .runtime_transport import completion_deadline
            remaining = session.deadline - session.clock() if session.deadline is not None else None
            if remaining is not None and remaining <= 0:
                session.emit('exhausted', reason=response_failure_kind(observation), failures=session.failures)
                return response, observation
            with (completion_deadline(remaining) if remaining is not None else nullcontext()), observe_response(**options) as observation:
                response = call()
            failure = response_failure_kind(observation)
            # 已收到的有效摘要由压缩器先落盘，再检查取消；失败重试前必须检查。
            if failure or not session.summary:
                session.check_active()
            if not failure:
                if session.last_failure:
                    session.emit('recovered')
                return response, observation
            if not session.wait(observation):
                return response, observation
    except RecoveryInterrupted as exc:
        raise exc.__cause__
    finally:
        _active.reset(token)
        if notify:
            try:
                notify(None)
            except Exception:
                pass
