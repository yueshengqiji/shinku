"""Angelos 同任务工具批次的范围和上限。任务循环仍负责预算、入账和终态。"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from pathlib import PurePosixPath
import re
from threading import BoundedSemaphore, Event


MAX_TOOL_CALLS_PER_BATCH = 4
MAX_CONCURRENT_READS = 3
MAX_HOST_CONCURRENT_READS = 4
DOC_TOOL_CALL_SOFT_LIMIT = 16
_READ_TOOLS = frozenset({'workspace_info', 'workspace_read_lines'})
_READ_POOL = ThreadPoolExecutor(max_workers=MAX_HOST_CONCURRENT_READS, thread_name_prefix='angelos-read')
_READ_SLOTS = BoundedSemaphore(MAX_HOST_CONCURRENT_READS)
_READ_BATCH_STOPPED = ContextVar('angelos_read_batch_stopped', default=None)


@contextmanager
def workspace_read_slot():
    """串行、并行读取共用宿主配额；已取消的等待项获得空位后直接退出。"""
    with _READ_SLOTS:
        stopped = _READ_BATCH_STOPPED.get()
        if stopped is not None and stopped.is_set():
            from shinku.agent_runtime.contracts import AgentBoundaryError
            raise AgentBoundaryError('workspace_task_changed')
        yield


def tool_batch_enabled(context):
    from shinku.agent_runtime.reply_delivery import delivery_turn
    turn = delivery_turn(context)
    return turn is not None and turn.scope.session.startswith('angelos:')


def workspace_read_target(arguments, context):
    """只归一可信绑定内已知的路径。实际路径安全检查仍由原适配器执行。"""
    root = (context.get('angelos_workspace_binding') or {}).get('root')
    path = arguments.get('path')
    if not root or not isinstance(path, str) or not path.strip() or '\\' in path or '\x00' in path:
        return None
    root, path = PurePosixPath(root), PurePosixPath(path)
    if not path.is_absolute():
        path = root / path
    if path == root or not path.is_relative_to(root) or any(part in {'..', '.git'} for part in path.parts):
        return None
    return path


def parallel_read_batch(calls, handlers, policy, context):
    if len(calls) < 2 or any(call.name not in _READ_TOOLS for call in calls):
        return False
    from shinku.agent_runtime.reply_delivery import delivery_turn
    turn = delivery_turn(context)
    # 旧宿主没有登记线程的入口时沿用串行执行，避免创建无人排空的后台读取。
    if not callable(getattr(getattr(turn, 'service', None), 'angelos_submit_read', None)):
        return False
    targets = set()
    for call in calls:
        target_for = getattr(handlers.get(call.name), 'agent_parallel_read_target', None)
        if not callable(target_for) or (policy is not None and policy.requires_approval(call.name)):
            return False
        target = target_for(call.arguments, context)
        if target is None or target in targets:
            return False
        targets.add(target)
    return True


def read_batch(calls, start, execute, check, *, submit):
    """先启动三路，有空位再启动余项；任务线程负责登记，工作线程只读。"""
    stopped = Event()
    futures = []

    def execute_if_running(call):
        if not stopped.is_set():
            token = _READ_BATCH_STOPPED.set(stopped)
            try:
                return execute(call)
            finally:
                _READ_BATCH_STOPPED.reset(token)

    try:
        pending = set()
        while pending or len(futures) < len(calls):
            check()
            offset = len(futures)
            new = calls[offset:offset + MAX_CONCURRENT_READS - len(pending)]
            if new:
                start(new, bool(futures))
                for call in new:
                    future = submit(_READ_POOL, copy_context().run, execute_if_running, call)
                    futures.append(future)
                    pending.add(future)
            _, pending = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
        check()
        return [future.result() for future in futures]
    finally:
        # 已经运行的只读 I/O 可以自然返回；取消尚未开始的调用，丢弃迟到输出。
        stopped.set()
        for future in futures:
            future.cancel()


_DOC = re.compile(r'(?<![a-z])(?:docs|markdown|readme)(?![a-z])|\.md(?![a-z])|文档|说明书|笔记', re.I)
_EDIT = re.compile(r'写|整理|更新|补充|添加|修改|修复|修正|转写|记录|归档|放[进到入]|\b(?:write|edit|update|fix|add|record|revise)\b', re.I)
_INVESTIGATION = re.compile(r'调查|排查|调研|审计|诊断|重新核实|从头核实|分析原因|\b(?:investigate|diagnose|audit|research)\b', re.I)


def doc_discovery_limited(context, used):
    """软阈值只收窄明确的文档整理请求；调查任务继续使用原发现预算。"""
    if used < DOC_TOOL_CALL_SOFT_LIMIT or not tool_batch_enabled(context):
        return False
    requests = context.get('agent_task_state', {}).get('requests', [])
    text = requests[-1]['text'] if requests else ''
    return document_edit(text)


def document_edit(text):
    return bool(_DOC.search(text) and local_edit(text))


def local_edit(text):
    return bool(_EDIT.search(text) and not _INVESTIGATION.search(text))


DOC_DISCOVERY_GUIDANCE = '文档任务已达到 16 次工具调用。请停止扩搜，直接核对目标、写入并验收；需要的定点读取仍可用。'
