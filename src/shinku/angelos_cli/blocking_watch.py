"""逐行终端的前台观察。按切片读取同一任务，显式超时或取消观察时交还输入。"""
import json
import time

from .client import CLIError, retryable_observation
from .display import notice


# 观察续接策略：底层 session.watch 按有限切片等待，避免无限阻塞导致 --wait-timeout、
# 心跳与停滞提示不可达；短暂网络失败自动续接，持续读失败仍受用户指定的等待上限约束。
WATCH_SLICE_SECONDS = 30.0
WATCH_RESUME_INTERVAL = 1.0
WATCH_RETRY_DELAY = 2.0
WATCH_HEARTBEAT_SECONDS = 60.0
WATCH_STALL_SECONDS = 120.0
WATCH_IDLE_STATUS = {'completed', 'partial', 'failed', 'cancelled', 'canceled', 'idle'}


def _watch_fingerprint(observed):
    """提取活动轮次的稳定观察指纹，用于判断状态是否确有推进。

    仅比较状态、阶段、修订号、任务版本、进展摘要与待确认项等稳定字段，
    避免长任务正常推进时仍误报「状态无变化」。
    """
    if not isinstance(observed, dict):
        return None
    progress = observed.get('progress') if isinstance(observed.get('progress'), dict) else {}
    snapshot = progress.get('snapshot') if isinstance(progress.get('snapshot'), dict) else {}
    task = observed.get('task') if isinstance(observed.get('task'), dict) else {}
    approvals = observed.get('pending_approvals')
    approval_ids = tuple(
        row.get('id') if isinstance(row, dict) else str(row)
        for row in (approvals if isinstance(approvals, list) else ())
    )
    return (
        observed.get('status'),
        observed.get('phase'),
        observed.get('reason'),
        observed.get('text'),
        observed.get('question'),
        approval_ids,
        progress.get('label'),
        progress.get('summary'),
        progress.get('headline'),
        snapshot.get('ledger_status'),
        snapshot.get('attempt'),
        snapshot.get('revision'),
        snapshot.get('phase'),
        snapshot.get('step'),
        snapshot.get('summary'),
        snapshot.get('updated_at'),
        task.get('status'),
        task.get('attempt'),
        task.get('version'),
        task.get('updated_at'),
    )


def approve_prompt(session, value, pending):
    for row in pending:
        notice(f"待批准工具 {row['tool']} · 尝试 {row['attempt']} · ID {row['id']}")
        notice(json.dumps(row['arguments'], ensure_ascii=False, indent=2))
        decision = input('批准本次调用？[y 批准 / n 拒绝 / Enter 返回会话] ').strip().lower()
        if decision not in {'y', 'n'}:
            return False
        session.approve(value, row, 'approve' if decision == 'y' else 'deny')
    return True


def watch_turn(session, value, *, timeout, cursor, on_pause):
    """游标由当前聊天持有并跨切片复用。on_pause 让聊天入口可以用空回车接回观察。"""
    try:
        return _watch_slices(session, value, timeout=timeout, cursor=cursor, on_pause=on_pause)
    except KeyboardInterrupt:
        # 用户可在网络退避期间离开；即便宿主仍离线也要交还输入。
        try:
            latest = session.observe(value['conversation_id'], value['turn_id'])
        except CLIError as exc:
            if not retryable_observation(exc):
                raise
            latest = value
        if latest['active']:
            on_pause()
            notice('已断开观察，后台任务继续；按 Enter 或输入 /watch 恢复观察，/cancel 才取消。', 'warn')
        return latest


def _watch_slices(session, value, *, timeout, cursor, on_pause):
    # 观察是可恢复的只读通道：按有限切片调用 session.watch，使外层心跳、停滞检测与
    # --wait-timeout 均可达；到达等待上限或 Ctrl-C 只交还输入，绝不取消或重提任务。
    now = time.monotonic()
    started = now
    last_heartbeat = now
    last_change = now
    last_stall_notice = 0.0
    last_fingerprint = _watch_fingerprint(value)
    last_observed = value
    # timeout<=0 或 None 表示不设自动等待上限，但仍按切片维持心跳与停滞检测。
    wait_limit = float(timeout) if (timeout is not None and timeout > 0) else None
    deadline = (started + wait_limit) if wait_limit is not None else None
    last_error = ''

    def _timeout_notice():
        # 超时返回仅交还前台输入，通知聊天入口已暂停观察，确保用户按 Enter 或 /watch 即可恢复观察。
        on_pause()
        limit_label = f'{int(wait_limit)}s' if wait_limit.is_integer() else f'{wait_limit:g}s'
        notice(
            f'本次观察已达 --wait-timeout（{limit_label}），后台任务继续运行未取消；'
            '按 Enter 或输入 /watch 继续观察，/cancel 才取消。',
            'warn',
        )

    while True:
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            _timeout_notice()
            return last_observed

        # 单次底层等待切片受默认切片、心跳/停滞周期与剩余总超时共同约束。
        slice_candidates = [WATCH_SLICE_SECONDS]
        if WATCH_HEARTBEAT_SECONDS and WATCH_HEARTBEAT_SECONDS > 0:
            slice_candidates.append(WATCH_HEARTBEAT_SECONDS)
        if WATCH_STALL_SECONDS and WATCH_STALL_SECONDS > 0:
            slice_candidates.append(WATCH_STALL_SECONDS)
        if deadline is not None:
            slice_candidates.append(max(0.001, deadline - now))
        slice_timeout = min(val for val in slice_candidates if val and val > 0)

        try:
            observed = session.watch(
                value['conversation_id'],
                value['turn_id'],
                timeout=slice_timeout, cursor=cursor,
                approval_handler=lambda v, p: approve_prompt(session, v, p),
            )
        except CLIError as exc:
            if not retryable_observation(exc):
                raise
            if not last_error:
                confirmation = getattr(session, 'last_confirmation', None)
                detail = ''
                if confirmation and confirmation[:2] == (value['conversation_id'], value['turn_id']):
                    _, _, when, facts = confirmation
                    detail = (f" 上次确认 {when} · {facts['ledger_status']} · "
                              f"attempt={facts['attempt']} rev={facts['revision']}。")
                notice(f'观察连接暂不可用（{exc.code}），正在自动重连。' + detail, 'warn')
            last_error = exc.code
            delay = WATCH_RETRY_DELAY
            if deadline is not None:
                delay = min(delay, max(0, deadline - time.monotonic()))
            time.sleep(delay)
            continue

        if last_error:
            notice('观察已恢复。')
            last_error = ''
        last_observed = observed
        if not observed['active']:
            return observed

        now = time.monotonic()
        fingerprint = _watch_fingerprint(observed)
        if fingerprint != last_fingerprint or observed.get('status') in WATCH_IDLE_STATUS:
            last_fingerprint = fingerprint
            last_change = now
            last_stall_notice = 0.0

        if WATCH_HEARTBEAT_SECONDS and (now - last_heartbeat) >= WATCH_HEARTBEAT_SECONDS:
            total_elapsed = now - started
            notice(
                f'[{total_elapsed / 60:.1f} 分钟] 本轮仍在执行 · 任务未取消 · '
                f"{observed['conversation_id']}/{observed['turn_id']}"
            )
            last_heartbeat = now

        if observed.get('status') not in WATCH_IDLE_STATUS:
            quiet = now - last_change
            if WATCH_STALL_SECONDS and quiet >= WATCH_STALL_SECONDS and quiet >= last_stall_notice + WATCH_STALL_SECONDS:
                last_stall_notice = quiet
                notice(
                    f'[{quiet / 60:.1f} 分钟] 状态无变化（{observed.get("status")}）· 任务未取消；'
                    '观察继续，/cancel 才取消。',
                    'warn',
                )

        if deadline is not None and now >= deadline:
            _timeout_notice()
            return observed

        pause = min(WATCH_RESUME_INTERVAL, slice_timeout) if WATCH_RESUME_INTERVAL > 0 else 0.0
        if deadline is not None:
            pause = min(pause, max(0.0, deadline - time.monotonic()))
        if pause > 0:
            time.sleep(pause)
