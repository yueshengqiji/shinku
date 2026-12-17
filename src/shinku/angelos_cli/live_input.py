"""常驻输入框的只读观察。网络读取在工作线程，提示框、Vim 和所有渲染共用前台。"""

import asyncio
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import json
import uuid
import time

from .code_view import with_patch_steps
from .client import CLIError, component, retryable_observation
from .display import emit, notice, safe_text, snapshot
from .inbox_receipts import requests, send_input
from .session import WatchCursor, render_progress

STATES = {
    "queued": "已排队",
    "sent": "已启动",
    "paused": "队列已暂停",
    "received": "宿主已收到",
    "provided": "模型已收到该指令",
    "undelivered": "任务结束前未交给模型",
    "withdrawn": "已撤回",
}


HISTORY_INTERVAL = 4.0


def needs_observation(value):
    return value and (value.get('active') or value.get('question') or value.get('status') == 'unknown')


def turn_key(value):
    return value['conversation_id'], value['turn_id'], value.get('attempt') or 1


def history_updates(session, cid, since):
    """分页期间固定起始游标。断线后重读同一窗口，界面消费后才推进游标。"""
    if since:
        rows = []
        cursor = ''
        try:
            while True:
                page = session.client.get(f'/conversations/{component(cid)}/history/changes',
                                          since=since, cursor=cursor)
                rows.extend(page['items'])
                cursor = page.get('next_cursor')
                if not cursor:
                    return rows, page, False
        except CLIError as exc:
            if exc.code != 'turn_cursor_expired':
                raise
    page = session.history(cid, limit=1)
    return page['items'], page, bool(since)


class LiveInput:
    def __init__(self):
        self.cursors = {}
        self.states = {}
        self.finished = set()
        self.approvals = {}
        self.sync_cursors = {}
        self.next_sync = {}
        self.errors = {}
        self.inbox_errors = {}
        self.controls = ThreadPoolExecutor(max_workers=2, thread_name_prefix="angelos-cli-control")
        self.cancels = {}

    def cancel(self, session, value):
        # 发送时冻结会话/轮次/尝试；用户切屏不会让后台写请求改指其他任务。
        cid, tid = value["conversation_id"], value["turn_id"]
        key = (cid, tid, value.get("attempt") or 1)
        if key not in self.cancels:
            api = f"/conversations/{component(cid)}/turns/{component(tid)}/cancel"
            self.cancels[key] = self.controls.submit(session.client.post, api, {"attempt": key[2]})
        notice("正在发送停止请求 · " + tid)
        return self.cancels[key]

    def control_results(self, cid):
        lines = []
        for key, future in list(self.cancels.items()):
            if key[0] == cid and future.done():
                del self.cancels[key]
                try:
                    future.result()
                    lines.append("宿主已接收停止请求 · " + key[1])
                except CLIError as exc:
                    lines.append("停止请求未确认 · " + key[1] + " · " + exc.code)
        return lines

    def snapshot(self, session, cid, value, since, sync, cached):
        # 历史发现外部发起和恢复的轮次；精确接口负责当前轮的实时执行回执。
        changed = {}
        target = value.get('turn_id') if value else None
        reset = False
        if sync:
            items, page, reset = history_updates(session, cid, since)
            since = page.get('sync_cursor')
            for row in items:
                tid = row['turn_id']
                turn = row.get('turn')
                if turn and not turn.get('progress_query'):
                    changed[tid] = snapshot(cid, turn)
                elif turn is None and tid == target:
                    target = None
            summary = page.get('summary') or {}
            active = (summary.get('activeTurn') or {}).get('turnId')
            latest = (summary.get('latestTurn') or {}).get('turnId')
            if active and (active in changed or not value or reset):
                target = active
            elif latest in changed and (not active or active != target):
                target = latest
            if reset and not latest:
                target = None

        switched = bool(target and (not value or target != value['turn_id']))
        if switched and value and value['turn_id'] not in changed:
            # 新会话首次同步可能晚于另一终端的提交；先交付手中的原轮再换目标。
            prior = value
            if needs_observation(prior):
                try:
                    prior = session.observe(cid, value['turn_id'], cached=cached)
                except CLIError as exc:
                    if exc.code != 'record_not_found':
                        raise
                    prior = None
            if prior:
                changed[prior['turn_id']] = prior
        refresh = target in changed or switched or reset or needs_observation(value)
        current = changed.pop(target, value) if target else None
        if target and refresh:
            if switched:
                cached = {}
            try:
                current = session.observe(cid, target, cached=cached)
            except CLIError as exc:
                if exc.code != 'record_not_found':
                    raise
                # 轮次可在历史页和精确读取之间删除，下次会话增量会给出删除记录。
                current = None
        # 历史增量页里的轮次没有经过精确 observe，补齐离线期间结束的轮次。
        others = [{**with_patch_steps(session.client, row), 'historical_steps': True}
                  for row in changed.values() if turn_key(row) not in self.finished or needs_observation(row)]
        return others, current, since, cached, reset

    @staticmethod
    def inbox(session, cid, current):
        rows = session.client.get(f'/conversations/{component(cid)}/inbox')["rows"]
        pending = session.approvals(current) if current and current.get("active") else []
        return rows, pending

    def record(self, recorder, current, output):
        key = turn_key(current)
        # 宿主允许原轮重新执行，按实际回执的 attempt 选择显示游标。
        if needs_observation(current):
            self.finished.discard(key)
        elif key in self.finished:
            return
        cursor = self.cursors.setdefault(key, WatchCursor())
        render_progress(recorder, current, cursor)
        if not needs_observation(current):
            output.append((emit, (current,)))
            self.finished.add(key)
        elif current.get('question'):
            # 同一问题保存答案后可能恢复被拒；诊断变化也须显示，不能只按问题 ID 去重。
            marker = json.dumps({'id': current['question'].get('id'),
                'saved': current['question'].get('answer_received'), 'error': current.get('question_error'),
                'issues': current.get('material_issues')}, sort_keys=True, ensure_ascii=False)
            if self.states.get(key) != marker:
                output.append((emit, (current,)))
                self.states[key] = marker

    async def observe(self, session, cid, get_value, put_value, render):
        if not cid:
            return
        while True:
            value = get_value()
            cursor = self.cursors.get(turn_key(value)) if value else None
            sync = cid in self.errors or time.monotonic() >= self.next_sync.get(cid, 0)
            try:
                # 工作线程只返回本次读取。切换页面取消协程时不推进会话游标。
                changed, current, since, cached, reset = await asyncio.to_thread(
                    self.snapshot, session, cid, value, self.sync_cursors.get(cid), sync,
                    dict(cursor.cached) if cursor else {},
                )
            except CLIError as exc:
                if not retryable_observation(exc):
                    render(lambda: notice("会话观察失败 · " + exc.code, "error"))
                    return
                if cid not in self.errors and needs_observation(value):
                    render(lambda: notice("观察连接暂不可用，正在自动重连 · " + exc.code, "warn"))
                self.errors.setdefault(cid, bool(needs_observation(value)))
                await asyncio.sleep(2)
                continue
            output = [(notice, (line,)) for line in self.control_results(cid)]
            if self.errors.pop(cid, False):
                output.append((notice, ('观察已恢复。',)))
            if reset:
                output.append((notice, ('历史增量已过期，已重新同步当前轮次。',)))
            recorder = copy(session)
            recorder._notify = lambda message, kind="dim": output.append((notice, (message, kind)))
            recorder.say = lambda text: output.append((session.say, (text,)))
            for updated in changed:
                self.record(recorder, updated, output)
            if current:
                self.record(recorder, current, output)
                self.cursors.setdefault(turn_key(current), WatchCursor()).cached = cached
            put_value(current)
            if output:
                render(lambda: self.show(output))
            if sync:
                self.sync_cursors[cid] = since
                self.next_sync[cid] = time.monotonic() + HISTORY_INTERVAL

            # 输入箱或审批读失败不能吞掉已经取得的最终答复。
            output = []
            try:
                rows, pending = await asyncio.to_thread(self.inbox, session, cid, current)
                self.inbox_errors.pop(cid, None)
            except CLIError as exc:
                if self.inbox_errors.get(cid) != exc.code and (needs_observation(current)
                                                               or not retryable_observation(exc)):
                    render(lambda: notice('输入箱或审批暂不可读 · ' + exc.code, 'warn'))
                self.inbox_errors[cid] = exc.code
                rows, pending = [], []
            for approval in pending:
                ident = approval["id"]
                if self.approvals.get((cid, ident)) != approval:
                    text = safe_text(json.dumps(approval.get("arguments", {}), ensure_ascii=False))
                    output.append(
                        (
                            notice,
                            (
                                f"待批准 {safe_text(approval['tool'])} · {text} · /approve {ident} 或 /deny {ident}",
                            ),
                        )
                    )
                    self.approvals[(cid, ident)] = approval
            for row in rows:
                ident = (cid, row["key"])
                if self.states.get(ident) != row["state"]:
                    output.append(
                        (notice, (f"{STATES.get(row['state'], row['state'])} · {row['key']} · {safe_text(row['text'][:60])}",))
                    )
                    self.states[ident] = row["state"]
            if output:
                render(lambda: self.show(output))
            await asyncio.sleep(1)

    @staticmethod
    def show(output):
        for function, args in output:
            function(*args)


def recover_inputs(session, cid):
    """重新进入会话时核对尚未终结的输入，输出仍属于该会话。"""
    for row in requests(session.client, session.state, cid=cid, inputs_only=True):
        if row['lookup'] == 'found':
            detail = STATES.get(row['host_state'], row['host_state'])
        elif row['lookup'] == 'not_found':
            detail = '宿主目前查无记录，定位保留'
        else:
            detail = '暂未核实 · ' + row['lookup_error']
        notice(f"输入核对 · {row['mode']} · {row['key']} · {detail}")


def inbox_command(session, cid, value, command, argument, line, prompt_box, live):
    if not cid:
        raise CLIError("session_required", "请先进入会话。")
    api = f"/conversations/{component(cid)}/inbox"
    if command == "/queue" and not argument.strip():
        rows = session.client.get(api)["rows"]
        for row in rows:
            notice(f"{STATES.get(row['state'], row['state'])} · {row['key']} · {row['text']} {row.get('reason') or ''}")
        if not rows:
            notice("输入箱为空。")
        return
    if command in {"/withdraw", "/release"}:
        payload = {"mode": command[1:], "key": argument.strip()}
    else:
        body = argument if command in {"/steer", "/queue"} else line
        if not value or (command == "/steer" and not value.get("active")):
            if prompt_box:
                prompt_box.drafts[cid] = (body, True)
            raise CLIError("steer_target_finished", "原任务未在执行，输入保留为草稿。")
        payload = {
            "mode": "steer" if command == "/steer" else "queue",
            "text": body,
            "target": value["turn_id"],
            "attempt": value.get("attempt") or 1,
            "key": uuid.uuid4().hex,
        }
    try:
        receipt = (send_input(session, cid, payload) if 'text' in payload
                   else session.client.post(api, payload)["receipt"])
    except CLIError as exc:
        if exc.code == "submission_unknown":
            # 只查询原键。网络故障时用户仍能看见定位，不会产生第二份写请求。
            notice("提交结果待核对 · " + payload["key"] + (" · /requests 核对原键" if "text" in payload else " · /queue 查看状态"), "warn")
            raise
        if prompt_box and "text" in payload:
            prompt_box.drafts[cid] = (payload["text"], True)
        if exc.code == "steer_target_finished":
            raise CLIError(exc.code, "原任务已经结束，正文已保留；可作为新任务发送。") from exc
        raise
    position = (
        f" · 第 {receipt['position']} 位" if receipt["state"] == "queued" and "position" in receipt else ""
    )
    notice(STATES.get(receipt["state"], receipt["state"]) + position + " · " + receipt["key"])
    if live:
        live.states[cid, receipt["key"]] = receipt["state"]
