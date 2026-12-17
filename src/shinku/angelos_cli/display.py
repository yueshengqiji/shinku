"""终端与 JSON 输出投影；执行状态采用服务器协议，正文不能冒充成功。

机器输出保持原 JSON 数据；人类输出去除终端控制码，防止模型/文件正文操作终端。
stdout 只输出结果，进度/提示写 stderr；未知、partial、待答分别具有独立退出码。
"""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import shutil
import sys
import unicodedata

from .chat_output import write_line
from .client import component


ACTIVE = {'running', 'queued', 'planning', 'yielded', 'waiting_background', 'canceling'}
# 按协议本应有答复正文的终态。只有这些状态下的空正文才说明正文尚未落盘；
# canceled/failed/waiting_user 等本来就不产生正文，把它们的空正文当「仍在等」
# 会把已取消的任务显示成仍在进行（退出码从 6 变 7），是不允许的语义扩张。
REPLY_EXPECTED = {'completed', 'partial'}


def safe_text(value):
    return ''.join(c if c in '\n\t' or unicodedata.category(c) not in {'Cc', 'Cs'}
                   and c not in '\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069' else ''
                   for c in str(value))


USER_TAG = '┃ 你 '
AGENT_TAG = '┃ 我 '
TAG_WIDTH = 4

# 颜色只由paint()及markdown_view生成；原始正文先经safe_text()，模型/文件不能自带转义。
# 颜色与身份的对应关系：你=深红（256 色 88），我=白，系统进度=灰，错误/拒绝=红，待批准=黄。
# 色值按 256 色序列写（38;5;N），不是 8 色 30-37；用户侧取 88（暗）而非 1 红，误差更小。
# 仅在人类输出且目标为 tty、TERM 有效、未设 NO_COLOR/CLICOLOR=0 时启用；管道、重定向、--json 一律无字节污染。
COLORS = {'user': '38;5;88', 'agent': '37', 'dim': '90', 'warn': '33', 'error': '31',
          'attention': '1;38;5;214'}
RESET = '\x1b[0m'
NO_COLOR_TERMS = {'', 'dumb', 'unknown'}


def _stream():
    # 按实际接收输出的流决定；原始stdout仍是TTY也不能污染当前重定向/捕获的正文。
    stream = getattr(sys, 'stdout', None)
    return stream if stream is not None and stream.isatty() else None


def markdown_enabled():
    return _stream() is not None and os.environ.get('TERM', '').strip().lower() not in NO_COLOR_TERMS


def color_enabled():
    import os
    if os.environ.get('NO_COLOR') or os.environ.get('CLICOLOR') == '0':
        return False
    if os.environ.get('CLICOLOR_FORCE') == '1' and _stream() is not None:
        return True
    if _stream() is None:
        return False
    return os.environ.get('TERM', '').strip().lower() not in NO_COLOR_TERMS


def paint(text, kind=None):
    """给已消毒文本包一层颜色；文本自带 \x1b 时先删掉，避免嵌套。"""
    body = str(text).replace('\x1b', '')
    code = COLORS.get(kind or '')
    if not code or not color_enabled():
        return body
    return '\x1b[' + code + 'm' + body + RESET


def paint_block(rendered, kind=None):
    """逐行包色：保留换行，续行缩进不丢；无颜色时逐字节等于原渲染结果。"""
    if not color_enabled():
        return rendered
    return '\n'.join(paint(line, kind) for line in str(rendered).split('\n'))


def speaker(tag, body):
    """把发言人和正文画成左右分明的两块；先消毒正文，标签由本函数加。

    正文里自带的「你> 」等字样不会被提升成身份，因为标签来自 tag 参数而非内容。
    """
    lines = safe_text(body).expandtabs(TAG_WIDTH).split('\n')
    out = []
    for index, line in enumerate(lines):
        if index == 0:
            out.append(tag + line)
        else:
            out.append((' ' * TAG_WIDTH + line).rstrip())
    return '\n'.join(out)


def user_block(body, *, color=False):
    rendered = speaker(USER_TAG, body)
    return paint_block(rendered, 'user') if color else rendered


def agent_block(body, *, color=False):
    if color and markdown_enabled():
        from .markdown_view import render_markdown
        # 先消毒原始正文，再让库生成受控样式；续行按中文标签的实际5列宽对齐。
        indent = sum(2 if unicodedata.east_asian_width(c) in {'W', 'F'} else 1 for c in AGENT_TAG)
        rendered = render_markdown(safe_text(body), width=shutil.get_terminal_size((100, 24)).columns - indent,
                                   color=color_enabled())
        if rendered is not None:
            lines = rendered.split('\n')
            return '\n'.join((paint(AGENT_TAG, 'agent') if index == 0 else ' ' * indent) + line
                             for index, line in enumerate(lines))
    rendered = speaker(AGENT_TAG, body)
    return paint_block(rendered, 'agent') if color else rendered


def reply_text(turn, result):
    """本轮次已落盘的正文；来源优先级与展示一致。空串表示正文尚不可见。"""
    return (turn.get('reply') or (result.get('verified_answer') or {}).get('text')
            or (result.get('execution_report') or {}).get('text') or '')


def reply_missing(value):
    """轮次已结束且可读，却没有可显示正文：这是需要明确告知的缺项，不是成功答复。

    待答、待批准、读失败或已带原因的状态不算缺项；它们各有独立提示。
    """
    return bool(value.get('task_id') and not value.get('active') and not value.get('result_pending')
                and not value.get('reply') and not value.get('question')
                and not value.get('reason') and value.get('status') not in {'unknown', 'waiting_user'})


MATERIAL_ERRORS = {'material_source_expired_or_revoked', 'recovery_required_material_missing',
                   'material_reference_unavailable', 'material_input_binding_conflict',
                   'material_input_content_conflict', 'material_input_refresh_unavailable'}


def material_problem(value):
    """只解释宿主的资料诊断；不凭问题正文猜测失效，不鼓励重复提交无效答案。"""
    issues = value.get('material_issues') or []
    if not issues and value.get('question_error') not in MATERIAL_ERRORS:
        return ''
    lines = ['恢复所需资料需要重新核验或补充；重复相同回答不会自动修复。']
    for item in issues[:16]:
        source = safe_text(item.get('source_id') or item.get('reference') or '未标明来源')
        lines.append('待核验资料：' + source)
    return '\n'.join(lines)


def snapshot(cid, turn):
    """只投影当前尝试的回执；服务不可读时不把历史成功当作新状态。"""
    presentation = turn.get('presentation') or {}
    view, result = turn.get('view') or {}, turn.get('result') or {}
    unavailable = bool(turn.get('read_error') or turn.get('task_id') and not presentation.get('available'))
    status = 'unknown' if unavailable else presentation.get('status') or turn.get('stage', 'unknown')
    active = not unavailable and (presentation.get('execution', {}).get('worker_active') is True
                                 or status in ACTIVE or not turn.get('task_id') and status in {'preparing', 'submitting'})
    current = not unavailable and (not turn.get('task_id') or
        (result.get('task_id') == turn['task_id'] and result.get('attempt') == view.get('attempt')
         and result.get('version') == view.get('version')
         and (result.get('scope') or {}).get('session') == 'angelos:' + cid))
    # 精确接口的执行观察可能比工作台正文落盘先到；此时继续等同一轮次原件，
    # 不能以 completed 提前返回一个没有正文/产物的成功结果。
    # 同一情况也可能出现在「current 已成立、但本轮正文尚未落盘」：轮次已结束而正文仍为空，
    # 若不再等待就只打印状态行，正文被静默吞掉。
    # 只有预期会交付正文的终态（completed / partial），或者尚未进入终态时，
    # 才能判定为 pending。canceled / failed / blocked / waiting_user 等终态绝不产生新的答复正文，
    # 绝不能把它们的空正文或旧版 result 当作「仍在等」，否则已取消/失败的任务会显示成仍在进行并死循环。
    terminal_no_reply = status in {'canceled', 'failed', 'blocked', 'waiting_user'}
    if terminal_no_reply:
        pending = False
    else:
        empty_reply = (current and bool(turn.get('task_id')) and not active
                       and status in REPLY_EXPECTED and not reply_text(turn, result))
        pending = bool(not unavailable and turn.get('task_id') and not active
                       and ((status in REPLY_EXPECTED and not current) or empty_reply
                            or (turn.get('stage') in {'preparing', 'submitting', 'executing'} and status not in REPLY_EXPECTED)))
    active = active or pending
    # 工作台先记录提交定位，再进入服务接纳事务；这段窗口查无任务仍属于输入准备。
    # 真正提交失败会由工作台转为 executing/failed，不能把所有 unknown 都当作继续等待。
    if turn.get('stage') in {'preparing', 'submitting'} and turn.get('read_error') == 'task_not_found':
        status, active = turn['stage'], True
    if not current:
        result = {}
    budget = (view.get('budget') or result.get('budget') or {}) if active else (result.get('budget') or view.get('budget') or {})
    question = turn.get('question') if not unavailable else None
    question_error = turn.get('question_error', '') if (question and turn.get('question_error_id') == question.get('id')) else ''
    return {'reference': cid + '/' + turn['id'], 'conversation_id': cid, 'turn_id': turn['id'],
            'task_id': turn.get('task_id'), 'status': status, 'active': active, 'result_pending': pending,
            'model': turn.get('model'),
            'attempt': presentation.get('attempt'), 'version': presentation.get('version'),
            'reason': turn.get('read_error') or turn.get('error') or presentation.get('reason', ''),
            'verification': presentation.get('verification', {}), 'delivery': presentation.get('delivery', {}),
            'reply': reply_text(turn, result) if current else '',
            'question': question, 'question_error': question_error,
            'material_issues': turn.get('question_material_issues', []) if question_error else [],
            'tools_used': budget.get('tools'), 'tool_limit': budget.get('request_max_tools'),
            'artifacts': result.get('artifacts') or [], 'progress': turn.get('live_progress'),
            **({'progress_query': True, 'progress_target': turn.get('progress_target')}
               if turn.get('progress_query') is True else {}),
            'allowed_actions': presentation.get('allowed_actions', [])}


def exit_status(value):
    if value.get('question') or value.get('pending_approvals'):
        return 3
    if value.get('active'):
        return 7
    return {'completed': 0, 'replied': 0, 'partial': 5, 'canceled': 6,
            'unknown': 4, 'conflict': 4, 'waiting_user': 3}.get(value.get('status'), 1)


def snapshot_lines(facts, *, show_checkpoint=False):
    """按证据来源分行，观察时可只输出发生变化的行。"""
    if not facts:
        return {}
    def fields(row, keys):
        return ' · '.join(f'{key}={json.dumps(row[key], ensure_ascii=False)}'
                          for key in keys if row.get(key) is not None)
    ledger = facts['progress_ledger']
    rows = {
        '状态': fields(facts, ('workbench_stage', 'ledger_status', 'view_status', 'worker_active',
                              'awaiting_answer', 'stop_reason')),
        '工具回执': fields(facts.get('last_receipt') or {}, ('id', 'name', 'status', 'executed',
                       'path', 'start_line', 'end_line', 'reused_read')),
        '进度账本': ' · '.join(filter(None, (fields(facts, ('patch_receipts',)), fields(ledger, ('stalled',)),
                               fields(ledger.get('last_event') or {}, ('tool', 'new_evidence', 'progress'))))),
        '工作目标': fields(facts.get('work_item') or {}, ('id', 'status', 'previous_task_id', 'progress', 'pending'))
            if (facts.get('work_item') or {}).get('revision', 0) > 1 else '',
        '接续来源': fields(facts.get('work_item_projection') or {}, ('source_task_id', 'selection', 'omitted', 'gaps')),
        '材料复用': fields(facts['reused_materials'][-1], ('source_task_id', 'reference')) if facts.get('reused_materials') else '',
        '恢复输入': fields(facts.get('receipt_projection') or {}, ('included_previews', 'duplicate_lines',
                         'preview_tokens_estimate', 'input_tokens_estimate')),
        '模型计划': fields(facts.get('model_plan') or {}, ('current', 'next', 'blocker')),
    }
    # 实时流已经按事件 ID 显示说明，计数与最近理由只在查看快照时展开。
    if show_checkpoint and (budget := facts.get('checkpoint')):
        rows['检查点'] = (f"有效 {budget['used']}/{budget['limit']} · 工具调用 {budget['total']} · "
                        f"缓存复用 {budget['cached']} · 导航扣减 {budget['navigation_discount']} · "
                        f"登记补读 {budget['extensions']} 批")
        rows['最近补读'] = budget.get('latest_reason')
    return {label: safe_text(detail) for label, detail in rows.items() if detail}


def progress_line(value):
    progress = value.get('progress') or {}
    text = '等待当前轮次结果归档' if value.get('result_pending') else progress.get('text') or progress.get('message') or ''
    return safe_text(f"[{value['status']}] {text}").strip() if text else safe_text(f"[{value['status']}]")


def extract_tool_rows(value):
    if not isinstance(value, dict):
        return None
    if 'activity' in value and isinstance(value['activity'], dict):
        act_tools = value['activity'].get('tools')
        if isinstance(act_tools, dict) and 'rows' in act_tools:
            return act_tools['rows']
    if 'tools' in value and isinstance(value['tools'], dict) and 'rows' in value['tools']:
        return value['tools']['rows']
    return None


def format_tools_overview(rows, *, omitted=0):
    if not rows:
        return paint('[tools] 本轮暂无工具调用记录。', 'dim')
    lines = [paint(f"[tools] 工具调用记录 (共 {len(rows)} 项):", 'dim')]
    for index, row in enumerate(rows, omitted + 1):
        name = row.get('name') or row.get('tool') or 'unknown'
        status = row.get('status') or 'ok'
        is_error = status == 'error' or bool(row.get('error'))
        tag = '[error]' if is_error else '[ok]'
        tag_color = 'error' if is_error else 'dim'

        args = row.get('arguments') or {}
        arg_summary = ''
        if isinstance(args, dict):
            if 'command' in args:
                cmd = str(args['command']).split('\n')[0].strip()
                if len(cmd) > 80:
                    cmd = cmd[:77] + '...'
                arg_summary = f"cmd: {cmd}"
            elif args.get('action') == 'poll':
                arg_summary = 'action: poll'
            elif 'path' in args:
                p = args['path']
                if 'query' in args:
                    arg_summary = f"path: {p}, query: {args['query']}"
                elif 'start_line' in args:
                    arg_summary = f"path: {p}:{args['start_line']}"
                else:
                    arg_summary = f"path: {p}"
            elif 'target' in args:
                target = str(args['target']).strip()
                if len(target) > 60:
                    target = target[:57] + '...'
                arg_summary = f"target: {target}"
            else:
                s = json.dumps(args, ensure_ascii=False)
                if len(s) > 60:
                    s = s[:57] + '...'
                arg_summary = s
        elif isinstance(args, str):
            arg_summary = args[:60]

        summary_part = f" · {arg_summary}" if arg_summary else ''
        lines.append(f"  [{index}] " + paint(f"{tag:<7}", tag_color) + f" {name}{summary_part}")
        if is_error and row.get('error'):
            lines.append(paint(f"        [error_detail] {safe_text(row['error'])}", 'error'))
    return '\n'.join(lines)


def format_execution_trace(value):
    progress = value.get('progress') or {}
    events = progress.get('events') or []
    if not events:
        receipts = (progress.get('overview') or {}).get('receiptChecks') or []
        if receipts:
            events = [{'id': r.get('invocation_id', ''), 'state': r.get('execution_status', 'ok'),
                       'text': f"{r.get('tool', 'tool')} ({r.get('reason', '')})"} for r in receipts]
    if not events:
        updates = (progress.get('updates') or {}).get('rows') or []
        if updates:
            events = [{'id': u.get('id', ''), 'state': 'error' if u.get('is_error') else 'ok',
                       'text': u.get('text', '')} for u in updates]
    if not events:
        return []

    lines = []
    error_count = sum(1 for e in events if e.get('state') == 'error' or '执行报错' in str(e.get('text', '')))
    header = f"[trace] 执行记录 (共 {len(events)} 项" + (f"，含 {error_count} 处报错" if error_count else '') + "):"
    lines.append((header, 'dim' if not error_count else 'warn'))

    # 最近 24 条是一个滑动窗口；显示号使用本尝试的绝对步骤号。
    offset = max(0, progress.get('totalEvents', 0) - len(events)) if progress.get('events') else 0
    for index, event in enumerate(events, offset + 1):
        state = event.get('state', 'ok')
        raw_text = str(event.get('text', '')).strip()
        is_error = state == 'error' or '执行报错' in raw_text or ('退出码' in raw_text and not '退出码 0' in raw_text)
        if is_error:
            tag = '[error]'
            color = 'error'
        elif any(k in raw_text for k in ('运行命令', '执行命令', '查看命令进展', 'shell')):
            tag = '[exec]'
            color = 'agent'
        elif any(k in raw_text for k in ('应用文件修改', '写入文件', '修改文件', 'patch')):
            tag = '[patch]'
            color = 'agent'
        elif any(k in raw_text for k in ('读取代码', 'read', '搜索项目文件', 'search')):
            tag = '[read]'
            color = 'dim'
        else:
            tag = '[call]'
            color = 'dim'

        line = f"  [{index}] {tag:<7} {safe_text(raw_text)}"
        lines.append((line, color))
    return lines


def emit(value, *, as_json=False, show_checkpoint=False):
    if as_json:
        write_line(json.dumps(value, ensure_ascii=False))
        return
    tool_rows = extract_tool_rows(value)
    if tool_rows is not None:
        tools = value.get('activity', value).get('tools') or {}
        write_line(format_tools_overview(tool_rows, omitted=tools.get('omitted', 0)))
        return
    if 'reference' in value and 'status' in value:
        # 身份色由公共入口统一维护；正文强调来自Markdown，状态仍只来自宿主字段。
        write_line(paint(safe_text('任务 ' + value['reference']), 'dim'))
        write_line(paint(progress_line(value), 'dim'))
        facts = (value.get('progress') or {}).get('snapshot')
        if facts:
            write_line(paint(f"任务快照 · attempt={facts['attempt']} · revision={facts['revision']} · updated_at={facts['updated_at']}", 'dim'))
            for label, detail in snapshot_lines(facts, show_checkpoint=show_checkpoint).items():
                write_line(paint(label + '  ' + detail, 'dim'))
        if value.get('task_id'):
            write_line(paint(safe_text('宿主任务 ' + value['task_id']), 'dim'))
        if value.get('verification'):
            write_line(paint(safe_text('核验 ' + str(value['verification'].get('status', 'unknown'))), 'dim'))
        if value.get('reason'):
            write_line(paint(safe_text('原因 ' + value['reason']), 'error'))
        trace_lines = format_execution_trace(value)
        if trace_lines:
            write_line()
            for line, color in trace_lines:
                write_line(paint(line, color))
        reply = value.get('reply') or ''
        question = value.get('question')
        question_text = (question or {}).get('text') or ''
        # 等待用户时，执行报告可能就是问题正文；只在待答标签下展示一次。
        if reply and reply.strip() != question_text.strip():
            write_line('\n' + agent_block(reply, color=True))
        elif reply_missing(value):
            # 正文缺失要显式说出来并给出恢复命令；不能只留一个状态行让人以为答复已给。
            write_line(paint('\n本轮没有可显示的答复正文；任务已结束但正文未落盘。'
                        '可用 /watch 重新读取，或用 /attach 会话ID/轮次ID 定位。', 'warn'))
        if question:
            # 人工等待独立成块；只强化提示，不改变问题正文或代替用户提交答案。
            write_line(paint('\n┌─ 需要回答：', 'attention'))
            write_line(paint('任务已暂停，等待你的决定。', 'attention'))
            if question_text:
                write_line(agent_block(question_text, color=True))
            problem = material_problem(value)
            hint = problem or ('回答已保存，尚未恢复；可重试相同答案。' if question.get('answer_received')
                    else '使用 /answer 回答内容，提交后继续。')
            write_line(paint('└─ ' + hint, 'attention'))
        if value.get('pending_approvals'):
            write_line(paint('等待工具批准：' + safe_text(', '.join(a['id'] for a in value['pending_approvals'])), 'warn'))
        patch_steps = value.get('patch_steps') or {}
        artifacts = value.get('artifacts') or []
        if patch_steps:
            write_line('已改文件')
            prefix = (component(value['turn_id']) + ':' + str(value['attempt']) + ':'
                      if value.get('historical_steps') else '')
            by_path = {}
            for index, artifact in enumerate(artifacts):
                by_path.setdefault(artifact.get('path'), []).append(index)
            for path, steps in patch_steps.items():
                label = ''.join(ch if ch.isprintable() else ' ' for ch in safe_text(path))
                commands = '  '.join(f'/code {prefix}{step}' for step in steps)
                ids = ' '.join(f'[{i}]' for i in by_path.get(path, []))
                write_line(f'  {label}  {commands}' + (f'  · 产物 {ids}' if ids else ''))
        elif value.get('patch_steps_error'):
            write_line(paint('改动步骤暂不可读，可用 /code 重查。', 'warn'))
        for index, row in enumerate(artifacts):
            if row.get('path') not in patch_steps:
                write_line(paint(safe_text(f"产物 [{index}] {row.get('path', '')}"), 'dim'))
        return
    if 'sessions' in value:
        for row in value['sessions']:
            latest = row.get('latestTask') or {}
            write_line(safe_text(f"{row['id']}  {latest.get('status', 'empty'):14} {row.get('title', '')}"))
        if not value['sessions']:
            write_line('当前范围没有会话。')
        if value.get('next_cursor'):
            write_line(safe_text('下一页：--cursor ' + value['next_cursor']))
        return
    write_line(safe_text(json.dumps(value, ensure_ascii=False, indent=2)))


def emit_history(page, *, as_json=False, observe=None):
    """终端直接排版已读取的历史页；脚本保留原有数据结构与分页游标。"""
    if as_json or _stream() is None:
        emit(page, as_json=as_json)
        return
    for row in page['items']:
        turn = row['turn']
        write_line(user_block(turn.get('text', ''), color=True))
        value = snapshot(page['conversation_id'], turn)
        # 归档页偶尔落后于最新任务回执。只为尚未结算的轮次读取精确状态，管道仍输出原页。
        if observe and turn.get('stage') in {'preparing', 'submitting', 'executing'}:
            value = observe(page['conversation_id'], turn['id'])
        emit(value)
        write_line()
    if not page['items']:
        write_line('当前页没有对话记录。')
    if page.get('next_cursor'):
        write_line(safe_text('下一页：--cursor ' + page['next_cursor']))


_modal_notice_sink = ContextVar('angelos_modal_notice_sink', default=None)


@contextmanager
def retain_modal_notices(append):
    """独占终端的命令仍即时提示，返回聊天后也能看到编辑回执和冲突草稿路径。"""
    token = _modal_notice_sink.set(append)
    try:
        yield
    finally:
        _modal_notice_sink.reset(token)


def notice(message, kind='dim'):
    """stderr 进度提示；默认灰色，与你/我的对话正文区分。"""
    rendered = paint(safe_text(message), kind)
    write_line(rendered, file=sys.stderr, flush=True)
    sink = _modal_notice_sink.get()
    if sink:
        sink(rendered)
