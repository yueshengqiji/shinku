"""启动时浏览会话快照。选择只返回 ID，恢复执行仍走会话内的显式命令。"""
from datetime import datetime
import shutil
import sys
import unicodedata

from .client import CLIError
from .display import color_enabled, safe_text
from .landing_theme import load_theme, rgb

LABELS = {
    'completed': '已完成', 'partial': '部分完成', 'failed': '失败', 'blocked': '受阻',
    'waiting_user': '等待用户', 'approval': '待批准', 'answer': '待回答', 'queued': '排队中',
    'running': '运行中', 'planning': '规划中', 'yielded': '已让出执行', 'interrupted': '已中断',
    'waiting_background': '后台等待', 'executing': '执行中', 'preparing': '准备中',
    'submitting': '提交中', 'canceled': '已取消', 'canceling': '取消中',
    'unknown': '状态未知', 'empty': '暂无任务',
}


def _one_line(value):
    return ' '.join(safe_text(value or '').split())


def _clip(text, width):
    cells = [0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in 'WF' else 1
             for c in text]
    if sum(cells) <= width:
        return text
    used = 0
    for index, cell in enumerate(cells):
        if used + cell > width - 1:
            return text[:index] + '…'
        used += cell
    return text


def _updated(stamp):
    try:
        then = datetime.fromtimestamp(stamp)
    except (TypeError, ValueError, OverflowError, OSError):
        return ''
    days = (datetime.now().date() - then.date()).days
    if days in (0, 1):
        return ('今天 ' if days == 0 else '昨天 ') + then.strftime('%H:%M')
    return then.strftime('%Y-%m-%d')


def _state(row, pending):
    view = row.get('latestPresentation') or {}
    task = row.get('latestTask') or {}
    status = view.get('status') or task.get('status') or 'empty'
    # 批准和待答只匹配本轮与本次尝试，旧问题不能把部分交付染成待处理。
    if view.get('task_id') and (row['id'], view['task_id'], view.get('attempt')) in pending:
        status = 'approval'
    elif status == 'waiting_user' and any(a.get('action') == 'answer' and a.get('allowed')
                                           for a in view.get('allowed_actions', [])):
        status = 'answer'
    role = 'attention' if status in {'answer', 'approval', 'waiting_user'} else (
        'error' if status in {'failed', 'blocked', 'conflict'} else 'muted')
    return LABELS.get(status, _one_line(status)), role, _one_line(view.get('reason'))


def latest_title(session, rows=None):
    """从宿主加载最近任务标题。聊天中的选择器先准备数据，再接管终端。"""
    if rows is None:
        rows = [r for r in session.boot.get('conversations', [])
                if not session.workspace_id or r['workspaceId'] == session.workspace_id]
    latest = next((r for r in rows if r.get('latestTask')), None)
    if not latest:
        return ''
    try:
        items = session.history(latest['id'], limit=1)['items']
        turn = items[0]['turn'] if items else {}
        if turn.get('id') == latest['latestTask']['id'] and turn.get('text', '').strip():
            return _one_line(turn['text'])
    except CLIError:
        pass
    return '会话 · ' + _one_line(latest['title'])


def choose_session(session, approvals, *, title=None):
    rows = session.boot.get('conversations', [])
    if session.workspace_id:
        session.workspace()  # 沿用显式工作区的校验，避免无效 ID 被当作空工作区。
        rows = [r for r in rows if r['workspaceId'] == session.workspace_id]
    if not rows:
        return None
    local = {w['id'] for w in session.workspace_matches()}
    names = {w['id']: _one_line(w['name']) for w in session.boot['workspaces']}
    pending = {(a.get('conversationId'), a.get('taskId'), a.get('attempt')) for a in approvals}
    theme = load_theme()
    colors = sys.stderr.isatty() and color_enabled()

    def styled(text, role):
        return f'\033[38;2;{rgb(theme[role])}m{text}\033[0m' if colors else text

    def line(text):
        print(text, file=sys.stderr, flush=True)

    latest = next((r for r in rows if r.get('latestTask')), None)
    if latest:
        # 标题可以由用户改名；只有轮次 ID 一致才将该轮请求作为最近任务展示。
        if title is None:
            title = latest_title(session, rows)
        cols = shutil.get_terminal_size().columns
        line(styled('最近任务', 'accent') + '  ' + _clip(title, max(1, cols - 10)))
        status, role, reason = _state(latest, pending)
        line(styled(_clip(status + (' · ' + reason if reason else ''), cols), role))

    home = sorted(rows, key=lambda r: r['workspaceId'] not in local)[:5]
    mode, query, page = 'home', '', 0
    while True:
        matches = home if mode == 'home' else rows
        if mode == 'search':
            matches = [r for r in rows if query.casefold() in r['title'].casefold()]
        size = 10
        visible = matches[page * size:(page + 1) * size]
        width = shutil.get_terminal_size().columns
        heading = {'home': '最近会话', 'all': '全部会话', 'search': '标题搜索'}[mode]
        line(styled(_clip(heading + (' · ' + query if mode == 'search' else ''), width), 'accent'))
        for number, row in enumerate(visible, 1):
            status, role, _ = _state(row, pending)
            meta = [_updated(row.get('updated'))]
            if row['workspaceId'] not in local:
                meta.insert(0, '工作区 ' + names.get(row['workspaceId'], '未知'))
            prefix = f'{number}. '
            title = _one_line(row['title']) or '未命名会话'
            # 窄屏把元信息移到下一行，标题和状态都保留可读空间。
            detail = ' · '.join(filter(None, [status, *meta]))
            if width >= 72:
                # 各列按终端列宽截断，不按 Unicode 字符数量估计中文宽度。
                right = width // 2
                line(prefix + _clip(title, width - right - len(prefix) - 3)
                     + ' · ' + styled(_clip(detail, right), role))
            else:
                line(prefix + _clip(title, max(1, width - len(prefix))))
                line('   ' + styled(_clip(detail, max(1, width - 3)), role))
        if not visible:
            line('没有匹配的会话')
        line(styled('/ 搜标题  ·  a 全部会话', 'muted'))
        if (page + 1) * size < len(matches):
            line('n. 下一页')
        if page:
            line('p. 上一页')
        choice = input('选择会话序号，Enter 新建：').strip()
        if not choice:
            return None
        if choice.startswith('/'):
            query = _one_line(choice[1:] or input('搜索标题：'))
            mode, page = ('search' if query else 'home'), 0
        elif choice.lower() == 'a':
            mode, page = 'all', 0
        elif choice.lower() == 'n' and (page + 1) * size < len(matches):
            page += 1
        elif choice.lower() == 'p' and page:
            page -= 1
        elif choice.isascii() and choice.isdecimal() and len(choice) <= 2 and 1 <= int(choice) <= len(visible):
            return visible[int(choice) - 1]['id']
        else:
            line(styled('请输入列表里的序号或命令。', 'error'))
