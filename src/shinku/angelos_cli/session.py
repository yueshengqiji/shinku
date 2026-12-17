"""CLI 会话操作：工作区匹配→持久化提交定位→只读观察→显式控制。

后台任务由服务器持有。该模块不启动宿主、不读其数据库、不加载模型/工具；
所有写入均沿用 HTTP 令牌和宿主复核。轮次引用稳定为 conversation_id/turn_id。
"""
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import time
import uuid

from .client import CLIError, component
from .code_view import with_patch_steps
from .display import snapshot, progress_line, snapshot_lines, material_problem, MATERIAL_ERRORS


def workspace_brief(row):
    return {**{key: row.get(key, '') for key in ('id', 'name', 'path')},
            'access': row.get('access', 'inherit'),
            **({'extra_write_roots': row['extra_write_roots']} if row.get('extra_write_roots') else {})}


@dataclass
class WatchCursor:
    """一次连续观察的显示位置；切片与短暂断线复用，重新接入单独回放。"""
    cached: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    updates: set = field(default_factory=set)
    imported: bool = False
    last_line: str | None = None
    last_stage: tuple | None = None
    last_progress_time: float = 0.0


def render_progress(session, value, cursor):
    """同步观察与常驻输入共用同一个回执游标，界面线程独占输出。"""
    facts = (value.get('progress') or {}).get('snapshot')
    if facts:
        rows = snapshot_lines(facts)
        for label, detail in rows.items():
            if cursor.facts.get(label) != detail:
                session.notify(label + '  ' + detail)
        cursor.facts = rows
    line = progress_line(value)
    now = time.monotonic()
    is_action_state = bool((value.get('progress') or {}).get('scope_request')) or any(kw in line for kw in ('应用', '写入', '命令', '报错', '恢复', '重试', '批准'))
    is_final_or_blocked = not value['active'] or value.get('status') in {'completed', 'failed', 'blocked', 'waiting_user', 'canceled'}
    # 阶段变更立即显示；20 秒节流只合并同一阶段的普通进展。
    stage = (value.get('status'), (value.get('progress') or {}).get('phase'))
    should_notify_line = (stage != cursor.last_stage) or is_final_or_blocked or is_action_state or (line != cursor.last_line and (now - cursor.last_progress_time >= 20.0))
    if line != cursor.last_line and should_notify_line:
        session.notify(line)
        cursor.last_line = line
        cursor.last_progress_time = now
    cursor.last_stage = stage

    # 每条宿主回执按调用及状态去重；读取和搜索也保留短提示，避免调查阶段看似停住。
    for event in (value.get('progress') or {}).get('events', []):
        call_id = event.get('id')
        raw_text = event.get('text', '')
        if event.get('source') == 'executor' and cursor.events.get(call_id) != (event.get('state'), raw_text):
            cursor.events[call_id] = (event.get('state'), raw_text)
            is_err = event.get('state') == 'error' or '执行报错' in raw_text or bool(re.search(r'退出码\s*[1-9]', raw_text))
            is_action = any(raw_text.startswith(p) for p in ('应用文件修改', '写入文件', '修改文件', '执行命令', '运行命令', '查看命令进展'))
            if is_err:
                session.notify(f"[error] {raw_text}", kind='error')
            elif event.get('kind') == 'tool_discovery':
                session.notify(f'[tools] {raw_text}')
            elif event.get('kind') == 'scope_access':
                session.notify(f'[scope] {raw_text}')
            elif is_action:
                prefix = '[exec] ' if ('命令' in raw_text) else '[patch] '
                session.notify(f"{prefix}{raw_text}")
            else:
                session.notify('[tool] ' + raw_text)

    from .subagents import progress_lines
    for identifier, signature, text in progress_lines(value):
        key = 'subagent:' + identifier
        if cursor.events.get(key) != signature:
            cursor.events[key] = signature
            session.notify(text, kind='warn' if signature[0] in {'failed', 'blocked'} else None)

    if len(cursor.events) > 128:
        cursor.events = dict(list(cursor.events.items())[-64:])
    # 过程正文：宿主下发的 live_progress.updates.rows 是本轮已归档的过程文字。
    # 首次连接时若已有历史行，先标注来源再逐条输出正文——不输出数字条数，避免刷屏。
    rows = ((value.get('progress') or {}).get('updates') or {}).get('rows') or []
    fresh = [row for row in rows if row.get('id') and row['id'] not in cursor.updates]
    if not cursor.imported:
        cursor.imported = True
        if fresh:
            session.say('（以下是本轮在此次连接之前已产生的过程记录。）')
    for row in fresh:
        r_text = row.get('text', '')
        if row.get('is_error') or '[error]' in r_text:
            session.notify(r_text, kind='error')
        else:
            session.say(r_text)
        # 只保留本次 watch 的 ID；长任务的历史缓存提示也只打印一次。
        cursor.updates.add(row['id'])


class Session:
    def __init__(self, client, state, *, directory=None, workspace_id=None, notify=lambda message, **kw: None,
                 say=lambda text: None):
        self.client, self.state = client, state
        self._notify = notify
        # say 输出宿主已归档的公开助手正文（过程进展）；未注入时仍以提示行呈现，不静默丢弃。
        self.say = say if say is not None else self.notify
        self.directory = Path(directory or Path.cwd()).expanduser().resolve()
        self.workspace_id = workspace_id
        self.boot = client.bootstrap()

    def notify(self, message, kind='dim'):
        if callable(self._notify):
            try:
                self._notify(message, kind=kind)
            except TypeError:
                self._notify(message)

    def workspace_matches(self):
        return [w for w in self.boot['workspaces'] if w.get('path')
                and Path(w['path']).resolve() == self.directory]

    def workspace(self, *, create=False):
        if self.workspace_id:
            selected = next((w for w in self.boot['workspaces'] if w['id'] == self.workspace_id), None)
            if selected is None:
                raise CLIError('workspace_unavailable')
            return selected
        matches = self.workspace_matches()
        if len(matches) > 1:
            raise CLIError('workspace_ambiguous', '同一目录有多个工作区，请指定 --workspace 或 --session。',
                           details={'workspaces': [workspace_brief(w) for w in matches]})
        if matches:
            return matches[0]
        if not create:
            return None
        suffix = hashlib.sha256(str(self.directory).encode()).hexdigest()[:8]
        return self.create_workspace(f'{self.directory.name or "root"}-{suffix}')

    def create_workspace(self, name=None, *, read_only=False, extra_write_roots=()):
        if not self.directory.is_dir():
            raise CLIError('workspace_directory_missing')
        name = name or f'{self.directory.name or "root"}-cli-{uuid.uuid4().hex[:6]}'
        row = self.client.post('/workspaces', {'name': name, 'path': str(self.directory), 'description': '',
            **({'access': 'read_only'} if read_only else {}),
            **({'extra_write_roots': list(extra_write_roots)} if extra_write_roots else {})})['workspace']
        self.boot['workspaces'].append(row)
        self.workspace_id = row['id']
        return row

    def sessions(self, *, all_workspaces=False, cursor='', query=''):
        workspace = None if all_workspaces else self.workspace()
        if workspace is None and not all_workspaces:
            return {'sessions': [], 'next_cursor': None}
        data = self.client.get('/conversations', workspaceId=workspace['id'] if workspace else '',
                               cursor=cursor, q=query, limit=50)
        return {'sessions': data['items'], 'next_cursor': data.get('next_cursor')}

    def history(self, cid, *, limit=20, cursor=''):
        return self.client.get('/conversations/' + component(cid) + '/history', limit=limit, cursor=cursor)

    def new_conversation(self):
        if not self.boot.get('agent', {}).get('ready'):
            raise CLIError('agent_unavailable', 'Angelos 宿主尚未就绪。')
        wid = self.workspace(create=True)['id']
        return self.client.post('/conversations', {'workspaceId': wid})['conversation']['id']

    def check_session(self, cid):
        cid = str(cid or '').strip()
        if len(cid) < 32:
            # 支持会话ID前缀匹配接回
            candidates = self.sessions(all_workspaces=True).get('sessions', [])
            matched = [s['id'] for s in candidates if s['id'].startswith(cid)]
            if len(matched) == 1:
                cid = matched[0]
            elif len(matched) > 1:
                raise CLIError('ambiguous_session_id', f'会话ID前缀 {cid} 匹配到多个会话，请提供更长的前缀。')
        data = self.history(cid, limit=1)
        meta = data['conversation']
        workspace = next((w for w in self.boot['workspaces'] if w['id'] == meta['workspaceId']), None)
        if workspace is None:
            raise CLIError('workspace_unavailable')
        if self.workspace_id and workspace['id'] != self.workspace_id:
            raise CLIError('session_workspace_mismatch')
        return data, workspace

    def submit(self, cid, text, *, request_key=None):
        if not text.strip() or len(text) > 12000:
            raise CLIError('invalid_message', '任务正文需为 1–12000 字。', exit_code=2)
        use_subagents = bool(getattr(self, 'next_subagents', False))
        tid = request_key or uuid.uuid4().hex
        if len(tid) > 128 or '/' in tid or tid in {'.', '..'}:
            raise CLIError('invalid_request_key', exit_code=2)
        # 稳定定位在网络写入前落盘；没有落盘成功就不提交有副作用的请求。
        self.state.remember(self.client.endpoint, cid, tid, text=text)
        self.notify('任务定位 ' + cid + '/' + tid)
        try:
            self.client.post('/conversations/' + component(cid) + '/messages',
                             {'text': text, 'request_key': tid, 'attachments': [],
                              **({'subagents': True} if use_subagents else {})})
            self.next_subagents = False
        except KeyboardInterrupt:
            self.next_subagents = False
            raise CLIError('submission_interrupted', '提交观察已中断；任务可能已接收，请按原定位查询。',
                           exit_code=130, details={'reference': cid + '/' + tid}) from None
        except CLIError as exc:
            exc.details.setdefault('reference', cid + '/' + tid)
            if use_subagents and exc.code in {'conversation_busy', 'conversation_queue_pending'}:
                raise CLIError('subagent_mode_requires_idle', '子代理任务尚未接收；请等待会话空闲后再提交，模式仍保留。') from None
            if exc.code != 'submission_unknown':
                raise
            self.next_subagents = False
            # 服务器可能已经接收。查询失败仍保留原定位，绝不创建新键再次发送。
            try:
                value = self.observe(cid, tid)
                value['submission_reconciled'] = True
                return value
            except CLIError:
                raise CLIError('submission_unknown', str(exc), exit_code=4,
                               details={'reference': cid + '/' + tid}) from None
        try:
            return self.observe(cid, tid)
        except CLIError as exc:
            raise CLIError('submission_observation_failed', '任务已接收，但当前结果读取失败；请按原定位查询。',
                           exit_code=4, details={'reference': cid + '/' + tid, 'reason': exc.code}) from None

    def permissions(self, level=None):
        """显式选择复用网页的宿主权限与版本校验；普通查询只读。"""
        if level is not None:
            # 终端可能跨过宿主重启，先取当前令牌，再读取与这次选择相邻的版本。
            self.boot = self.client.bootstrap()
        current = self.client.get('/permissions')['permissions']
        if level is None:
            return current
        if not current.get('available'):
            raise CLIError('permission_controls_unavailable', '当前宿主尚未提供权限切换。')
        level = level.strip().lower()
        levels = [row['id'] for row in current['levels']]
        if level not in levels:
            raise CLIError('invalid_permission_level', '可用宿主权限：' + ' / '.join(levels), exit_code=2)
        try:
            return self.client.post('/permissions', {'level': level, 'revision': current['revision']})['permissions']
        except CLIError as exc:
            messages = {
                'permission_version_conflict': '宿主权限刚被修改，请先查询当前档位，再重新选择。',
                'session_token_required': '宿主连接刚更新，请重新输入权限切换命令。',
                'submission_unknown': '无法确认切换结果。请用 /permissions 或 angelos permissions 查询当前档位。',
            }
            if exc.code not in messages:
                raise
            raise CLIError(exc.code, messages[exc.code], exit_code=exc.exit_code, details=exc.details) from None

    def resolve(self, reference):
        if '/' in reference:
            parts = reference.split('/')
            if len(parts) == 2 and all(parts):
                return tuple(parts)
        # 原始 Agent task_id 只能通过本机已知绑定解析，不扫描/猜测其他会话任务。
        rows = self.state.rows(self.client.endpoint)
        matches = [r for r in rows if r.get('task_id') == reference]
        if len(matches) == 1:
            return matches[0]['conversation_id'], matches[0]['turn_id']
        raise CLIError('task_reference_required', '请使用提交时显示的 会话ID/轮次ID。')

    def observe(self, cid, tid, *, cached=None):
        query = {'if_epoch': cached['epoch'], 'if_revision': cached['revision']} if cached else {}
        data = self.client.get(f'/conversations/{component(cid)}/turns/{component(tid)}', **query)
        if data.get('unchanged'):
            if not cached:
                raise CLIError('invalid_response')
            turn = {**cached['turn'], **data['observation']}
        else:
            turn = data['turn']
        if cached is not None:
            cached.update(turn=turn, epoch=data['epoch'], revision=data['revision'])
        value = snapshot(cid, turn)
        facts = (value.get('progress') or {}).get('snapshot')
        if facts:
            self.last_confirmation = (cid, tid, time.strftime('%Y-%m-%d %H:%M:%S'), facts)
        if value.get('task_id'):
            # 只在绑定首次出现时落盘；实时轮询不会持续写客户端磁盘。
            previous = self.state.read(self.client.endpoint, cid + '/' + tid)
            if previous.get('task_id') != value['task_id']:
                self.state.remember(self.client.endpoint, cid, tid, task_id=value['task_id'], state='observed')
        return with_patch_steps(self.client, value)

    def approvals(self, value):
        data = self.client.get('/permissions')['permissions']
        return [row for row in data.get('pending', []) if row.get('conversationId') == value['conversation_id']
                and row.get('taskId') == value.get('task_id') and row.get('attempt') == value.get('attempt')]

    def approve(self, value, row, decision):
        # 使用用户看到的修订号，不能在批准前偷偷换成最新参数/权限版本。
        if (row.get('conversationId'), row.get('taskId'), row.get('attempt')) != (
                value['conversation_id'], value.get('task_id'), value.get('attempt')):
            raise CLIError('approval_task_mismatch')
        return self.client.post('/approvals/' + component(row['id']),
                                {'revision': row['revision'], 'decision': decision})

    def watch(self, cid, tid, *, timeout=300, interval=.7, approval_handler=None, cursor=None):
        started = time.monotonic()
        cursor = cursor if cursor is not None else WatchCursor()
        while True:
            value = self.observe(cid, tid, cached=cursor.cached)
            render_progress(self, value, cursor)
            if value['active']:
                pending = self.approvals(value)
                if pending:
                    value['pending_approvals'] = pending
                    if approval_handler is None or not approval_handler(value, pending):
                        return value
            # 任务结果可能先于 worker 退出。等同一轮的收尾快照，避免把正在执行
            # 的旧阶段当作最终工作目标状态；超时和等待用户审批仍由原入口处理。
            if not value['active']:
                return value
            if timeout and time.monotonic() - started >= timeout:
                value['observation_timed_out'] = True
                return value
            time.sleep(interval)

    def control(self, value, action, text=''):
        if action != 'cancel':
            allowed = next((row for row in value['allowed_actions'] if row['action'] == action), None)
            if not allowed or not allowed['allowed']:
                raise CLIError((allowed or {}).get('reason') or 'action_unavailable')
        payload = {'attempt': value['attempt'], 'version': value['version']}
        if action in {'resume', 'supplement'}:
            payload['request_key'] = uuid.uuid4().hex
        if action in {'answer', 'supplement'}:
            if not text.strip():
                raise CLIError('answer_required', exit_code=2)
            payload['text'] = text
        if action == 'answer':
            payload['question_id'] = (value['question'] or {})['id']
        path = f"/conversations/{component(value['conversation_id'])}/turns/{component(value['turn_id'])}/{action}"
        try:
            self.client.post(path, payload)
        except CLIError as exc:
            if action == 'answer' and exc.code in MATERIAL_ERRORS:
                try:
                    problem = material_problem(self.observe(value['conversation_id'], value['turn_id']))
                except CLIError:
                    problem = ''
                if problem:
                    raise CLIError(exc.code, problem, exit_code=exc.exit_code, details=exc.details) from None
            raise
        return self.observe(value['conversation_id'], value['turn_id'])

    def compact(self, cid, reason=''):
        return self.client.post('/conversations/' + component(cid) + '/compact', {'reason': reason})

    def artifacts(self, cid, tid):
        value = self.observe(cid, tid)
        history = self.client.get(f'/conversations/{component(cid)}/artifact-history/{component(tid)}')['history']
        return {'reference': cid + '/' + tid, 'current': value['artifacts'], 'history': history}

    def download(self, cid, tid, index, destination, *, attempt=None, result_hash=None):
        path = f'/conversations/{component(cid)}'
        if attempt is not None:
            if attempt < 1 or not result_hash or len(result_hash) != 64 or any(c not in '0123456789abcdef' for c in result_hash):
                raise CLIError('invalid_history_reference', exit_code=2)
            path += f'/artifact-history/{component(tid)}/{attempt}/{result_hash}/{index}/download'
        else:
            path += f'/artifacts/{component(tid)}/{index}'
        raw = self.client.request(path, binary=True)
        # 下载地址来自任务回执；本地目标必须由用户指定，独占创建且不覆盖符号链接。
        target = Path(destination).expanduser()
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise CLIError('destination_exists', '目标已存在，请指定新文件。') from None
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return {'path': str(target.absolute()), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
