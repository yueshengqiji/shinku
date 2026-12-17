"""本机终端持有真红父对话到工作台分支的索引。工作台始终持有执行状态和审批。

写入前记录稳定引用；网络结果未知时只读核对。终端重开无需重新提交或启动执行器。
"""
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from .angelos_cli.client import CLIError, Client, component
from .angelos_cli.display import snapshot
from .terminal_branch_protocol import checked_action, conversation_id


def stable_key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:32]


class Branches:
    def __init__(self, parent, *, endpoint, directory=None, state_root=None, client_factory=Client):
        self.endpoint = Client(endpoint).endpoint
        self.scope = stable_key(parent, self.endpoint)
        self.directory = Path(directory or Path.cwd()).resolve()
        root = Path(state_root or os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state')/'shinku-chat'
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root/'branches.sqlite3'
        self.client_factory = client_factory
        with self.database() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS branches (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, creation TEXT UNIQUE NOT NULL,
                cid TEXT NOT NULL, workspace TEXT NOT NULL, title TEXT NOT NULL, tid TEXT NOT NULL,
                phase TEXT NOT NULL, observation TEXT NOT NULL DEFAULT '{}')''')
            db.execute('CREATE INDEX IF NOT EXISTS branches_by_parent ON branches(scope,id)')
        self.path.chmod(0o600)

    @contextmanager
    def database(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def rows(self):
        with self.database() as db:
            return [dict(row) for row in db.execute('SELECT * FROM branches WHERE scope=? ORDER BY id', (self.scope,))]

    def catalogue(self, *, handles=None):
        result = []
        with self.database() as db:
            rows = db.execute('SELECT id,title,observation FROM branches WHERE scope=? ORDER BY id DESC LIMIT 100',
                              (self.scope,)).fetchall()[::-1]
        for index, row in enumerate(rows):
            item = {'id': str(row['id']), 'title': row['title']}
            observed = json.loads(row['observation'])
            if handles is not None:
                handles[item['id']] = (observed.get('attempt'), observed.get('question_id'), observed.get('version'))
            # 普通聊天只附最近四项短回执；主动查询仍可读完整分支列表。
            if observed and index >= len(rows) - 4:
                item['last_receipt'] = self.describe(row, observed)[:480]
            result.append(item)
        return result

    def row(self, target):
        with self.database() as db:
            row = db.execute('SELECT * FROM branches WHERE scope=? AND id=?', (self.scope, target)).fetchone()
        if row is None:
            raise CLIError('unknown_branch')
        return dict(row)

    def _workspace(self, workspaces, name):
        if name:
            matches = [w for w in workspaces if name in {w['id'], w['name']}]
        else:
            matches = [w for w in workspaces if w.get('path') and Path(w['path']).resolve() == self.directory]
            if not matches:
                matches = [w for w in workspaces if w['id'] == 'default']
        if len(matches) != 1:
            raise CLIError('workspace_ambiguous' if matches else 'workspace_unavailable',
                           '请指定已登记的工作区名称或 ID。')
        return matches[0]['id']

    def _phase(self, row, phase):
        with self.database() as db:
            db.execute('UPDATE branches SET phase=? WHERE scope=? AND id=? AND tid=?',
                       (phase, self.scope, row['id'], row['tid']))

    def create(self, client, boot, entry, key, shared):
        wid = self._workspace(boot['workspaces'], entry.get('workspace'))
        cid = conversation_id(key)
        task = entry.get('text')
        tid = stable_key(key, 'turn') if task else ''
        message = task or ''
        if task and shared:
            message += '\n共同要求：' + shared
        if len(message) > 12000:
            raise CLIError('branch_request_too_long')
        with self.database() as db:
            cursor = db.execute("""INSERT OR IGNORE INTO branches(scope,creation,cid,workspace,title,tid,phase)
                VALUES(?,?,?,?,?,?,'creating')""", (self.scope, key, cid, wid, entry['title'], ''))
            if not cursor.rowcount:
                row = db.execute('SELECT id FROM branches WHERE scope=? AND creation=?', (self.scope, key)).fetchone()
                return f"#{row['id']} 已有登记，请查看原分支。"
            branch = cursor.lastrowid
        row = self.row(branch)
        result = client.post('/conversations', {'workspaceId': wid, 'creationKey': key})['conversation']
        if (result.get('id'), result.get('workspaceId')) != (cid, wid):
            raise CLIError('branch_binding_mismatch')
        self._phase(row, 'empty')
        if task:
            self._start(client, row, tid, message)
        workspace_name = next(w['name'] for w in boot['workspaces'] if w['id'] == wid)
        return f"#{branch} {entry['title']} · {workspace_name} · " + ('工作台已接收任务' if task else '已建空会话')

    def _start(self, client, row, tid, text):
        # 两个终端同时给空会话下任务时仅一方占位，宿主再与工作台直接输入互斥。
        with self.database() as db:
            changed = db.execute("""UPDATE branches SET tid=?, phase='submitting', observation='{}'
                WHERE scope=? AND id=? AND tid='' AND phase='empty'""", (tid, self.scope, row['id'])).rowcount
        if not changed:
            raise CLIError('branch_already_started')
        row['tid'] = tid
        try:
            value = client.post('/conversations/' + component(row['cid']) + '/messages', {
                'text': text, 'request_key': tid, 'attachments': [], 'first_turn_only': True})['conversation']
        except CLIError as exc:
            # 只释放宿主明确在写入前拒绝的占位；超时保留原定位，永不自动重发。
            if exc.code in {'first_turn_exists', 'agent_unavailable', 'conversation_queue_pending', 'conversation_busy'}:
                with self.database() as db:
                    db.execute("UPDATE branches SET tid='', phase='empty' WHERE scope=? AND id=? AND tid=?",
                               (self.scope, row['id'], tid))
            raise
        if value.get('id') != row['cid'] or not any(t['id'] == row['tid'] for t in value.get('turns', [])):
            raise CLIError('submission_unknown')
        self._phase(row, 'submitted')

    def observe(self, client, row):
        """精确读同一轮。完成正文由工作台已有版本/来源校验投影，未知状态始终可重查。"""
        if not row['tid']:
            history = client.get('/conversations/' + component(row['cid']) + '/history', order='asc', limit=1)
            meta = history['conversation']
            if (meta.get('id'), meta.get('workspaceId')) != (row['cid'], row['workspace']):
                raise CLIError('branch_binding_mismatch')
            # 主人在工作台中给空分支发起的第一轮也接回；之后不随工作台最新轮漂移。
            if history['items']:
                tid = history['items'][0]['turn']['id']
                with self.database() as db:
                    db.execute("UPDATE branches SET tid=?, phase='submitted' WHERE scope=? AND id=? AND tid=''",
                               (tid, self.scope, row['id']))
                return self.observe(client, self.row(row['id']))
            if row['phase'] != 'empty':
                self._phase(row, 'empty')
            return {'status': '空会话', 'active': False, 'reply': ''}
        path = f"/conversations/{component(row['cid'])}/turns/{component(row['tid'])}"
        turn = client.get(path)['turn']
        if turn.get('id') != row['tid']:
            raise CLIError('branch_binding_mismatch')
        return snapshot(row['cid'], turn)

    def report(self, target=None, *, changes=False, refresh_finished=False):
        client = self.client_factory(self.endpoint)
        rows = [self.row(target)] if target else self.rows()
        lines = []
        pending = None
        for row in rows:
            previous = json.loads(row['observation'])
            if changes and previous.get('finished') and not refresh_finished:
                continue
            try:
                value = self.observe(client, row)
                if value.get('active') and value.get('task_id'):
                    if pending is None:
                        pending = client.get('/permissions')['permissions'].get('pending', [])
                    approval = any(p.get('conversationId') == row['cid'] and p.get('taskId') == value['task_id']
                                   and p.get('attempt') == value['attempt'] for p in pending)
                else:
                    approval = False
                question = value.get('question') or {}
                reply = value.get('reply') or ''
                if len(reply) > 2400:
                    reply = reply[:2400] + f"…（/angelos {row['id']} 查看完整结果）"
                artifacts = [str(a.get('name') or a.get('filename') or a.get('id') or '')[:128]
                             for a in (value.get('artifacts') or [])[:8] if isinstance(a, dict)]
                status = '正在接收结果' if value.get('result_pending') else value['status']
                item = {'artifacts': list(filter(None, artifacts)), 'status': '待批准' if approval else status, 'reply': reply,
                        'question_id': question.get('id'), 'attempt': value.get('attempt'),
                        'version': value.get('version'), 'question': question.get('text', '') or question.get('question', ''),
                        'reason': value.get('reason', ''), 'finished': value['status'] in
                        {'completed','partial','failed','canceled'} and not value.get('result_pending')}
            except CLIError as exc:
                item = {'status': '暂未确认', 'reason': exc.code}
            if item != previous:
                with self.database() as db:
                    # 慢读返回时另一终端可能已经收到了更新；避免把旧观察覆盖到新回执上。
                    written = db.execute("""UPDATE branches SET observation=?
                        WHERE scope=? AND id=? AND tid=? AND observation=?""",
                        (json.dumps(item, ensure_ascii=False), self.scope, row['id'],
                         row['tid'], row['observation'])).rowcount
                if not written and changes:
                    continue
            line = self.describe(row, item)
            if changes:
                if previous and line == self.describe(row, previous):
                    continue
                if (not item.get('finished') and not item.get('question')
                        and item['status'] not in {'待批准', '暂未确认', 'blocked', 'waiting_user'}):
                    continue
            lines.append(line)
        return lines

    @staticmethod
    def describe(row, item):
        extra = item.get('question') or item.get('reply') or item.get('reason') or ''
        labels = {'waiting_user': '等你回答', 'completed': '已完成', 'failed': '失败', 'blocked': '受阻',
                  'partial': '部分完成', 'canceled': '已取消', 'running': '运行中', 'preparing': '准备中',
                  'submitting': '正在提交', 'executing': '执行中', 'queued': '已排队', 'unknown': '状态未知'}
        status = labels.get(item['status'], item['status'])
        lines = [f"#{row['id']} {row['title']} · {status}"]
        if extra:
            lines.append(str(extra))
        if item.get('artifacts'):
            lines.append('产物：' + '、'.join(item['artifacts']))
        return '\n'.join(lines)

    def execute(self, args, original, request_id, *, handles=None):
        checked_action(args, self.catalogue(), original)
        op = args['operation']
        if op == 'status':
            return self.report(args.get('target')) or ['当前对话还没有工作台分支。']
        row = self.row(args['target']) if 'target' in args else None
        client = self.client_factory(self.endpoint)
        if op == 'create':
            boot = client.bootstrap()
            if not boot['agent'].get('keyedConversations'):
                raise CLIError('workbench_upgrade_required', '工作台需支持可接回的新会话。')
            lines = []
            for index, entry in enumerate(args['branches']):
                try:
                    lines.append(self.create(client, boot, entry, stable_key(self.scope, request_id, index), args.get('shared', '')))
                except CLIError as exc:
                    lines.append(entry['title'] + ' · 未确认受理（' + exc.code + '）')
            return lines
        if op == 'start':
            tid = stable_key(self.scope, request_id, 'turn')
            self._start(client, row, tid, args['text'])
        elif op in {'answer', 'supplement'}:
            view = self.observe(client, row)
            if not any(a['action'] == op and a['allowed'] for a in view.get('allowed_actions', [])):
                raise CLIError('action_unavailable')
            if op == 'answer':
                # 用户回答的是已经展示的问题；后台出现新问题时先重新展示，不能替换句柄。
                shown = json.loads(row['observation'])
                question = view.get('question') or {}
                previous = (shown.get('attempt'), shown.get('question_id'), shown.get('version'))
                expected = previous if handles is None else handles.get(args['target'])
                if not question.get('id') or (view['attempt'], question['id'], view['version']) != expected:
                    raise CLIError('question_changed', '待答问题已变化，请用 /tasks 核对。')
            payload = {'attempt': view['attempt'], 'version': view['version'], 'text': args['text']}
            if op == 'answer':
                payload['question_id'] = (view.get('question') or {}).get('id')
            else:
                payload['request_key'] = stable_key(self.scope, request_id, op)
            path = f"/conversations/{component(row['cid'])}/turns/{component(row['tid'])}/{op}"
            receipt = client.post(path, payload)['conversation']
            updated = next((t for t in receipt.get('turns', []) if t['id'] == row['tid']), {})
            key = payload.get('request_key') or payload.get('question_id')
            if receipt.get('id') != row['cid'] or not any(s.get('id') == key and s.get('text') == args['text']
                    for s in updated.get('supplements', [])):
                raise CLIError('submission_unknown')
        else:
            raise CLIError('invalid_branch_operation')
        return [f"#{row['id']} {row['title']} · 工作台已接收"]
