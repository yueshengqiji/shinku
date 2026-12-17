"""工作台记录的唯一写入者。

SQLite 保存工作区、会话元信息和逐轮完整记录；执行事实仍由 AgentPort 提供。
事务只覆盖本机记录，模型请求和工具执行永远在事务之外。文件不进入 Git。
"""
from contextlib import closing, contextmanager, nullcontext
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid


class WorkbenchStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS items (kind TEXT, id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            from .workbench_migrations import initialize_queries
            initialize_queries(db)
            if not db.execute("SELECT 1 FROM items WHERE kind='workspace'").fetchone():
                self.put(db, 'workspace', {'id': 'default', 'name': '日常工作', 'path': '', 'description': ''})
        self.path.chmod(0o600)

    @contextmanager
    def transaction(self):
        """写操作串行提交；锁顺序为调用方工作台锁 -> 本存储写锁 -> SQLite。"""
        with self.lock, closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            yield db

    @contextmanager
    def reading(self):
        """独立只读快照，不等待进程内写锁，也不向 SQLite 申请写事务。"""
        uri = self.path.resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db, db:
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            yield db

    @staticmethod
    def put(db, kind, value):
        if kind == 'conversation':
            from .workbench_turns import put_full, state, Snapshot
            put_full(db, value)
            WorkbenchStore._index(db, value['id'])
            if isinstance(value, Snapshot):
                # 兼容调用方在自己的成功写入后继续持有该dict；仍拒绝别的快照造成的过期覆盖。
                current = state(db, value['id'])
                value.epoch, value.revision = current['epoch'], current['revision']
                revisions = dict(db.execute('SELECT tid,revision FROM workbench_turns WHERE cid=?', (value['id'],)))
                for turn in value['turns']:
                    if isinstance(turn, Snapshot):
                        turn.epoch, turn.revision = current['epoch'], revisions[turn['id']]
            return
        db.execute('''INSERT INTO items (kind,id,payload) VALUES (?,?,?)
            ON CONFLICT(id) DO UPDATE SET kind=excluded.kind,payload=excluded.payload
            WHERE items.kind<>excluded.kind OR items.payload<>excluded.payload''',
            (kind, value['id'], json.dumps(value, ensure_ascii=False)))
    @staticmethod
    def _index(db, cid):
        if db.execute('SELECT 1 FROM workbench_query_dirty WHERE id=?', (cid,)).fetchone():
            from .workbench_queries import index_conversation
            from .workbench_turns import metadata
            index_conversation(db, metadata(db, cid))

    @staticmethod
    def get(db, kind, key):
        if kind == 'conversation':
            from .workbench_turns import full
            return full(db, key)
        row = db.execute('SELECT payload FROM items WHERE kind=? AND id=?', (kind, key)).fetchone()
        if not row:
            raise ValueError('record_not_found')
        return json.loads(row[0])

    def list(self, kind):
        with self.reading() as db:
            if kind == 'conversation':
                # 兼容显式完整历史读取；列表页使用独立轻量索引，不调用这个入口。
                return [self.get(db, kind, row[0]) for row in db.execute("SELECT id FROM items WHERE kind='conversation'")]
            rows = db.execute('SELECT payload FROM items WHERE kind=?', (kind,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def read(self, kind, key):
        with self.reading() as db:
            return self.get(db, kind, key)

    @contextmanager
    def _reader(self, db=None):
        # API可把元信息、轮次、摘要和附件置于同一只读事务，不各读一个时间点。
        with nullcontext(db) if db is not None else self.reading() as connection:
            yield connection

    def conversation_meta(self, cid, *, db=None):
        from .workbench_turns import metadata
        with self._reader(db) as connection:
            return metadata(connection, cid)

    def turn(self, cid, turn_id, *, db=None):
        from .workbench_turns import turn
        with self._reader(db) as connection:
            return turn(connection, cid, turn_id)

    def turn_for_task(self, cid, task_id, *, db=None):
        from .workbench_turns import for_task
        with self._reader(db) as connection:
            return for_task(connection, cid, task_id)

    def turn_window(self, cid, *, db=None, **filters):
        from .workbench_turns import window
        with self._reader(db) as connection:
            return window(connection, cid, **filters)

    def observation_window(self, cid, *, db=None, **filters):
        from .workbench_turns import observation_window
        with self._reader(db) as connection:
            return observation_window(connection, cid, **filters)

    def conversation_stats(self, cid, *, db=None):
        """内部生命周期筛选计数；显示提示和真实任务资格仍由各原调用方核对。"""
        from .workbench_turns import state
        with self._reader(db) as connection:
            value = state(connection, cid)
            return {key: value[key + '_count'] for key in
                    ('turn', 'preparing', 'submitting', 'executing', 'monitoring', 'question')}

    def turn_references(self, cid, *, after=-1, limit=100, db=None):
        from .workbench_turns import state
        if type(after) is not int or after < -1 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('invalid_turn_window')
        with self._reader(db) as connection:
            state(connection, cid)
            rows = connection.execute('''SELECT tid,task_id,stage,position FROM workbench_turns
                WHERE cid=? AND position>? ORDER BY position LIMIT ?''', (cid, after, limit + 1)).fetchall()
            return {'items': [dict(zip(('id', 'task_id', 'stage', 'position'), row)) for row in rows[:limit]],
                    'next_position': rows[limit - 1][3] if len(rows) > limit else None}

    def attachment_summaries(self, cid, *, db=None):
        from .workbench_turns import state
        with self._reader(db) as connection:
            state(connection, cid)
            # 内容只留原记录；SQL按所属会话筛选/投影，Python不载入其他会话附件正文。
            return [dict(id=row[0], name=row[1]) for row in connection.execute('''
                SELECT id,json_extract(payload,'$.name') FROM items
                WHERE kind='attachment' AND json_extract(payload,'$.conversationId')=?''', (cid,))]

    @staticmethod
    def put_meta(db, value):
        from .workbench_turns import put_metadata
        put_metadata(db, value)
        WorkbenchStore._index(db, value['id'])

    @staticmethod
    def put_turn(db, cid, value):
        return WorkbenchStore.put_turns(db, cid, [value])[0]

    @staticmethod
    def put_turns(db, cid, values):
        """一批已观察变化在同一事务落盘，只在末尾更新一次派生会话摘要。"""
        from .workbench_turns import put_turn, state, Snapshot
        updated = [(value, put_turn(db, cid, value)) for value in values]
        WorkbenchStore._index(db, cid)
        epoch = state(db, cid)['epoch']
        return [Snapshot(value, cid=cid, epoch=epoch, revision=revision, kind='turn') for value, revision in updated]

    def change_turn(self, cid, turn_id, update, *, db=None):
        from .workbench_turns import put_turn, put_metadata
        with nullcontext(db) if db is not None else self.transaction() as connection:
            value = self.turn(cid, turn_id, db=connection)
            update(value)
            put_turn(connection, cid, value)
            # 原change('conversation')会更新时间；单轮更新仍保持原会话排序语义。
            meta = self.conversation_meta(cid, db=connection)
            meta['updated'] = time.time()
            put_metadata(connection, meta)
            self._index(connection, cid)
            return self.turn(cid, turn_id, db=connection)

    @staticmethod
    def delete_conversation(db, cid):
        from .workbench_turns import delete_conversation
        delete_conversation(db, cid)

    def turns_page(self, cid, *, db=None, **filters):
        from .workbench_turn_queries import page
        with self._reader(db) as connection:
            return page(connection, cid, **filters)

    def turn_changes(self, cid, *, db=None, **filters):
        from .workbench_turn_queries import changes
        with self._reader(db) as connection:
            return changes(connection, cid, **filters)

    def export_legacy(self, destination):
        from .workbench_turn_migrations import export_legacy
        with self.reading() as db:
            return export_legacy(db, destination)

    def conversation_summaries(self, *, include_search=True):
        from .workbench_queries import conversation_summaries
        with self.reading() as db:
            return conversation_summaries(db, include_search=include_search)

    def conversation_page(self, **filters):
        from .workbench_queries import conversation_page
        with self.reading() as db:
            return conversation_page(db, **filters)

    def conversation_ids(self, *, db=None, **filters):
        from .workbench_queries import conversation_ids
        with self._reader(db) as connection:
            return conversation_ids(connection, **filters)

    def conversation_counts(self):
        from .workbench_queries import conversation_counts
        with self.reading() as db:
            return conversation_counts(db)

    def change(self, kind, key, update):
        with self.transaction() as db:
            value = self.get(db, kind, key)
            update(value)
            value['updated'] = time.time()
            self.put(db, kind, value)
            return value

    def workspace(self, data, key=None):
        name = str(data.get('name', '')).strip()
        path = str(data.get('path', '')).strip()
        description = str(data.get('description', '')).strip()
        if not name or len(name) > 60 or len(path) > 500 or len(description) > 2000:
            raise ValueError('invalid_workspace')
        if path:
            directory = Path(path).expanduser()
            if not directory.is_absolute() or not directory.is_dir():
                raise ValueError('workspace_directory_missing')
            path = str(directory.resolve())
        with self.transaction() as db:
            previous = self.get(db, 'workspace', key) if key else {}
            # 旧客户端省略权限字段时沿用已保存值，编辑名称或路径不能解除只读。
            access = data.get('access', previous.get('access', 'inherit'))
            if not isinstance(access, str) or access not in {'inherit', 'read_only'}:
                raise ValueError('invalid_workspace_access')
            for row in db.execute("SELECT payload FROM items WHERE kind='workspace'"):
                existing = json.loads(row[0])
                if existing['name'] == name and existing['id'] != key:
                    raise ValueError('workspace_name_exists')
            value = dict(id=key or uuid.uuid4().hex, name=name, path=path, description=description, access=access)
            # 只有面向用户的工作区配置能登记额外可写根；不从简介、路径前缀或模型理由推导。
            old_roots = previous.get('extra_write_roots', []) if previous.get('path') == path else []
            roots = data.get('extra_write_roots', old_roots)
            if not isinstance(roots, list) or len(roots) > 16:
                raise ValueError('invalid_workspace_write_roots')
            if roots:
                from shinku.tools.workspace_security import is_sensitive_path
                checked = []
                for raw in roots:
                    if not isinstance(raw, str) or not raw or len(raw) > 500:
                        raise ValueError('invalid_workspace_write_roots')
                    extra = Path(raw)
                    if (not path or not extra.is_absolute() or not extra.is_dir() or extra.resolve() != extra
                            or Path(path).is_relative_to(extra) or extra.is_relative_to(path) or is_sensitive_path(extra)):
                        raise ValueError('invalid_workspace_write_roots')
                    checked.append(str(extra))
                value['extra_write_roots'] = sorted(set(checked))
            self.put(db, 'workspace', value)
            return value

    def conversation(self, workspace, *, creation_key=None):
        with self.transaction() as db:
            self.get(db, 'workspace', workspace)
            # 同一终端请求断线后仍有确定的接回地址；兼容旧客户端的随机建会话。
            cid = uuid.uuid4().hex
            if creation_key is not None:
                if not isinstance(creation_key, str) or len(creation_key) != 32 or uuid.UUID(creation_key).hex != creation_key:
                    raise ValueError('invalid_creation_key')
                from shinku.terminal_branch_protocol import conversation_id
                cid = conversation_id(creation_key)
                if db.execute("SELECT 1 FROM items WHERE kind='conversation' AND id=?", (cid,)).fetchone():
                    previous = self.conversation_meta(cid, db=db)
                    if previous['workspaceId'] != workspace:
                        raise ValueError('idempotency_key_conflict')
                    return previous
            value = dict(id=cid, workspaceId=workspace, title='新会话', draft='',
                         turns=[], created=time.time(), updated=time.time())
            self.put(db, 'conversation', value)
            return value
