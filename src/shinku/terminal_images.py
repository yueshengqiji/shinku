"""本机终端的短期图片原件。记忆原消息决定可见性，附件库只保存可按需取回的字节。"""
from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sqlite3
import time

from .qq.napcat import NapCatVisualInput

TTL = 24 * 3600
CATALOGUE_LIMIT = 24
SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs (
    conversation TEXT, digest TEXT, data BLOB NOT NULL, PRIMARY KEY(conversation,digest));
CREATE TABLE IF NOT EXISTS refs (
    conversation TEXT, message TEXT, position INTEGER, record TEXT NOT NULL, version TEXT NOT NULL,
    digest TEXT NOT NULL, mime TEXT NOT NULL, name TEXT NOT NULL, received REAL NOT NULL, expires REAL NOT NULL,
    PRIMARY KEY(conversation,message,position));
CREATE INDEX IF NOT EXISTS refs_recent ON refs(conversation,received DESC);
CREATE INDEX IF NOT EXISTS refs_expiry ON refs(expires);
CREATE INDEX IF NOT EXISTS refs_blob ON refs(conversation,digest);
CREATE INDEX IF NOT EXISTS refs_record ON refs(record);
CREATE TRIGGER IF NOT EXISTS remove_unused_blob AFTER DELETE ON refs BEGIN
    DELETE FROM blobs WHERE conversation=OLD.conversation AND digest=OLD.digest AND NOT EXISTS
        (SELECT 1 FROM refs WHERE conversation=OLD.conversation AND digest=OLD.digest);
END;
"""


@contextmanager
def read_transaction(path):
    uri = path.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        yield db


class TerminalImageStore:
    def __init__(self, root, memory, *, clock=time.time):
        self.path = Path(root) / 'terminal_attachments' / 'images.sqlite3'
        self.memory = memory
        self.clock = clock
        memory.store.on_forget(self.forget)

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=4)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA secure_delete=ON')
            db.executescript(SCHEMA)
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM refs WHERE expires <= ?', (self.clock(),))
            yield db

    def forget(self, *, scope, record_ids):
        if not self.path.exists():
            return
        with self.transaction() as db:
            if not scope and not record_ids:  # 记忆库重置
                db.execute('DELETE FROM refs')
            else:
                db.executemany('DELETE FROM refs WHERE record=?', ((key,) for key in record_ids))

    def bind(self, conversation, owner, message, owner_valid):
        return TerminalImageTurn(self, conversation, owner, message, self.clock(), owner_valid)


@dataclass
class TerminalImageTurn:
    store: TerminalImageStore
    conversation: str
    owner: str
    message: str
    received: float
    owner_valid: Callable[[], bool] = field(repr=False)
    offered: dict = field(default_factory=dict, repr=False)
    selected: tuple = ()
    authority_valid: Callable[[], bool] | None = field(default=None, repr=False)

    def _original(self, db, message):
        memory = self.store.memory
        scope = memory.scope_for(self.conversation, 'desktop')
        source = 'turn:' + self.conversation + ':' + message
        row = db.execute('SELECT event_id FROM memory_events WHERE scope=? AND source_id=?',
                         (scope, source)).fetchone()
        if row:
            original = memory.integrity_reader.retained_original(db, record_id='event:' + row[0],
                scope=scope, conversation_id=self.conversation, now=int(memory.clock()))
            if (original and original.metadata.get('role') == 'user'
                    and original.metadata.get('sender_id') == self.owner
                    and original.metadata.get('conversation_type') == 'desktop'
                    and original.metadata.get('message_id') == message):
                return original
        return None

    def prepare(self, turn):
        """入站原话已保存。索引与字节同时提交；已被遗忘的消息不会因附件库而恢复。"""
        inputs = turn.visuals_for(self.message)
        if not inputs and not self.store.path.exists():
            return
        with self.store.transaction() as blobs, read_transaction(self.store.memory.store.path) as sources:
            record = self._original(sources, self.message) if inputs else None
            if record:
                for index, item in enumerate(inputs):
                    prefix, body = item.data_url.split(',', 1)
                    raw = base64.b64decode(body, validate=True)
                    digest = sha256(raw).hexdigest()
                    added = blobs.execute('INSERT OR IGNORE INTO refs VALUES(?,?,?,?,?,?,?,?,?,?)',
                        (self.conversation, self.message, index, record.record_id, record.metadata['source_version'],
                         digest, prefix, item.reference, self.received, self.received + TTL))
                    if added.rowcount:
                        blobs.execute('INSERT OR IGNORE INTO blobs VALUES(?,?,?)', (self.conversation, digest, raw))
            rows = blobs.execute('SELECT * FROM refs WHERE conversation=? AND received<=? AND message!=? '
                                 'ORDER BY received DESC,rowid DESC', (self.conversation, self.received, self.message))
            originals = {}
            for row in rows:
                mid = row['message']
                if mid not in originals:
                    originals[mid] = self._original(sources, mid)
                old = originals[mid]
                if not old or old.metadata['source_version'] != row['version']:
                    blobs.execute('DELETE FROM refs WHERE conversation=? AND message=?', (self.conversation, mid))
                    continue
                # 模型只能选本轮目录内的编号，不能指定路径、身份或其他会话。
                key = f"{mid}/{row['position'] + 1}"
                sent_at = datetime.fromtimestamp(old.created_at, timezone.utc).isoformat()
                self.offered[key] = ({**row, 'sent_at': sent_at}, old.text[:240])
                if len(self.offered) >= CATALOGUE_LIMIT:
                    break

    def catalogue(self):
        return [{'id': key, 'name': row['name'], 'sent_at': row['sent_at'], 'sent_with': text}
                for key, (row, text) in reversed(self.offered.items())]

    def available(self, keys, *, load=False):
        """读取前及交付前复核同一原件。仅实际读取时延长所选引用的有效期。"""
        access = self.store.transaction() if load else read_transaction(self.store.path)
        with access as blobs, read_transaction(self.store.memory.store.path) as sources:
            by_message = {}
            originals = {}
            for key in keys:
                row, _ = self.offered[key]
                mid = row['message']
                if mid not in originals:
                    originals[mid] = self._original(sources, mid)
                old = originals[mid]
                args = (self.conversation, mid, row['position'], row['digest'], row['version'])
                if not old or old.metadata['source_version'] != row['version'] or not blobs.execute(
                    'SELECT 1 FROM refs WHERE conversation=? AND message=? AND position=? AND digest=? AND version=? AND expires>?',
                    (*args, self.store.clock())).fetchone():
                    return None
                if load:
                    data = blobs.execute('SELECT data FROM blobs WHERE conversation=? AND digest=?',
                                         (self.conversation, row['digest'])).fetchone()
                    if not data or sha256(data[0]).hexdigest() != row['digest']:
                        return None
                    url = row['mime'] + ',' + base64.b64encode(data[0]).decode('ascii')
                    item = NapCatVisualInput('terminal', row['name'], url, mid, self.owner, reference_kind='inherited')
                    by_message.setdefault(mid, []).append(item)
            if load:
                for key in keys:
                    row = self.offered[key][0]
                    blobs.execute('UPDATE refs SET expires=? WHERE conversation=? AND message=? AND position=?',
                        (self.store.clock() + TTL, self.conversation, row['message'], row['position']))
            return tuple((mid, tuple(items)) for mid, items in by_message.items())

    def guard(self, phase='reply'):
        # 片段只在宿主内部缓冲；生成前后及交付时完整核验，避免逐个 token 重开两个 SQLite 库。
        if self.selected:
            try:
                if not self.owner_valid() or not self.authority_valid or not self.authority_valid():
                    return 'terminal_image_permission_changed'
                if phase != 'stream' and self.available(self.selected) is None:
                    return 'terminal_image_source_unavailable'
            except (sqlite3.Error, OSError):
                return 'terminal_image_source_unavailable'
        return ''
