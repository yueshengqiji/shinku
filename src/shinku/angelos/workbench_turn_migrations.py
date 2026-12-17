"""显式启动事务中的轮次迁移与兼容导出，不在GET中回填历史。

升级保留逐字节旧JSON作为只读证据，当前元信息/轮次成为唯一读写来源。
DDL、证据、拆分、存储版本原子提交；旧版索引初始化看到版本2即明确拒绝。
降级必须导出到新的独立数据库，不能把正在增长的当前库覆盖回旧格式。
"""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time

from . import workbench_turns as turns


def initialize(db):
    """调用者必须持BEGIN IMMEDIATE；返回后仍由调用者维护派生列表索引再提交。"""
    if not db.in_transaction:
        raise ValueError('turn_migration_requires_transaction')
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='workbench_storage_meta'").fetchone()
    if exists:
        version = db.execute("SELECT value FROM workbench_storage_meta WHERE key='schema'").fetchone()
        if version != (turns.STORAGE_VERSION,):
            raise ValueError('workbench_storage_version_unsupported')
        # 已迁移库也更新触发器逻辑；只替换DDL，不回填、重写原件或变更存储版本。
        _metadata_triggers(db)
        return False
    prior = db.execute("SELECT 1 FROM sqlite_master WHERE name='workbench_query_meta'").fetchone()
    if prior:
        version = db.execute("SELECT value FROM workbench_query_meta WHERE key='schema'").fetchone()
        if version is not None and version != (1,):
            raise ValueError('workbench_storage_version_unsupported')
    db.execute('CREATE TABLE workbench_storage_meta (key TEXT PRIMARY KEY,value INTEGER NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS workbench_query_meta (key TEXT PRIMARY KEY,value INTEGER NOT NULL)')
    db.execute("INSERT OR IGNORE INTO workbench_query_meta VALUES ('generation',0)")
    db.execute('CREATE TABLE IF NOT EXISTS workbench_query_dirty (id TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE workbench_text_dirty (id TEXT PRIMARY KEY)')
    db.execute('''CREATE TABLE IF NOT EXISTS workbench_conversations (
        id TEXT PRIMARY KEY,workspace_id TEXT NOT NULL,updated REAL NOT NULL,summary TEXT NOT NULL,
        search_body TEXT NOT NULL,search_normalized TEXT NOT NULL,monitoring INTEGER NOT NULL,
        preparing INTEGER NOT NULL,submitting INTEGER NOT NULL,busy INTEGER NOT NULL)''')
    db.execute('''CREATE TABLE workbench_turn_state (cid TEXT PRIMARY KEY,epoch TEXT NOT NULL,
        revision INTEGER NOT NULL,floor INTEGER NOT NULL,next_position INTEGER NOT NULL,turn_count INTEGER NOT NULL,
        preparing_count INTEGER NOT NULL,submitting_count INTEGER NOT NULL,executing_count INTEGER NOT NULL,
        monitoring_count INTEGER NOT NULL,question_count INTEGER NOT NULL)''')
    db.execute('''CREATE TABLE workbench_turns (cid TEXT NOT NULL,tid TEXT NOT NULL,position INTEGER NOT NULL,
        revision INTEGER NOT NULL,payload TEXT NOT NULL,fingerprint TEXT NOT NULL,projection TEXT NOT NULL,
        search_text TEXT NOT NULL,search_normalized TEXT NOT NULL,task_id TEXT,stage TEXT NOT NULL,
        monitoring INTEGER NOT NULL,question INTEGER NOT NULL,observations TEXT NOT NULL,
        PRIMARY KEY(cid,tid),UNIQUE(cid,position))''')
    for name, columns in [('task', 'task_id'), ('monitor', 'monitoring'), ('stage', 'stage'), ('question', 'question')]:
        db.execute(f'CREATE INDEX workbench_turns_{name} ON workbench_turns(cid,{columns},position)')
    db.execute('''CREATE TABLE workbench_turn_events (cid TEXT NOT NULL,revision INTEGER NOT NULL,
        tid TEXT,position INTEGER,deleted INTEGER NOT NULL,PRIMARY KEY(cid,revision))''')
    db.execute('''CREATE TABLE workbench_turn_tombstones (cid TEXT NOT NULL,tid TEXT NOT NULL,
        position INTEGER NOT NULL,revision INTEGER NOT NULL,PRIMARY KEY(cid,tid))''')
    db.execute('CREATE INDEX workbench_tombstones_revision ON workbench_turn_tombstones(cid,revision)')
    db.execute('''CREATE TABLE workbench_legacy_conversations (id TEXT PRIMARY KEY,payload TEXT NOT NULL,
        sha256 TEXT NOT NULL,migrated_at REAL NOT NULL)''')
    # 原A1触发器会删除整个派生索引，造成每次进度变化都重建全文搜索；元信息新触发器只标脏。
    for name in ('insert', 'update', 'delete'):
        db.execute(f'DROP TRIGGER IF EXISTS workbench_query_{name}')
    _triggers(db)
    # 使用有界游标遍历旧行；同一事务内处理一条原件，异常时包括DDL/旧JSON变更全部回滚。
    last = None
    while True:
        where, args = ("kind='conversation' AND id>?", (last,)) if last is not None else ("kind='conversation'", ())
        rows = db.execute(f'SELECT id,payload FROM items WHERE {where} ORDER BY id LIMIT 32', args).fetchall()
        if not rows:
            break
        for cid, raw in rows:
            value = json.loads(raw)
            if value.get('id') != cid:
                raise ValueError('legacy_conversation_identity_mismatch')
            db.execute('INSERT INTO workbench_legacy_conversations VALUES (?,?,?,?)',
                       (cid, raw, turns.digest(raw), time.time()))
            turns.put_full(db, value)
        last = rows[-1][0]
    db.execute("INSERT INTO workbench_storage_meta VALUES ('schema',?)", (turns.STORAGE_VERSION,))
    db.execute("INSERT OR REPLACE INTO workbench_query_meta VALUES ('schema',?)", (turns.STORAGE_VERSION,))
    return True


def _triggers(db):
    for event in ('INSERT', 'UPDATE'):
        db.execute(f'''CREATE TRIGGER workbench_turn_guard_{event.lower()} BEFORE {event} ON items
            WHEN NEW.kind='conversation' AND (json_type(NEW.payload,'$.turns') IS NOT NULL
                OR json_extract(NEW.payload,'$.id') IS NOT NEW.id)
            BEGIN SELECT RAISE(ABORT,'workbench_legacy_write_rejected'); END''')
    _metadata_triggers(db)
    # 不依赖连接PRAGMA foreign_keys/recursive_triggers；旧SQL删除或OR REPLACE换kind也不留幽灵行。
    def cleanup(identity):
        tables = ('workbench_turns', 'workbench_turn_events', 'workbench_turn_tombstones', 'workbench_turn_state')
        sql = ''.join(f'DELETE FROM {table} WHERE cid={identity};' for table in tables)
        sql += ''.join(f'DELETE FROM {table} WHERE id={identity};' for table in
                       ('workbench_conversations', 'workbench_query_dirty', 'workbench_text_dirty'))
        return sql + "UPDATE workbench_query_meta SET value=value+1 WHERE key='generation';"
    db.execute(f'''CREATE TRIGGER workbench_turn_delete AFTER DELETE ON items
        WHEN OLD.kind='conversation' BEGIN {cleanup('OLD.id')} END''')
    db.execute(f'''CREATE TRIGGER workbench_turn_kind_update AFTER UPDATE ON items
        WHEN OLD.kind='conversation' AND NEW.kind<>'conversation' BEGIN {cleanup('OLD.id')} END''')
    db.execute(f'''CREATE TRIGGER workbench_turn_kind_replace AFTER INSERT ON items
        WHEN NEW.kind<>'conversation' AND EXISTS (SELECT 1 FROM workbench_turn_state WHERE cid=NEW.id)
        BEGIN {cleanup('NEW.id')} END''')
    for event in ('UPDATE', 'DELETE'):
        db.execute(f'''CREATE TRIGGER workbench_legacy_readonly_{event.lower()} BEFORE {event} ON workbench_legacy_conversations
            BEGIN SELECT RAISE(ABORT,'legacy_evidence_readonly'); END''')


def _metadata_triggers(db):
    # 外层UPSERT的冲突策略可覆盖触发器内部OR IGNORE；用存在性条件避免实际制造冲突。
    # state与dirty都可能已存在（连续保存草稿/全量兼容写），不能靠IGNORE保证幂等。
    metadata_body = '''
        INSERT INTO workbench_turn_state SELECT NEW.id,lower(hex(randomblob(16))),0,0,0,0,0,0,0,0,0
            WHERE NOT EXISTS (SELECT 1 FROM workbench_turn_state WHERE cid=NEW.id);
        UPDATE workbench_turn_state SET revision=revision+1 WHERE cid=NEW.id;
        INSERT INTO workbench_turn_events SELECT cid,revision,NULL,NULL,0 FROM workbench_turn_state WHERE cid=NEW.id;
        INSERT INTO workbench_query_dirty SELECT NEW.id
            WHERE NOT EXISTS (SELECT 1 FROM workbench_query_dirty WHERE id=NEW.id);
        UPDATE workbench_query_meta SET value=value+1 WHERE key='generation';'''
    for event in ('insert', 'update'):
        db.execute(f'DROP TRIGGER IF EXISTS workbench_turn_meta_{event}')
    db.execute(f'''CREATE TRIGGER workbench_turn_meta_insert AFTER INSERT ON items
        WHEN NEW.kind='conversation' BEGIN {metadata_body} END''')
    db.execute(f'''CREATE TRIGGER workbench_turn_meta_update AFTER UPDATE ON items
        WHEN NEW.kind='conversation' AND (OLD.kind<>NEW.kind OR OLD.payload<>NEW.payload)
        BEGIN {metadata_body} END''')


def export_legacy(db, destination):
    """从调用方一致读事务导出独立旧格式库；不覆盖已有文件，不包含外部归档字节。"""
    if not db.in_transaction:
        raise ValueError('legacy_export_requires_snapshot')
    path = Path(destination)
    # O_EXCL与权限在创建时生效；中途失败保留明确未完成目标，用户可检查而不覆盖原件。
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    records = []
    with closing(sqlite3.connect(path)) as target, target:
        target.execute('CREATE TABLE items (kind TEXT,id TEXT PRIMARY KEY,payload TEXT NOT NULL)')
        target.execute('CREATE TABLE workbench_export_manifest (id TEXT PRIMARY KEY,kind TEXT,sha256 TEXT NOT NULL)')
        for kind, cid, raw in db.execute('SELECT kind,id,payload FROM items ORDER BY id'):
            if kind == 'conversation':
                raw = turns.encoded(turns.full(db, cid))
            target.execute('INSERT INTO items VALUES (?,?,?)', (kind, cid, raw))
            sha = turns.digest(raw)
            target.execute('INSERT INTO workbench_export_manifest VALUES (?,?,?)', (cid, kind, sha))
            records.append({'id': cid, 'kind': kind, 'sha256': sha})
    return {'schema_version': 1, 'records': records, 'external_files_included': False}
