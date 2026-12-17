"""A2原语的真实SQLite迁移/单行写/在线收敛；只用合成数据，不启用正式Store入口。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from shinku.angelos import workbench_turns as storage
from shinku.angelos import workbench_turn_migrations as migration
from shinku.angelos import workbench_turn_queries as query


def conversation(cid='c', count=8):
    return {'id': cid, 'workspaceId': 'default', 'title': '合成会话', 'draft': '未发送',
        'created': 1, 'updated': 2, 'unknown_meta': {'保留条件': ['仅合成', False, None]},
        'turns': [{'id': f't{i}', 'stage': 'finished', 'text': f'合成输入 {i}', 'reply': f'合成回复 {i}',
            'result': {'result_hash': f'opaque-original-{i}', 'body': 'preserve-body-' * 1000},
            'reasoning': [{'text': '保留原推理'}], 'attachments': ['synthetic-a'],
            'workspace_snapshot': {'id': 'old', 'description': '原约束'},
            'artifact_history': [{'record_id': f'original-{i}'}], 'unknown': {'index': i}}
            for i in range(count)]}


@contextmanager
def transaction(path, *, write=False):
    db = sqlite3.connect(path, timeout=3)
    try:
        if not write:
            db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def legacy(path, values):
    raw = {row['id']: json.dumps(row, ensure_ascii=False, indent=2) for row in values}
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE items (kind TEXT,id TEXT PRIMARY KEY,payload TEXT NOT NULL)')
        for cid, value in raw.items():
            db.execute('INSERT INTO items VALUES (?,?,?)', ('conversation', cid, value))
        db.execute('INSERT INTO items VALUES (?,?,?)', ('attachment', 'synthetic-a', '{"id":"synthetic-a","content":"合成附件"}'))
    return raw


def normalized(tmp_path, count=8):
    path = tmp_path / 'synthetic.sqlite3'
    original = conversation(count=count)
    legacy(path, [original])
    with transaction(path, write=True) as db:
        assert migration.initialize(db)
    return path, original


def edit(path, tid, **fields):
    with transaction(path, write=True) as db:
        value = storage.turn(db, 'c', tid)
        value.update(fields)
        storage.put_turn(db, 'c', value)


def test_metadata_upsert_continuous_dirty_and_noop_preserve_turn_originals(tmp_path):
    path, original = normalized(tmp_path, count=5)
    with transaction(path, write=True) as db:
        before = storage.state(db, 'c')
        rows = db.execute('SELECT * FROM workbench_turns ORDER BY position').fetchall()
        assert db.execute("SELECT id FROM workbench_query_dirty WHERE id='c'").fetchone()
        # SQL authorizer会检查尚未执行的删除触发器分支；临时审计触发器记录实际发生的写入。
        db.execute('CREATE TEMP TABLE turn_writes (operation TEXT)')
        for operation in ('INSERT', 'UPDATE', 'DELETE'):
            db.execute(f'''CREATE TEMP TRIGGER audit_{operation.lower()} AFTER {operation} ON workbench_turns
                BEGIN INSERT INTO turn_writes VALUES ('{operation}'); END''')
        for number in range(4):
            value = storage.metadata(db, 'c'); value['draft'] = f'连续草稿{number}'
            storage.put_metadata(db, value)
            current = storage.state(db, 'c')
            assert current['revision'] == before['revision'] + number + 1
            assert current['epoch'] == before['epoch'] and current['turn_count'] == 5
            no_change = storage.metadata(db, 'c')
            storage.put_metadata(db, no_change)
            assert storage.state(db, 'c') == current
        assert db.execute('SELECT * FROM turn_writes').fetchall() == []
        assert db.execute('SELECT * FROM workbench_turns ORDER BY position').fetchall() == rows
        assert storage.full(db, 'c')['turns'] == original['turns']
        assert db.execute("SELECT count(*) FROM workbench_query_dirty WHERE id='c'").fetchone() == (1,)


def test_full_compatibility_write_changes_only_metadata_and_noop_is_stable(tmp_path):
    path, _ = normalized(tmp_path, count=3)
    with transaction(path, write=True) as db:
        before = storage.state(db, 'c')
        rows = db.execute('SELECT * FROM workbench_turns ORDER BY position').fetchall()
        value = storage.full(db, 'c'); value['title'] = '改标题'; value['unknown_meta']['追加'] = True
        storage.put_full(db, value)
        assert storage.full(db, 'c') == value
        assert storage.state(db, 'c')['revision'] == before['revision'] + 1
        assert db.execute('SELECT * FROM workbench_turns ORDER BY position').fetchall() == rows
        storage.put_full(db, storage.full(db, 'c'))
        assert storage.state(db, 'c')['revision'] == before['revision'] + 1


def test_reopen_repairs_previous_metadata_triggers_without_reprocessing_history(tmp_path):
    path, original = normalized(tmp_path, count=2)
    with transaction(path, write=True) as db:
        before = storage.state(db, 'c')
        db.execute('DROP TRIGGER workbench_turn_meta_update')
        # 模拟第一版原语已创建的真实旧触发器；初始化须原子替换它，而不是重新迁移旧证据。
        db.execute('''CREATE TRIGGER workbench_turn_meta_update AFTER UPDATE ON items
            WHEN NEW.kind='conversation' BEGIN
            INSERT OR IGNORE INTO workbench_turn_state
                VALUES (NEW.id,'old-trigger',0,0,0,0,0,0,0,0,0); END''')
        assert migration.initialize(db) is False
        assert storage.state(db, 'c') == before
        assert storage.full(db, 'c') == original
        value = storage.metadata(db, 'c'); value['draft'] = '重开后修改'
        storage.put_metadata(db, value)
        assert storage.state(db, 'c')['revision'] == before['revision'] + 1
        assert storage.full(db, 'c')['turns'] == original['turns']


def test_migration_preserves_unknown_fields_and_exact_evidence(tmp_path):
    path = tmp_path / 'legacy.sqlite3'; original = conversation()
    raw = legacy(path, [original])
    with transaction(path, write=True) as db:
        assert migration.initialize(db)
    with transaction(path) as db:
        assert storage.full(db, 'c') == original
        saved, sha = db.execute('SELECT payload,sha256 FROM workbench_legacy_conversations WHERE id=?', ('c',)).fetchone()
        assert saved == raw['c'] and sha == storage.digest(saved)
        assert 'turns' not in json.loads(db.execute("SELECT payload FROM items WHERE id='c'").fetchone()[0])
        assert storage.state(db, 'c')['turn_count'] == len(original['turns'])
        assert db.execute("SELECT value FROM workbench_query_meta WHERE key='schema'").fetchone() == (2,)
        assert db.execute("SELECT payload FROM items WHERE id='synthetic-a'").fetchone()[0] == '{"id":"synthetic-a","content":"合成附件"}'
    with transaction(path, write=True) as db:
        assert not migration.initialize(db)
        with pytest.raises(sqlite3.IntegrityError, match='legacy_evidence_readonly'):
            db.execute("DELETE FROM workbench_legacy_conversations WHERE id='c'")
        with pytest.raises(sqlite3.IntegrityError, match='workbench_legacy_write_rejected'):
            db.execute("UPDATE items SET payload=? WHERE id='c'", (raw['c'],))


def test_interrupted_migration_rolls_back_originals_and_schema(tmp_path, monkeypatch):
    path = tmp_path / 'interrupt.sqlite3'; originals = [conversation('a'), conversation('b')]
    raw = legacy(path, originals)
    put = storage.put_full
    def interrupt(db, value):
        if value['id'] == 'b':
            raise RuntimeError('synthetic migration interruption')
        put(db, value)
    with monkeypatch.context() as patch:
        patch.setattr(storage, 'put_full', interrupt)
        with pytest.raises(RuntimeError, match='synthetic migration interruption'), transaction(path, write=True) as db:
            migration.initialize(db)
    with transaction(path) as db:
        assert dict(db.execute("SELECT id,payload FROM items WHERE kind='conversation'")) == raw
        assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'workbench_%'").fetchall() == []
    with transaction(path, write=True) as db:
        assert migration.initialize(db)
        assert [storage.full(db, cid) for cid in ('a', 'b')] == originals


@pytest.mark.parametrize('broken', ['duplicate', 'missing'])
def test_invalid_legacy_identity_is_not_silently_repaired(tmp_path, broken):
    path = tmp_path / 'invalid.sqlite3'; value = conversation()
    if broken == 'duplicate':
        value['turns'][1]['id'] = value['turns'][0]['id']
    else:
        value['turns'][0].pop('id')
    raw = legacy(path, [value])
    with pytest.raises(ValueError), transaction(path, write=True) as db:
        migration.initialize(db)
    with transaction(path) as db:
        assert db.execute("SELECT payload FROM items WHERE id='c'").fetchone()[0] == raw['c']


def test_concurrent_migration_waits_and_reopen_does_not_replay_deleted_history(tmp_path):
    path = tmp_path / 'concurrent.sqlite3'; legacy(path, [conversation()])
    entered = threading.Event()
    def second():
        entered.set()
        with transaction(path, write=True) as db:
            return migration.initialize(db)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with transaction(path, write=True) as db:
            migration.initialize(db)
            future = pool.submit(second)
            assert entered.wait(1) and not future.done()
        assert future.result(timeout=3) is False
    with transaction(path, write=True) as db:
        old_epoch = storage.state(db, 'c')['epoch']
        storage.delete_conversation(db, 'c')
    with transaction(path, write=True) as db:
        assert not migration.initialize(db)
        with pytest.raises(ValueError, match='record_not_found'):
            storage.full(db, 'c')
        assert db.execute('SELECT count(*) FROM workbench_turns').fetchone() == (0,)
        assert db.execute('SELECT count(*) FROM workbench_legacy_conversations').fetchone() == (1,)
        storage.put_full(db, conversation(count=1))
        assert storage.state(db, 'c')['epoch'] != old_epoch


def test_single_turn_update_does_not_read_or_rewrite_other_payloads(tmp_path):
    path, original = normalized(tmp_path, count=100)
    with transaction(path, write=True) as db:
        before = dict(db.execute("SELECT tid,fingerprint FROM workbench_turns WHERE cid='c'"))
        version = storage.state(db, 'c')['revision']
        db.execute('CREATE TEMP TABLE changed (tid TEXT,old_hash TEXT,new_hash TEXT)')
        db.execute('''CREATE TEMP TRIGGER watch_turn AFTER UPDATE ON workbench_turns
            BEGIN INSERT INTO changed VALUES (NEW.tid,OLD.fingerprint,NEW.fingerprint); END''')
        def no_payload_read(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == 'workbench_turns' and column == 'payload':
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(no_payload_read)
        changed = {**original['turns'][50], 'reply': '仅改单轮'}
        storage.put_turn(db, 'c', changed)
        assert db.execute('SELECT tid FROM changed').fetchall() == [('t50',)]
        assert storage.state(db, 'c')['revision'] == version + 1
        after = dict(db.execute("SELECT tid,fingerprint FROM workbench_turns WHERE cid='c'"))
        assert [tid for tid in before if before[tid] != after[tid]] == ['t50']
        storage.put_turn(db, 'c', changed)
        assert storage.state(db, 'c')['revision'] == version + 1


def test_full_compatibility_diff_and_stale_snapshot_conflicts(tmp_path):
    path, original = normalized(tmp_path)
    with transaction(path) as db:
        old = storage.full(db, 'c'); one = storage.turn(db, 'c', 't0')
        assert json.loads(json.dumps(old)) == original
        copied = copy.deepcopy(old)
        assert isinstance(copied, storage.Snapshot) and copied.revision == old.revision
    edit(path, 't7', reply='另一轮变更')
    with transaction(path, write=True) as db:
        with pytest.raises(ValueError, match='conversation_version_conflict'):
            storage.put_full(db, old)
        one['reply'] = '不覆盖其他轮'
        storage.put_turn(db, 'c', one)
        assert storage.turn(db, 'c', 't7')['reply'] == '另一轮变更'
        with pytest.raises(ValueError, match='turn_version_conflict'):
            storage.put_turn(db, 'c', one)
        current = storage.full(db, 'c'); version = storage.state(db, 'c')['revision']
        storage.put_full(db, current)
        assert storage.state(db, 'c')['revision'] == version
        reordered = dict(current); reordered['turns'] = list(reversed(current['turns']))
        storage.put_full(db, reordered)
        assert storage.state(db, 'c')['epoch'] != current.epoch
        assert storage.full(db, 'c')['turns'] == reordered['turns']


def test_export_is_verified_independent_old_shape_and_never_overwrites(tmp_path):
    path, _ = normalized(tmp_path)
    edit(path, 't0', reply='导出当前版本')
    destination = tmp_path / 'export.sqlite3'
    with transaction(path) as db:
        expected = storage.full(db, 'c')
        receipt = migration.export_legacy(db, destination)
        with pytest.raises(FileExistsError):
            migration.export_legacy(db, destination)
        with pytest.raises(FileExistsError):
            migration.export_legacy(db, path)
    with sqlite3.connect(destination) as db:
        assert json.loads(db.execute("SELECT payload FROM items WHERE id='c'").fetchone()[0]) == expected
        for cid, kind, sha in db.execute('SELECT id,kind,sha256 FROM workbench_export_manifest'):
            assert storage.digest(db.execute('SELECT payload FROM items WHERE id=? AND kind=?', (cid, kind)).fetchone()[0]) == sha
    assert not receipt['external_files_included'] and destination.stat().st_mode & 0o777 == 0o600


def merge(cache, value):
    """模拟客户端的版本幂等合并；保留删除版本，迟到旧页不能复活已删除轮次。"""
    for row in value['items']:
        tid = row['turn_id']
        if tid not in cache or row['revision'] >= cache[tid][0]:
            cache[tid] = (row['revision'], row['turn'])


def catch_up(path, since, cache, *, search=''):
    cursor = ''
    while True:
        with transaction(path) as db:
            batch = query.changes(db, 'c', since=since, cursor=cursor, limit=2, query=search)
        merge(cache, batch)
        cursor = batch['next_cursor']
        if not cursor:
            return batch['sync_cursor']


def test_streaming_updates_do_not_prevent_old_pages_and_delta_converges(tmp_path):
    path, _ = normalized(tmp_path, count=9)
    with transaction(path) as db:
        first = query.page(db, 'c', limit=2)
    cache = {}; merge(cache, first)
    cursor = first['next_cursor']; pages = 1
    while cursor:
        edit(path, 't8', reply=f'流式更新{pages}')
        edit(path, 't0', reply=f'旧轮更新{pages}')
        with transaction(path, write=True) as db:
            storage.put_turn(db, 'c', {'id': f'new{pages}', 'stage': 'finished', 'text': '新追加'})
        with transaction(path) as db:
            current = query.page(db, 'c', limit=2, cursor=cursor)
        assert current['sync_cursor'] == first['sync_cursor'] and current['upper_position'] == 8
        merge(cache, current); cursor = current['next_cursor']; pages += 1
        assert pages <= 5
    assert {tid for tid in cache} == {f't{i}' for i in range(9)}
    catch_up(path, first['sync_cursor'], cache)
    with transaction(path) as db:
        expected = {t['id']: dict(t) for t in storage.full(db, 'c')['turns']}
    assert {tid: raw for tid, (_, raw) in cache.items() if raw is not None} == expected


def test_fixed_delta_upper_progress_and_late_old_pages_never_overwrite_newer(tmp_path):
    path, _ = normalized(tmp_path, count=5)
    with transaction(path) as db:
        old_page = query.page(db, 'c', limit=5)
    cache = {}; merge(cache, old_page)
    for i in range(5):
        edit(path, f't{i}', reply='窗口内变更')
    with transaction(path) as db:
        first = query.changes(db, 'c', since=old_page['sync_cursor'], limit=1)
    merge(cache, first); upper = first['revision']; cursor = first['next_cursor']; batches = 1
    while cursor:
        edit(path, 't4', reply=f'U之后继续更新{batches}')
        if batches == 1:
            with transaction(path, write=True) as db:
                storage.delete_turn(db, 'c', 't3')
        with transaction(path) as db:
            value = query.changes(db, 'c', since=old_page['sync_cursor'], limit=1, cursor=cursor)
        assert value['revision'] == upper
        merge(cache, value); cursor = value['next_cursor']; batches += 1
        assert batches <= 5
    # 已先显示的新正文和删除版本不能被迟到旧页面覆盖/复活。
    newer = copy.deepcopy(cache); merge(cache, old_page); assert cache == newer
    catch_up(path, value['sync_cursor'], cache)
    with transaction(path) as db:
        assert {tid: raw for tid, (_, raw) in cache.items() if raw is not None} == {t['id']: dict(t) for t in storage.full(db, 'c')['turns']}


def test_query_membership_and_summary_cover_unloaded_turns(tmp_path):
    path, _ = normalized(tmp_path, count=60)
    edit(path, 't0', text='匹配项', stage='executing', question={'id': 'q0', 'text': '保留问题'})
    with transaction(path) as db:
        first = query.page(db, 'c', query='匹配', limit=1)
        assert first['summary']['turnCount'] == 60
        assert first['summary']['activity']['stage'] == 'executing'
        assert first['summary']['waiting'][0]['turnId'] == 't0'
        assert first['conversation'].get('turns') is None
        assert len(first['summary']['taskStates']) == 50
        assert first['summary']['activeTurn']['turnId'] == 't0'
        assert first['summary']['activeTurnCount'] == 1
        assert first['summary']['latestTurn'] == {'turnId': 't59', 'taskId': None, 'stage': 'finished'}
    edit(path, 't1', stage='preparing')
    with transaction(path) as db:
        value = query.page(db, 'c', limit=1)['summary']
        assert value['activeTurn'] == {'turnId': 't1', 'taskId': None, 'stage': 'preparing', 'presentation': None}
        assert value['activeTurnCount'] == 2 and value['activeTurnSelection'] == 'latest_position'
        assert storage.state(db, 'c')['monitoring_count'] == 1
    cache = {}; merge(cache, first)
    edit(path, 't0', text='现在移出')
    edit(path, 't59', text='现在匹配项')
    catch_up(path, first['sync_cursor'], cache, search='匹配')
    assert {tid for tid, (_, raw) in cache.items() if raw is not None} == {'t59'}
    with transaction(path) as db:
        with pytest.raises(ValueError, match='invalid_turn_cursor'):
            query.changes(db, 'c', since=first['sync_cursor'], query='其他')


def test_change_retention_can_reclaim_consumed_prefix_between_batches(tmp_path, monkeypatch):
    path, _ = normalized(tmp_path)
    monkeypatch.setattr(storage, 'CHANGE_RETENTION', 8)
    with transaction(path) as db:
        since = query.page(db, 'c')['sync_cursor']
    for i in range(4):
        edit(path, f't{i}', reply='需同步')
    with transaction(path) as db:
        first = query.changes(db, 'c', since=since, limit=2)
    for i in range(6):
        edit(path, 't7', reply=f'持续更新{i}')
    with transaction(path) as db:
        current = storage.state(db, 'c')
        assert current['floor'] > query._decode(since, 'c', current, '', 'sync', ('revision',))['revision']
        last = query.changes(db, 'c', since=since, cursor=first['next_cursor'], limit=2)
        assert [r['turn_id'] for r in last['items']] == ['t2', 't3']
        assert last['next_cursor'] is None and last['revision'] == first['revision']
        assert db.execute("SELECT count(*) FROM workbench_turn_events WHERE cid='c'").fetchone()[0] <= 8
    for i in range(10):
        edit(path, 't7', reply=f'超过窗口{i}')
    with transaction(path) as db, pytest.raises(ValueError, match='turn_cursor_expired'):
        query.changes(db, 'c', since=last['sync_cursor'])


def test_unknown_schema_is_rejected_before_any_migration(tmp_path):
    path = tmp_path / 'future.sqlite3'; raw = legacy(path, [conversation()])
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE workbench_query_meta (key TEXT PRIMARY KEY,value INTEGER NOT NULL)')
        db.execute("INSERT INTO workbench_query_meta VALUES ('schema',99)")
    with pytest.raises(ValueError, match='workbench_storage_version_unsupported'), transaction(path, write=True) as db:
        migration.initialize(db)
    with transaction(path) as db:
        assert db.execute("SELECT payload FROM items WHERE id='c'").fetchone()[0] == raw['c']
        assert db.execute("SELECT name FROM sqlite_master WHERE name='workbench_storage_meta'").fetchone() is None


@pytest.mark.parametrize('action', ['delete', 'replace'])
def test_raw_sql_delete_or_kind_replace_cannot_resurrect_history(tmp_path, action):
    path, _ = normalized(tmp_path)
    with transaction(path) as db:
        token = query.page(db, 'c', limit=1)['next_cursor']
    # 不使用Store连接PRAGMA，证明清理不依赖外部连接开启外键/递归触发器。
    with sqlite3.connect(path) as db:
        if action == 'delete':
            db.execute("DELETE FROM items WHERE id='c'")
        else:
            db.execute('INSERT OR REPLACE INTO items VALUES (?,?,?)', ('attachment', 'c', '{"id":"c"}'))
    with transaction(path, write=True) as db:
        assert not migration.initialize(db)
        for name in ('workbench_turns', 'workbench_turn_state', 'workbench_turn_events', 'workbench_turn_tombstones'):
            assert db.execute(f'SELECT count(*) FROM {name}').fetchone()[0] == 0
        storage.put_full(db, conversation(count=2))
        with pytest.raises(ValueError, match='turn_cursor_expired'):
            query.page(db, 'c', limit=1, cursor=token)
        assert storage.state(db, 'c')['turn_count'] == 2


def test_summary_and_target_lookup_do_not_read_unrelated_turn_payloads(tmp_path, monkeypatch):
    path, _ = normalized(tmp_path, count=100)
    edit(path, 't0', task_id='unique-synthetic-task', stage='executing')
    decoded = []
    original = json.loads
    def loads(raw, *args, **kwargs):
        decoded.append(len(raw.encode('utf-8')))
        assert 'preserve-body-' not in raw
        return original(raw, *args, **kwargs)
    with transaction(path) as db:
        db.set_authorizer(lambda action, table, column, *_:
            sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == 'workbench_turns' and column == 'payload'
            else sqlite3.SQLITE_OK)
        with monkeypatch.context() as patch:
            patch.setattr(json, 'loads', loads)
            shown = query.summary(db, 'c')
        assert shown['turnCount'] == 100 and shown['activeTurn']['turnId'] == 't0'
        assert len(decoded) <= 52
        references = storage.observation_window(db, 'c', limit=2)
        assert references['next_position'] == 1
        first = references['items'][0]
        assert 'result' not in first['turn'] and 'reasoning' not in first['turn']
        assert first['observations']['reasoning'] == storage.digest(storage.encoded([{'text': '保留原推理'}]))
    with transaction(path, write=True) as db, pytest.raises(ValueError, match='turn_version_conflict'):
        storage.put_turn(db, 'c', first['turn'])
    with transaction(path) as db:
        assert storage.for_task(db, 'c', 'unique-synthetic-task')['id'] == 't0'
        assert storage.window(db, 'c', selector='monitoring', limit=1)['items'][0]['id'] == 't0'
        plan = db.execute('EXPLAIN QUERY PLAN SELECT tid FROM workbench_turns WHERE cid=? AND task_id=? LIMIT 2', ('c', 'unique-synthetic-task')).fetchall()
        assert any('workbench_turns_task' in row[-1] for row in plan)
    edit(path, 't1', task_id='unique-synthetic-task')
    with transaction(path) as db, pytest.raises(ValueError, match='task_turn_not_unique'):
        storage.for_task(db, 'c', 'unique-synthetic-task')
