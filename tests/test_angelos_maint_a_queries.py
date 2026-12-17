"""A1 的真实 SQLite/API 回归：合成原件、锁、回填、搜索和旧客户端兼容。"""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import threading

import pytest

from shinku.angelos.store import WorkbenchStore
from shinku.angelos.workbench import Workbench
from shinku.angelos import workbench_migrations, workbench_queries
from test_angelos import env, new, post


def record(key='a', *, workspace='default', stage='finished', updated=1):
    return {'id': key, 'workspaceId': workspace, 'title': '合成项目 ' + key,
            'draft': '', 'created': 1, 'updated': updated,
            'turns': [{'id': 'turn-' + key, 'stage': stage, 'text': '早期记录 NEEDLE %_',
                       'view': {'status': 'completed' if stage == 'finished' else 'running', 'attempt': 2},
                       'result': {'report': 'PRIVATE_SYNTHETIC_BODY' * 4000}, 'attachments': []}]}


def write(store, value):
    with store.transaction() as db:
        store.put(db, 'conversation', value)


def legacy_database(path, values):
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE items (kind TEXT,id TEXT PRIMARY KEY,payload TEXT NOT NULL)')
        for value in values:
            db.execute('INSERT INTO items VALUES (?,?,?)', ('conversation', value['id'], json.dumps(value)))


def test_startup_backfill_preserves_original_and_reopen_does_not_parse_history(tmp_path, monkeypatch):
    path = tmp_path / 'legacy.sqlite3'
    values = [record(), record('b', stage='executing')]
    legacy_database(path, values)
    with sqlite3.connect(path) as db:
        before = db.execute("SELECT id,payload FROM items WHERE kind='conversation' ORDER BY id").fetchall()
    store = WorkbenchStore(path)
    assert store.read('conversation', 'a') == values[0]
    assert store.conversation_ids(monitoring=True) == ['b']
    with sqlite3.connect(path) as db:
        # A2升级后的唯一来源是元信息/轮次；旧完整JSON仍按原字节保存在不可变迁移证据中。
        assert db.execute("SELECT id,payload FROM workbench_legacy_conversations ORDER BY id").fetchall() == before
    monkeypatch.setattr(workbench_migrations, 'index_conversation', lambda *_: pytest.fail('unneeded backfill'))
    assert len(WorkbenchStore(path).conversation_summaries()) == 2


def test_failed_backfill_is_atomic_and_can_resume(tmp_path, monkeypatch):
    path = tmp_path / 'legacy.sqlite3'
    legacy_database(path, [record(), record('b')])
    original = workbench_migrations.index_conversation
    calls = []
    def fail_second(db, value):
        calls.append(value['id'])
        if len(calls) == 2:
            raise RuntimeError('synthetic interrupted migration')
        original(db, value)
    with monkeypatch.context() as patch:
        patch.setattr(workbench_migrations, 'index_conversation', fail_second)
        with pytest.raises(RuntimeError):
            WorkbenchStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT count(*) FROM items').fetchone()[0] == 2
        assert db.execute("SELECT name FROM sqlite_master WHERE name='workbench_conversations'").fetchone() is None
    assert len(WorkbenchStore(path).conversation_summaries()) == 2


def test_readers_do_not_request_writer_lock_or_see_uncommitted_updates(tmp_path):
    store = WorkbenchStore(tmp_path / 'read.sqlite3'); write(store, record())
    # 外部写事务持有 RESERVED 锁；旧 BEGIN IMMEDIATE 读取在此会等待/失败。
    with store.transaction() as writer:
        value = store.get(writer, 'conversation', 'a'); value['title'] = '尚未提交'
        store.put(writer, 'conversation', value)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(lambda: (store.read('conversation', 'a'), store.list('workspace'),
                                           store.conversation_page(), store.conversation_counts()))
            data = future.result(timeout=2)
        assert data[0]['title'] == '合成项目 a'
        assert data[2]['items'][0]['title'] == '合成项目 a'
    assert store.conversation_page()['items'][0]['title'] == '尚未提交'
    with store.reading() as reader, pytest.raises(sqlite3.OperationalError, match='readonly'):
        reader.execute("DELETE FROM items WHERE id='a'")


def test_projection_and_original_commit_together_and_noop_keeps_cursor(tmp_path, monkeypatch):
    store = WorkbenchStore(tmp_path / 'atomic.sqlite3'); write(store, record())
    before = store.conversation_page()
    write(store, record())
    assert store.conversation_page() == before
    with monkeypatch.context() as patch:
        patch.setattr(workbench_queries, 'index_conversation', lambda *_: (_ for _ in ()).throw(RuntimeError('index fault')))
        with pytest.raises(RuntimeError):
            store.change('conversation', 'a', lambda c: c.update(title='must rollback'))
    assert store.conversation_page() == before
    assert store.read('conversation', 'a')['title'] == '合成项目 a'


def test_old_full_writer_is_rejected_and_metadata_dirty_requires_explicit_restart(tmp_path):
    store = WorkbenchStore(tmp_path / 'old-writer.sqlite3'); write(store, record())
    value = record(); value['title'] = '旧版本写入'
    with sqlite3.connect(store.path) as db, pytest.raises(sqlite3.IntegrityError, match='workbench_legacy_write_rejected'):
        db.execute('UPDATE items SET payload=? WHERE id=?', (json.dumps(value), 'a'))
    assert store.read('conversation', 'a') == record()
    value.pop('turns')
    with sqlite3.connect(store.path) as db:
        db.execute('UPDATE items SET payload=? WHERE id=?', (json.dumps(value), 'a'))
    with pytest.raises(ValueError, match='workbench_index_rebuild_required'):
        store.conversation_page()
    assert store.read('conversation', 'a')['title'] == '旧版本写入'
    store = WorkbenchStore(store.path)
    assert store.conversation_page()['items'][0]['title'] == '旧版本写入'
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM items WHERE id='a'")
    assert store.conversation_summaries() == []
    assert store.conversation_ids(monitoring=True) == []


def test_kind_replacement_and_old_insert_replace_do_not_leave_ghost_conversation(tmp_path):
    store = WorkbenchStore(tmp_path / 'replace.sqlite3'); write(store, record())
    with sqlite3.connect(store.path) as db:
        db.execute('INSERT OR REPLACE INTO items VALUES (?,?,?)', ('attachment', 'a', '{"id":"a"}'))
    assert store.conversation_page()['items'] == []


def test_pagination_workspace_literal_search_binding_and_revision(tmp_path):
    store = WorkbenchStore(tmp_path / 'pages.sqlite3')
    for key in ('a', 'b', 'c'):
        write(store, record(key))
    write(store, record('foreign', workspace='other'))
    first = store.conversation_page(workspace='default', query='needle %_', limit=2)
    assert [c['id'] for c in first['items']] == ['c', 'b']
    assert all('search' not in c and 'turns' not in c for c in first['items'])
    second = store.conversation_page(workspace='default', query='NEEDLE %_', limit=2, cursor=first['next_cursor'])
    assert [c['id'] for c in second['items']] == ['a'] and second['next_cursor'] is None
    assert not store.conversation_page(query="' OR 1=1 --")['items']
    with pytest.raises(ValueError, match='invalid_conversation_cursor'):
        store.conversation_page(workspace='other', query='needle %_', cursor=first['next_cursor'])
    store.change('conversation', 'a', lambda c: c.update(title='changed'))
    with pytest.raises(ValueError, match='conversation_page_changed'):
        store.conversation_page(workspace='default', query='needle %_', cursor=first['next_cursor'])


@pytest.mark.parametrize('filters', [{'limit': 0}, {'limit': 101}, {'limit': True}, {'query': 'x'*501},
                                     {'workspace': 'x'*129}, {'cursor': 'not a cursor'}])
def test_query_limits(tmp_path, filters):
    store = WorkbenchStore(tmp_path / 'invalid.sqlite3')
    with pytest.raises(ValueError, match='invalid_conversation_'):
        store.conversation_page(**filters)


def test_lightweight_queries_never_read_items_payload(tmp_path):
    store = WorkbenchStore(tmp_path / 'index.sqlite3'); write(store, record())
    with store.reading() as db:
        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == 'items':
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(authorize)
        assert workbench_queries.conversation_page(db)['items'][0]['id'] == 'a'
        assert workbench_queries.conversation_summaries(db)[0]['search'] == '早期记录 NEEDLE %_'
        assert workbench_queries.conversation_ids(db, monitoring=True) == []
        assert workbench_queries.conversation_counts(db) == {'preparing': 0, 'busy': 0}


def test_two_store_writers_do_not_lose_updates(tmp_path):
    first = WorkbenchStore(tmp_path / 'writers.sqlite3'); write(first, record())
    second = WorkbenchStore(first.path); barrier = threading.Barrier(2)
    def update(store, field):
        barrier.wait(timeout=2)
        for i in range(15):
            store.change('conversation', 'a', lambda c: c.update({field: str(i) if field == 'draft' else i}))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(update, first, 'draft'), pool.submit(update, second, 'counter')]
        for future in futures:
            future.result(timeout=5)
    value = first.read('conversation', 'a')
    assert value['draft'] == '14' and value['counter'] == 14
    assert first.conversation_page()['items'][0]['draft'] == '14'


def test_bootstrap_old_search_and_new_page_use_index_and_keep_scope(env, monkeypatch):
    client, bench, host = env
    cid = new(client)
    value = record(cid); value['modelSettings'] = {'providerId': 'synthetic', 'modelId': 'stub', 'effort': 'auto'}
    write(bench.store, value)
    original = bench.store.list
    def list_without_history(kind):
        assert kind != 'conversation', 'must not decode all conversation originals'
        return original(kind)
    monkeypatch.setattr(bench.store, 'list', list_without_history)
    old = client.get('/angelos/api/bootstrap').json()['conversations'][0]
    assert old['search'] == '早期记录 NEEDLE %_'
    assert old['latestTask'] == {'id': 'turn-' + cid, 'stage': 'finished', 'status': 'completed', 'attempt': 2}
    assert old['activity'] is None and old['waiting'] == []
    assert 'PRIVATE_SYNTHETIC_BODY' not in json.dumps(old) and 'turns' not in old
    compact = client.get('/angelos/api/bootstrap?compact=true').json()['conversations'][0]
    assert {k:v for k,v in old.items() if k != 'search'} == compact
    page = client.get('/angelos/api/conversations', params={'workspaceId': 'default', 'q': 'needle'}).json()
    assert [c['id'] for c in page['items']] == [cid]
    assert client.get('/angelos/api/conversations', headers={'origin': 'https://invalid.example'}).status_code == 403
    assert host.preparations == 0
    post(client, '/conversations/' + cid + '/delete', {'confirm': True})
    assert client.get('/angelos/api/conversations').json()['items'] == []


def test_startup_and_monitor_select_only_needed_conversations(tmp_path, monkeypatch):
    store = WorkbenchStore(tmp_path / 'monitor.sqlite3')
    for key, stage in [('old', 'finished'), ('pending', 'preparing'), ('live', 'executing')]:
        write(store, record(key, stage=stage))
    before = store.read('conversation', 'old')
    read = store.read
    def bounded_read(kind, key):
        assert (kind, key) != ('conversation', 'old')
        return read(kind, key)
    monkeypatch.setattr(store, 'read', bounded_read)
    monkeypatch.setattr(store, 'list', lambda *_: pytest.fail('monitor scanned all originals'))
    bench = Workbench(store)
    assert read('conversation', 'pending')['turns'][0]['stage'] == 'interrupted'
    class Once:
        count = 0
        def wait(self, timeout):
            self.count += 1
            return self.count > 1
        def is_set(self):
            return self.count > 1
        def set(self):
            self.count = 2
    # 只控制monitor的一次唤醒；原stop保留真实Event，不撤销准备/归档授权。
    bench._monitor_stopping = Once(); refreshed = []
    def observe(cid, *, include_history):
        assert include_history is False
        refreshed.append(cid)
    monkeypatch.setattr(bench, 'refresh', observe)
    try:
        bench._monitor()
        assert refreshed == ['live']
        assert read('conversation', 'old') == before
    finally:
        bench.close()
