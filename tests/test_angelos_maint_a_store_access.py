"""实际Store的规范存储包装：完整兼容、同事务读模型、精确写入与轻量索引。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import sqlite3

import pytest

from shinku.angelos.store import WorkbenchStore
from test_angelos_maint_a_turn_storage import conversation, legacy


def fixture_store(tmp_path, count=12):
    path = tmp_path / 'store.sqlite3'
    original = conversation(count=count)
    legacy(path, [original])
    return WorkbenchStore(path), original


@contextmanager
def decoded_turns(monkeypatch, allowed):
    """记录真实JSON解码的完整轮次；轻量projection不含合成大正文标记。"""
    original = json.loads
    decoded = []
    def load(raw, *args, **kwargs):
        value = original(raw, *args, **kwargs)
        if isinstance(value, dict) and 'turns' in value:
            pytest.fail('轻量路径解码了完整会话')
        if isinstance(value, dict) and isinstance(value.get('result'), dict) and 'body' in value['result']:
            decoded.append(value['id'])
            assert value['id'] in allowed, '解码了无关历史正文: ' + value['id']
        return value
    with monkeypatch.context() as patch:
        patch.setattr(json, 'loads', load)
        yield decoded


def audit_turn_writes(db):
    db.execute('CREATE TEMP TABLE changed_turns (tid TEXT,operation TEXT)')
    for action in ('INSERT', 'UPDATE', 'DELETE'):
        row = 'OLD' if action == 'DELETE' else 'NEW'
        db.execute(f'''CREATE TEMP TRIGGER track_{action.lower()} AFTER {action} ON workbench_turns
            BEGIN INSERT INTO changed_turns VALUES ({row}.tid,'{action}'); END''')


def test_complete_compatibility_and_own_write_snapshot_reuse(tmp_path):
    store, original = fixture_store(tmp_path)
    assert store.read('conversation', 'c') == original
    assert store.list('conversation') == [original]
    with store.transaction() as db:
        value = store.get(db, 'conversation', 'c')
        value['draft'] = '第一次保存'; store.put(db, 'conversation', value)
        value['draft'] = '第二次保存'; store.put(db, 'conversation', value)
        assert store.get(db, 'conversation', 'c') == value
    stale = store.read('conversation', 'c')
    store.change_turn('c', 't0', lambda t: t.update(reply='并发单轮'))
    with store.transaction() as db, pytest.raises(ValueError, match='conversation_version_conflict'):
        stale['draft'] = '过期草稿'; store.put(db, 'conversation', stale)
    assert store.read('conversation', 'c')['draft'] == '第二次保存'
    assert store.turn('c', 't0')['reply'] == '并发单轮'


def test_single_turn_update_keeps_other_payloads_and_reuses_search(tmp_path, monkeypatch):
    store, original = fixture_store(tmp_path, count=120)
    with store.transaction() as db:
        before = dict(db.execute('SELECT tid,payload FROM workbench_turns'))
        search = db.execute('SELECT search_body FROM workbench_conversations').fetchone()
        audit_turn_writes(db)
        with decoded_turns(monkeypatch, {'t0'}):
            saved = store.change_turn('c', 't0', lambda t: t.update(reasoning=[{'text': '新观察'}]), db=db)
        assert saved['unknown'] == original['turns'][0]['unknown']
        assert db.execute('SELECT * FROM changed_turns').fetchall() == [('t0', 'UPDATE')]
        assert db.execute('SELECT search_body FROM workbench_conversations').fetchone() == search
        after = dict(db.execute('SELECT tid,payload FROM workbench_turns'))
        assert [tid for tid in before if before[tid] != after[tid]] == ['t0']
        # 修改text才更新搜索，显式全量重排也不能保留旧的兼容search顺序。
        store.change_turn('c', 't0', lambda t: t.update(text='独有新词'), db=db)
    assert store.conversation_page(query='独有新词')['items'][0]['id'] == 'c'
    complete = store.read('conversation', 'c'); complete['turns'].reverse()
    with store.transaction() as db:
        store.put(db, 'conversation', complete)
    assert store.conversation_summaries()[0]['search'] == '\n'.join(t['text'] for t in complete['turns'])


def test_concurrent_store_instances_update_independent_turns_without_lost_history(tmp_path):
    store, original = fixture_store(tmp_path, count=4)
    other = WorkbenchStore(store.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(owner.change_turn, 'c', tid, lambda t, v=tid: t.update(reply=v))
                for owner, tid in [(store, 't0'), (other, 't3')]]
        for job in jobs:
            job.result(timeout=3)
    saved = store.read('conversation', 'c')
    assert [t['reply'] for t in saved['turns']] == ['t0', '合成回复 1', '合成回复 2', 't3']
    assert [t['result'] for t in saved['turns']] == [t['result'] for t in original['turns']]


def test_reference_and_attachment_queries_do_not_decode_bodies_or_cross_scope(tmp_path, monkeypatch):
    store, _ = fixture_store(tmp_path, count=103)
    with store.transaction() as db:
        for cid in ('c', 'other'):
            store.put(db, 'attachment', {'id': 'attachment-' + cid, 'name': cid + '.txt',
                'conversationId': cid, 'content': 'ONLY_SQL_ATTACHMENT_BODY' * 2000})
    with store.reading() as db:
        # SQL授权器只拒绝SELECT完整turn payload，附件SQL可投影name但不能JSON解码content。
        db.set_authorizer(lambda action, table, column, *_: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and table == 'workbench_turns' and column == 'payload'
            else sqlite3.SQLITE_OK)
        original_load = json.loads
        def no_attachment_body(raw, *args, **kwargs):
            assert 'ONLY_SQL_ATTACHMENT_BODY' not in raw
            return original_load(raw, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(json, 'loads', no_attachment_body)
            first = store.turn_references('c', limit=100, db=db)
            last = store.turn_references('c', after=first['next_position'], db=db)
            assert len(first['items']) == 100 and len(last['items']) == 3 and last['next_position'] is None
            assert set(first['items'][0]) == {'id', 'task_id', 'stage', 'position'}
            assert store.attachment_summaries('c', db=db) == [{'id': 'attachment-c', 'name': 'c.txt'}]
        with pytest.raises(ValueError, match='record_not_found'):
            store.attachment_summaries('missing', db=db)


def test_page_summary_metadata_and_scope_share_one_read_snapshot(tmp_path):
    store, _ = fixture_store(tmp_path, count=3)
    with sqlite3.connect(store.path) as db:
        db.execute('PRAGMA journal_mode=WAL')
    with store.reading() as reader:
        first = store.turns_page('c', limit=1, db=reader)
        store.change_turn('c', 't0', lambda t: t.update(stage='executing'))
        assert store.conversation_stats('c', db=reader)['executing'] == 0
        old = store.turns_page('c', limit=1, cursor=first['next_cursor'], db=reader)
        assert old['summary']['activeTurnCount'] == 0 and old['observed_revision'] == first['observed_revision']
    new = store.turn_changes('c', since=first['sync_cursor'])
    assert new['summary']['activeTurn']['turnId'] == 't0'
    assert new['summary']['activeTurnCount'] == 1 and new['summary']['turnCount'] == 3
    assert new['items'][0]['turn']['stage'] == 'executing'


def test_delete_recreate_and_export_preserve_only_current_authority(tmp_path):
    store, _ = fixture_store(tmp_path, count=2)
    old = store.turns_page('c')
    with store.transaction() as db:
        store.delete_conversation(db, 'c')
    assert WorkbenchStore(store.path).conversation_summaries() == []
    replacement = conversation(count=1); replacement['turns'][0]['reply'] = '重建后的唯一原文'
    with store.transaction() as db:
        store.put(db, 'conversation', replacement)
    with pytest.raises(ValueError, match='turn_cursor_expired'):
        store.turn_changes('c', since=old['sync_cursor'])
    destination = tmp_path / 'export.sqlite3'; manifest = store.export_legacy(destination)
    with sqlite3.connect(destination) as db:
        actual = json.loads(db.execute("SELECT payload FROM items WHERE id='c'").fetchone()[0])
    assert actual == replacement and manifest['external_files_included'] is False
    with pytest.raises(FileExistsError):
        store.export_legacy(store.path)


@pytest.mark.parametrize('reverse,limit', [(False, 1), (True, 1), (True, 8)])
def test_window_lookahead_does_not_materialize_an_extra_original(tmp_path, reverse, limit):
    store, _ = fixture_store(tmp_path, count=20)
    with store.reading() as db:
        fetched = []
        def observe(cursor, row):
            # SQLite row_factory见到实际返回的每一行，能捕获被fetchall后丢弃的额外正文。
            for column, raw in zip(cursor.description, row):
                if column[0] == 'payload' and 'preserve-body-' in raw:
                    fetched.append(json.loads(raw)['id'])
            return row
        db.row_factory = observe
        first = store.turn_window('c', limit=limit, reverse=reverse, db=db)
        assert fetched == [turn['id'] for turn in first['items']]
        assert first['next_position'] is not None
        fetched.clear()
        second = store.turn_window('c', limit=limit, reverse=reverse, after=first['next_position'], db=db)
        assert fetched == [turn['id'] for turn in second['items']]
        assert not set(t['id'] for t in first['items']) & set(fetched)
