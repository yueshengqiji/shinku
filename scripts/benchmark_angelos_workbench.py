"""合成工作台列表与逐轮存储基准：保留A1/I1采样，补实际调用的A2结构成本。

每次在 TMPDIR 新建独立库，不接受已有库路径。报告列表查询时间和逻辑读取字节，
不把它称为磁盘物理 I/O、整页渲染耗时或生产性能。独立旧库与规范库使用相同输入，
另记录SQL返回/JSON编解码、实际行写和受控锁等待；只操作临时合成库。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
import sqlite3
import threading
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shinku.angelos.store import WorkbenchStore
from shinku.angelos.workbench import Workbench
from shinku.angelos.live_activity import turn_snapshot


class CostCursor:
    """统计SQLite实际返回到Python的行/文本；不冒充磁盘页或物理I/O。"""
    def __init__(self, cursor, meter):
        self.cursor, self.meter = cursor, meter

    def _row(self, row):
        if row is not None:
            self.meter.counts['sql_rows_materialized'] += 1
            for column, value in zip(self.cursor.description or (), row):
                if isinstance(value, str):
                    size = len(value.encode('utf-8'))
                    self.meter.counts['sql_text_bytes_materialized'] += size
                    self.meter.columns[column[0]] += size
        return row

    def fetchone(self):
        return self._row(self.cursor.fetchone())

    def fetchall(self):
        return [self._row(row) for row in self.cursor.fetchall()]

    def fetchmany(self, *args):
        return [self._row(row) for row in self.cursor.fetchmany(*args)]

    def __iter__(self):
        for row in self.cursor:
            yield self._row(row)

    def __getattr__(self, name):
        return getattr(self.cursor, name)


class CostConnection:
    def __init__(self, raw, meter):
        self.raw, self.meter, self.closed = raw, meter, False
        tables = {row[0] for row in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        raw.execute('CREATE TEMP TABLE measured_writes (table_name TEXT,identity TEXT,operation TEXT,bytes INTEGER)')
        for table, identity, payload in (
                ('items', 'id', 'length(cast({row}.payload AS BLOB))'),
                ('workbench_turns', 'tid', 'length(cast({row}.payload AS BLOB))'),
                ('workbench_conversations', 'id', 'length(cast({row}.summary||{row}.search_body||{row}.search_normalized AS BLOB))'),
                ('workbench_turn_state', 'cid', '0'), ('workbench_turn_events', 'cid', '0'),
                ('workbench_turn_tombstones', 'tid', '0'), ('workbench_query_dirty', 'id', '0'),
                ('workbench_text_dirty', 'id', '0'), ('workbench_query_meta', 'key', '0')):
            if table not in tables:
                continue
            for action in ('INSERT', 'UPDATE', 'DELETE'):
                row = 'OLD' if action == 'DELETE' else 'NEW'
                size = '0' if action == 'DELETE' else payload.format(row=row)
                raw.execute(f'''CREATE TEMP TRIGGER measured_{table}_{action} AFTER {action} ON {table}
                    BEGIN INSERT INTO measured_writes VALUES ('{table}',{row}.{identity},'{action}',{size}); END''')

    def execute(self, sql, *args, **kwargs):
        self.meter.statements[sql.strip().split()[0].upper()] += 1
        return CostCursor(self.raw.execute(sql, *args, **kwargs), self.meter)

    def close(self):
        if not self.closed:
            self.meter.writes.extend(self.raw.execute('SELECT * FROM measured_writes').fetchall())
            self.raw.close()
            self.closed = True

    def __enter__(self):
        self.raw.__enter__()
        return self

    def __exit__(self, *args):
        return self.raw.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self.raw, name)


class CostMeter:
    """单线程合成操作的逻辑成本：SQL实际返回、JSON编解码和临时触发器实际行写。

    审计触发器只存在于测量连接，创建和读取审计本身不计业务成本。耗时基准
    不启用这个探针；否则探针成本会污染原A1/I1七次采样口径。
    """
    def __init__(self):
        self.counts, self.columns, self.statements, self.writes = Counter(), Counter(), Counter(), []

    def __enter__(self):
        self.connect, self.loads, self.dumps = sqlite3.connect, json.loads, json.dumps
        def connect(*args, **kwargs):
            return CostConnection(self.connect(*args, **kwargs), self)
        def loads(raw, *args, **kwargs):
            self.counts['json_loads'] += 1
            self.counts['json_load_utf8_bytes'] += len(raw.encode('utf-8') if isinstance(raw, str) else raw)
            return self.loads(raw, *args, **kwargs)
        def dumps(*args, **kwargs):
            raw = self.dumps(*args, **kwargs)
            self.counts['json_dumps'] += 1
            self.counts['json_dump_utf8_bytes'] += len(raw.encode('utf-8'))
            return raw
        sqlite3.connect, json.loads, json.dumps = connect, loads, dumps
        return self

    def __exit__(self, *args):
        sqlite3.connect, json.loads, json.dumps = self.connect, self.loads, self.dumps

    def report(self, value):
        changes = {}
        for table in sorted({row[0] for row in self.writes}):
            rows = [r for r in self.writes if r[0] == table]
            changes[table] = {'row_operations': dict(Counter(r[2] for r in rows)),
                'distinct_identities': len({r[1] for r in rows}), 'written_text_bytes': sum(r[3] for r in rows)}
        return {**dict(self.counts), 'application_sql_statements': dict(self.statements),
            'materialized_text_bytes_by_column': dict(self.columns), 'actual_table_writes': changes,
            'response_json_bytes': 0 if value is None else len(json.dumps(value, ensure_ascii=False).encode('utf-8'))}


def cost(operation):
    with CostMeter() as meter:
        value = operation()
    return meter.report(value)


def legacy_conversation(path, cid):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        return json.loads(db.execute("SELECT payload FROM items WHERE kind='conversation' AND id=?", (cid,)).fetchone()[0])


def legacy_change(path, cid, update):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = json.loads(db.execute("SELECT payload FROM items WHERE kind='conversation' AND id=?", (cid,)).fetchone()[0])
        update(row)
        row['updated'] = time.time()
        db.execute('UPDATE items SET payload=? WHERE id=?', (json.dumps(row, ensure_ascii=False), cid))


def ignored(operation):
    operation()


def controlled_lock_wait(store, legacy_path, cid):
    """受控锁判据：新只读在写锁释放前完成，旧读与新写必须等待；不按速度比例推断。"""
    entered = [threading.Event() for _ in range(3)]
    def started(index, operation):
        entered[index].set()
        return operation()
    with ThreadPoolExecutor(max_workers=3) as pool:
        with store.transaction(), closing(sqlite3.connect(legacy_path)) as legacy_writer:
            legacy_writer.execute('BEGIN IMMEDIATE')
            futures = [pool.submit(started, 0, lambda: store.turn(cid, 'turn-0')),
                pool.submit(started, 1, lambda: legacy_conversation(legacy_path, cid)),
                pool.submit(started, 2, lambda: store.change_turn(cid, 'turn-0', lambda t: t.update(lock_probe=True)))]
            assert all(event.wait(2) for event in entered)
            futures[0].result(timeout=2)
            time.sleep(.03)
            facts = {'new_read_completed_before_writer_release': futures[0].done(),
                'legacy_read_waited_for_writer_release': not futures[1].done(),
                'new_write_waited_for_writer_release': not futures[2].done()}
        for future in futures:
            future.result(timeout=3)
    assert all(facts.values()), facts
    return facts


def storage_costs(store, legacy_path, cid, turns, body_chars):
    reasoning = [{'text': 'synthetic-detail-' * (body_chars // 17)}]
    def reader(_cid, turn):
        return reasoning
    reader.reads_turn_identity_only = True
    bench = Workbench(store, SimpleNamespace(read_reasoning=reader))
    sync = store.turns_page(cid, limit=1)['sync_cursor']
    try:
        rows = {'target_turn': {
            'legacy': cost(lambda: next(t for t in legacy_conversation(legacy_path, cid)['turns'] if t['id'] == 'turn-0')),
            'normalized': cost(lambda: store.turn(cid, 'turn-0'))},
            'monitor_unchanged': {'legacy': cost(lambda: ignored(lambda: [reader(cid, t)
                for t in legacy_conversation(legacy_path, cid)['turns']])),
                'normalized': cost(lambda: bench.refresh(cid, include_history=False))}}
        rows['single_turn_update'] = {
            'legacy': cost(lambda: legacy_change(legacy_path, cid, lambda c: c['turns'][0].update(reasoning=[{'text': 'changed'}]))),
            'normalized': cost(lambda: ignored(lambda: bench._update_turn(cid, 'turn-0', reasoning=[{'text': 'changed'}])))}
        def old_refresh():
            row = legacy_conversation(legacy_path, cid)
            changed = False
            for turn in row['turns']:
                measured = reader(cid, turn)
                if measured and turn.get('reasoning') != measured:
                    turn['reasoning'] = measured; changed = True
            if changed:
                with closing(sqlite3.connect(legacy_path)) as db, db:
                    db.execute('BEGIN IMMEDIATE')
                    db.execute('UPDATE items SET payload=? WHERE id=?', (json.dumps(row, ensure_ascii=False), cid))
        rows['monitor_one_old_turn_changed'] = {'legacy': cost(old_refresh),
            'normalized': cost(lambda: bench.refresh(cid, include_history=False))}
        extra = {'id': 'turn-extra', 'stage': 'finished', 'text': '合成追加',
                 'reasoning': reasoning, 'result': {'text': 'Y' * body_chars}}
        def append():
            with store.transaction() as db:
                store.put_turn(db, cid, extra)
                metadata = store.conversation_meta(cid, db=db); metadata['updated'] = time.time()
                store.put_meta(db, metadata)
        rows['append_turn'] = {'legacy': cost(lambda: legacy_change(legacy_path, cid, lambda c: c['turns'].append(extra))),
            'normalized': cost(append)}
        rows['online_page_50'] = cost(lambda: store.turns_page(cid, limit=50))
        rows['delta_after_old_turn_change_and_append'] = cost(lambda: store.turn_changes(cid, since=sync))
        rows['activity_latest'] = cost(lambda: turn_snapshot(bench, cid))
        rows['artifact_original_lookup'] = cost(lambda: bench.artifacts._turn(cid, 'turn-0'))
        rows['draft_edit_legacy_complete_response'] = cost(lambda: bench.edit_conversation(cid, {'draft': '合成保存'}))
        rows['controlled_lock_wait'] = controlled_lock_wait(store, legacy_path, cid)
        # 判据来自实际SQLite审计，而非耗时快慢：进度更新和追加各只写一个完整轮次。
        for operation, verb in [('single_turn_update', 'UPDATE'), ('append_turn', 'INSERT')]:
            writes = rows[operation]['normalized']['actual_table_writes']['workbench_turns']
            assert writes['distinct_identities'] == 1 and writes['row_operations'] == {verb: 1}
            assert writes['written_text_bytes'] < rows[operation]['legacy']['actual_table_writes']['items']['written_text_bytes']
        assert not rows['monitor_unchanged']['normalized']['actual_table_writes']
        assert rows['target_turn']['normalized']['json_load_utf8_bytes'] < rows['target_turn']['legacy']['json_load_utf8_bytes']
        return rows
    finally:
        bench.close()


def legacy_list(path):
    """重放 bf0a735 的列表读取及投影，不包含模型、HTTP 与浏览器成本。"""
    def task(t):
        return {'id': t['id'], 'attempt': (t.get('view') or {}).get('attempt', 1),
                'stage': t['stage'], 'status': (t.get('view') or {}).get('status', t['stage'])}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        originals = [json.loads(row[0]) for row in db.execute("SELECT payload FROM items WHERE kind='conversation'")]
    return [{**{k: c[k] for k in ('id', 'workspaceId', 'title', 'draft', 'updated')},
        'search': '\n'.join(t['text'] for t in c['turns']),
        'latestTask': task(c['turns'][-1]) if c['turns'] else None,
        'taskStates': [task(t) for t in c['turns'][-50:]], 'modelSettings': c.get('modelSettings'),
        'waiting': [dict(t['question'], turnId=t['id']) for t in c['turns'] if t.get('question')],
        'activity': next(({'stage': t['stage'], 'status': (t.get('view') or {}).get('status', t['stage'])}
                        for t in reversed(c['turns']) if t['stage'] in {'preparing', 'submitting', 'executing'}), None)}
        for c in originals]


def timed(read, samples):
    read()  # 冷热启动单独记录；此处比较相同条件下的稳定查询。
    durations = []
    for _ in range(samples):
        started = time.perf_counter(); value = read()
        durations.append((time.perf_counter() - started) * 1000)
    ordered = sorted(durations)
    return {'median_ms': round(statistics.median(durations), 3),
            'p95_ms': round(ordered[math.ceil(len(ordered) * .95) - 1], 3),
            'samples_ms': [round(v, 3) for v in durations],
            'response_json_bytes': len(json.dumps(value, ensure_ascii=False).encode())}


def measure(root, conversations, turns, body_chars, samples):
    store = WorkbenchStore(root / f'fixture-{conversations}-{turns}.sqlite3')
    legacy_path = root / f'legacy-{conversations}-{turns}.sqlite3'
    with closing(sqlite3.connect(legacy_path)) as old_db, old_db, store.transaction() as db:
        old_db.execute('CREATE TABLE items (kind TEXT,id TEXT PRIMARY KEY,payload TEXT NOT NULL)')
        for i in range(conversations):
            value = {'id': f'synthetic-{i:04}', 'workspaceId': 'default',
                'title': f'合成工作 {i}', 'draft': '', 'created': i, 'updated': i,
                'turns': [{'id': f'turn-{j}', 'stage': 'finished', 'text': f'合成请求 {j} NEEDLE',
                           'view': {'status': 'completed', 'attempt': 1},
                           'reasoning': [{'text': 'synthetic-detail-' * (body_chars // 17)}],
                           'result': {'text': 'X' * body_chars}} for j in range(turns)]}
            store.put(db, 'conversation', value)
            old_db.execute('INSERT INTO items VALUES (?,?,?)', ('conversation', value['id'], json.dumps(value, ensure_ascii=False)))
    old = legacy_list(legacy_path); indexed = store.conversation_summaries()
    # I1状态协议与A2页外引用是明确新增字段，旧字段仍逐项核对。仅放行列明的键，
    # 其余键和值逐项比较，不能用 subset 比较掩盖旧字段删除或意外增量。
    presentation_fields = {'presentation_schema_version', 'latestPresentation', 'taskPresentations'}
    history_fields = {'turnCount', 'latestTurn', 'activeTurn', 'activeTurnCount', 'activeTurnSelection'}
    legacy_projection = [{k: v for k, v in row.items() if k not in presentation_fields | history_fields} for row in indexed]
    assert {v['id']: v for v in old} == {v['id']: v for v in legacy_projection}
    present_fields = sorted({key for row in indexed for key in presentation_fields if key in row})
    with closing(sqlite3.connect(legacy_path)) as db:
        original_bytes = db.execute("SELECT sum(length(cast(payload AS BLOB))) FROM items WHERE kind='conversation'").fetchone()[0]
    report = {'conversations': conversations, 'turns_per_conversation': turns, 'body_chars': body_chars,
            'legacy': {**timed(lambda: legacy_list(legacy_path), samples), 'original_json_bytes_materialized': original_bytes},
            'indexed_legacy_compatible': {**timed(store.conversation_summaries, samples), 'original_json_bytes_materialized': 0},
            'compact_page_50': timed(lambda: store.conversation_page(limit=50), samples),
            'search_page_50': timed(lambda: store.conversation_page(query='NEEDLE', limit=50), samples),
            'monitoring_index': timed(lambda: store.conversation_ids(monitoring=True), samples),
            'legacy_response_equivalent': True, 'added_presentation_fields': present_fields,
            # 新查询的响应字节含新增字段，旧响应大小另报，不把投影排除后的大小
            # 冒充实际传输成本；此值仍不是 HTTP 编码或浏览器渲染性能。
            'indexed_response_includes_presentation': bool(present_fields),
            'added_history_fields': sorted(history_fields)}
    report['storage_costs'] = storage_costs(store, legacy_path, 'synthetic-0000', turns, body_chars)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; preserve previous evidence')
    with tempfile.TemporaryDirectory(prefix='angelos-query-benchmark-') as temporary:
        rows = [measure(Path(temporary), c, t, 4096, 7) for c, t in ((10, 20), (100, 100))]
    report = {'kind': 'synthetic_list_and_normalized_storage', 'model_calls': 0, 'production_access': False,
              'physical_io_measured': False, 'observer_contract': 'explicitly_marked_synthetic_identity_reader',
              'cost_scope': 'SQL text materialized, JSON codecs, actual per-table row operations; excludes probe overhead and physical pages',
              'legacy_database': 'independent old-format copy of identical synthetic inputs', 'results': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
