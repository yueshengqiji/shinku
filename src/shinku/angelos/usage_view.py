"""Angelos 本机用量展示：接收实际 SDK 请求事件，按会话投影，不参与预算或验收。

UsageView 保存每次物理请求的最新回执，started/终态按 ID 去重；摘要、重试和
失败均沿用 request_ledger 的同一入口。read_usage 从工作台绑定解析作用域，
不允许浏览器提交任务 ID 或数据库路径。旧任务没有采集记录时不补造零消耗。
"""
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.evaluation import provider_usage, summarize_calls
from shinku.phase_timing import PHASES, clean_span, summarize_phases
from shinku.llm.cache_prefix import clean_prefix


PHASES_PER_BINDING = 512
PHASE_CAPACITY = 32768
PHASE_PRUNE_BATCH = 256
HIGH_MISS_THRESHOLD = 50_000
# 该部分索引只包含可能触线的终态回执，实时轮询按同一条件读取本轮绑定。
_HIGH_MISS = f"""status NOT IN ('started','unknown') AND COALESCE(
    json_extract(payload,'$.usage.cache_miss_tokens'),
    json_extract(payload,'$.usage.input_tokens') - json_extract(payload,'$.usage.cache_hit_tokens')
) > {HIGH_MISS_THRESHOLD}"""


def _cache_miss_update(row):
    """按一条物理请求结算。只用可核对的缓存分项，未提供命中量不能视作零命中。"""
    usage = row['usage']
    total, hit, miss = (usage.get(key) for key in ('input_tokens', 'cache_hit_tokens', 'cache_miss_tokens'))
    if miss is None:
        # 带独立缓存创建量的旧回执无法确认 input 是否包含缓存读写量。
        if total is None or hit is None or usage.get('cache_creation_tokens') is not None:
            return None
        miss = total - hit
    if miss <= HIGH_MISS_THRESHOLD:
        return None
    if total is not None:
        if miss > total or (hit is not None and hit + miss != total):
            return None
        hit = total - miss
    elif hit is not None:
        total = hit + miss
    details = f'命中 {hit:,} token · 命中率 {hit / total:.1%}' if hit is not None else '命中量及命中率未知'
    phase = PHASES.get(row.get('phase'), '未分类')
    ended = row.get('started_at')
    if ended is not None:
        ended += row.get('elapsed_seconds') or 0
    return {'id': f"cache-miss:{row['binding']}:{row['request_id']}", 'created': ended,
            'source': 'provider_usage', 'is_error': True, 'is_fact_evidence': False,
            'text': f"[error] 本次 API 请求缓存（{phase} · {row['request_id'][:8]}）· 未命中 {miss:,} token · {details}"}


class UsageView:
    """独立展示库的唯一写入者；不保存提示词、模型正文、工具参数或凭据。

    写入失败仅标记统计不完整，原模型调用和已有外部账本继续运行。任务恢复
    使用同一绑定，新请求使用新 ID，故包含旧尝试的真实消耗而不重复累计。
    """
    def __init__(self, path=None, *, downstream=None):
        self.lock, self.healthy, self.downstream = threading.RLock(), True, downstream
        self.phase_healthy = True
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path) if path else ':memory:', check_same_thread=False)
        self.db.execute('''CREATE TABLE IF NOT EXISTS usage_calls (
            binding TEXT NOT NULL, request_id TEXT NOT NULL, status TEXT NOT NULL,
            payload TEXT NOT NULL, PRIMARY KEY(binding, request_id))''')
        self.db.execute(f'CREATE INDEX IF NOT EXISTS usage_high_miss ON usage_calls(binding) WHERE {_HIGH_MISS}')
        # 仍使用本机用量库；阶段记录不写任务账本、不参与恢复或预算。
        self.db.execute('''CREATE TABLE IF NOT EXISTS phase_timings (
            binding TEXT NOT NULL, span_id TEXT NOT NULL, status TEXT NOT NULL,
            payload TEXT NOT NULL, PRIMARY KEY(binding, span_id))''')
        self._initialize_phase_retention()
        if path:
            path.chmod(0o600)

    def _initialize_phase_retention(self):
        """旧版满库时会漏掉整轮事件；保存接管时刻，避免把此前任务误报为完整。"""
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('CREATE TABLE IF NOT EXISTS phase_gaps (binding TEXT PRIMARY KEY)')
            self.db.execute('CREATE TABLE IF NOT EXISTS phase_retention (id INTEGER PRIMARY KEY, legacy_until REAL)')
            if not self.db.execute('SELECT 1 FROM phase_retention WHERE id=1').fetchone():
                count = self.db.execute('SELECT count(*) FROM phase_timings').fetchone()[0]
                cutoff = time.time() if count >= PHASE_CAPACITY else None
                self.db.execute('INSERT INTO phase_retention VALUES (1, ?)', (cutoff,))
                self.db.execute('''INSERT OR IGNORE INTO phase_gaps SELECT binding FROM phase_timings
                    GROUP BY binding HAVING count(*) >= ?''', (PHASES_PER_BINDING,))

    def __call__(self, event):
        try:
            # 只投影规范化字段；不把接收器的任意额外数据带进 API。
            row = {k: event.get(k) for k in ('binding', 'request_id', 'status', 'elapsed_seconds')}
            row['phase'] = event.get('phase') if event.get('phase') in PHASES else 'unclassified'
            row['prefix'] = clean_prefix(event.get('prefix'))
            started = event.get('started_at')
            row['started_at'] = started if type(started) in (int, float) and math.isfinite(started) and started >= 0 else None
            row['usage'] = {k: (event.get('usage') or {}).get(k) for k in provider_usage({})}
            if not all(isinstance(row[k], str) and row[k] for k in ('binding', 'request_id')):
                raise ValueError('invalid_usage_binding')
            check = dict(row, status='unknown' if row['status'] == 'started' else row['status'])
            summarize_calls([check])
            with self.lock, self.db:
                self.db.execute('''INSERT INTO usage_calls VALUES (?,?,?,?)
                    ON CONFLICT(binding,request_id) DO UPDATE SET
                    status=excluded.status, payload=excluded.payload
                    WHERE usage_calls.status='started' ''',
                    (row['binding'], row['request_id'], row['status'], json.dumps(row)))
        except Exception:
            self.healthy = False
        finally:
            # 外部评测/审计账本仍收到原始事件且只收到一次；观测失败由原入口隔离。
            if callable(self.downstream):
                self.downstream(event)

    def _trim_phases(self, binding, newest):
        """只淘汰计时样本，优先保留未结束阶段；缺口与淘汰在同一事务登记。"""
        size = self.db.execute('SELECT count(*) FROM phase_timings WHERE binding=?', (binding,)).fetchone()[0]
        if size > PHASES_PER_BINDING:
            victims = self.db.execute('''SELECT rowid,binding FROM phase_timings WHERE binding=? AND rowid!=?
                ORDER BY (status='started'), rowid LIMIT 1''', (binding, newest)).fetchall()
        elif self.db.execute('SELECT count(*) FROM phase_timings').fetchone()[0] > PHASE_CAPACITY:
            victims = self.db.execute('''SELECT rowid,binding FROM phase_timings WHERE rowid!=?
                ORDER BY (status='started'), rowid LIMIT ?''', (newest, PHASE_PRUNE_BATCH)).fetchall()
        else:
            return
        self.db.executemany('INSERT OR IGNORE INTO phase_gaps VALUES (?)', {(owner,) for _, owner in victims})
        self.db.executemany('DELETE FROM phase_timings WHERE rowid=?', [(key,) for key, _ in victims])

    def observe_phase(self, event):
        """开始和终态共用一个位置。只有新增阶段需要回收容量，旧终态始终优先于迟到的开始。"""
        try:
            row = clean_span(event)
            payload = json.dumps(row)
            with self.lock, self.db:
                inserted = self.db.execute('''INSERT INTO phase_timings VALUES (?,?,?,?)
                    ON CONFLICT(binding,span_id) DO NOTHING''', (row['binding'], row['span_id'], row['status'], payload))
                if inserted.rowcount:
                    self._trim_phases(row['binding'], inserted.lastrowid)
                elif row['status'] != 'started':
                    self.db.execute('''UPDATE phase_timings SET status=?,payload=?
                        WHERE binding=? AND span_id=? AND status='started' ''',
                        (row['status'], payload, row['binding'], row['span_id']))
        except Exception:
            self.phase_healthy = False

    def read_phases(self, bindings):
        with self.lock:
            return [json.loads(row[0]) for binding in dict.fromkeys(bindings)
                    for row in self.db.execute('SELECT payload FROM phase_timings WHERE binding=?', (binding,))]

    def phase_sample(self, bindings, created):
        """在同一次读取中取得该轮的样本和缺口，其他任务的容量淘汰不会污染这轮。"""
        with self.lock:
            cutoff, = self.db.execute('SELECT legacy_until FROM phase_retention WHERE id=1').fetchone()
            legacy_gap = cutoff is not None and (created is None or created <= cutoff)
            gap = any(self.db.execute('SELECT 1 FROM phase_gaps WHERE binding=?', (binding,)).fetchone()
                      for binding in bindings)
            return self.read_phases(bindings), legacy_gap or gap or not self.phase_healthy

    def cache_miss_updates(self, bindings):
        """准备与执行各有绑定；相同请求的流式回执、重复轮询和重连均沿用同一条记录。"""
        with self.lock:
            try:
                payloads = [raw for binding in dict.fromkeys(bindings) for raw, in self.db.execute(
                    f'SELECT payload FROM usage_calls WHERE binding=? AND {_HIGH_MISS}', (binding,))]
            except sqlite3.Error:
                return []  # 可选观测库不可读时仍展示任务和工具进度。
        return [notice for raw in payloads if (notice := _cache_miss_update(json.loads(raw)))]

    def read(self, bindings):
        with self.lock:
            rows = []
            for binding in dict.fromkeys(bindings):
                rows.extend(json.loads(r[0]) for r in self.db.execute(
                    'SELECT payload FROM usage_calls WHERE binding=?', (binding,)))
        # started 可能因进程退出而永远没有终态，不能伪装已结算或重新派发。
        return [dict(r, status='unknown' if r['status'] == 'started' else r['status']) for r in rows]


def _summarize(rows):
    """仅对已记录请求给出小计；缺失字段保留 unknown，不以缓存量重复增加总量。"""
    result = summarize_calls(rows)
    fields = ('input_tokens', 'output_tokens', 'cache_hit_tokens', 'cache_miss_tokens')
    counts = {k: result['requests'] - len(result['missing_by_field'][k]) for k in fields}
    totals = {k: result['totals'][k] if counts[k] else None for k in fields}
    known = {k: result['known_subtotals'][k] if counts[k] else None for k in fields}
    complete_pairs = [r for r in rows if all(r['usage'].get(k) is not None
                                           for k in ('input_tokens', 'output_tokens'))]
    known_total = sum(r['usage']['input_tokens'] + r['usage']['output_tokens'] for r in complete_pairs)
    total = known_total if rows and len(complete_pairs) == len(rows) else None
    # 矛盾缓存回执不展示百分比；不得用其它请求的低命中抵消本次超过输入量的问题。
    invalid_cache = any(
        r['usage'].get('input_tokens') is not None and r['usage'].get('cache_hit_tokens') is not None
        and (r['usage']['cache_hit_tokens'] > r['usage']['input_tokens']
             or (r['usage'].get('cache_miss_tokens') is not None
                 and r['usage']['cache_hit_tokens'] + r['usage']['cache_miss_tokens'] != r['usage']['input_tokens']))
        for r in rows)
    return {'requests': len(rows), 'totals': totals, 'known': known, 'reported': counts,
            'totalTokens': total, 'knownTotalTokens': known_total if complete_pairs else None,
            'cacheHitRatio': None if invalid_cache else result['cache_hit_ratio'],
            'invalidCache': invalid_cache,
            'unsettledRequests': sum(r['status'] == 'unknown' for r in rows),
            'incompleteRequests': len(rows) - len(complete_pairs)}


def summarize(rows):
    """同一物理请求只属于一组；旧记录不能倒推成普通调用或压缩后首轮。

    累计仍用全部供应商用量；逐请求诊断最多展示末20条，不影响分组/总量，
    不持久保存正文。缺回执、矛盾回执与失败按原统计语义保留。
    """
    result = _summarize(rows)
    groups = {key: [] for key in ('ordinary', 'summary', 'post_compaction', 'unclassified')}
    requests = []
    # 主键为随机请求ID，数据库索引顺序不代表调用先后；旧记录没有时钟则排前，
    # 只标记未分类，不伪造历史执行顺序。
    for index, row in enumerate(sorted(rows, key=lambda r: r.get('started_at') or 0)):
        prefix = clean_prefix(row.get('prefix'))
        category = prefix['category'] if prefix['available'] else (
            'summary' if row.get('phase') == 'compaction' else 'unclassified')
        groups[category].append(row)
        if index >= len(rows) - 20:
            requests.append({'requestId': row['request_id'], 'category': category,
                             'prefix': prefix, **_summarize([row])})
    result['cacheGroups'] = {key: _summarize(values) for key, values in groups.items()}
    result['recentRequests'] = requests[-20:]
    result['omittedRequestDetails'] = max(0, len(rows) - 20)
    return result


def read_usage(host, cid, conversation):
    """已鉴权 API 传入存储原件；再次核对任务所属会话，失败不暴露其它会话用量。"""
    if conversation.get('id') != cid:
        raise ValueError('usage_conversation_mismatch')
    rows, turns, spans = [], {}, []
    missing_turns = 0
    for turn in conversation['turns']:
        bindings = ['prepare:' + cid + ':' + turn['id']]
        if turn.get('task_id'):
            try:
                scope = AgentScope(host.requester, 'angelos:' + cid)
                with host.service._lock:
                    task = host.service._get(scope, turn['task_id'])
                    host.service._grant(scope, task, 'inspect')
                bindings.append(turn['task_id'])
                # 子调用没有伪造工作台轮次；父会话用量显式包含同作用域关系中的子绑定。
                family = getattr(host, 'subagents', None)
                if family is not None:
                    bindings.extend(row['child_id'] for row in family.rows(turn['task_id'])
                        if (row['requester'], row['session']) == (scope.requester, scope.session))
            except Exception:
                turns[turn['id']] = {'available': False}
                missing_turns += 1
                continue
        calls = host.usage_view.read(bindings)
        phases, truncated = host.usage_view.phase_sample(bindings, turn.get('created'))
        turns[turn['id']] = dict(summarize(calls), available=True,
            performance=summarize_phases(phases, calls, truncated=truncated))
        rows.extend(calls)
        spans.extend(phases)
        missing_turns += not bool(calls)
    # 防止同一任务被多个历史索引引用时把消耗再加一次。
    unique = {(r['binding'], r['request_id']): r for r in rows}
    result = summarize(list(unique.values()))
    result['performance'] = summarize_phases(spans, list(unique.values()),
        truncated=any(t.get('performance', {}).get('truncated') for t in turns.values()))
    return {'available': True, 'conversationId': cid, 'sampledAt': time.time(),
            'refreshSeconds': 15, 'healthy': host.usage_view.healthy,
            'unrecordedTurns': missing_turns, 'summary': result, 'turns': turns,
            'source': 'provider_usage', 'scope': 'recorded_requests', 'is_fact_evidence': False}
