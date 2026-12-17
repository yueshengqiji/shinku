"""按稳定位置前进的在线分页与有限上界增量；不保存历史正文快照。

页游标固定首屏位置上界和sync基准，持续流式写入不阻断翻页。增量只枚举固定U
以内的身份日志，再读当前原文并如实标版本；客户端按轮次版本幂等合并。只有epoch
变化或未消费日志被回收才要求重取，不把任意revision变化当作分页失效。
"""
import base64
import binascii
import hashlib
import json

from . import workbench_turns as turns
from .workbench_queries import BUSY_STAGES, project_conversation
from .workbench_presentation import project_turn


def summary(db, cid):
    """完整会话提示从元信息/计数/最近50展示与问题索引构造，不读其他轮次正文。"""
    meta = turns.metadata(db, cid)
    current = turns.state(db, cid)
    rows = db.execute('SELECT projection FROM workbench_turns WHERE cid=? ORDER BY position DESC LIMIT 50', (cid,)).fetchall()
    recent = [json.loads(row[0]) for row in reversed(rows)]
    value = project_conversation({**meta, 'turns': recent})[0]
    value['turnCount'] = current['turn_count']
    questions = db.execute('SELECT projection FROM workbench_turns WHERE cid=? AND question=1 ORDER BY position', (cid,))
    waiting = [json.loads(row[0]) for row in questions]
    value['waiting'] = [dict(row['question'], turnId=row['id']) for row in waiting]
    value['latestTurn'] = _reference(recent[-1]) if recent else None
    value['activeTurnCount'] = sum(current[key + '_count'] for key in BUSY_STAGES)
    value['activeTurnSelection'] = 'latest_position'
    # 分别取三个stage索引的最后一行，再选最新者；避免IN后排序扫描大量历史活动行。
    candidates = [db.execute('''SELECT projection,position FROM workbench_turns WHERE cid=? AND stage=?
        ORDER BY position DESC LIMIT 1''', (cid, stage)).fetchone() for stage in sorted(BUSY_STAGES)]
    active = max((row for row in candidates if row), key=lambda row: row[1], default=None)
    if active:
        row = json.loads(active[0])
        value['activity'] = {'stage': row['stage'], 'status': (row.get('view') or {}).get('status', row['stage'])}
        value['activeTurn'] = {**_reference(row), 'presentation': project_turn(row)}
    else:
        value['activity'] = None
        value['activeTurn'] = None
    return value


def _reference(row):
    task = row.get('task_id')
    return {'turnId': row['id'], 'taskId': task if isinstance(task, str) else None, 'stage': row['stage']}


def _filter(query):
    if not isinstance(query, str) or len(query) > 500:
        raise ValueError('invalid_turn_query')
    return query.strip().casefold()


def _query_hash(query):
    return hashlib.sha256(query.encode('utf-8')).hexdigest()


def _limit(value):
    if type(value) is not int or not 1 <= value <= 100:
        raise ValueError('invalid_turn_query')


def _encode(value):
    return base64.urlsafe_b64encode(turns.encoded(value).encode('utf-8')).decode('ascii')


def _base(cid, current, query, kind):
    return {'schema': 1, 'kind': kind, 'cid': cid, 'epoch': current['epoch'], 'query': _query_hash(query)}


def _decode(raw, cid, current, query, kind, fields):
    try:
        if not isinstance(raw, str) or not 1 <= len(raw) <= 2048:
            raise ValueError()
        value = json.loads(base64.b64decode(raw.encode('ascii'), altchars=b'-_', validate=True))
        if (not isinstance(value, dict) or set(value) != {'schema', 'kind', 'cid', 'epoch', 'query', *fields}
                or type(value['schema']) is not int or value['schema'] != 1 or value['kind'] != kind or value['cid'] != cid
                or value['query'] != _query_hash(query) or not isinstance(value['epoch'], str)):
            raise ValueError()
    except (ValueError, TypeError, UnicodeError, binascii.Error) as exc:
        raise ValueError('invalid_turn_cursor') from exc
    if value['epoch'] != current['epoch']:
        raise ValueError('turn_cursor_expired')
    return value


def _integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError('invalid_turn_cursor')


def _sync(cid, current, query, revision):
    return _encode({**_base(cid, current, query, 'sync'), 'revision': revision})


def _envelope(db, cid, current, revision, query):
    return {'schema_version': 1, 'conversation_id': cid, 'epoch': current['epoch'],
            'revision': revision, 'observed_revision': current['revision'],
            'conversation': turns.metadata(db, cid), 'summary': summary(db, cid),
            'sync_cursor': _sync(cid, current, query, revision)}


def page(db, cid, *, limit=50, cursor='', query='', order='desc'):
    """每页是当前读事务的原文；首屏sync不随后续页更新，旧轮变化可由增量补齐。"""
    _limit(limit); query = _filter(query)
    if order not in ('asc', 'desc') or not isinstance(cursor, str):
        raise ValueError('invalid_turn_query')
    current = turns.state(db, cid)
    revision, upper = current['revision'], current['next_position'] - 1
    after = None
    if cursor:
        value = _decode(cursor, cid, current, query, 'page', ('revision', 'upper', 'after', 'order'))
        _integer(value['revision'], 0, current['revision'])
        _integer(value['upper'], -1, upper)
        _integer(value['after'], 0, value['upper'])
        if value['order'] != order:
            raise ValueError('invalid_turn_cursor')
        revision, upper, after = value['revision'], value['upper'], value['after']
    conditions, params = ['cid=?', 'position<=?'], [cid, upper]
    if after is not None:
        conditions.append('position>?' if order == 'asc' else 'position<?'); params.append(after)
    if query:
        conditions.append('instr(search_normalized,?)>0'); params.append(query)
    rows = db.execute('SELECT tid,position,revision,payload FROM workbench_turns WHERE '
        + ' AND '.join(conditions) + ' ORDER BY position ' + order + ' LIMIT ?', (*params, limit + 1)).fetchall()
    selected = rows[:limit]
    result = _envelope(db, cid, current, revision, query)
    result.update(upper_position=upper,
        items=[{'turn_id': tid, 'position': position, 'revision': version, 'turn': json.loads(raw)}
               for tid, position, version, raw in selected], next_cursor=None)
    if len(rows) > limit:
        result['next_cursor'] = _encode({**_base(cid, current, query, 'page'), 'revision': revision,
            'upper': upper, 'after': selected[-1][1], 'order': order})
    return result


def changes(db, cid, *, since, limit=50, cursor='', query=''):
    """固定日志上界保证增量可完成；原文若已更晚则标真实版本，下一轮允许幂等重复。"""
    _limit(limit); query = _filter(query)
    if not isinstance(cursor, str):
        raise ValueError('invalid_turn_query')
    current = turns.state(db, cid)
    source = _decode(since, cid, current, query, 'sync', ('revision',))
    _integer(source['revision'], 0, current['revision'])
    after, upper = source['revision'], current['revision']
    if cursor:
        value = _decode(cursor, cid, current, query, 'changes', ('since', 'upper', 'after'))
        if type(value['since']) is not int or value['since'] != source['revision']:
            raise ValueError('invalid_turn_cursor')
        _integer(value['upper'], source['revision'], current['revision'])
        _integer(value['after'], source['revision'], value['upper'])
        after, upper = value['after'], value['upper']
    if after < current['floor']:
        raise ValueError('turn_cursor_expired')
    # MAX只在固定窗口内计算；未来写入不会把已选ID移到下一页之外。回收已消费前缀
    # 也不会使原since过旧的进行中游标误失效，真正未消费的缺口才明确拒绝。
    rows = db.execute('''SELECT tid,max(revision) AS changed FROM workbench_turn_events
        WHERE cid=? AND revision>? AND revision<=? AND tid IS NOT NULL
        GROUP BY tid ORDER BY changed LIMIT ?''', (cid, after, upper, limit + 1)).fetchall()
    result = _envelope(db, cid, current, upper, query)
    result.update(items=[], next_cursor=None)
    for tid, changed in rows[:limit]:
        row = db.execute('SELECT position,revision,payload,search_normalized FROM workbench_turns WHERE cid=? AND tid=?', (cid, tid)).fetchone()
        if row:
            position, version, raw, text = row
            included = not query or query in text
            item = {'operation': 'upsert' if included else 'delete', 'turn_id': tid,
                    'changed_revision': changed, 'revision': version, 'position': position,
                    'turn': json.loads(raw) if included else None}
        else:
            tombstone = db.execute('SELECT position,revision FROM workbench_turn_tombstones WHERE cid=? AND tid=?', (cid, tid)).fetchone()
            if tombstone is None:
                raise ValueError('turn_change_unavailable')
            item = {'operation': 'delete', 'turn_id': tid, 'changed_revision': changed,
                    'revision': tombstone[1], 'position': tombstone[0], 'turn': None}
        result['items'].append(item)
    if len(rows) > limit:
        result['next_cursor'] = _encode({**_base(cid, current, query, 'changes'), 'since': source['revision'],
            'upper': upper, 'after': rows[limit - 1][1]})
    return result
