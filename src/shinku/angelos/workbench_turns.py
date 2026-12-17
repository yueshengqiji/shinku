"""工作台归一化存储原语：元信息与完整轮次各有一个权威行。

本模块只在调用方提供的SQLite事务内读写，不开后台任务、不接触宿主或文件。
迁移见workbench_turn_migrations，在线分页见workbench_turn_queries；Store负责
同事务更新派生会话索引。变更日志只保存身份/版本，不能用作第二份历史正文。
"""
import hashlib
import json
import uuid


STORAGE_VERSION = 2
CHANGE_RETENTION = 4096


class Snapshot(dict):
    """保持原JSON形状，内部版本不参与序列化，用于拒绝过期整对象/单轮写回。"""
    def __init__(self, value, *, cid, epoch, revision, kind):
        super().__init__(value)
        self.cid, self.epoch, self.revision, self.kind = cid, epoch, revision, kind


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def digest(raw):
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def state(db, cid):
    keys = ('epoch', 'revision', 'floor', 'next_position', 'turn_count', 'preparing_count',
            'submitting_count', 'executing_count', 'monitoring_count', 'question_count')
    row = db.execute('SELECT ' + ','.join(keys) + ' FROM workbench_turn_state WHERE cid=?', (cid,)).fetchone()
    if row is None:
        raise ValueError('record_not_found')
    return dict(zip(keys, row))


def metadata(db, cid):
    row = db.execute("SELECT payload FROM items WHERE kind='conversation' AND id=?", (cid,)).fetchone()
    if row is None:
        raise ValueError('record_not_found')
    current = state(db, cid)
    return Snapshot(json.loads(row[0]), cid=cid, epoch=current['epoch'], revision=current['revision'], kind='meta')


def turn(db, cid, tid):
    current = state(db, cid)
    row = db.execute('SELECT payload,revision FROM workbench_turns WHERE cid=? AND tid=?', (cid, tid)).fetchone()
    if row is None:
        raise ValueError('record_not_found')
    return Snapshot(json.loads(row[0]), cid=cid, epoch=current['epoch'], revision=row[1], kind='turn')


def full(db, cid):
    meta = metadata(db, cid)
    rows = db.execute('SELECT payload,revision FROM workbench_turns WHERE cid=? ORDER BY position', (cid,))
    turns = [Snapshot(json.loads(raw), cid=cid, epoch=meta.epoch, revision=revision, kind='turn') for raw, revision in rows]
    return Snapshot({**meta, 'turns': turns}, cid=cid, epoch=meta.epoch, revision=meta.revision, kind='full')


def for_task(db, cid, task_id):
    state(db, cid)
    rows = db.execute('SELECT tid FROM workbench_turns WHERE cid=? AND task_id=? LIMIT 2', (cid, task_id)).fetchall()
    if len(rows) != 1:
        raise ValueError('task_turn_not_unique' if rows else 'record_not_found')
    return turn(db, cid, rows[0][0])


def window(db, cid, *, selector='all', after=-1, limit=100, reverse=False, before_turn=None):
    """后台有界窗口，位置不复用；不是浏览器跨请求的一致性/授权句柄。"""
    if (selector not in ('all', 'monitoring', 'preparation', 'with_task') or type(limit) is not int or not 1 <= limit <= 100
            or type(after) is not int or after < -1 or type(reverse) is not bool):
        raise ValueError('invalid_turn_window')
    current = state(db, cid)
    conditions, args = ['cid=?'], [cid]
    if before_turn is not None:
        # 首轮派发时当前输入可能还没有 task_id。按已落盘的轮次位置截断，
        # 不用任务指针或时间戳猜测前序，后提交的轮次也不会进入候选。
        conditions.append('position < (SELECT position FROM workbench_turns WHERE cid=? AND tid=?)')
        args.extend((cid, before_turn))
    if after >= 0:
        conditions.append('position<?' if reverse else 'position>?'); args.append(after)
    if selector == 'monitoring':
        conditions.append('monitoring=1')
    if selector == 'preparation':
        conditions.append("stage IN ('preparing','submitting')")
    if selector == 'with_task':
        conditions.append("task_id <> ''")  # 状态答复等无任务轮次不挤占接续窗口。
    order = 'DESC' if reverse else 'ASC'
    selected = db.execute('SELECT payload,revision,position FROM workbench_turns WHERE '
        + ' AND '.join(conditions) + f' ORDER BY position {order} LIMIT ?', (*args, limit)).fetchall()
    # 后继只查存在性；latest limit=1、记忆末8轮等调用不额外把第2/第9份正文拉进Python。
    more = bool(len(selected) == limit and db.execute('SELECT 1 FROM workbench_turns WHERE '
        + ' AND '.join(conditions) + (' AND position<?' if reverse else ' AND position>?')
        + ' LIMIT 1', (*args, selected[-1][2])).fetchone())
    return {'items': [Snapshot(json.loads(raw), cid=cid, epoch=current['epoch'], revision=revision, kind='turn')
                      for raw, revision, _ in selected],
            'next_position': selected[-1][2] if more else None}


def observation_window(db, cid, *, after=-1, limit=100):
    """完整轮次集合的轻量观察引用；摘要不可写回为原件，变化时再读指定完整轮次。"""
    if type(after) is not int or after < -1 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('invalid_turn_window')
    current = state(db, cid)
    rows = db.execute('''SELECT projection,observations,revision,position FROM workbench_turns
        WHERE cid=? AND position>? ORDER BY position LIMIT ?''', (cid, after, limit + 1)).fetchall()
    return {'items': [{'turn': Snapshot(json.loads(raw), cid=cid, epoch=current['epoch'], revision=revision, kind='reference'),
                       'observations': json.loads(observed)} for raw, observed, revision, _ in rows[:limit]],
            'next_position': rows[limit - 1][3] if len(rows) > limit else None}


def _validate_identity(value):
    if not isinstance(value, dict) or not isinstance(value.get('id'), str) or not value['id']:
        raise ValueError('invalid_workbench_record')


def _check_snapshot(value, current, *, cid, revision, kind):
    if isinstance(value, Snapshot) and (value.cid != cid or value.kind != kind
            or value.epoch != current['epoch'] or value.revision != revision):
        raise ValueError('conversation_version_conflict' if kind != 'turn' else 'turn_version_conflict')


def invalidate(db, cid, *, text_changed=False):
    db.execute('INSERT OR IGNORE INTO workbench_query_dirty VALUES (?)', (cid,))
    if text_changed:
        db.execute('INSERT OR IGNORE INTO workbench_text_dirty VALUES (?)', (cid,))
    db.execute("UPDATE workbench_query_meta SET value=value+1 WHERE key='generation'")


def prune(db, cid):
    """只回收已经落后于保留窗的身份日志；过旧消费者必须明确重取，不能假称无变化。"""
    current = state(db, cid)
    floor = max(current['floor'], current['revision'] - CHANGE_RETENTION)
    if floor > current['floor']:
        db.execute('DELETE FROM workbench_turn_events WHERE cid=? AND revision<=?', (cid, floor))
        db.execute('DELETE FROM workbench_turn_tombstones WHERE cid=? AND revision<=?', (cid, floor))
        db.execute('UPDATE workbench_turn_state SET floor=? WHERE cid=?', (floor, cid))


def _bump(db, cid, tid, position, *, deleted=False, text_changed=False):
    db.execute('UPDATE workbench_turn_state SET revision=revision+1 WHERE cid=?', (cid,))
    revision = state(db, cid)['revision']
    db.execute('INSERT INTO workbench_turn_events VALUES (?,?,?,?,?)', (cid, revision, tid, position, int(deleted)))
    invalidate(db, cid, text_changed=text_changed)
    prune(db, cid)
    return revision


def put_metadata(db, value):
    _validate_identity(value)
    if 'turns' in value:
        raise ValueError('metadata_contains_turns')
    cid = value['id']
    if isinstance(value, Snapshot):
        current = state(db, cid)
        _check_snapshot(value, current, cid=cid, revision=current['revision'], kind='meta')
    raw = encoded(value)
    # 元信息触发器负责epoch/元信息变更日志；不反序列化或重写任何轮次正文。
    db.execute('''INSERT INTO items(kind,id,payload) VALUES ('conversation',?,?)
        ON CONFLICT(id) DO UPDATE SET kind='conversation',payload=excluded.payload
        WHERE items.kind<>'conversation' OR items.payload<>excluded.payload''', (cid, raw))
    prune(db, cid)


def projection(value):
    """索引只保留B所需展示字段；未知原字段仍完整保存在唯一payload行。"""
    keys = ('id', 'stage', 'text', 'task_id', 'view', 'task_binding', 'question', 'deferred_question', 'read_error')
    shown = {key: value[key] for key in keys if key in value}
    monitoring = (value.get('stage') == 'executing' or bool(value.get('question'))
                  or (value.get('view') or {}).get('status') == 'waiting_user')
    text = value.get('text', '')
    return encoded(shown), text, text.casefold(), int(monitoring), int(bool(value.get('question')))


def put_turn(db, cid, value, *, position=None):
    _validate_identity(value)
    current = state(db, cid)
    tid = value['id']
    row = db.execute('SELECT fingerprint,position,revision,search_text,stage,monitoring,question FROM workbench_turns WHERE cid=? AND tid=?', (cid, tid)).fetchone()
    if isinstance(value, Snapshot):
        if row is None:
            raise ValueError('turn_version_conflict')
        _check_snapshot(value, current, cid=cid, revision=row[2], kind='turn')
    raw = encoded(value); fingerprint = digest(raw)
    if row is not None and row[0] == fingerprint and (position is None or row[1] == position):
        return row[2]
    if position is None:
        position = row[1] if row is not None else current['next_position']
    if type(position) is not int or position < 0:
        raise ValueError('invalid_turn_position')
    db.execute('UPDATE workbench_turn_state SET next_position=max(next_position,?) WHERE cid=?', (position + 1, cid))
    shown, text, normalized, monitoring, question = projection(value)
    observations = encoded({key: digest(encoded(value.get(key))) for key in ('reasoning', 'model_outputs', 'context_usage')})
    revision = _bump(db, cid, tid, position, text_changed=row is None or row[3] != text)
    task_id = value.get('task_id') if isinstance(value.get('task_id'), str) else None
    if row is not None and row[0] == fingerprint:
        # 显式重排只改位置/版本，不能为调顺序重写未变化的正文。
        db.execute('UPDATE workbench_turns SET position=?,revision=? WHERE cid=? AND tid=?', (position, revision, cid, tid))
    else:
        db.execute('''INSERT INTO workbench_turns
            (cid,tid,position,revision,payload,fingerprint,projection,search_text,search_normalized,task_id,stage,monitoring,question,observations)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(cid,tid) DO UPDATE SET
            position=excluded.position,revision=excluded.revision,payload=excluded.payload,
            fingerprint=excluded.fingerprint,projection=excluded.projection,search_text=excluded.search_text,
            search_normalized=excluded.search_normalized,task_id=excluded.task_id,stage=excluded.stage,
            monitoring=excluded.monitoring,question=excluded.question,observations=excluded.observations''',
            (cid, tid, position, revision, raw, fingerprint, shown, text, normalized, task_id,
             value.get('stage', ''), monitoring, question, observations))
    db.execute('DELETE FROM workbench_turn_tombstones WHERE cid=? AND tid=?', (cid, tid))
    old_stage, old_monitor, old_question = (row[4], row[5], row[6]) if row is not None else (None, 0, 0)
    _counts(db, cid, value.get('stage'), monitoring, question, old_stage, old_monitor, old_question, int(row is None))
    return revision


def _counts(db, cid, stage, monitoring, question, old_stage, old_monitoring, old_question, count):
    # 单轮增量维护计数，不能每次进度更新扫描全会话统计或反序列化其他原文。
    differences = [int(stage == item) - int(old_stage == item) for item in ('preparing', 'submitting', 'executing')]
    db.execute('''UPDATE workbench_turn_state SET turn_count=turn_count+?,preparing_count=preparing_count+?,
        submitting_count=submitting_count+?,executing_count=executing_count+?,
        monitoring_count=monitoring_count+?,question_count=question_count+? WHERE cid=?''',
        (count, *differences, monitoring - old_monitoring, question - old_question, cid))


def delete_turn(db, cid, tid):
    state(db, cid)
    row = db.execute('SELECT position,stage,monitoring,question FROM workbench_turns WHERE cid=? AND tid=?', (cid, tid)).fetchone()
    if row is None:
        raise ValueError('record_not_found')
    revision = _bump(db, cid, tid, row[0], deleted=True, text_changed=True)
    db.execute('DELETE FROM workbench_turns WHERE cid=? AND tid=?', (cid, tid))
    _counts(db, cid, None, 0, 0, row[1], row[2], row[3], -1)
    db.execute('INSERT OR REPLACE INTO workbench_turn_tombstones VALUES (?,?,?,?)', (cid, tid, row[0], revision))


def put_full(db, value):
    """完整兼容入口按身份差分；新增/改单轮不重写其他正文，过期快照明确拒绝。"""
    _validate_identity(value)
    turns = value.get('turns')
    if not isinstance(turns, list):
        raise ValueError('invalid_conversation_turns')
    for item in turns:
        _validate_identity(item)
    ids = [item['id'] for item in turns]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_turn_id')
    cid = value['id']
    if isinstance(value, Snapshot):
        current = state(db, cid)
        _check_snapshot(value, current, cid=cid, revision=current['revision'], kind='full')
    put_metadata(db, {key: data for key, data in value.items() if key != 'turns'})
    previous = [row[0] for row in db.execute('SELECT tid FROM workbench_turns WHERE cid=? ORDER BY position', (cid,))]
    previous_set, incoming = set(previous), set(ids)
    surviving = [tid for tid in previous if tid in incoming]
    existing_order = [tid for tid in ids if tid in previous_set]
    append_order = surviving + [tid for tid in ids if tid not in previous_set]
    reordered = existing_order != surviving or ids != append_order
    for tid in previous_set - incoming:
        delete_turn(db, cid, tid)
    if reordered:
        # 普通追加/删除的位置永不复用；显式整对象重排改变epoch，旧游标须重新建立。
        current = state(db, cid)
        db.execute('UPDATE workbench_turn_state SET epoch=?,floor=revision,next_position=0 WHERE cid=?', (uuid.uuid4().hex, cid))
        db.execute('DELETE FROM workbench_turn_events WHERE cid=?', (cid,))
        db.execute('DELETE FROM workbench_turn_tombstones WHERE cid=?', (cid,))
        db.execute('UPDATE workbench_turns SET position=-position-1 WHERE cid=?', (cid,))
        invalidate(db, cid, text_changed=True)
    for index, item in enumerate(turns):
        # 完整快照已按会话版本校验；元信息/前一轮写入不能使同批其他轮次的旧版本误报冲突。
        put_turn(db, cid, dict(item), position=index if reordered else None)


def delete_conversation(db, cid):
    state(db, cid)
    # 删除触发器同时清理当前权威行、变更与派生索引；只读迁移证据不是恢复来源。
    db.execute("DELETE FROM items WHERE kind='conversation' AND id=?", (cid,))
