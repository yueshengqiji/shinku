"""工作台轻量查询投影，不拥有会话原文或任务执行事实。

store.put 在同一写事务维护投影；迁移模块负责启动时重建。列表、活动监视、
搜索只查投影，不反序列化历史工具/思考正文。旧 bootstrap 仍可请求原搜索字段，
新分页接口按需搜索、不返回该字段。任务状态沿用既有展示语义，不参与授权。
"""
import base64
import binascii
import hashlib
import json
import math

from .workbench_presentation import PRESENTATION_VERSION, project_turn

SCHEMA_VERSION = 1
BUSY_STAGES = frozenset({'preparing', 'submitting', 'executing'})


def task_summary(turn):
    """保留旧 bootstrap 的结构，只摘取已记录状态，不从正文判断成功。"""
    view = turn.get('view') or {}
    return {'id': turn['id'], 'attempt': view.get('attempt', 1),
            'stage': turn['stage'], 'status': view.get('status', turn['stage'])}


def project_conversation(value):
    """原列表字段的纯投影；输入轮次由调用方选择，完整原件由规范存储持有。"""
    turns = value['turns']
    summary = {k: value[k] for k in ('id', 'workspaceId', 'title', 'draft', 'updated')}
    summary.update(
        latestTask=task_summary(turns[-1]) if turns else None,
        taskStates=[task_summary(t) for t in turns[-50:]],
        modelSettings=value.get('modelSettings'),
        waiting=[dict(t['question'], turnId=t['id']) for t in turns if t.get('question')],
        activity=next(({'stage': t['stage'], 'status': (t.get('view') or {}).get('status', t['stage'])}
                       for t in reversed(turns) if t['stage'] in BUSY_STAGES), None))
    # 新客户端消费同一 B 协议；旧 latestTask/taskStates/activity 保持原形状。
    # 列表写入维护派生索引；分页摘要传入最近50个展示投影，不加载历史正文或归档副本。
    summary.update(presentation_schema_version=PRESENTATION_VERSION,
        latestPresentation=project_turn(turns[-1]) if turns else None,
        taskPresentations=[{'turnId': t['id'], 'presentation': project_turn(t)} for t in turns[-50:]])
    search = '\n'.join(t.get('text', '') for t in turns)
    return (summary, search,
            any(t['stage'] == 'executing' or t.get('question')
                or (t.get('view') or {}).get('status') == 'waiting_user' for t in turns),
            sum(t['stage'] == 'preparing' for t in turns),
            sum(t['stage'] == 'submitting' for t in turns))


def index_conversation(db, value):
    """按变化行维护派生索引；统计/最近50展示不解码其他轮次正文。"""
    from .workbench_turn_queries import summary as turn_summary
    from .workbench_turns import state
    cid = value['id']
    summary = turn_summary(db, cid)
    current = state(db, cid)
    previous = db.execute('SELECT search_body FROM workbench_conversations WHERE id=?', (cid,)).fetchone()
    if previous is None or db.execute('SELECT 1 FROM workbench_text_dirty WHERE id=?', (cid,)).fetchone():
        # 只有原用户text/顺序改变才重建兼容全文搜索；普通进度/思考/结果更新复用原搜索字段。
        search = '\n'.join(row[0] for row in db.execute('SELECT search_text FROM workbench_turns WHERE cid=? ORDER BY position', (cid,)))
    else:
        search = previous[0]
    db.execute('''INSERT INTO workbench_conversations
        (id,workspace_id,updated,summary,search_body,search_normalized,monitoring,preparing,submitting,busy)
        VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
        workspace_id=excluded.workspace_id,updated=excluded.updated,summary=excluded.summary,
        search_body=excluded.search_body,search_normalized=excluded.search_normalized,
        monitoring=excluded.monitoring,preparing=excluded.preparing,submitting=excluded.submitting,busy=excluded.busy''',
        (cid, value['workspaceId'], value['updated'], json.dumps(summary, ensure_ascii=False),
         search, (value['title'] + ' ' + search).casefold(), int(current['monitoring_count'] > 0),
         current['preparing_count'], current['submitting_count'],
         int(summary['activity'] is not None)))
    db.execute('DELETE FROM workbench_query_dirty WHERE id=?', (cid,))
    db.execute('DELETE FROM workbench_text_dirty WHERE id=?', (cid,))


def require_index(db):
    """元信息直写会触发失效标记；查询不偷偷迁移或忽略漏项，重开存储可重建。"""
    if db.execute('SELECT 1 FROM workbench_query_dirty LIMIT 1').fetchone():
        raise ValueError('workbench_index_rebuild_required')


def conversation_summaries(db, *, include_search=True):
    require_index(db)
    columns = 'summary,search_body' if include_search else 'summary'
    rows = db.execute(f'SELECT {columns} FROM workbench_conversations ORDER BY updated DESC,id DESC').fetchall()
    result = []
    for row in rows:
        value = json.loads(row[0])
        if include_search:
            value['search'] = row[1]
        result.append(value)
    return result


def conversation_ids(db, *, monitoring=False, interrupted=False, workspace=''):
    require_index(db)
    condition = 'monitoring=1' if monitoring else '(preparing>0 OR submitting>0)' if interrupted else '1'
    if workspace:
        condition += ' AND workspace_id=?'
    return [row[0] for row in db.execute(
        f'SELECT id FROM workbench_conversations WHERE {condition} ORDER BY id', (workspace,) if workspace else ())]


def conversation_counts(db):
    require_index(db)
    row = db.execute('SELECT coalesce(sum(preparing),0),coalesce(sum(busy),0) FROM workbench_conversations').fetchone()
    return {'preparing': row[0], 'busy': row[1]}


def _filter_key(workspace, query):
    return hashlib.sha256(json.dumps([workspace, query], ensure_ascii=False).encode()).hexdigest()


def conversation_page(db, *, workspace='', query='', limit=50, cursor=''):
    """读事务内固定集合版本。游标是定位信息，不是授权；过滤条件每次独立应用。"""
    if (type(limit) is not int or not 1 <= limit <= 100 or not isinstance(query, str)
            or len(query) > 500 or not isinstance(workspace, str) or len(workspace) > 128
            or not isinstance(cursor, str) or len(cursor) > 2048):
        raise ValueError('invalid_conversation_query')
    query = query.strip().casefold()
    require_index(db)
    revision = db.execute("SELECT value FROM workbench_query_meta WHERE key='generation'").fetchone()[0]
    where, params = [], []
    if workspace:
        where.append('workspace_id=?'); params.append(workspace)
    if query:
        # instr 采用字面包含查询，用户的 %/_ 不会扩大匹配，也不解释搜索操作符。
        where.append('instr(search_normalized,?)>0'); params.append(query)
    key = _filter_key(workspace, query)
    if cursor:
        try:
            data = json.loads(base64.b64decode(cursor.encode('ascii'), altchars=b'-_', validate=True))
            if (not isinstance(data, dict) or data.get('schema') != SCHEMA_VERSION or data.get('filter') != key
                    or type(data.get('revision')) is not int or type(data.get('updated')) not in (int, float)
                    or not math.isfinite(data['updated']) or not isinstance(data.get('id'), str)):
                raise ValueError()
        except (ValueError, TypeError, UnicodeError, binascii.Error) as exc:
            raise ValueError('invalid_conversation_cursor') from exc
        if data['revision'] != revision:
            raise ValueError('conversation_page_changed')
        where.append('(updated<? OR (updated=? AND id<?))')
        params.extend((data['updated'], data['updated'], data['id']))
    rows = db.execute('SELECT id,updated,summary FROM workbench_conversations'
                      + (' WHERE ' + ' AND '.join(where) if where else '')
                      + ' ORDER BY updated DESC,id DESC LIMIT ?', (*params, limit + 1)).fetchall()
    selected = rows[:limit]
    next_cursor = None
    if len(rows) > limit:
        last = selected[-1]
        next_cursor = base64.urlsafe_b64encode(json.dumps({'schema': SCHEMA_VERSION, 'filter': key,
            'revision': revision, 'updated': last[1], 'id': last[0]}, separators=(',', ':')).encode()).decode()
    return {'schema_version': SCHEMA_VERSION, 'revision': revision,
            'items': [json.loads(row[2]) for row in selected], 'next_cursor': next_cursor}
