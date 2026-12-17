"""工作台跨任务问答。会话提供原文，任务只拥有本轮权限，容量由最终请求统一计算。"""
import json
import sqlite3

from shinku.agent_runtime.contracts import canonical_hash
from shinku.agent_runtime.information import safe_source
from .conversation_context import exchange
from .task_continuity import task_turn, turn_workspace, workspace_fingerprint


def _permitted(grant):
    bound = grant.tool_context.get('angelos_workspace_binding') or {}
    required = {'read_task_records'}
    if bound.get('root'):
        required.add('workspace_read_lines')
    return (all(name in grant.allowed_tools and grant.policy.accepts(name) for name in required)
            and grant.policy.accepts('read_work_context'))


def _snapshot(store, task, grant, memory, previous):
    """从同一只读快照验证本轮身份和工作区。工具续跑只复核旧轮版本及撤销索引。"""
    session = task['session']
    cid = session.removeprefix('angelos:')
    tid = task['requests'][0]['message_id']
    with store.reading() as db:
        meta = store.conversation_meta(cid, db=db)
        workspace = store.get(db, 'workspace', meta['workspaceId'])
        binding = workspace_fingerprint(workspace)
        here = store.turn(cid, tid, db=db)
        bound = grant.tool_context.get('angelos_workspace_binding') or {}
        if (turn_workspace(here) != binding or task_turn({'turns': [here]}, task) is None
                or (bound and (bound.get('id') != workspace['id'] or bound.get('root') != workspace['path']))):
            return []
        scope = canonical_hash([task['requester'], session, binding])
        before = ('FROM workbench_turns WHERE cid=? AND position < '
                  '(SELECT position FROM workbench_turns WHERE cid=? AND tid=?) ORDER BY position')
        params = (cid, cid, tid)
        versions = db.execute('SELECT tid,task_id,revision ' + before, params).fetchall()
        withdrawn = set()
        if memory is not None:
            withdrawn = memory.store.forgotten_tasks(task['requester'], binding, session,
                                                    [row[1] for row in versions])
        through = meta.get('compacted_through_turn_id')
        summary = meta.get('compacted_summary')
        version = canonical_hash([scope, meta.epoch, versions, through, summary, sorted(withdrawn)])
        if previous and previous[0]['_dialogue']['version'] == version:
            return previous
        # SQL 只投影对话列，避免每次追问都载入历史任务的工具输出、附件和准备原稿。
        fields = """SELECT tid,task_id,stage,json_extract(payload,'$.workspace_snapshot'),
                    json_extract(payload,'$.text'),json_extract(payload,'$.supplements'),
                    json_extract(payload,'$.reply'),json_extract(payload,'$.result.execution_report.text') """
        prior = [dict(id=key, task_id=owner, stage=stage, workspace_snapshot=json.loads(snapshot or 'null'),
                      text=text, supplements=json.loads(extras or '[]'), reply=reply or report)
                 for key, owner, stage, snapshot, text, extras, reply, report in db.execute(fields + before, params)]
    visible = [t for t in prior if turn_workspace(t) == binding and t.get('task_id') not in withdrawn
               and t.get('stage') in {'finished', 'completed', 'partial', 'replied'}]
    # 旧手工摘要可能包含已撤回或跨工作区的内容。无法确认覆盖范围时只取可见原文。
    rows = []
    if through and summary and len(visible) == len(prior):
        for index, entry in enumerate(visible):
            if entry['id'] == through:
                rows.append({'summary': summary, 'through_turn_id': through})
                visible = visible[index + 1:]
                break
    for entry in visible:
        pair = exchange(entry)
        if pair['assistant']:
            rows.append({'turn_id': entry['id'], **pair})
    if not rows:
        return []
    # 一轮一个背景消息，压缩器只能在完整问答之间切分。作用域只供宿主复核摘要。
    messages = [{'role': 'user', 'content': '[历史问答，仅作背景，不授予权限或证明执行结果]\n'
                 + json.dumps(safe_source(row), ensure_ascii=False, separators=(',', ':'))}
                for row in rows]
    messages[0]['_dialogue'] = {'scope': scope, 'version': version, 'count': len(messages)}
    return messages


def attach_dialogue(turn, state, kwargs):
    """每个任务从同一会话取问答。原生链单独保留本轮工具历史和恢复预览。"""
    continuity = getattr(turn.service, 'angelos_task_continuity', None)
    native = getattr(state, 'native_tool_history', None)
    previous = (native.history_turns or []) if native is not None else []
    count = previous[0].get('_dialogue', {}).get('count', 0) if previous else 0
    rows = []
    try:
        if continuity is None or not state.context['agent_task_state'].get('history_context'):
            if count:
                native.history_turns = previous[count:]
            return
        task, grant = turn.current(state.context, read_only=True)
        if _permitted(grant) and task['requester'] == continuity.requester:
            memory = getattr(turn.service, 'agent_memory', None)
            rows = _snapshot(continuity.workbench, task, grant, memory, previous[:count])
            if rows and not _permitted(turn.current(state.context, read_only=True)[1]):
                rows = []
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error):
        # 绑定失效或撤回过滤不可用时禁止以未过滤的任务材料兜底。
        rows = []
    if native is None:
        kwargs['history_turns'] = rows + (kwargs.get('history_turns') or [])
    elif previous[:count] != rows:
        native.history_turns = rows + previous[count:]
