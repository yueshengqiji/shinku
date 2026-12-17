"""从当前尝试的执行账本定位代码；列表不展开原件，只为选中的步骤取回文字。"""
from pathlib import Path
import re

from .code_locations import current_location
from .execution_log import _bound_calls, _redactor, _scrub, _secret_shapes, _task_for, original_receipt

KINDS = {'workspace_read_lines': 'read', 'workspace_preview_patch': 'preview', 'workspace_apply_patch': 'patch'}


def _updates(call):
    return (call.get('data') or {}).get('state_updates') or {}


def code_receipts(host, cid, turn, *, step=None, attempt=None, open_current=None):
    scope, task = _task_for(host, cid, turn)
    current = task['execution_attempt'] if task else None
    if attempt is not None and attempt != current:
        raise ValueError('code_attempt_changed')
    calls = _bound_calls(scope, task) if task else []
    rows = []
    selected = None
    previews = {}
    for number, call in enumerate(calls, 1):
        kind = KINDS.get(call.get('name'))
        args = call.get('arguments') or {}
        data = _updates(call)
        path = data.get('path') or args.get('path')
        if (not kind or not isinstance(path, str) or not path or call.get('status') != 'ok'
                or data.get('executed', call.get('executed')) is False):
            continue
        row = {'step': number, 'id': call['id'], 'kind': kind, 'path': path}
        rows.append(row)
        source = call
        if kind == 'preview' and data.get('preview_id'):
            previews[(path, data['preview_id'], data.get('sha256'))] = call
        elif kind == 'patch':
            # apply 本身只保留写后版本；只接受本尝试同路径、同凭据、同原版本的预览。
            source = previews.get((path, args.get('preview_id'), args.get('expected_sha256')))
        if number == step:
            selected = row, source, data.get('sha256')
            break
    if step is None:
        return {'attempt': current, 'rows': rows}
    if selected is None:
        raise ValueError('code_step_unavailable')
    row, source, version = selected
    saved = original_receipt(host, task, source) if source else None
    data = {**(_updates(source) if source else {}), **((saved or {}).get('state_updates') or {})}
    field = 'text' if row['kind'] == 'read' else 'diff'
    text = data.get(field)
    if isinstance(text, str):
        text = _secret_shapes(_scrub(text, _redactor(host)))
    else:
        text = None
    source_args = (source or {}).get('arguments') or {}
    start = data.get('start_line') or source_args.get('start_line', 1)
    if field == 'diff' and text:
        hunk = re.search(r'^@@ -\d+(?:,\d+)? \+(\d+)', text, re.M)
        start = max(1, int(hunk[1])) if hunk else 1
    detail = {**row, 'attempt': current, 'text': text, 'line': start,
            'end_line': data.get('end_line'), 'version': version,
            'partial': text is None or not saved or (source.get('material_reference') or {}).get('complete') is False
                       or (field == 'read' and isinstance(data.get('end_line'), int)
                           and len(text.splitlines()) != data['end_line'] - start + 1)}
    if open_current is not None:
        file = open_current(detail)
        if file is not None:
            detail['file'] = file
            detail['location'] = current_location(detail, source_args, data, file)
    return detail


def code_target(workbench, cid, turn, detail, *, edit):
    """实时工作区和轮次快照必须仍指向同一个根；文件开放与保存再走工作台原有权限。"""
    snapshot = turn.get('workspace_snapshot') or {}
    with workbench.store.reading() as db:
        meta = workbench.store.conversation_meta(cid, db=db)
        workspace = workbench.store.get(db, 'workspace', meta['workspaceId'])
    if (not snapshot.get('path') or snapshot.get('id') != workspace['id']
            or snapshot['path'] != workspace['path'] or (edit and snapshot.get('access') == 'read_only')):
        raise ValueError('code_workspace_not_editable' if edit else 'code_workspace_unavailable')
    path = Path(detail['path'])
    if path.is_absolute():
        if not path.is_relative_to(snapshot['path']):
            raise ValueError('file_path_outside_workspace')
        path = path.relative_to(snapshot['path'])
    return workspace['id'], str(path)
