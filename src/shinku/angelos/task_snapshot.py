"""Angelos 轮次诊断的只读投影。工具回执、进度账本和模型计划各自保留来源。"""
from shinku.agent_runtime.information import safe_text


def receipt(call):
    updates = (call.get('data') or {}).get('state_updates') or {}
    result = {key: call.get(key) for key in ('id', 'name', 'status')}
    result['executed'] = updates.get('executed', call.get('executed'))
    if call.get('name') == 'workspace_read_lines':
        path = updates.get('path') or (call.get('arguments') or {}).get('path')
        result.update(path=safe_text(path) if isinstance(path, str) else None,
                      start_line=updates.get('start_line'), end_line=updates.get('end_line'),
                      reused_read=updates.get('reused_read'))
    elif call.get('name') == 'private_shell' and result['status'] == 'error' and result['executed'] is True:
        # path 是 CLI 和网页已有的路径栏；命令记录的是进程实际目录，不从调用参数猜测。
        process = updates.get('execution_session') or {}
        if isinstance(process.get('cwd'), str) and process['cwd']:
            result['path'] = safe_text(process['cwd'])
        if type(process.get('returncode')) is int:
            result['returncode'] = process['returncode']
    return result


def _checkpoint(task, progress):
    """只展示该任务实际使用的阈值，旧任务缺少记录时不推测。"""
    limit = progress.get('task_checkpoint_limit')
    if not limit:
        return None
    from .task_checkpoint import checkpoint_counts, extension_updates
    counts = checkpoint_counts(task, task.get('budget', {}).get('tools', 0))
    notices = extension_updates(task)
    notices.extend(row for row in progress.get('investigation_updates', ()) if row.get('extension'))
    latest = max(notices, key=lambda row: row['created'], default=None)
    return {**counts, 'limit': limit, 'reached': counts['used'] >= limit,
            'extensions': len(notices), 'latest_reason': latest['text'] if latest else None}


def task_snapshot(task, view, turn, calls, plan):
    question = turn.get('question') or {}
    progress = task.get('progress') or {}
    event = progress.get('last_event') or {}
    patch_count = 0
    for call in calls:
        if call.get('name') == 'workspace_apply_patch' and call.get('status') == 'ok':
            updates = (call.get('data') or {}).get('state_updates') or {}
            if updates.get('changed') is True and updates.get('executed', call.get('executed')) is not False:
                patch_count += 1
    return {
        'turn_id': turn.get('id'), 'task_id': task['task_id'], 'attempt': task['execution_attempt'],
        'revision': task['revision'], 'updated_at': task.get('updated'),
        'request': safe_text(turn.get('text') or ''), 'workbench_stage': turn.get('stage'),
        'ledger_status': task.get('status'), 'stop_reason': task.get('stop_reason'),
        'view_status': view.get('status'), 'worker_active': view.get('worker_active'),
        'awaiting_answer': bool(question and not question.get('answer_received')) if 'question' in turn else None,
        'model_plan': plan or None,
        'work_item': task.get('work_item'),
        'work_item_projection': progress.get('work_item_projection')
            if (progress.get('work_item_projection') or {}).get('attempt') == task['execution_attempt'] else None,
        'reused_materials': [{k: r[k] for k in ('source_task_id', 'reference', 'source_call_id') if k in r}
                             for r in (task.get('material_information') or {}).get('read_receipts', ())
                             if r.get('historical_only')],
        'receipt_projection': progress.get('receipt_projection')
            if (progress.get('receipt_projection') or {}).get('attempt') == task['execution_attempt'] else None,
        'last_receipt': receipt(calls[-1]) if calls else None,
        'checkpoint': _checkpoint(task, progress),
        'patch_receipts': patch_count,
        'progress_ledger': {'stalled': progress.get('stalled'),
                            'last_event': {k: event.get(k) for k in ('tool', 'status', 'new_evidence', 'progress')}
                            if event else None},
    }
