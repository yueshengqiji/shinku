"""当前尝试的执行概况，供同一规划循环对齐本轮交付。

只读真实任务绑定与注册工具元数据，不运行命令、不扫描Git或判定业务验收。
文件版本变化与认证进程退出单列；预览、旧尝试、模型计划及历史产物不算本轮修改。
原始回执及其后续有效性仍由任务/材料库和ReplyDeliveryGate负责。
"""
from collections import Counter, deque
from collections.abc import Mapping

from shinku.agent.execution_sessions import execution_event


def task_activity(task, handlers, grant, attempt, context):
    """范围取宿主身份；摘要不是测试通过或目标完成的证明，也不携带命令/日志正文。"""
    identity = {key: task[key] for key in ('task_id', 'requester', 'session')}
    identity['attempt'] = attempt
    statuses, classes = Counter(), Counter()
    changes, commands = [], []
    track_resume = (task.get('resume_report_origin') or {}).get('attempt') == attempt - 1
    receipt_ids = deque(maxlen=4)
    count = 0
    for call in task.get('tool_calls', []):
        binding = call.get('execution_binding')
        handler = handlers.get(call.get('name'))
        if (not isinstance(binding, Mapping) or any(binding.get(k) != v for k, v in identity.items())
                or handler is None or getattr(handler, 'agent_execution_evidence', True) is False
                or call['name'] not in grant.allowed_tools or not grant.policy.accepts(call['name'])):
            continue
        count += 1
        statuses[str(call.get('status', 'unknown'))] += 1
        if (track_resume and call.get('status') == 'ok'
                and call.get('executed') is True and call.get('id')):
            receipt_ids.append(call['id'])
        permission = getattr(handler, 'agent_permission_class', 'unknown')
        classes[permission if permission in ('read', 'change', 'write') else 'other'] += 1
        receipt = (call.get('data') or {}).get('state_updates') or {}
        if not isinstance(receipt, Mapping):
            continue
        # 只记注册写工具实际返回的前后版本差异；已有文件或preview diff不能充作已修改。
        effects = getattr(handler, 'agent_completion_effects', ()) or ()
        if (call.get('status') == 'ok' and call.get('executed') is not False
                and 'write' in effects and receipt.get('changed') is True):
            old, new = receipt.get('previous_sha256'), receipt.get('sha256')
            if (isinstance(old, str) and isinstance(new, str) and old != new
                    and len(old) == len(new) == 64 and isinstance(receipt.get('path'), str)):
                changes.append({'invocation_id': call.get('id'), 'path': receipt['path'],
                    'previous_sha256': old, 'sha256': new, 'current_validity': 'not_rechecked'})
        event = execution_event(handler, receipt, context)
        session = receipt.get('execution_session')
        if event is not None and isinstance(session, Mapping):
            commands.append({'invocation_id': call.get('id'), 'status': session.get('status'),
                'returncode': session.get('returncode'), 'receipt_authenticated': True})
    if not count:
        return None
    return {'scope': 'current_execution_attempt', 'attempt': attempt,
        'execution_receipt_count': count, 'counts_are_task_budget': False, 'statuses': dict(statuses), 'permission_classes': dict(classes),
        **({'recent_successful_receipt_ids': list(receipt_ids)} if track_resume else {}),
        'reported_file_version_changes': changes[-16:], 'omitted_file_changes': max(0, len(changes) - 16),
        'process_receipts': commands[-8:], 'omitted_process_receipts': max(0, len(commands) - 8),
        'untracked_changes': 'not_observed', 'test_results': 'not_inferred_from_exit_code',
        'goal_completion': 'not_assessed', 'grants_permissions': False}


def activity_navigation(activity):
    """模型导航只随结果类型、文件版本或进程状态变化；逐次用量仍取原预算账本。

    普通读取次数增长不应每轮替换旧导航、破坏原生请求缓存前缀。
    详细计数留在只读概况中，不在历史里再造一份持续变化的用量账本。
    """
    counters = {'execution_receipt_count', 'counts_are_task_budget', 'statuses',
                'permission_classes', 'recent_successful_receipt_ids'}
    return {**{k: v for k, v in activity.items() if k not in counters},
        'statuses_observed': sorted(activity['statuses']),
        'permission_classes_observed': sorted(activity['permission_classes'])}


def read_coverage_navigation(task, context, *, include_references):
    """从本任务入账回执派生少量文件版本与行段，不读取磁盘或重复提供正文。"""
    from shinku.angelos.tool_batches import workspace_read_target
    identity = {key: task[key] for key in ('task_id', 'requester', 'session')}
    package = task.get('material_package') or {}
    retained = {row['reference']: row for group in ('items', 'archived_tool_refs')
                for row in package.get(group, ())} if include_references else {}
    versions, files = {}, {}
    for call in reversed(task.get('tool_calls', ())):
        binding = call.get('execution_binding') or {}
        if (call.get('status') != 'ok' or call.get('executed') is not True
                or any(binding.get(key) != value for key, value in identity.items())):
            continue
        name = call.get('name')
        if name not in {'workspace_read_lines', 'workspace_apply_patch'}:
            continue
        data = (call.get('data') or {}).get('state_updates') or {}
        if data.get('reused_read') is True:
            continue
        path, version = data.get('path'), data.get('sha256')
        if (not isinstance(path, str) or len(path) > 360 or not isinstance(version, str) or len(version) != 64
                or workspace_read_target({'path': path}, context) is None):
            continue
        if versions.setdefault(path, version) != version or name != 'workspace_read_lines':
            continue
        start, end = data.get('start_line'), data.get('end_line')
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            continue
        if path not in files:
            if len(files) == 6:
                continue
            files[path] = {'path': path, 'sha256': version, 'ranges': [], 'source_pages': []}
        entry = files[path]
        if len(entry['ranges']) == 16:
            continue
        entry['ranges'].append((start, end))
        locator = call.get('material_reference') or {}
        reference = locator.get('reference')
        row = retained.get(reference)
        if (row and locator.get('complete') is True and len(entry['source_pages']) < 4
                and all(row.get(key) == locator.get(key) for key in ('content_sha256', 'version'))):
            entry['source_pages'].append({'lines': [start, end], 'reference': reference,
                                          'content_chars': locator.get('content_chars')})
    for entry in files.values():
        merged = []
        for start, end in sorted(entry['ranges']):
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        entry['ranges'] = merged
    if not files:
        return {}
    return {'files': list(files.values()), 'text_in_index': False, 'version_status': 'at_read_time',
            'guidance': '复用已读范围继续当前步骤。上下文缺原文时用现有材料引用补回；文件改写后核对新版本。'}
