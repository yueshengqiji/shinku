"""从已有任务账本派生可见进度，不调用模型、不写任务状态、不参与完成判定。

阅读顺序：read_progress 校验宿主会话与任务版本，project 组织当前阶段和回执。
等待时长只是活动提示；模型计划单独标记，不能替代真实工具或验收证据。
"""
from inspect import signature
from pathlib import PurePosixPath
import re
import sqlite3
import time

from shinku.tools.execution import shell_session_scope_denied
from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.information import safe_text
from shinku.agent.work_state import input_binding
from .task_commands import is_progress_query
from .task_snapshot import receipt, task_snapshot
from .task_overview import project_overview

ACTIVE = {'queued', 'running', 'planning', 'yielded', 'waiting_background'}
TOOL_LABELS = {
    'workspace_info': '定位当前工作区', 'workspace_search': '搜索项目文件',
    'workspace_read_lines': '读取代码', 'workspace_preview_patch': '检查修改差异',
    'workspace_apply_patch': '应用文件修改', 'browser_observe': '查看网页',
    'private_file_read': '读取文件', 'private_file_write': '写入文件',
    'private_file_edit': '修改文件', 'private_shell': '执行命令',
    'private_shell_execute': '执行命令', 'private_browser_open': '读取网页',
    'private_web_search': '检索资料', 'private_download': '下载文件',
    'declare_task_contract': '确认任务目标', 'read_self_state': '查看当前能力',
    'update_work_plan': '更新工作计划', 'read_work_context': '读取工作记录',
    'task_material_read': '读取已保留资料', 'read_task_records': '读取任务记录',
    'request_task_extension': '登记续跑理由', 'discover_tools': '展开工具组',
}


SCOPE_TOOLS = {'workspace_read_lines', 'workspace_search', 'workspace_preview_patch', 'workspace_apply_patch'}


def clean(value, limit=180):
    return safe_text(str(value or ''))[:limit]


def scope_text(value, limit):
    """终端只显示可打印的单行理由与目标；原输入随工具账本保留。"""
    return ''.join(ch if ch.isprintable() else ' ' for ch in clean(value, limit))


def tool_label(call):
    name = str(call.get('name') or '')
    label = TOOL_LABELS.get(name, '调用工具 ' + (name if re.fullmatch(r'[\w.-]{1,80}', name) else '未知工具'))
    if name == 'private_shell':
        label = {'start': '运行命令', 'poll': '查看命令进展', 'write': '向运行中命令输入',
                 'stop': '停止命令'}.get(call.get('arguments', {}).get('action'), label)
    # 参数可能包含命令、凭据或大段正文；这里只摘取路径末段，不输出完整参数。
    path = call.get('arguments', {}).get('path')
    if isinstance(path, str):
        label += ' · ' + clean(PurePosixPath(path.replace('\\', '/')).name, 80)
    return label


def progress_reply(workbench, cid, conversation):
    """状态追问选择本会话的执行轮次，复用精确轮次的宿主观察。"""
    turns = [t for t in reversed(conversation['turns']) if
             (t.get('task_id') or t['stage'] in {'preparing', 'submitting'}) and not is_progress_query(t['text'])]
    turn = next((t for t in turns if t['stage'] in {'preparing', 'submitting', 'executing'}),
                turns[0] if turns else None)
    if turn is None:
        return None, '当前会话还没有可查询的任务。'
    from .workbench_presentation import current_turn

    turn = current_turn(workbench, cid, turn)
    reader = getattr(workbench.host, 'read_progress', None)
    progress = reader(cid, turn) if callable(reader) else None
    if not progress or not progress.get('available'):
        return turn['id'], f"轮次 `{turn['id']}` 的执行状态暂时无法核对。"
    overview = progress.get('overview') or {}
    lines = [f"轮次 `{turn['id']}` · {progress['text']}"]
    if progress.get('events'):
        lines.append('最近回执：' + progress['events'][-1]['text'])
    files = [item['name'] for item in overview.get('files', []) if item['state'] == 'receipt_valid']
    if files:
        lines.append('已有产物回执：' + '、'.join(files[:5]))
    elif turn.get('task_id'):
        lines.append('当前尝试暂无已核验的文件产物。')
    if overview.get('reason'):
        lines.append('原因：' + overview['reason'])
    return turn['id'], '\n\n'.join(lines)


def _shell_scope_error(call, original):
    """仅核对 Shell 自身的归属错误；旧工具只在错误信封中返回机器码。"""
    if 'shell_session_scope_denied' in call:
        return call['shell_session_scope_denied'] is True
    updates = call.get('data', {}).get('state_updates', {})
    if shell_session_scope_denied(updates, None):
        return True
    if original is None or updates.get('execution_session') or not call.get('material_reference'):
        return False
    result = original(call) or {}
    return (result.get('execution_status') == 'error'
            and shell_session_scope_denied(result.get('state_updates') or {}, result.get('feedback')))


def project(task, view, *, activity=None, pending=(), now=None, turn=None, work_state=None, original=None):
    now = time.time() if now is None else now
    attempt = task['execution_attempt']
    session = task['session']
    calls = [c for c in task.get('tool_calls', []) if
        c.get('execution_binding', {}).get('attempt') == attempt
        and c.get('execution_binding', {}).get('task_id') == task['task_id']
        and c.get('execution_binding', {}).get('session') == session
        and c.get('execution_binding', {}).get('requester', task.get('requester')) == task.get('requester')]
    events = []
    for index, call in enumerate(calls[-24:]):
        state = call.get('status', 'unknown')
        updates = call.get('data', {}).get('state_updates', {})
        executed = updates.get('executed', call.get('executed'))
        if executed is False:
            state = 'blocked'
        outcome = {'ok': '已取得回执', 'error': '执行报错', 'blocked': '未执行'}.get(state, '结果待核实')
        process = updates.get('execution_session') or {}
        # 进程仍在运行时不能只写“已取得回执”，更不能把退出码等同于整项成功。
        if state == 'ok' and executed is not False:
            if process.get('status') == 'running':
                outcome = '命令仍在运行，等待后续结果'
            elif process.get('status') == 'completed' and type(process.get('returncode')) is int:
                outcome = '命令已退出，退出码 ' + str(process['returncode'])
        elif state == 'error' and call.get('name') == 'private_shell':
            if call.get('arguments', {}).get('action') == 'poll' and _shell_scope_error(call, original):
                outcome = '命令会话不属于本次任务（shell_session_not_in_task）'
            failed = receipt(call)
            if 'returncode' in failed:
                outcome += '，退出码 ' + str(failed['returncode'])
            if 'path' in failed:
                outcome += ' · 工作目录 ' + failed['path']
        if call.get('name') == 'workspace_search':
            # 旧回执可能只存观察签名，留用原通用文案；当前覆盖状态由工具提供。
            if state == 'ok':
                search_status = updates.get('search_status')
                if search_status == 'partial':
                    outcome = '快速定位未扫完'
                elif search_status == 'completed_with_skips':
                    outcome = '搜索结束，部分条目未读'
                elif search_status == 'complete' and updates.get('total_matches') == 0:
                    outcome = '当前范围无命中'
            elif state == 'error':
                outcome = {
                    'search_path_not_found': '搜索起点不存在',
                    'search_path_unsupported': '搜索起点类型不受支持',
                    'search_path_excluded': '搜索起点已排除',
                    'workspace_not_authorized': '搜索授权已失效',
                }.get(updates.get('error_code'), outcome)
        event = {'id': f"{attempt}:{call.get('id', index)}", 'state': state,
                 'text': tool_label(call) + '：' + outcome, 'source': 'executor'}
        if call.get('name') == 'discover_tools':
            event['kind'] = 'tool_discovery'
            event['text'] = '展开工具组 · ' + scope_text(call.get('arguments', {}).get('group', ''), 48) + '：' + outcome
        audit = updates.get('scope_audit')
        if isinstance(audit, dict) and call.get('name') in SCOPE_TOOLS:
            code = updates.get('error_code')
            if code and state in {'blocked', 'error'}:
                outcome += f' ({scope_text(code, 100)})'
            event['kind'] = 'scope_access'
            event['text'] = (f"{TOOL_LABELS[call['name']]} · {scope_text(audit.get('target'), 500)} · "
                             f"{scope_text(audit.get('reason'), 320) or '缺少跨区理由'} · {outcome}")
        events.append(event)
    scope_request = None
    status = view['status']
    running = status in ACTIVE and view.get('worker_active') is True
    phase, text, since = status, '', None
    if view.get('cancel_requested') and view.get('worker_active'):
        phase, text = 'canceling', '已请求停止，正在等待当前操作退出。'
    elif status == 'waiting_background' and task.get('progress', {}).get('subagent_wait'):
        phase, text = 'subagents_wait', '等待只读子代理结果，父任务已让出工作线程 · 可取消。'
    elif status == 'waiting_background' and (parked := task.get('progress', {}).get('model_wait')):
        reason = '等待网络恢复' if parked['kind'] == 'network' else '等待下次模型请求'
        phase, since = 'model_recovery', parked['since']
        text = f"{reason} · {parked['model']} · 已用 {parked['used']}/{parked['maximum']} 次请求"
        if parked.get('failures'):
            text += ' · 上次原因 ' + parked['failures'][-1]['reason']
        if parked['kind'] == 'backoff':
            from math import ceil
            text += f" · 本次退避 {ceil(parked['due'] - since)} 秒"
        text += ' · 可取消。'
    elif not running:
        text = {
            'completed': '本轮结果已交付。', 'failed': '本轮执行失败，请查看具体错误。',
            'canceled': '本轮已停止，已发生的改动保留。',
            'blocked': '本轮遇到阻碍，等待处理。', 'waiting_user': '需要你的补充或决定。',
            'partial': '已交付部分结果，仍有未完成项。', 'unverified': '已有结果，尚未通过验收。',
            'queued': '任务已排队，等待工作线程。',
        }.get(status, '暂时无法核对最新执行状态。')
    else:
        approvals = [p for p in pending if p.get('taskId') == task['task_id']
            and p.get('conversationId') == session[8:] and p.get('attempt') == attempt]
        if approvals:
            phase, text, since = 'approval', '正在等待你批准工具执行，尚未执行该操作。', approvals[0]['created']
        elif task.get('inflight'):
            call = task['inflight'][0]
            phase, text, since = 'tool', '正在' + tool_label(call) + '。', task['updated']
            # 起步账本先于文件 I/O 提交。还没有回执时只显示请求意图。
            args = call.get('arguments') or {}
            if call.get('name') in SCOPE_TOOLS and args.get('scope_reason'):
                scope_request = {'id': call['id'], 'target': scope_text(args.get('path'), 500),
                                 'reason': scope_text(args['scope_reason'], 320)}
                text = f"已登记跨区请求 · {scope_request['target']} · {scope_request['reason']} · 等待工具回执。"
        elif activity and activity.get('recovery'):
            recovery = activity['recovery']
            retry_attempt = recovery.get('next_attempt', recovery.get('attempt'))
            reason = '模型返回空内容' if recovery.get('reason') == 'output_empty' else '模型请求暂时失败'
            text = (f"{reason}，正在恢复，第 {retry_attempt}/{recovery['maximum']} 次请求。"
                    if recovery['status'] == 'waiting' else
                    f"正在重试模型请求，第 {retry_attempt}/{recovery['maximum']} 次；已完成步骤保留。")
            if recovery.get('model'):
                text += ' 模型 ' + recovery['model']
            phase, since = 'model_recovery', activity['started']
        elif activity:
            phase, text, since = 'model', '正在等待模型返回，收到结果后继续处理。', activity['started']
        elif view.get('execution', {}).get('finalization_pending'):
            phase, text = 'finalizing', '正在封存本轮结果和执行回执。'
        else:
            phase, text, since = 'working', '任务仍在运行，正在等待下一条执行记录。', task['updated']
    failures = task.get('progress', {}).get('model_failures')
    if failures and status in {'failed', 'partial', 'blocked'}:
        text += ' 请求记录：' + '，'.join(f"{row['attempt']}. {row['model']} {row['reason']}" for row in failures)
    wait_seconds = max(0, int(now - since)) if since is not None else 0
    # 每20秒只更新同一条等待提示，既不刷屏，也不把心跳算成工作进展。
    wait_bucket = wait_seconds // 20 * 20
    if wait_bucket:
        text += f' 已等待 {wait_bucket} 秒。'
    plan = work_state if work_state is not None else task.get('work_state') or {}
    current_plan = {}
    if plan.get('attempt') == attempt and plan.get('binding') == input_binding(task):
        proposal = plan.get('plan', {})
        step = next((s for s in proposal.get('steps', []) if s.get('id') == proposal.get('current_step')), {})
        current_plan = {'current_step': proposal.get('current_step'), 'current': clean(step.get('goal')), 'next': clean(proposal.get('next_action')),
            'blocker': clean(proposal.get('blocker')), 'source': 'model_plan', 'verified': False}
    return {'available': True, 'taskId': task['task_id'], 'attempt': attempt, 'version': task['revision'], 'phase': phase,
        **({'scope_request': scope_request} if scope_request else {}),
        'active': running or phase == 'model_recovery', 'text': text, 'waitSeconds': wait_bucket, 'events': events,
        'totalEvents': len(calls), 'plan': current_plan, 'overview': project_overview(task, view, calls),
        'snapshot': task_snapshot(task, view, turn or {}, calls, current_plan),
        'source': 'host_execution_state',
        'is_fact_evidence': False}


def read_progress(host, cid, turn):
    """仅宿主绑定的当前会话可读；跨版本快照拒绝展示，旧尝试不能冒充当前执行。"""
    task_id = turn.get('task_id')
    usage_view = getattr(host, 'usage_view', None)
    bindings = [f"prepare:{cid}:{turn['id']}"] if turn.get('id') else []
    if not task_id:
        preparing = turn.get('stage') in {'preparing', 'submitting'}
        alerts = usage_view.cache_miss_updates(bindings) if usage_view else []
        if preparing or alerts:
            return {'available': True, 'phase': 'preparing' if preparing else turn.get('stage'), 'active': preparing,
                'text': '正在接收要求并准备本轮执行。' if preparing else '',
                'events': [], 'totalEvents': 0, 'updates': {'rows': alerts, 'omitted': 0}}
        return None
    try:
        scope = AgentScope(host.requester, 'angelos:' + cid)
        with host.service._lock:
            task = host.service._get(scope, task_id)
            host.service._grant(scope, task, 'inspect')
            view = host.port(cid).status(task_id)
            fresh = host.service._get(scope, task_id)
            if (not view.get('available') or view.get('version') != task['revision']
                    or (fresh['revision'], fresh['execution_attempt']) != (task['revision'], task['execution_attempt'])):
                raise ValueError('progress_snapshot_changed')
            binding = turn.get('task_binding') or {}
            if any(key in binding and binding[key] != expected for key, expected in (
                    ('task_id', task_id), ('attempt', task['execution_attempt']), ('revision', task['revision']))):
                raise ValueError('progress_snapshot_changed')
            plan = task.get('work_state') or {}
            if 'revision' in plan and 'plan' not in plan:
                pointer = plan
                try:
                    plan = host.service.task_store.get_work_state(task_id, requester=scope.requester,
                        session=scope.session, revision=pointer['revision']) or {}
                except (ValueError, sqlite3.Error):
                    plan = {}
                if plan.get('sha256') != pointer.get('sha256'):
                    plan = {}
            controls = getattr(host, 'permissions', None)
            pending = controls.snapshot()['pending'] if controls else []
            from .execution_log import original_receipt
            result = project(task, view, activity=host.reasoning_view.activity(task_id), pending=pending,
                             turn=turn, work_state=plan, original=lambda call: original_receipt(host, task, call))
            family = getattr(host, 'subagents', None)
            if family is not None and turn.get('subagents_enabled'):
                children = family.snapshot(scope, task_id)['children']
                result['subagents'] = [{k: row[k] for k in ('child_id', 'goal', 'status', 'worker_active',
                    'budget', 'error', 'parent_review', 'updated', 'last_receipt')} for row in children]
            try:
                from .commentary import read_updates
                # 支持尚未接收 task 的旧正文读取器；先检查签名，执行异常时不重复读取。
                extra = {'task': task} if 'task' in signature(read_updates).parameters else {}
                result['updates'] = read_updates(host, task_id, **extra)
            except Exception:
                # 过程正文为补充展示，失败不能抹去本轮已核验的工具回执或运行状态。
                result['updates'] = {'rows': [], 'omitted': 0, 'reason': 'commentary_unavailable'}
            # 与助手过程正文走同一可见通道，CLI 与网页无需改协议。理由来自已落盘的宿主回执。
            from .task_checkpoint import extension_updates
            from .task_closeout import notices
            reasons = [*extension_updates(task), *notices(task),
                       *task.get('progress', {}).get('investigation_updates', [])]
            if usage_view:
                reasons.extend(usage_view.cache_miss_updates([*bindings, task_id]))
            usage = turn.get('context_usage') or {}
            if usage.get('request_status') == 'summary_transport_deferred':
                reasons.append({'id': 'summary-transport:' + str(usage.get('transport_deferral_id') or task_id),
                    'text': '上下文摘要请求遇到传输故障。当前输入仍在预算内，已沿用上一份摘要继续。',
                    'source': 'host_context', 'created': task.get('updated', 0)})
            if reasons:
                updates = result['updates']
                rows = [*updates.get('rows', []), *reasons]
                updates['rows'] = sorted(rows, key=lambda row: row.get('created') or 0)
            return result
    except Exception:
        # 展示故障不改变任务，不触发恢复、工具调用或额外模型重试。
        return {'available': False, 'phase': 'unavailable', 'active': False,
            'text': '暂时无法核对最新进度；下次刷新会重新读取。', 'events': [], 'totalEvents': 0}
