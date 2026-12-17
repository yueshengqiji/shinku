"""任务工作卡：只读拼接当前尝试的目标、验收和产物记录。

调用方先核对任务作用域和版本；本模块不读磁盘、不调用模型、不修改账本。
旧结构化任务展示契约核验；普通会话区分答复交付与逐工具回执。文件只展示
执行器关联，不冒充 Git 改动归因或当前磁盘状态。旧尝试的成功、正文和产物
不能混进恢复中的新尝试。
"""
from pathlib import PurePosixPath

from shinku.agent_runtime.information import safe_text
from .task_presentation import project_task_presentation


def _text(value, limit=180):
    return safe_text(value)[:limit] if isinstance(value, str) else ''


def project_overview(task, view, calls):
    """接收已经过滤绑定的工具回执，生成展示数据，不授予新的执行/完成权限。"""
    presentation = project_task_presentation(view, expected={
        'task_id': task['task_id'], 'attempt': task['execution_attempt'], 'revision': task['revision'],
        'scope': {'requester': task['requester'], 'session': task['session']}})
    if not presentation['available']:
        # 不一致快照不得拼接当前文件与旧验收；旧前端仍可显示“尚未通过”。
        return {'source': 'host_task_records', 'is_authority': False, 'attempt': task['execution_attempt'],
            'status': 'unknown', 'verification': 'not_verified', 'answerEvidence': '',
            'goalVerification': 'unknown',
            'report': 'not_recorded', 'checks': [], 'omittedChecks': 0, 'files': [], 'omittedFiles': 0,
            'receiptCount': 0, 'receiptChecks': [], 'reason': presentation['reason'],
            'cancelRequested': False, 'workerActive': False, 'presentation': presentation}
    verification = presentation['verification']
    current = verification.get('current_attempt') is True
    policy = verification['policy']
    status = presentation['status']
    verdict = verification['status']
    if verdict == 'reply_only' and (policy == 'conversation_reply' or not calls):
        return None  # 日常回复不展示空的任务验收卡。
    # 目标验收来自展示协议；分析交付、回执重验和模型自报都不能升级此状态。
    goal_verification = {
        'verified': 'verified', 'partial': 'partial', 'pending': 'pending', 'unknown': 'unknown',
    }.get(verdict, 'not_verified')
    # 旧工作卡字段只是 v1 协议的兼容名称，不能在这里再解释一套完成规则。
    verdict = {'reply_only': 'reply_delivered', 'unknown': 'not_verified'}.get(verdict, verdict)
    requirements = [] if policy == 'agent_reply_delivery' else (task.get('contract') or {}).get('requirements', [])
    satisfied = set(verification.get('satisfied', [])) if current else set()
    missing = set(verification.get('missing', [])) if current else set()
    checks = [{'id': _text(row.get('id'), 80), 'description': _text(row.get('description')),
               'state': 'satisfied' if row.get('id') in satisfied else
                        'missing' if row.get('id') in missing else 'pending'}
              for row in requirements[:24]]
    files, file_count = [], 0
    for call in calls:
        updates = call.get('data', {}).get('state_updates', {})
        # 拒绝执行/报错中的路径不被包装成成功产物；不从工具参数猜文件改动。
        if call.get('status') != 'ok' or updates.get('executed', call.get('executed')) is False:
            continue
        for artifact in updates.get('artifact_receipts', []):
            if not isinstance(artifact, dict) or not isinstance(artifact.get('path'), str):
                continue
            file_count += 1
            if len(files) < 12:
                files.append({'name': _text(PurePosixPath(artifact['path'].replace('\\', '/')).name),
                    'state': 'receipt_valid' if artifact.get('result_valid') is True else 'unconfirmed'})
    result = task.get('execution_result') or {}
    bound = (result.get('task_id') == task['task_id'] and
             result.get('attempt') == task['execution_attempt'] and
             result.get('scope') == {'requester': task['requester'], 'session': task['session']})
    body = (result.get('execution_report') or {}).get('text') if bound else None
    # 正文存在只是已归档，不代表用户看到、外部发送成功或事实已核验。
    report = 'available' if isinstance(body, str) and body.strip() else 'not_recorded'
    # 逐工具核验也必须能和本次尝试的账本调用对上。保留未核验调用的总数，
    # 但不展示旧尝试或没有匹配调用的核验结果。
    call_keys = {(row.get('id'), row.get('name')) for row in calls if row.get('id')}
    receipt_checks = []
    if current and policy == 'agent_reply_delivery' and status not in {'unknown', 'conflict'}:
        for row in (task.get('completion') or {}).get('evidence', []):
            if not isinstance(row, dict):
                continue
            key = (row.get('invocation_id'), row.get('tool'))
            if key not in call_keys:
                continue
            call_keys.remove(key)
            receipt_checks.append(dict(row))
    return {'source': 'host_task_records', 'is_authority': False,
        'attempt': task['execution_attempt'], 'status': status, 'verification': verdict,
        'goalVerification': goal_verification,
        'answerEvidence': verification['answer_evidence'], 'report': report,
        'checks': checks, 'omittedChecks': max(0, len(requirements)-len(checks)),
        'files': files, 'omittedFiles': file_count-len(files),
        'receiptCount': len(calls), 'reason': _text(view.get('reason'), 120),
        'receiptChecks': receipt_checks,
        'cancelRequested': view.get('cancel_requested') is True,
        'workerActive': view.get('worker_active') is True, 'presentation': presentation}
