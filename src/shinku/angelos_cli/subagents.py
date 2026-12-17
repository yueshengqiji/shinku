"""子代理开关只影响下一项直接提交；树和详情来自宿主账本，不解析模型自述。"""
from .client import CLIError, component
from .display import emit, notice, safe_text


def progress_lines(value):
    for row in ((value.get('progress') or {}).get('subagents') or []):
        budget = row.get('budget') or {}
        signature = (row['status'], row.get('worker_active'), budget.get('requests'), budget.get('tools'),
                     str(row.get('parent_review')), str(row.get('last_receipt')))
        label = safe_text(row.get('goal', '')).replace('\n', ' ')[:100]
        status = {'running':'运行中', 'queued':'排队', 'waiting_background':'等待', 'completed':'已交付',
                  'partial':'部分结果', 'failed':'失败', 'blocked':'受阻', 'canceled':'已停止',
                  'waiting_user':'缺少信息'}.get(row['status'], row['status'])
        text = f"[子代理] {row['child_id']} · {status} · {label}"
        if budget:
            text += f" · 请求 {budget.get('requests', '未知')} · 工具 {budget.get('tools', '未知')}"
        if row.get('last_receipt'):
            receipt = row['last_receipt']
            text += ' · 最近回执 `' + safe_text(str(receipt.get('name'))) + '`:' + safe_text(str(receipt.get('status')))
        if row.get('error'):
            text += ' · ' + safe_text(row['error'])
        yield row['child_id'], signature, text


def agents_command(session, cid, value, argument):
    argument = argument.strip()
    if argument in {'on', 'off'}:
        if argument == 'on' and value and (value.get('active') or value.get('question')):
            raise CLIError('subagent_mode_requires_idle', '请先结束或取消当前任务，再开启下一项任务的子代理模式。')
        session.next_subagents = argument == 'on'
        notice('下一项直接提交的任务允许使用只读子代理；接收后自动关闭。' if session.next_subagents else '下一任务子代理模式已关闭。')
        return
    if not cid or not value or not value.get('task_id'):
        notice('下一任务子代理：' + ('开启' if getattr(session, 'next_subagents', False) else '关闭') + ' · /agents on 开启')
        return
    path = f"/conversations/{component(cid)}/turns/{component(value['turn_id'])}/subagents"
    if argument.startswith('cancel '):
        child_id = argument.removeprefix('cancel ').strip()
        emit(session.client.post(path + '/cancel', {'child_id': child_id}))
        return
    if argument:
        emit(session.client.get(path, child_id=argument), as_json=True)
        return
    data = session.client.get(path)['subagents']
    notice('当前任务子代理 · 最多 2 个 · 子报告须由主代理复核')
    if not data['children']:
        notice('当前任务没有子代理。/agents on 只为下一项任务开启。')
    for row in data['children']:
        emit(row, as_json=True)
