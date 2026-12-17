"""从已归档的公开助手正文或核心执行动作中提取进展；不读取推理、不生成总结、不签发执行事实。

设计原因与关键边界：
1. 优先展示公开正文：若模型输出带有针对用户的面向性伴随文字，优先保留并展示；
2. 哑巴模型兜底（如 Gemini 纯 tool_calls 模式）：当正文为空时，从工具账本中精准提取
   “主要实质动作”（文件修改、命令运行）与“必须看的报错提示”（执行报错、非零退出码）；
3. 严格防止刷屏：普通的日常代码读取与检索（如 workspace_read_lines、workspace_search）
   成功时不沉淀为持久历史条目，避免数十步长任务满屏琐碎只读日志；
4. 报错强制醒目：执行报错、非零退出码等关键阻碍第一时间捕获并标明，绝不漏看。
"""
from pathlib import PurePosixPath
import json
from shinku.agent_runtime.information import safe_text

_PRIMARY_TOOLS = {
    'workspace_apply_patch', 'workspace_write_file', 'private_file_write',
    'private_file_edit', 'private_shell', 'command_run',
}


def _clean_cmd(cmd: str, limit: int = 70) -> str:
    s = safe_text(str(cmd or '')).strip()
    return s[:limit] + '...' if len(s) > limit else s


def _extract_tool_milestones(calls, redact=None):
    """从工具调用序列中精炼出主要实质动作与必须看的报错提示，杜绝只读刷屏。"""
    rows = []
    for index, call in enumerate(calls):
        name = str(call.get('name') or '')
        status = call.get('status', 'unknown')
        args = call.get('arguments', {}) if isinstance(call.get('arguments'), dict) else {}
        data = call.get('data', {}) if isinstance(call.get('data'), dict) else {}
        updates = data.get('state_updates', {}) if isinstance(data.get('state_updates'), dict) else {}
        session = updates.get('execution_session') or {}
        returncode = session.get('returncode') if isinstance(session, dict) else None
        executed = updates.get('executed', call.get('executed'))

        is_error = status == 'error' or (executed is False and status == 'blocked') or (
            isinstance(returncode, int) and returncode != 0
        )

        entry_text = ''
        is_milestone = False

        if is_error:
            # 1. 必须看的报错提示：醒目突出展示（无 emoji 极客风格）
            if name in {'private_shell', 'command_run'}:
                cmd = _clean_cmd(args.get('command'))
                code_str = str(returncode) if returncode is not None else '异常'
                entry_text = f"[error] 命令未通过（退出码 {code_str}）：{cmd}"
            else:
                entry_text = f"[error] 工具 {name} 执行失败"
            is_milestone = True
        elif name in _PRIMARY_TOOLS:
            # 2. 主要实质动作：写入、修改、命令运行
            if name == 'workspace_apply_patch':
                entry_text = "[patch] 应用文件修改补丁"
            elif name in {'workspace_write_file', 'private_file_write'}:
                path = PurePosixPath(str(args.get('path', '')).replace('\\', '/')).name or '文件'
                entry_text = f"[write] 写入文件：{path}"
            elif name in {'private_file_edit'}:
                path = PurePosixPath(str(args.get('path', '')).replace('\\', '/')).name or '文件'
                entry_text = f"[edit] 修改文件：{path}"
            elif name in {'private_shell', 'command_run'}:
                cmd = _clean_cmd(args.get('command'))
                entry_text = f"[exec] 执行命令：{cmd}"
            is_milestone = True

        if not is_milestone or not entry_text:
            continue

        if callable(redact):
            entry_text = redact(entry_text, max_chars=2400)

        call_id = call.get('id') or f"milestone_{index}"
        if rows and rows[-1]['text'] == entry_text:
            continue

        rows.append({
            'id': f"tool_{call_id}",
            'text': entry_text[:2400],
            'created': None,
            'omitted_chars': max(0, len(entry_text) - 2400),
            'source': 'tool_milestone',
            'is_error': is_error,
            'is_fact_evidence': False,
        })
    return rows


def read_updates(host, task_id, *, task=None):
    reader = getattr(host.reasoning_view, 'outputs', None)
    redact = getattr(host.profile.runtime, '_redact_secrets', None)
    rows = []
    if callable(reader):
        for row in reader(task_id):
            diagnostics = row.get('diagnostics') or {}
            if (row.get('source') != 'provider_message_content'
                    or not any(e.get('stage') == 'native_call' for e in diagnostics.get('events', []))):
                continue
            text = safe_text(str(row.get('text') or '')).strip()
            if not text:
                continue
            try:
                json.loads(text)
            except (ValueError, TypeError):
                pass
            else:
                continue  # 结构化协议对象留在诊断栏，不能当面向用户的进展。
            if callable(redact):
                text = redact(text, max_chars=12000)
            if rows and rows[-1]['text'] == text:
                continue
            rows.append({'id': row['id'], 'text': text[:2400], 'created': row.get('created'),
                'omitted_chars': max(0, len(text)-2400), 'source': 'assistant_commentary',
                'is_error': False, 'is_fact_evidence': False})

    # 若模型输出正文为空（如 Gemini 哑巴模式），自动从工具调用提取主要动作与报错提示兜底
    if not rows and task is not None and isinstance(task.get('tool_calls'), list):
        rows = _extract_tool_milestones(task['tool_calls'], redact=redact)

    return {'rows': rows[-32:], 'omitted': max(0, len(rows)-32)}
