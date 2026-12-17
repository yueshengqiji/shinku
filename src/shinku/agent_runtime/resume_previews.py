"""恢复规划时把旧回执正文移到可压缩的背景消息；材料库和调用账本保留原件。"""
from collections import defaultdict
import json
import math

from shinku.llm.context_budget import estimate_text_tokens


def file_excerpt(row, call, original, coverage, shown):
    """仅复用已有读取覆盖认定的文件版本。行号与受控原文对应才输出，按实际输出行去重。"""
    data = original.get('state_updates') or {}
    recorded = (call.get('data') or {}).get('state_updates') or {}
    path, version = recorded.get('path'), recorded.get('sha256')
    start, end = recorded.get('start_line'), recorded.get('end_line')
    file = coverage.get(path)
    if (not file or file['sha256'] != version or type(start) is not int or type(end) is not int
            or any(data.get(k) != recorded.get(k) for k in ('path', 'sha256', 'start_line', 'end_line'))
            or not any(lo <= start <= end <= hi for lo, hi in file['ranges'])):
        return [], 0
    lines = (data.get('text') or '').splitlines(keepends=True)
    if len(lines) != end - start + 1:
        return [], 0
    seen = shown[path, version]
    repeated = sum(n in seen for n in range(start, end + 1))
    chunks = []
    remaining = len(row['content'])
    for n, line in enumerate(lines, start):
        if n in seen:
            continue
        if len(line) > remaining:
            break
        if not chunks or chunks[-1]['end_line'] != n - 1:
            chunks.append({'start_line': n, 'end_line': n, 'text': ''})
        chunks[-1]['end_line'] = n
        chunks[-1]['text'] += line
        remaining -= len(line)
        seen.add(n)
    return chunks, repeated


def project_receipts(task, payload, originals, coverage, focus, *, can_read):
    """根输入只放旧调用定位。候选正文限于已重验的材料，计划绑定优先，其次取最近回执。"""
    info = payload['information']
    usage = info['read_usage']
    gaps = {g.get('reference'): g['reason'] for g in info['gaps'] if g.get('reason') != 'material_read_pending'}
    calls = {c.get('id'): c for c in task.get('tool_calls', ())}
    files = {f['path']: f for f in coverage.get('files', ())}
    sources = {s['reference']: s for s in info['sources']}
    can_read = (can_read and usage['reads'] < usage['max_reads'] and usage['chars'] < usage['max_read_chars']
                and payload['task_materials'].get('read_limits', {}).get('page_chars', 0) > 0)
    for file in files.values():
        file['source_pages'] = [s for s in file['source_pages'] if can_read and s['reference'] not in gaps]
    rows = payload['task_materials']['items']
    ordered = sorted(reversed(rows), key=lambda row: row.get('provenance', {}).get('invocation_id') not in focus)
    shown = defaultdict(set)
    previews = []
    recent_outcomes = set()
    merged = 0
    for row in ordered:
        if row.get('required') is not False or row.get('kind') != 'executor_result':
            continue
        ref = row['reference']
        call_id = row.get('provenance', {}).get('invocation_id')
        call = calls.get(call_id, {})
        binding = call.get('execution_binding') or {}
        if binding.get('attempt') == task['execution_attempt']:
            continue
        original = originals.get(ref)
        locator = call.get('material_reference') or {}
        valid = (all(binding.get(k) == task[k] for k in ('task_id', 'requester', 'session'))
                 and all(locator.get(k) == row.get(k) for k in ('reference', 'version', 'content_sha256')))
        text = row.get('content') or ''
        brief = {'call_id': call_id, 'tool': call.get('name'), 'status': call.get('status'), 'reference': ref}
        if valid:
            row['observation'] = {k: brief[k] for k in ('call_id', 'tool', 'status')}
            updates = (call.get('data') or {}).get('state_updates') or {}
            if call.get('name') == 'workspace_read_lines':
                row['observation'].update({k: updates[k] for k in ('path', 'sha256', 'start_line', 'end_line',
                                          'reused_read') if k in updates})
        if valid and original and text:
            if call.get('name') == 'workspace_read_lines' and call.get('status') == 'ok':
                parts, duplicate = file_excerpt(row, call, original, files, shown)
                merged += duplicate
                if parts:
                    data = original['state_updates']
                    previews.append({**brief, 'path': data['path'], 'sha256': data['sha256'], 'ranges': parts})
            else:
                # 同类操作保留最近成功/错误各一份；当前步骤明确引用的回执另外保留。
                outcome = (call.get('name'), call.get('status'))
                if outcome not in recent_outcomes or call_id in focus:
                    previews.append({**brief, 'preview': text, 'omitted_chars': row['omitted_chars']})
                recent_outcomes.add(outcome)
        row.update(content='', omitted_chars=row['content_chars'], preview_projection='prior_receipt')
        if ref in sources:
            # 此字段描述本次根输入；旧的读取记录仍可在 read_receipts 中查到。
            sources[ref]['provided_complete'] = False
        if not valid or ref in gaps or not can_read:
            row['retrieval'] = gaps.get(ref) or ('page_read_unavailable' if valid else 'unverified_call_binding')
    return tuple('[此前工具回执 · 历史观察]\n' + json.dumps(p, ensure_ascii=False) for p in previews), merged


def select_previews(messages, capacity):
    """按整次请求的同口径估算追加背景；目标只约束可选回执正文。"""
    remaining = (capacity['working_target_tokens'] - capacity['estimated_tokens']
                 if capacity.get('working_mode') == 'enforce' else float('inf'))
    if capacity.get('window_tokens'):
        remaining = min(remaining, capacity['remaining_tokens'])
    selected = []
    cost = 0
    for text in messages:
        extra = math.ceil((estimate_text_tokens(text) + 4) * capacity.get('estimate_multiplier', 1))
        if extra <= remaining:
            selected.append({'role': 'user', 'content': text})
            remaining -= extra
            cost += extra
    return selected, cost
