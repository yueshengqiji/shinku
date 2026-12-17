"""为 Angelos 原生根消息合并旧工具资料的重复描述。材料库负责原件、权限和已读判定。"""
from .work_context import focused_steps


def project_material_index(payload, work, tool_focus, *, readable_chars):
    """保留当前步骤与最近两条回执的详情；其他可选回执只需一个定位及其缺口。

    只改刚组装的提示副本。没有正文回读条件时，唯一留在材料行里的预览仍须交给模型。
    旧版本或不一致的来源保持原形，以免根据不完整的元数据错误省略必需来源。
    """
    package, info = payload['task_materials'], payload['information']
    items = package.get('items', [])
    sources = {s['reference']: s for s in info.get('sources', []) if s.get('reference')}
    gaps = {}
    for gap in info.get('gaps', []):
        gaps.setdefault(gap.get('reference'), []).append(gap)
    steps = focused_steps(work) if work and work.get('status') == 'active' else set()
    keep = {r['id'] for r in (work or {}).get('references', [])
            if r.get('kind') == 'material' and r.get('step_id') in steps}
    receipts = [r for r in items if r.get('kind') == 'executor_result']
    keep.update(r.get('reference') for r in receipts[-2:])
    indexed = {}
    for row in receipts:
        ref = row.get('reference')
        source = sources.get(ref)
        call_id = (row.get('provenance') or {}).get('invocation_id')
        if (not ref or not call_id or ref in keep or call_id in tool_focus or row.get('required') is not False
                or not source or source.get('required') is not False or source.get('kind') != 'executor_result'
                or not row.get('version') or not row.get('content_sha256')
                or any(row[key] != source.get(key) for key in ('version', 'content_sha256'))
                or any(g.get('required') is not False for g in gaps.get(ref, []))):
            continue
        missing = gaps.get(ref, [])
        if row.get('content') and (len(row['content']) > readable_chars or row.get('retrieval') != 'available'
                or not source.get('retained_complete') or any(g.get('reason') != 'material_read_pending' for g in missing)):
            continue
        # 计划可凭版本和摘要绑定原件；旧回执的文件版本与行号取自核验过的 observation。
        observation = row.get('observation') or {}
        retrieval = row.get('retrieval')
        if retrieval == 'available':
            retrieval = next((g['reason'] for g in missing if g.get('reason') not in
                              (None, 'material_read_pending', 'material_upstream_incomplete')), retrieval)
            if retrieval == 'available' and readable_chars <= 0:
                retrieval = 'page_read_unavailable'
        entry = {'reference': ref, 'call_id': call_id, 'retrieval': retrieval,
                 'version': row['version'], 'content_sha256': row['content_sha256'],
                 'content_chars': row.get('content_chars'),
                 **{k: observation[k] for k in ('tool', 'status', 'path', 'sha256', 'start_line', 'end_line')
                    if k in observation}}
        if missing:
            entry['gaps'] = [{k: v for k, v in g.items() if k not in ('reference', 'required', 'source_id')}
                             for g in missing]
        indexed[ref] = entry
    if indexed:
        payload['task_materials'] = {**package, 'items': [r for r in items if r.get('reference') not in indexed],
                                     'older_optional_tool_index': list(indexed.values())}
        payload['information'] = {
            **info,
            'sources': [r for r in info.get('sources', []) if r.get('reference') not in indexed],
            'gaps': [g for g in info.get('gaps', []) if g.get('reference') not in indexed],
        }
