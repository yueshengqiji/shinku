"""从任务账本重新确认用户补充；不续期外部资料，不把历史回答当作权限。"""
import copy

from .contracts import AgentBoundaryError
from .information import content_hash, safe_source


def input_source(store, reference, *, task, still_authorized):
    """只读匹配原件和宿主持久化输入；返回可重新登记的来源，普通读取仍拒绝旧引用。"""
    current = store._current(task, still_authorized, allow_canceled=True)
    item = next((r for r in current.get('material_package', {}).get('items', [])
                 if r.get('reference') == reference), None)
    if not item or item.get('kind') != 'clarification':
        return None
    with store.store.reading() as db:
        row = db.execute('SELECT payload FROM agent_task_materials WHERE reference=? AND scope=? AND task_id=?',
                         (reference, store.scope(current), current['task_id'])).fetchone()
    if not row:
        return None
    record = store.decode(row[0])
    if (record.get('revoked') is not False or record.get('kind') != 'clarification'
            or record.get('scope') != store.scope(current) or record.get('task_id') != current['task_id']
            or record.get('requires_revalidation') or record.get('origin') or record.get('media')
            or record.get('complete') is not True):
        return None
    for key in ('source_id', 'content_sha256', 'version', 'required', 'complete'):
        if item.get(key) != record.get(key):
            raise AgentBoundaryError('material_input_binding_conflict')
    provenance = record.get('provenance') or {}
    ident = record.get('source_id', '')
    if not ident.startswith('clarification:'):
        return None
    key = ident.removeprefix('clarification:')
    message_id = 'supplement:' + key
    requests = [r for r in current.get('requests', []) if r.get('message_id') == message_id]
    if (len(requests) != 1 or provenance.get('message_id') != message_id
            or provenance.get('sender_id') != current['requester']
            or provenance.get('relation') != 'caller_clarification'
            or not any(r.get('key') == key for r in current.get('material_supplements', []))):
        return None
    text = requests[0].get('text')
    if (not isinstance(text, str) or not text.strip() or safe_source(text) != record.get('content')
            or content_hash(record['content']) != record['content_sha256']):
        raise AgentBoundaryError('material_input_content_conflict')
    from .materials import MaterialSource
    return MaterialSource(ident, 'clarification', text, provenance=provenance,
        required=record['required'], version=f"input-renewal:{reference}:{current['revision']}:{int(store.store.clock())}")


def refresh_inputs(store, task, entries, *, authorization_ref, still_authorized):
    """完整恢复门通过后登记新原件，并仅在候选任务中替换索引；旧引用不变。"""
    if not entries:
        return []
    package = copy.deepcopy(task.get('material_package', {}))
    replacements = {}
    for entry in entries:
        reference = entry['reference']
        source = input_source(store, reference, task=task, still_authorized=still_authorized)
        if source is None:
            raise AgentBoundaryError('material_input_refresh_unavailable')
        # 只有已通过恢复门的宿主使用这个登记入口；取消任务的普通资料读取仍拒绝。
        replacements[reference] = store._retain(task, source, authorization_ref=authorization_ref, allow_canceled=True)
        if input_source(store, reference, task=task, still_authorized=still_authorized) is None:
            raise AgentBoundaryError('material_input_refresh_unavailable')
    package['items'] = [replacements.get(row['reference'], row) for row in package.get('items', [])]
    # 新引用不继承旧引用的已读证明；普通材料会话将重新按正文/分页核对。
    task['material_package'] = package
    return [{'previous_reference': old, 'reference': row['reference'], 'source_id': row['source_id']}
            for old, row in replacements.items()]
