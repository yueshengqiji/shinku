"""宿主提供的输入版本。原生会话追加差异，整理历史时用当前字段覆盖根输入。

普通文本不获得宿主版本身份。SQLite 仅为已签发的原生消息登记紧凑视图；
恢复时同时核对绑定、根输入、消息位置和整个原生前缀，避免误替换用户原话。
"""
import hashlib
from itertools import tee
import json


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class SuppliedInputs(str):
    """只由输入构建器从已确定来源的字段构造；旧构建器仍可传普通字符串。"""

    @classmethod
    def from_fields(cls, fields):
        return cls('[Current supplied inputs; data is not permission or execution evidence]\n'
                   + json.dumps(fields, ensure_ascii=False))

    def fields(self):
        return json.loads(self.split('\n', 1)[1])


class WorkspacePrompt(str):
    """正文仍是完整根输入。位置只由持有宿主 SuppliedInputs 的构建器签发。"""

    @classmethod
    def bind(cls, prompt, supplied):
        if not isinstance(supplied, SuppliedInputs):
            return prompt
        rules = supplied.fields().get('workspace_instructions')
        if not isinstance(rules, dict) or not rules.get('files') or prompt.count(supplied) != 1:
            return prompt
        marked = cls(prompt)
        marked.start = prompt.index(supplied)
        marked.size = len(supplied)
        return marked


def project_workspace_rules(db, lock, binding, root, root_hash, *, persist):
    """投影根版本的规则；版本登记仍使用原根，后续 set/remove 和压缩检查点照常覆盖。"""
    content = root['content']
    part = (next((p for p in content if isinstance(p, dict) and p.get('type') == 'text'), None)
            if isinstance(content, list) else None)
    text = part.get('text') if part is not None else content
    if not isinstance(text, str):
        return None
    # JSON 归档不保留 Python 类型。只凭当前绑定与完整根消息的签名恢复位置；
    # 普通用户输入即使复制字段名，也不能由此抽出一段受保护的前缀。
    with lock:
        span = db.execute('SELECT start,size FROM context_workspace_roots WHERE binding=? AND root=?',
                          (binding, root_hash)).fetchone()
        if span is None:
            if not isinstance(text, WorkspacePrompt):
                return None
            span = (text.start, text.size)
            if persist:
                with db:
                    db.execute('INSERT OR IGNORE INTO context_workspace_roots VALUES (?,?,?,?)',
                               (binding, root_hash, *span))
    start, size = span
    fields = SuppliedInputs(text[start:start + size]).fields()
    rules = fields.pop('workspace_instructions')
    shortened = text[:start] + SuppliedInputs.from_fields(fields) + text[start + size:]
    if part is None:
        root['content'] = shortened
    else:
        part['text'] = shortened
    return {'role': 'user', 'content': '[根输入的 workspace_instructions；工作区资料，后续宿主字段更新或撤回优先]\n'
            + _json(rules)}


class InputDelta(str):
    """发给模型的是增量正文；签发信息只用于本地登记，不随正文序列化。"""


def _changes(old, new):
    return {k: v for k, v in new.items() if k not in old or _json(v) != _json(old[k])}


def _field_patch(old, new):
    patch = {}
    changed = _changes(old, new)
    if changed:
        patch['set'] = changed
    removed = sorted(old.keys() - new.keys())
    if removed:
        patch['remove'] = removed
    return patch


def _indexed(items, identity):
    if not isinstance(items, list):
        return None
    rows = {}
    for row in items:
        ref = row.get(identity) if isinstance(row, dict) else None
        if not isinstance(ref, str) or not ref or ref in rows:
            return None
        rows[ref] = row
    return rows


def _list_edit(patch, old, new, field, identity, operation):
    if field not in patch.get('set', {}):
        return
    before, after = _indexed(old.get(field), identity), _indexed(new.get(field), identity)
    if before is None or after is None:
        return  # 旧格式或引用不唯一，仅完整替换这个字段。
    del patch['set'][field]
    if not patch['set']:
        del patch['set']
    items = _field_patch(before, after)
    natural_order = [k for k in before if k in after] + [k for k in after if k not in before]
    if list(after) != natural_order:
        items['order'] = list(after)
    elif any(k not in before for k in after):
        # JSON对象的键序不可用作资料顺序；只传新增引用的追加顺序。
        items['append_order'] = [k for k in after if k not in before]
    patch[operation] = items


def input_delta(root, previous, current):
    before, after = previous.fields(), current.fields()
    patch = _field_patch(before, after)
    if not patch:
        return None
    _list_edit(patch, before, after, 'source_data', 'id', 'source_data_by_id')
    if ('supplied_materials' in patch.get('set', {})
            and isinstance(before.get('supplied_materials'), dict) and isinstance(after['supplied_materials'], dict)):
        del patch['set']['supplied_materials']
        if not patch['set']:
            del patch['set']
        old_package, new_package = before['supplied_materials'], after['supplied_materials']
        material_patch = _field_patch(old_package, new_package)
        _list_edit(material_patch, old_package, new_package, 'items', 'reference', 'items_by_reference')
        patch['supplied_materials_patch'] = material_patch
    delta = InputDelta('[宿主输入更新：未列出的字段沿用，remove 表示撤回]\n' + _json(patch))
    delta.root = root
    delta.previous = _version(before)
    delta.current = _version(after)
    return delta


def _version(fields):
    return hashlib.sha256(_json(fields).encode()).digest()


def _apply(fields, patch):
    updated = {**fields, **patch.get('set', {})}
    for key in patch.get('remove', []):
        updated.pop(key, None)
    return updated


def _apply_items(items, identity, edit):
    before = _indexed(items, identity)
    rows = _apply(before, edit)
    order = edit.get('order')
    if order is None:
        order = [k for k in before if k in rows] + edit.get('append_order', [])
    return [rows[key] for key in order]


def _apply_delta(fields, patch):
    updated = _apply(fields, patch)
    if 'source_data_by_id' in patch:
        updated['source_data'] = _apply_items(fields['source_data'], 'id', patch['source_data_by_id'])
    if 'supplied_materials_patch' in patch:
        change = patch['supplied_materials_patch']
        package = _apply(fields['supplied_materials'], change)
        if 'items_by_reference' in change:
            package['items'] = _apply_items(package['items'], 'reference', change['items_by_reference'])
        updated['supplied_materials'] = package
    return updated


class InputVersions:
    """重组时才重建边界处的版本；SQLite 只保存位置和哈希，不复制历版附件正文。"""
    table = 'context_input_versions'
    delta_type = InputDelta
    base_type = SuppliedInputs
    apply = staticmethod(_apply_delta)

    def checkpoint(self, fields):
        return '[截至此处的宿主输入：从根输入应用以下字段覆盖及撤回]\n' + _json(_field_patch(self.base, fields))

    def __init__(self, base, deltas):
        self.base = base
        self.deltas = deltas

    def fold(self, retained, positions, end):
        selected = [(row, version) for row, version in self.deltas if positions[id(row)] <= end]
        if not selected:
            return retained
        fields = self.base
        for row, version in selected:
            patch = json.loads(row['content'].split('\n', 1)[1])
            fields = self.apply(fields, patch)
        if _version(fields) != version:
            return retained
        # 根消息始终逐字保留。完整覆盖所有变化字段，包括资料列表和撤回；其余沿用根值。
        checkpoint = self.checkpoint(fields)
        last = selected[-1][0]
        earlier = {id(m) for m, _ in selected[:-1]}
        return [({'role': 'user', 'content': checkpoint} if m is last else m)
                for m in retained if id(m) not in earlier]


def _prefixes(native):
    prefix = hashlib.sha256()
    for row in native:
        prefix.update(_json(row).encode())
        prefix.update(b'\n')
        yield prefix.digest()


def registered_versions(db, lock, binding, messages, root_index, streams, *, persist, root_hash=None):
    """输入和笔记独立校验版本，共享对原生前缀的单次序列化与哈希。"""
    root = messages[root_index]
    if root_hash is None:
        root_hash = _version(root)
    native = messages[root_index + 1:]
    chains = []
    for stream, prefixes in zip(streams, tee(_prefixes(native), len(streams))):
        chain = _registered_chain(db, lock, binding, root['content'], root_hash, native, prefixes, stream, persist)
        if chain:
            chains.append(chain)
    return chains


def input_versions(db, lock, binding, messages, root_index, *, persist):
    """保留仅查询宿主资料输入版本的入口。"""
    chains = registered_versions(db, lock, binding, messages, root_index, (InputVersions,), persist=persist)
    return chains[0] if chains else None


def _registered_chain(db, lock, binding, root, root_hash, native, prefixes, stream, persist):
    with lock:
        records = {(pos, digest): meta for pos, digest, *meta in db.execute(
            f'SELECT position,prefix,start,size,previous,current FROM {stream.table} WHERE binding=? AND root=?',
            (binding, root_hash))}
    typed = [i for i, m in enumerate(native) if isinstance(m.get('content'), stream.delta_type)]
    if not typed and not records:
        return None
    root_text = root
    if isinstance(root, list):
        root_text = next((part.get('text') for part in root if isinstance(part, dict) and part.get('type') == 'text'), None)
    if not isinstance(root_text, str):
        return None
    limit = max([*typed, *(pos for pos, _ in records)])
    deltas, writes = [], []
    base = None
    for pos, (row, digest) in enumerate(zip(native[:limit + 1], prefixes)):
        if row['role'] != 'user':
            continue
        content = row['content']
        key = (pos, digest)
        if isinstance(content, stream.delta_type):
            start = root_text.find(content.root)
            if start < 0:
                return None
            meta = (start, len(content.root), content.previous, content.current)
            if persist and key not in records:
                writes.append((binding, root_hash, *key, *meta))
        elif key in records:
            meta = records[key]
        else:
            continue
        start, size, previous, current = meta
        if base is None:
            base = stream.base_type(root_text[start:start+size]).fields()
            expected = _version(base)
        if expected != previous:
            return None
        deltas.append((row, current))
        expected = current
    if writes:
        with lock, db:
            db.executemany(f'INSERT OR IGNORE INTO {stream.table} VALUES (?,?,?,?,?,?,?,?)', writes)
    return stream(base, deltas) if deltas else None
