"""用同值回归、版本失效和压缩边界核对模型实际可见的宿主笔记。"""
import json
from types import SimpleNamespace

import pytest

from shinku.agent.native_history import NativeToolHistory
from shinku.llm.context_compaction import ContextCompactor
from shinku.llm.work_notes import FULL, UPDATE, WorkState, WorkVersions, work_delta
from test_context_compaction import Summarizer, bundle
from test_working_context import native_group
from work_state_fixture import visible_work_state


def note(version, receipts):
    return WorkState.from_fields({
        'plan': {'objective': 'stable objective' * 90},
        'workspace_read_coverage': {'files': [{'path': 'test.py', 'sha256': version, 'ranges': [[1, 8]]}]},
        'current_attempt_activity': {'process_receipts': receipts},
    })


@pytest.mark.parametrize('start_in_root', [True, False])
def test_return_to_original_state_only_appends_and_folds_at_covered_position(tmp_path, start_in_root):
    receipts = ['receipt-' + str(i) for i in range(8)]
    a = note('a' * 64, receipts)
    b_fields = a.fields()
    del b_fields['workspace_read_coverage']
    b_fields['current_attempt_activity']['process_receipts'] = receipts[1:] + ['new']
    b = WorkState.from_fields(b_fields)
    root_note = a if start_in_root else WorkState('')
    root = '根要求：只读\n' + root_note
    history = NativeToolHistory('scope', root, [], [], native_work_context=root_note)
    state = SimpleNamespace(last_envelope=None, tool_calls=[])
    def append(value):
        history.request_kwargs(state, 'scope', '根要求：只读\n' + value, native_work_context=value)
    append(a)
    old = list(history.messages)
    append(b)
    assert history.messages[:len(old)] == old
    issued = history.messages[-1]['content']
    assert issued.startswith(UPDATE)
    assert ['remove', ['workspace_read_coverage']] in json.loads(issued[len(UPDATE):])
    assert 'stable objective' not in issued and 'receipt-4' not in issued
    # 刻意复制签发正文：只按原生位置和签发身份折叠。回执本身仍保留在工具链。
    copied = {'role': 'user', 'content': str(issued)}
    rows = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': root},
            *history.messages, copied, *native_group(1, 'old file'), *native_group(2, 'new file')]
    packet = {'messages': rows, 'model': bundle().model}
    host = ContextCompactor(Summarizer(), tmp_path/'work.sqlite3', aware=True)
    def project(source):
        original, eligible, _, _, assemble, _ = host._projection(source, bundle(), 1, 't')
        return original, assemble({'summary': '背景'}, eligible[-2:])
    try:
        host._projection(packet, bundle(), 1, 't', persist_versions=True)
        ordinary, compact = project(packet)
        # 复制的 user 内容只是普通输入，不用测试解析器再次作为宿主补丁执行。
        assert any(m.get('content') == WorkState.from_fields(b_fields) for m in compact['messages'])
        assert compact['messages'].count(copied) == 1
        append(a)
        change = history.messages[-1]
        packet['messages'].append(change)
        host._projection(packet, bundle(), 1, 't', persist_versions=True)
        normal_after, compact_after = project(packet)
        assert normal_after['messages'] == ordinary['messages'] + [change]
        assert compact_after['messages'] == compact['messages'] + [change]
        assert WorkVersions.apply(b_fields, json.loads(change['content'][len(UPDATE):])) == a.fields()
        assert all(m in compact_after['messages'] for m in native_group(2, 'new file'))
        assert packet['messages'][1] in compact_after['messages']
        saved = json.loads(json.dumps(packet))
        host.db.close()
        host = ContextCompactor(Summarizer(), tmp_path/'work.sqlite3', aware=True)
        assert project(saved)[1] == compact_after
        saved['messages'][1]['content'] += '用户新限制'
        assert project(saved)[1]['messages'].count(copied) == 2
    finally:
        host.db.close()


def test_clear_and_reintroduce_work_note():
    a = note('a' * 64, [])
    empty = WorkState('')
    cleared = work_delta(a, a, empty)
    assert WorkVersions.apply(a.fields(), json.loads(cleared.split('\n', 1)[1])) == {}
    restored = work_delta(a, empty, a)
    assert restored.startswith(FULL)
    assert visible_work_state([{'role': 'user', 'content': v} for v in (a, cleared, restored)]) == a.fields()


def test_material_and_work_versions_share_prefix_but_fold_independently(tmp_path):
    from shinku.llm.supplied_inputs import SuppliedInputs, input_delta
    model = bundle()
    a, b = note('a' * 64, ['pending']), note('b' * 64, ['done'])
    original, revised = (SuppliedInputs.from_fields({'material': text}) for text in ('first', 'revised'))
    root = {'role': 'user', 'content': '要求\n' + a + '\n' + original}
    work = {'role': 'user', 'content': work_delta(a, a, b)}
    data = {'role': 'user', 'content': input_delta(original, original, revised)}
    packet = {'model': model.model, 'messages': [root, data, work, *native_group(1, 'first'), *native_group(2, 'tail')]}
    host = ContextCompactor(Summarizer(), tmp_path/'mixed.sqlite3', aware=True)
    def render(binding, packet, persist):
        _, eligible, _, _, assemble, _ = host._projection(packet, model, 0, binding, persist_versions=persist)
        return assemble({'summary': '背景'}, eligible[-2:])['messages']
    try:
        projected = render('task', packet, False)
        for table in ('context_input_versions', 'context_work_versions'):
            assert host.db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0
        assert visible_work_state(projected) == b.fields()
        assert data not in projected and work not in projected
        checkpoint, = [m for m in projected if str(m.get('content')).startswith('[截至此处的宿主输入')]
        assert json.loads(checkpoint['content'].split('\n')[1]) == {'set': {'material': 'revised'}}
        assert render('task', packet, True) == projected
        saved = json.loads(json.dumps(packet))
        assert render('task', saved, False) == projected
        foreign = render('different', saved, False)
        assert data in foreign and work in foreign
    finally:
        host.db.close()
