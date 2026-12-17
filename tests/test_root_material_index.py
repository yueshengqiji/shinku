"""根消息只投影旧工具目录；原件、硬条件和宿主读取状态仍须完整。"""
import copy
import json

from shinku.agent_runtime.material_index import project_material_index
from shinku.llm.context_budget import estimate_text_tokens


def material_payload(count):
    items, sources = [], []
    for i in range(count):
        ref, call = f'tm:{i:032x}', f'read-{i}'
        shared = {'reference': ref, 'kind': 'executor_result', 'required': False,
                  'version': str(i), 'content_sha256': f'{i:064x}', 'provenance': {'invocation_id': call}}
        items.append({**shared, 'content': '旧工具正文' * 120, 'content_chars': 600,
                      'retrieval': 'available', 'observation': {'call_id': call, 'path': f'p/{i}'}})
        sources.append({**shared, 'provided_complete': True, 'retained_complete': True})
    return {'task_materials': {'items': items}, 'information': {
        'sources': sources, 'gaps': [], 'required_status': 'complete', 'read_receipts': []}}


def test_projection_keeps_focus_latest_required_and_unrecoverable_preview():
    wire = material_payload(45)
    rows = wire['task_materials']['items']
    ref = [r['reference'] for r in rows]
    info = wire['information']
    rows[0]['required'] = info['sources'][0]['required'] = True
    info['gaps'] = [
        {'reference': ref[0], 'required': True, 'reason': 'material_read_pending'},
        {'reference': ref[1], 'required': False, 'reason': 'material_reference_unavailable'},
        {'reference': ref[2], 'required': False, 'reason': 'material_source_expired_or_revoked'},
    ]
    rows[2].update(content='', retrieval='material_source_expired_or_revoked')
    info['required_status'] = 'incomplete'
    info['read_receipts'] = [{'reference': ref[2], 'offset': 10}]
    info['sources'][5]['version'] = 'older-version'
    original = copy.deepcopy(wire)
    work = {'status': 'active', 'plan': {'current_step': 's', 'steps': [{'id': 's', 'depends': []}]},
            'references': [{'kind': 'material', 'id': ref[3], 'step_id': 's'}]}
    project_material_index(wire, work, ('read-4',), readable_chars=6000)
    full = {r['reference'] for r in wire['task_materials']['items']}
    assert full == {ref[i] for i in [0, 1, 3, 4, 5, 43, 44]}
    index = {r['reference']: r for r in wire['task_materials']['older_optional_tool_index']}
    assert set(index) == set(ref) - full
    assert index[ref[2]]['retrieval'] == 'material_source_expired_or_revoked'
    assert index[ref[2]]['gaps'] == [{'reason': 'material_source_expired_or_revoked'}]
    assert index[ref[6]]['version'] == '6' and index[ref[6]]['content_sha256'] == rows[6]['content_sha256']
    assert index[ref[6]]['path'] == 'p/6'
    assert wire['information']['required_status'] == 'incomplete'
    assert wire['information']['gaps'] == original['information']['gaps'][:2]
    assert wire['information']['read_receipts'] == original['information']['read_receipts']
    assert {'task_materials': {'items': rows}, 'information': info} == original
    def tokens(obj):
        return estimate_text_tokens(json.dumps(obj, ensure_ascii=False))
    assert tokens(wire) < tokens(original) * 0.6


def test_insufficient_page_budget_keeps_only_copy_of_body_and_legacy_rows():
    wire = material_payload(6)
    rows = wire['task_materials']['items']
    rows[0]['content'] = rows[1]['content'] = ''
    del wire['information']['sources'][0]['content_sha256']
    project_material_index(wire, None, (), readable_chars=1)
    assert wire['task_materials']['items'] == [rows[0], *rows[2:]]
    assert [r['reference'] for r in wire['task_materials']['older_optional_tool_index']] == [rows[1]['reference']]


def test_optional_materials_cannot_push_protected_root_over_96k(monkeypatch):
    import pytest
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    from shinku.llm.context_compaction import ContextCompactor
    from shinku.llm.native_messages import NativeProtocolError
    from shinku.llm.working_context import WorkingContextPolicy
    from test_context_compaction import Summarizer, bundle
    from test_working_context import unknown_window

    unknown_window(monkeypatch)
    host = ContextCompactor(Summarizer(), aware=True, working_policy=WorkingContextPolicy())
    ledger = material_payload(45)
    request = '继续修改并保留既有约束。'
    def wire():
        return {'messages': [{'role': 'user', 'content': request + json.dumps(ledger, ensure_ascii=False)}]}
    try:
        # 同一根请求、无可压的旧对话，只改变可选回执的展示；两次走真实发送前判定。
        cost = measure_payload(wire(), ContextBudgetPolicy())['total']
        request += 'a' * (4 * (96010 - cost))
        with pytest.raises(NativeProtocolError, match='context_protected_input_too_large'):
            host.project(wire(), bundle(), 0, 'old')
        project_material_index(ledger, None, (), readable_chars=6000)
        projected = wire()
        assert host.project(projected, bundle(), 0, 'new') == projected
        assert 64000 <= host.status('new')['estimated_tokens'] < 96000
    finally:
        host.db.close()
