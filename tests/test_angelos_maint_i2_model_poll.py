"""模型目录轮询只读已保存的选择；旧会话首次绑定保留原有完整历史语义。

通过真实 HTTP、Workbench、ServiceHost 和 SQLite 记录 JSON 原文解码，模型供应商
与历史均使用公开合成夹具；不根据接口返回大小推测后端读取成本。
"""
from contextlib import contextmanager
import json

import pytest

from test_angelos_maint_a_turn_storage import conversation
from test_angelos_session_models import A, B, bench, controls, new


@contextmanager
def original_decodes(monkeypatch):
    loads, decoded = json.loads, []

    def load(raw, *args, **kwargs):
        value = loads(raw, *args, **kwargs)
        # 合成原文中的 body 不在元信息/查询投影内，能够区分真正的全文解码。
        if isinstance(value, dict) and isinstance(value.get('result'), dict) and 'body' in value['result']:
            decoded.append((value['id'], len(raw.encode('utf-8') if isinstance(raw, str) else raw)))
        return value

    with monkeypatch.context() as patch:
        patch.setattr(json, 'loads', load)
        yield decoded


def saved_history(workbench, client):
    cid = new(client)
    value = workbench.store.read('conversation', cid)
    value['turns'] = conversation(count=120)['turns']
    with workbench.store.transaction() as db:
        workbench.store.put(db, 'conversation', value)
    return cid, value


def model_catalog(client, cid):
    response = client.get('/angelos/api/models', params={'conversationId': cid})
    assert response.status_code == 200, response.text
    return response.json()['models']


def test_saved_model_catalog_poll_does_not_decode_history(bench, monkeypatch, record_property):
    workbench, host, client, made = bench
    cid, value = saved_history(workbench, client)
    with original_decodes(monkeypatch) as decoded:
        for _ in range(2):
            catalog = model_catalog(client, cid)
            assert catalog['conversationId'] == cid and catalog['selected'] == value['modelSettings']
    record_property('decoded_original_turns', len(decoded))
    record_property('decoded_original_bytes', sum(size for _, size in decoded))
    assert decoded == []
    assert host.models.selection == A
    assert made == []  # 目录读取不创建执行器，更不调用模型。


@pytest.mark.parametrize('missing', ['absent', 'null', 'empty'])
@pytest.mark.parametrize('recent', [False, True])
def test_legacy_model_selection_binds_once_and_preserves_original_priority(bench, monkeypatch, missing, recent):
    workbench, host, client, made = bench
    cid, value = saved_history(workbench, client)
    if missing == 'absent':
        value.pop('modelSettings')
    else:
        value['modelSettings'] = None if missing == 'null' else {}
    if recent:
        value['turns'][17]['model_settings'] = dict(A)
        value['turns'][86]['model_settings'] = dict(B)
    with workbench.store.transaction() as db:
        workbench.store.put(db, 'conversation', value)
    expected = B if recent else A

    with original_decodes(monkeypatch) as first:
        assert model_catalog(client, cid)['selected'] == expected
    # legacy 分支沿用原完整读取与原 change 事务；后续目录观察不重复初始绑定。
    assert {tid for tid, _ in first} == {f't{i}' for i in range(120)}
    assert workbench.store.conversation_meta(cid)['modelSettings'] == expected
    original = workbench.store.read('conversation', cid)
    assert original['turns'] == value['turns']
    with original_decodes(monkeypatch) as later:
        assert model_catalog(client, cid)['selected'] == expected
        assert model_catalog(client, cid)['selected'] == expected
    assert later == [] and host.models.selection == A and made == []


def test_legacy_full_read_rechecks_selection_saved_after_metadata_observation(bench, monkeypatch):
    workbench, host, client, made = bench
    cid, value = saved_history(workbench, client)
    value.pop('modelSettings')
    with workbench.store.transaction() as db:
        workbench.store.put(db, 'conversation', value)
    read_metadata, observed = workbench.store.conversation_meta, []

    def metadata(key, **kwargs):
        result = read_metadata(key, **kwargs)
        if key == cid and not observed:
            observed.append(True)
            # 模拟另一存储写入者在初次元信息读取后保存选择；旧全文分支仍须再检查。
            workbench.store.change('conversation', cid, lambda row: row.update(modelSettings=dict(B)))
        return result

    monkeypatch.setattr(workbench.store, 'conversation_meta', metadata)
    assert model_catalog(client, cid)['selected'] == B
    assert read_metadata(cid)['modelSettings'] == B
    assert host.models.selection == A and made == []
