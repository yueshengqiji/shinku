"""A2与已固定C4内置观察标记的组合验收；真实ServiceHost/SQLite，无模型或工具请求。"""
from test_angelos import new
from test_angelos_maint_a_store_access import decoded_turns
from test_angelos_maint_a_turn_storage import conversation
from test_angelos_maint_i1_http import integration


def test_builtin_identity_observers_only_load_changed_turn_and_memory_tail(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    for name in ('read_reasoning', 'read_outputs', 'context_status'):
        assert getattr(getattr(host, name), 'reads_turn_identity_only', False) is True
    cid = new(client)
    value = bench.store.read('conversation', cid)
    originals = conversation(count=120)['turns']
    value['turns'] = originals
    with bench.store.transaction() as db:
        bench.store.put(db, 'conversation', value)
    # 首次真实容量观察可能写context_usage；先建立实际观测值，后验无变化路径的读取量。
    bench.refresh(cid, include_history=False)
    tail = {f't{i}' for i in range(112, 120)}
    with decoded_turns(monkeypatch, tail) as loaded:
        bench.refresh(cid, include_history=False)
    assert len(loaded) == 8 and set(loaded) == tail
    host.reasoning_view.append('prepare:' + cid + ':t0', '新增合成思考', model='synthetic')
    with decoded_turns(monkeypatch, tail | {'t0'}) as loaded:
        bench.refresh(cid, include_history=False)
    assert loaded.count('t0') == 1 and len(loaded) == 9
    first = bench.store.turn(cid, 't0')
    assert any('新增合成思考' in row.get('text', '') for row in first['reasoning'])
    assert first['unknown'] == originals[0]['unknown'] and first['result'] == originals[0]['result']
    assert not runtime.calls and tool.calls == 0
