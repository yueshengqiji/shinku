"""模型清理的目录、选择与持久化一致性；仅合成配置，不请求供应商。"""
import json

import pytest

from shinku.angelos.models import ModelControls
from test_angelos_controls import controls


def selection(model='deepseek-fixture', provider='deepseek'):
    return {'providerId': provider, 'modelId': model, 'effort': 'auto'}


def offered(controls, provider='deepseek'):
    return next(p['models'] for p in controls.snapshot()['providers'] if p['id'] == provider)


def test_fresh_directory_does_not_resurrect_withdrawn_configured_default(controls):
    assert [m['id'] for m in offered(controls)] == ['deepseek-fixture']
    controls.probe = lambda _: [{'id': 'current-model', 'effortLevels': []}]
    controls.refresh('deepseek')
    assert [m['id'] for m in offered(controls)] == ['current-model']
    with pytest.raises(ValueError, match='model_not_discovered'):
        controls.validate(selection())
    assert controls.validate(selection('current-model'))


def test_explicit_exclusion_cannot_be_bypassed_by_configured_default(controls):
    controls.excluded_models = {'deepseek': ['deepseek-fixture']}
    assert offered(controls) == []
    with pytest.raises(ValueError, match='model_not_discovered'):
        controls.validate(selection())


@pytest.mark.parametrize('entrypoint', ['apply', 'create_runtime'])
def test_hidden_model_is_rejected_by_actual_global_and_session_entrypoints(controls, entrypoint):
    controls.cache['deepseek'] = [{'id': 'deepseek-fixture', 'effortLevels': []}]
    controls.excluded_models = {'deepseek': ['deepseek-fixture']}
    with pytest.raises(ValueError, match='model_not_discovered'):
        getattr(controls, entrypoint)(selection())
    assert controls.selection is None and not controls.path.exists()


def test_refresh_and_restart_preserve_exclusions_without_removing_original_catalogue(controls):
    controls.excluded_models = {'deepseek': ['blocked-model']}
    controls.probe = lambda _: [{'id': mid, 'effortLevels': []} for mid in ['deepseek-fixture', 'blocked-model']]
    controls.refresh('deepseek')
    controls.apply(selection())
    assert [m['id'] for m in offered(controls)] == ['deepseek-fixture']
    saved = json.loads(controls.path.read_text())
    assert saved['excludedModels'] == {'deepseek': ['blocked-model']}
    assert [m['id'] for m in saved['models']['deepseek']] == ['deepseek-fixture', 'blocked-model']
    other = ModelControls(controls.controller, controls.path,
        probe=lambda _: pytest.fail('restore must not query network'))
    other.restore()
    assert [m['id'] for m in offered(other)] == ['deepseek-fixture']
    with pytest.raises(ValueError, match='model_not_discovered'):
        other.validate(selection('blocked-model'))


def test_exclusion_is_provider_scoped_and_cannot_hide_owner_ambiguity(controls):
    controls.excluded_models = {'openai': ['deepseek-fixture']}
    controls.refresh('deepseek')
    assert offered(controls) and controls.validate(selection())
    controls.excluded_models = {'deepseek': ['foreign']}
    controls.probe = lambda _: [{'id': 'local', 'owned_by': 'a'}, {'id': 'foreign', 'owned_by': 'b'}]
    with pytest.raises(ValueError, match='model_discovery_scope_required'):
        controls.refresh('deepseek')


def test_newly_added_catalogue_models_remain_visible(controls):
    controls.excluded_models = {'deepseek': ['broken']}
    controls.probe = lambda _: [{'id': mid, 'effortLevels': []} for mid in ['deepseek-fixture', 'new-model', 'broken']]
    controls.refresh('deepseek')
    assert [m['id'] for m in offered(controls)] == ['deepseek-fixture', 'new-model']
    assert controls.validate(selection('new-model'))


@pytest.mark.parametrize('outcome', ['withdrawn', 'listed', 'unknown', 'unrelated'])
def test_model_rejection_uses_the_actual_client_and_keeps_an_uncertain_catalog(controls, monkeypatch, outcome):
    """覆盖 SDK 返回错误、目录仍列出、探测失败、以及无关的 400。"""
    import httpx
    import openai
    from shinku.llm.response_protocol import observe_response
    from shinku.llm.provider_failure import failure_explanation

    controls.refresh('deepseek')
    controls.apply(selection())
    original = controls.path.read_bytes()
    probes = []
    def probe(settings):
        probes.append(settings.chat_model)
        if outcome == 'unknown':
            raise TimeoutError()
        name = 'replacement' if outcome == 'withdrawn' else settings.chat_model
        return [{'id': name, 'effortLevels': []}]
    controls.probe = probe
    monkeypatch.setenv('SHINKU_ANGELOS_NATIVE_TOOL_PROVIDER_ALLOWLIST','api.deepseek.com:deepseek-fixture')
    raw = controls.create_runtime(selection())
    code = 'bad_parameter' if outcome == 'unrelated' else 'model_not_found'
    def reject(**kwargs):
        raise openai.BadRequestError('synthetic', response=httpx.Response(400,
            request=httpx.Request('POST', 'https://fixture.invalid')), body={'error': {'code': code}})
    monkeypatch.setattr(raw, '_dispatch_completion', reject)
    try:
        with observe_response() as observation:
            raw.call_chat_json(system_prompt='测试', user_prompt='测试', fallback={})
    finally:
        raw.close()
    info = observation.call_failure
    if outcome == 'unrelated':
        assert not probes and 'catalog_status' not in info
        return
    assert probes == ['deepseek-fixture']
    assert info['category'] == 'model_not_found' and info['catalog_status'] == outcome
    if outcome == 'unknown':
        assert controls.path.read_bytes() == original
        assert '可用性未知' in failure_explanation(info)
    other = ModelControls(controls.controller, controls.path, probe=lambda _: pytest.fail('unexpected probe'))
    other.restore()
    assert other.selection == selection()
    if outcome == 'withdrawn':
        assert other.reconcile_missing_model('deepseek', 'deepseek-fixture') == 'withdrawn'
        with pytest.raises(ValueError, match='model_not_discovered'):
            other.validate(selection())
    else:
        assert other.validate(selection())


def test_last_model_withdrawal_survives_restart_and_manual_rediscovery(controls):
    controls.discovery_owners = {'deepseek': ['synthetic-owner']}
    # 无全局选择，两个并发会话收到同一拒绝，仅第一个需要探测。
    from concurrent.futures import ThreadPoolExecutor
    probes = []
    def discover_other(_):
        probes.append(1)
        return [{'id': 'elsewhere', 'owned_by': 'other-owner'}]
    controls.probe = discover_other
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: controls.reconcile_missing_model('deepseek', 'deepseek-fixture'), range(2)))
    assert results == ['withdrawn', 'withdrawn'] and len(probes) == 1
    restored = ModelControls(controls.controller, controls.path, discovery_owners=controls.discovery_owners,
        probe=lambda _: [{'id': 'deepseek-fixture', 'owned_by': 'synthetic-owner'}])
    restored.restore()
    assert offered(restored) == [] and restored.selection is None
    restored.refresh('deepseek')
    restored.restore()
    assert restored.validate(selection())


@pytest.mark.parametrize('page', [
    {'data': [{'id': 'x'}], 'has_more': True},
    {'data': [{'id': 'x'}] * 513},
    {'data': [{'id': ''}]},
])
def test_partial_or_malformed_catalog_is_not_evidence_of_withdrawal(monkeypatch, page):
    from types import SimpleNamespace
    from shinku.angelos import models
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(**page)), close=lambda: None)
    monkeypatch.setattr(models, 'build_llm_client', lambda **kwargs: client)
    settings = SimpleNamespace(protocol='openai', timeout_seconds=1, api_key='synthetic', base_url='synthetic')
    with pytest.raises(ValueError, match='model_catalog_incomplete'):
        models.discover(settings)
