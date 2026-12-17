"""共享网关的来源隔离：按显式 owner 过滤，不依赖模型名字或可切换状态。"""
import json
from types import SimpleNamespace

import pytest

from shinku.angelos.models import ModelControls, discover
from test_angelos_controls import controls


def test_discovery_preserves_owner_before_caching(monkeypatch):
    import shinku.angelos.models as module
    closed = []
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(data=[
        {'id': 'same-name', 'owned_by': 'route-a'},
        {'id': 'other', 'owned_by': 'route-b'}])), close=lambda: closed.append(True))
    monkeypatch.setattr(module, 'build_llm_client', lambda **kw: client)
    result = discover(SimpleNamespace(protocol='openai', api_key='fixture', base_url='http://127.0.0.1:1/v1', timeout_seconds=3))
    assert [(r['id'], r['owned_by']) for r in result] == [('same-name', 'route-a'), ('other', 'route-b')]
    assert closed == [True]


def test_display_and_selection_share_explicit_owner_scope(controls):
    controls.discovery_owners = {'deepseek': ['owner-a']}
    controls.probe = lambda settings: [
        {'id': 'workbuddy-name-does-not-determine-owner', 'owned_by': 'owner-a', 'effortLevels': []},
        {'id': 'looks-like-target', 'owned_by': 'owner-b', 'effortLevels': []},
        {'id': 'unknown-source', 'effortLevels': []}]
    snapshot = controls.refresh('deepseek')
    row = next(p for p in snapshot['providers'] if p['id'] == 'deepseek')
    ids = [m['id'] for m in row['models']]
    assert 'workbuddy-name-does-not-determine-owner' in ids
    assert 'looks-like-target' not in ids and 'unknown-source' not in ids
    assert row['discoveryOwners'] == ['owner-a']
    for mid in ('looks-like-target', 'unknown-source'):
        with pytest.raises(ValueError, match='model_not_discovered'):
            controls.validate({'providerId': 'deepseek', 'modelId': mid, 'effort': 'auto'})


def test_unmapped_mixed_gateway_and_missing_owner_never_replace_cache(controls):
    controls.refresh('deepseek')
    old = list(controls.cache['deepseek'])
    controls.probe = lambda settings: [{'id': 'a', 'owned_by': 'owner-a'}, {'id': 'b', 'owned_by': 'owner-b'}]
    with pytest.raises(ValueError, match='scope_required'):
        controls.refresh('deepseek')
    assert controls.cache['deepseek'] == old
    controls.discovery_owners = {'deepseek': ['owner-a']}
    controls.probe = lambda settings: [{'id': 'unknown'}]
    with pytest.raises(ValueError, match='scope_empty'):
        controls.refresh('deepseek')
    assert controls.cache['deepseek'] == old


def test_legacy_unattributed_cache_is_invalidated_without_network_or_selection_change(controls):
    controls.path.write_text(json.dumps({'models': {'deepseek': [{'id': 'foreign'}],
                                                     'openai': [{'id': 'fixture-chat'}]}}))
    other = ModelControls(controls.controller, controls.path,
        discovery_owners={'deepseek': ['owner-a']},
        probe=lambda *_: pytest.fail('startup must not discover'))
    other.restore()
    assert 'deepseek' not in other.cache
    assert other.cache['openai'] == [{'id': 'fixture-chat'}]
    assert other.selection is None


def test_scoped_route_never_falls_back_to_unattributed_registry_models(controls, monkeypatch):
    import shinku.angelos.models as module
    original = module.public_model_services_snapshot
    def stale_registry(*args):
        page = original(*args)
        next(p for p in page['providers'] if p['id'] == 'deepseek')['models'] = ['foreign-from-registry']
        return page
    monkeypatch.setattr(module, 'public_model_services_snapshot', stale_registry)
    controls.discovery_owners = {'deepseek': ['owner-a']}
    row = next(p for p in controls.snapshot()['providers'] if p['id'] == 'deepseek')
    assert row['discovered'] is False
    assert [m['id'] for m in row['models']] == ['deepseek-fixture']


def test_persisted_owner_metadata_and_saved_selection_survive_restart(controls, monkeypatch):
    monkeypatch.setenv('SHINKU_ANGELOS_DISCOVERY_OWNERS_JSON', '{"deepseek":["owner-a"]}')
    controls.discovery_owners = {'deepseek': ['owner-a']}
    controls.probe = lambda settings: [
        {'id': settings.chat_model, 'owned_by': 'owner-a', 'effortLevels': []}]
    controls.refresh('deepseek')
    selected = {'providerId': 'deepseek', 'modelId': 'deepseek-fixture', 'effort': 'auto'}
    controls.apply(selected)
    other = ModelControls(controls.controller, controls.path,
                          probe=lambda *_: pytest.fail('startup must not discover'))
    other.restore()
    assert other.selection == selected
    assert other.cache['deepseek'][0]['owned_by'] == 'owner-a'
    assert other.discovery_owners == controls.discovery_owners


def test_discover_parses_only_valid_deepseek_harness_badge(monkeypatch):
    import shinku.angelos.models as module
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(data=[
        {'id': 'deepseek-flash', 'name': 'DeepSeek-V4.1-Flash',
         'client_metadata': {'deepseek-harness': {'badge': {'text': '1214', 'tone': 'info'}}}},
        {'id': 'deepseek-v4-pro', 'client_metadata': {'deepseek-harness': {'badge': {'text': ['bad']}}}},
        {'id': 'other', 'client_metadata': {'other-vendor': {'badge': {'text': 'x'}}}}])),
        close=lambda: None)
    monkeypatch.setattr(module, 'build_llm_client', lambda **kw: client)
    rows = discover(SimpleNamespace(protocol='openai', api_key='[REDACTED_SECRET]',
        base_url='https://api.deepseek.com/v1', timeout_seconds=3))
    assert rows[0]['badge'] == {'text': '1214', 'tone': 'info'}
    assert 'badge' not in rows[1] and 'badge' not in rows[2]


def test_snapshot_keeps_badge_but_selection_uses_real_model_id(controls):
    controls.probe = lambda settings: [
        {'id': 'deepseek-fixture', 'name': 'Fixture', 'effortLevels': [],
         'badge': {'text': '1214', 'tone': 'info'}}]
    snapshot = controls.refresh('deepseek')
    row = next(p for p in snapshot['providers'] if p['id'] == 'deepseek')
    assert row['models'][0]['badge'] == {'text': '1214', 'tone': 'info'}
    assert controls.validate({'providerId': 'deepseek', 'modelId': 'deepseek-fixture', 'effort': 'auto'})
