"""目录选择和原生工具策略一致：真实 SDK 构建，无供应商生成请求。"""
import json
import os

import pytest

from shinku.angelos.session_models import OwnedRuntime
from test_angelos_controls import controls


@pytest.fixture
def gateway(controls, monkeypatch, tmp_path):
    # 老白名单只验证过一个模型，新目录模型依照宿主的供应商能力声明生成精确策略。
    monkeypatch.setenv('SHINKU_ANGELOS_NATIVE_TOOL_PROVIDER_ALLOWLIST', '127.0.0.1:18431:legacy-model')
    monkeypatch.setenv('SHINKU_NATIVE_TOOL_ALLOW_UNKNOWN_MODEL', '')
    for channel in ('CHAT', 'AUX'):
        for field, value in {'API_KEY': 'fixture', 'BASE_URL': 'http://127.0.0.1:18431/v1',
                             'API_PROTOCOL': 'openai', 'MODEL_NAME': 'legacy-model'}.items():
            monkeypatch.setenv(f'SHINKU_{channel}_{field}', value)
    runtime = OwnedRuntime(metrics_path=tmp_path/'metrics.sqlite3')
    controls.controller.runtime = runtime
    controls.controller.config_module.NATIVE_TOOL_PROVIDER_ALLOWLIST = '127.0.0.1:18431:legacy-model'
    def configure(capable):
        monkeypatch.setenv('SHINKU_PROVIDER_PRESETS_JSON', json.dumps([{
            'id': 'gateway-a', 'protocol': 'openai', 'baseUrl': 'http://127.0.0.1:18431/v1',
            'capabilities': ['stream', *(['native_tools'] if capable else [])]}]))
        controls.controller.store.save_provider(controls.controller.store.settings_from_mapping({
            'providerId': 'gateway-a', 'baseUrl': 'http://127.0.0.1:18431/v1',
            'apiKey': 'fixture-gateway', 'chatModel': 'configured-model'}))
        controls.cache['gateway-a'] = [{'id': 'new-catalog-model', 'effortLevels': []}]
        return {'providerId': 'gateway-a', 'modelId': 'new-catalog-model', 'effort': 'auto'}
    yield controls, configure
    runtime.close()


@pytest.mark.parametrize('scope', ['global', 'session'])
def test_declared_provider_capability_survives_stale_explicit_allowlist(gateway, scope):
    controls, configure = gateway
    selected = configure(True)
    before = dict(os.environ)
    if scope == 'global':
        assert controls.apply(selected)['selected'] == selected
        runtime = controls.controller.runtime
        allowlist = controls.controller.config_module.NATIVE_TOOL_PROVIDER_ALLOWLIST
    else:
        runtime = controls.create_runtime(selected)
        allowlist = runtime._env('NATIVE_TOOL_PROVIDER_ALLOWLIST')
        assert dict(os.environ) == before and controls.selection is None
    try:
        assert '127.0.0.1:18431:new-catalog-model' in allowlist.split(',')
        assert '127.0.0.1:18431:legacy-model' in allowlist.split(',')
        assert '*' not in allowlist
        assert runtime.chat_supports_native_tools()
        # 工具请求仍按原生通道构造，不能在选择通过后悄悄退化为普通文字。
        payload = runtime._build_payload(bundle=runtime.chat, system_prompt='synthetic',
            user_prompt='synthetic', temperature=0, json_mode=True, native_tool_choice='required',
            native_tools=[{'type': 'function', 'function': {'name': 'probe_noop',
                          'parameters': {'type': 'object', 'properties': {}}}}])
        assert payload['tools'][0]['function']['name'] == 'probe_noop'
        assert payload['tool_choice'] == 'required' and 'response_format' not in payload
    finally:
        if scope == 'session':
            runtime.close()


@pytest.mark.parametrize('scope', ['global', 'session'])
def test_catalog_hit_without_provider_declaration_is_still_rejected(gateway, scope):
    controls, configure = gateway
    selected = configure(False)
    before = dict(os.environ)
    with pytest.raises(ValueError, match='model_native_tools_unsupported'):
        controls.apply(selected) if scope == 'global' else controls.create_runtime(selected)
    assert dict(os.environ) == before
    assert controls.selection is None and not controls.path.exists()


def test_session_policy_is_frozen_and_does_not_inherit_other_models(gateway):
    controls, configure = gateway
    selected = configure(True)
    first = controls.create_runtime(selected)
    try:
        configure(False)
        before = dict(os.environ)
        with pytest.raises(ValueError, match='model_native_tools_unsupported'):
            controls.create_runtime(selected)
        assert first.chat_supports_native_tools()
        assert dict(os.environ) == before
    finally:
        first.close()


@pytest.mark.parametrize('scope', ['global', 'session'])
def test_http_selection_builds_real_runtime_with_declared_tools(gateway, tmp_path, scope):
    from fastapi.testclient import TestClient
    from shinku.agent_runtime.demo import demo_service
    from shinku.angelos.app import create_angelos_app
    from shinku.angelos.host import ServiceHost
    controls, configure = gateway
    selected = configure(True)
    service, tool, base = demo_service(tmp_path/'service')
    host = ServiceHost(service, models=controls)
    try:
        with TestClient(create_angelos_app(tmp_path/'ui', host=host)) as client:
            client.headers['x-angelos-token'] = client.get('/angelos/api/bootstrap').json()['token']
            if scope == 'session':
                cid = client.post('/angelos/api/conversations', json={'workspaceId': 'default'}).json()['conversation']['id']
                path = f'/angelos/api/conversations/{cid}/model'
            else:
                path = '/angelos/api/models/select'
            response = client.post(path, json=selected)
            assert response.status_code == 200, response.text
            assert response.json()['models']['selected'] == selected
            if scope == 'session':
                raw = host.session_models.entries[cid][1].profile.runtime.runtime
                assert raw.chat_supports_native_tools()
                assert controls.selection is None
            else:
                assert host.model == selected['modelId']
            assert tool.calls == 0 and not service._sessions
    finally:
        service.coordinator.shutdown(wait=True)
        host.session_models.close()
        service.task_store.close()
