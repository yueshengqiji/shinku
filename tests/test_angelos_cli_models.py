"""模型目录的真实终端入口与显式选择范围；不用生成请求冒充账号验证。"""
from types import SimpleNamespace

import pytest

from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.model_catalog import model_command
from test_angelos_controls import controls
from test_angelos_cli import server_at
from test_angelos_cli_terminal import terminal


def test_models_command_reads_real_host_without_submitting_task(tmp_path, controls):
    controls.refresh('deepseek')
    with server_at(tmp_path/'host', models=controls) as (url, bench, _, _, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> '); send('/models deepseek\n')
            until('deepseek/deepseek-fixture'); until('你> ')
            send('/model\n'); until('deepseek-fixture'); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        assert not runtime.calls and bench.store.conversation_summaries() == []


class CatalogClient:
    def __init__(self):
        self.reads, self.writes = [], []
    def get(self, path, **query):
        self.reads.append((path, query))
        return {'models': {'available': True, 'selected': {}, 'providers': [
            {'id': name, 'configured': True, 'models': [{'id': 'same'}, {'id': name+'-only'}]}
            for name in ('one', 'two')]}}
    def post(self, path, payload):
        self.writes.append((path, payload))
        return {'models': {'selected': payload}}


@pytest.mark.parametrize('cid', [None, 'conversation'])
def test_filtered_indices_select_only_visible_model_in_current_scope(cid):
    client = CatalogClient(); session = SimpleNamespace(client=client)
    model_command(session, cid, '/models', 'two')
    model_command(session, cid, '/model', '2')
    expected = '/conversations/conversation/model' if cid else '/models/select'
    assert client.writes == [(expected, {'providerId': 'two', 'modelId': 'two-only', 'effort': 'auto'})]
    assert client.reads[-1] == ('/models', {'conversationId': cid} if cid else {})


def test_ambiguous_names_and_unseen_indices_never_write():
    client = CatalogClient(); session = SimpleNamespace(client=client)
    for target in ('same', '1', 'missing'):
        with pytest.raises(CLIError):
            model_command(session, None, '/model', target)
    model_command(session, None, '/models', '')
    with pytest.raises(CLIError):
        model_command(session, 'other-conversation', '/model', '1')
    assert not client.writes


class RefreshClient(CatalogClient):
    def __init__(self, error=None):
        super().__init__()
        self.error = error
        self.refreshed = False
    def post(self, path, payload):
        if path != '/models/refresh':
            return super().post(path, payload)
        self.writes.append((path, payload))
        if self.error:
            raise CLIError(self.error)
        self.refreshed = True
        return {'models': {}}
    def get(self, path, **query):
        data = super().get(path, **query)
        if self.refreshed:
            data['models']['providers'][1]['models'] = [{'id': 'fresh-model'}]
            data['models']['providers'][1]['discovered'] = True
        return data


def test_refresh_reloads_scoped_catalog_and_replaces_numbered_choices(capsys):
    client = RefreshClient(); session = SimpleNamespace(client=client)
    model_command(session, 'c', '/models', 'two')
    model_command(session, 'c', '/models', '--refresh two')
    assert client.writes == [('/models/refresh', {'providerId': 'two'})]
    assert session._visible_models['rows'] == [{'providerId': 'two', 'modelId': 'fresh-model', 'effort': 'auto'}]
    assert client.reads[-1] == ('/models', {'conversationId': 'c'})
    output = capsys.readouterr()
    assert '目录刷新成功' in output.err and '本客户端确认时间' in output.err


@pytest.mark.parametrize('error', ['model_discovery_failed', 'model_change_busy', 'submission_unknown'])
def test_refresh_failure_preserves_old_list_but_invalidates_indices(error, capsys):
    client = RefreshClient(error); session = SimpleNamespace(client=client)
    model_command(session, None, '/models', 'two')
    with pytest.raises(CLIError, match='刷新失败'):
        model_command(session, None, '/models', '--refresh two')
    assert client.writes == [('/models/refresh', {'providerId': 'two'})]
    assert session._visible_models == {} and not client.refreshed
    output = capsys.readouterr()
    assert '陈旧' in output.err and 'two/two-only' in output.err
    with pytest.raises(CLIError):
        model_command(session, None, '/model', '1')
    assert len(client.writes) == 1


def test_refresh_requires_exact_configured_provider_without_writing():
    client = RefreshClient(); session = SimpleNamespace(client=client)
    for argument in ('--refresh', '--refresh missing', '--refresh two extra'):
        with pytest.raises(CLIError):
            model_command(session, None, '/models', argument)
    assert not client.writes


def test_refresh_command_updates_real_host_cache_without_model_generation(tmp_path, controls):
    probes = []
    def probe(settings):
        probes.append(settings.provider_id)
        return [{'id': 'fresh-fixture-model', 'effortLevels': []}]
    controls.probe = probe
    selected = dict(controls.snapshot()['selected'])
    with server_at(tmp_path/'host', models=controls) as (url, bench, _, _, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> '); send('/models --refresh deepseek\n')
            until('目录刷新成功：deepseek')
            until('当前选择已不在供应商目录中'); until('deepseek/fresh-fixture-model'); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        assert probes == ['deepseek'] and not runtime.calls
        assert controls.snapshot()['selected'] == selected
        assert controls.validate({'providerId': 'deepseek', 'modelId': 'fresh-fixture-model', 'effort': 'auto'})
        assert bench.store.conversation_summaries() == []


def test_models_list_shows_badge_and_filters_by_it_without_changing_selection(capsys):
    class BadgeClient(CatalogClient):
        def get(self, path, **query):
            data = super().get(path, **query)
            data['models']['providers'][0]['models'] = [
                {'id': 'same'}, {'id': 'one-only', 'badge': {'text': '1214', 'tone': 'info'}}]
            return data
    client = BadgeClient(); session = SimpleNamespace(client=client)
    model_command(session, None, '/models', '1214')
    output = capsys.readouterr()
    assert 'one/one-only [1214]' in output.err and 'one/same' not in output.err
    model_command(session, None, '/model', '1')
    assert client.writes == [('/models/select', {'providerId': 'one', 'modelId': 'one-only', 'effort': 'auto'})]
