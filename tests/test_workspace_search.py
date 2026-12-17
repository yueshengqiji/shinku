"""搜索扫描完整性及真实文件授权回归；使用合成项目，不访问正式数据。"""
import hashlib
import json

import pytest

from test_workspace_tools import setup, run, updates, context


def test_large_workspace_and_file_do_not_stop_before_target(setup):
    root, tools = setup
    # 一个超过旧4MiB单文件限制的文件，再加超过旧16MiB总量的资料。
    for n in range(5):
        (root / f'a{n}.txt').write_text('x' * (4 * 1024 * 1024) + '\n')
    target = root / 'z_project' / 'src' / 'learning'
    target.mkdir(parents=True)
    (target / 'plugin.py').write_text('class LearningPlugin: pass\n')
    result = updates(run(tools, 'search', {'query': 'learningplugin'}))
    assert result['scan_complete'] and not result['scan_bounded']
    assert result['scanned_bytes'] > 20 * 1024 * 1024
    assert result['matches'][0]['path'] == 'z_project/src/learning/plugin.py'
    assert result['skipped_counts'] == {}


def test_directory_enumeration_has_no_hidden_10001_cutoff(setup):
    root, tools = setup
    for n in range(10003):
        (root / f'{n:05}.txt').touch()
    result = updates(run(tools, 'search', {'query': '.txt', 'mode': 'path', 'limit': 1}))
    assert result['total_matches'] == 10003 and result['scan_complete']
    last = updates(run(tools, 'search', {'query': '.txt', 'mode': 'path', 'offset': 10002,
                                        'snapshot': result['snapshot']}))
    assert last['matches'] == [{'path': '10002.txt', 'kind': 'file'}]
    assert last['next_offset'] is None


def test_more_than_2000_matches_are_pageable_across_files(setup):
    root, tools = setup
    for name in ('a', 'b'):
        (root / name).write_text('hit\n' * 1500)
    first = updates(run(tools, 'search', {'query': 'hit', 'limit': 100}))
    assert first['total_matches'] == 3000 and len(first['matches']) == 100
    middle = updates(run(tools, 'search', {'query': 'hit', 'offset': 1499, 'limit': 3,
                                          'snapshot': first['snapshot']}))
    assert [(m['path'], m['line']) for m in middle['matches']] == [('a', 1500), ('b', 1), ('b', 2)]
    last = updates(run(tools, 'search', {'query': 'hit', 'offset': 2999, 'snapshot': first['snapshot']}))
    assert len(last['matches']) == 1 and last['next_offset'] is None


def test_large_line_chunk_boundary_unicode_and_line_numbers(setup, monkeypatch):
    from shinku.tools import workspace_search
    monkeypatch.setattr(workspace_search, 'CHUNK', 7)
    root, tools = setup
    raw = ('123456\r\n中文STRAßE\rthird\n' + 'x' * 1000 + 'STRASSE').encode()
    (root / 'unicode.txt').write_bytes(raw)
    result = updates(run(tools, 'search', {'query': 'strasse'}))
    assert [m['line'] for m in result['matches']] == [2, 4]
    assert result['matches'][1]['omitted_chars'] == 607
    assert all(m['sha256'] == hashlib.sha256(raw).hexdigest() for m in result['matches'])


@pytest.mark.parametrize('absolute', [False, True])
def test_subdirectory_case_and_path_discovery(setup, absolute):
    root, tools = setup
    (root / 'project' / 'Learning').mkdir(parents=True)
    (root / 'project' / 'Learning' / 'Plugin.py').write_text('LearningPlugin\n')
    (root / 'outside').write_text('LearningPlugin\n')
    path = str(root / 'project') if absolute else 'project'
    args = {'path': path, 'query': 'learningplugin'}
    result = updates(run(tools, 'search', args))
    assert len(result['matches']) == 1 and result['search_scope']['path'] == 'project'
    assert not updates(run(tools, 'search', {**args, 'ignore_case': False}))['matches']
    found = updates(run(tools, 'search', {'path': path, 'mode': 'path', 'query': 'learning'}))
    assert found['matches'][0] == {'path': 'project/Learning', 'kind': 'directory'}
    assert found['matches'][1]['kind'] == 'file'


@pytest.mark.parametrize('change', ['content', 'directory', 'case', 'path', 'query', 'glob'])
def test_snapshot_binds_scope_options_and_content(setup, change):
    root, tools = setup
    (root / 'sub').mkdir()
    (root / 'sub' / 'x').write_text('hit\nhit')
    args = {'query': 'hit'}
    first = updates(run(tools, 'search', args))
    if change == 'content': (root / 'sub' / 'x').write_text('hit\nhit\nhit')
    if change == 'directory': (root / 'added').write_text('hit')
    if change == 'case': args['ignore_case'] = False
    if change == 'path': args['path'] = 'sub'
    if change == 'query': args['query'] = 'hi'
    if change == 'glob': args['glob'] = '*.py'
    result = run(tools, 'search', {**args, 'offset': 1, 'snapshot': first['snapshot']})
    assert result.status == 'error' and 'search_snapshot_changed_restart' in str(result)


@pytest.mark.parametrize('absolute', [False, True])
def test_explicit_file_search_scans_only_target_and_supports_paging(setup, absolute):
    root, tools = setup
    (root / 'docs').mkdir()
    target = root / 'docs' / 'plan.md'
    target.write_text('条目 A\n其他\n条目 A\n')
    (target.parent / 'other.md').write_text('条目 A\n')
    path = str(target) if absolute else 'docs/plan.md'
    args = {'path': path, 'query': '条目 A', 'mode': 'content', 'limit': 1}
    first = updates(run(tools, 'search', args))
    assert first['scan_complete'] and first['scanned_files'] == 1
    assert first['total_matches'] == 2 and first['next_offset'] == 1
    assert [(m['path'], m['line']) for m in first['matches']] == [('docs/plan.md', 1)]
    second = updates(run(tools, 'search', {**args, 'offset': 1, 'snapshot': first['snapshot']}))
    assert [(m['path'], m['line']) for m in second['matches']] == [('docs/plan.md', 3)]
    located = updates(run(tools, 'search', {'path': path, 'query': 'plan.md', 'mode': 'path'}))
    assert located['matches'] == [{'path': 'docs/plan.md', 'kind': 'file'}]


@pytest.mark.parametrize('mode', ['content', 'path'])
@pytest.mark.parametrize('glob', ['plan.md', 'docs/plan.md'])
def test_search_glob_accepts_basename_and_workspace_relative_path(setup, mode, glob):
    root, tools = setup
    (root / 'docs').mkdir()
    for name in ('plan.md', 'other.md'):
        (root / 'docs' / name).write_text('plan\n')
    result = updates(run(tools, 'search', {'path': 'docs', 'mode': mode, 'query': 'plan', 'glob': glob}))
    assert result['scan_complete']
    assert [row['path'] for row in result['matches']] == ['docs/plan.md']


def test_explicit_file_search_rejects_missing_excluded_sensitive_and_link_targets(setup):
    root, tools = setup
    (root / 'private').mkdir()
    (root / 'private' / 'report.md').write_text('SAMPLE')
    (root / 'credentials.json').write_text('SAMPLE')
    (root / 'linked.md').symlink_to(root / 'credentials.json')
    for path, code in [('missing.md', 'search_path_not_found'),
                       ('private/report.md', 'search_path_excluded'),
                       ('credentials.json', 'sensitive_path_blocked'),
                       ('linked.md', 'search_path_unsupported')]:
        result = run(tools, 'search', {'path': path, 'query': 'SAMPLE'})
        assert result.status == 'error' and code in str(result)
        assert 'matches' not in result.data.get('state_updates', {})


@pytest.mark.parametrize('path', ['../other', '/etc', '.git', 'private', 'private/sub', '.hidden', 'missing', 'link'])
def test_search_start_keeps_exclusions_and_no_symlink_escape(setup, path):
    root, tools = setup
    for name in ('.git', 'private', '.hidden'):
        (root / name).mkdir(); (root / name / 'secret').write_text('SECRET')
    outside = root.parent / (root.name + '-outside')
    outside.mkdir(); (outside / 'secret').write_text('SECRET')
    (root / 'link').symlink_to(outside, target_is_directory=True)
    result = run(tools, 'search', {'path': path, 'query': 'SECRET'})
    assert result.status == 'error' and 'SECRET' not in str(result)


def test_skip_diagnostics_are_compact_and_do_not_hide_later_match(setup):
    root, tools = setup
    for n in range(30): (root / f'a{n}').write_bytes(b'\x00binary')
    (root / 'z').write_text('hit')
    result = updates(run(tools, 'search', {'query': 'hit'}))
    assert result['matches'][0]['path'] == 'z'
    assert result['skipped_counts'] == {'binary_file': 30}
    assert len(result['skipped_examples']) == 5 and not result['scan_complete']
    assert result['search_status'] == 'completed_with_skips'


def test_revocation_mid_file_aborts_instead_of_returning_partial_success(setup, monkeypatch):
    root, tools = setup
    (root / 'x').write_text('hit\n' * 100000)
    access = tools['workspace_search'].access
    original = access.authorize
    calls = []
    def authorize(ctx, write):
        calls.append(1)
        return len(calls) < 7 and original(ctx, write)
    monkeypatch.setattr(access, 'authorize', authorize)
    result = run(tools, 'search', {'query': 'hit'})
    assert result.status == 'error' and 'workspace_not_authorized' in str(result)
    assert 'matches' not in result.data.get('state_updates', {})


def test_invalid_case_and_large_offset_validation(setup):
    _, tools = setup
    assert run(tools, 'search', {'query': 'x', 'ignore_case': 'false'}).status == 'error'
    assert tools['workspace_search'].normalize_call({'query': 'x', 'offset': 100001}) is not None


@pytest.mark.parametrize('mode', ['content', 'symbol', 'map'])
def test_real_workbench_routes_scoped_search_then_reads_target(tmp_path, mode):
    from test_angelos_workspace_tools import workbench, conversation, send, call, final
    from test_angelos import wait
    root = tmp_path / 'project'; root.mkdir()
    (root / 'nested').mkdir(); (root / 'nested' / 'plugin.py').write_text('# fixture\nclass LearningPlugin: pass\n')
    def respond(kw, count, service):
        if count == 1:
            if mode == 'map':
                return call('search', mode='map', path='nested')
            return call('search', mode=mode, path='nested', query='learningplugin', ignore_case=True)
        if count == 2:
            after_key = kw['user_prompt'].split('"matches": ', 1)[1]
            matches, _ = json.JSONDecoder().raw_decode(after_key)
            hit, = matches
            if mode in {'symbol', 'map'}:
                assert hit['symbol'] == 'LearningPlugin' and hit['kind'] == 'class'
            return call('read_lines', path=hit['path'], start_line=hit['line'], line_count=1)
        assert 'class LearningPlugin: pass' in kw['user_prompt']
        return final()
    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, root); send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed'
        assert [e['tool'] for e in result['evidence']] == ['workspace_search', 'workspace_read_lines']
        assert len(calls) == 3 and host.permissions.level == 'he'


def test_symbol_definitions_import_aliases_and_unresolved_attribute_calls(setup):
    root, tools = setup
    source = ('from .worker import (\n    run as dispatch,\n)\n'
              'class First:\n    async def run(self):\n        dispatch()\n'
              'class Second:\n    def run(self):\n        get_worker().run()\n'
              '# run() in a comment\nlabel = "def run():"\n')
    (root / 'entry.py').write_text(source)
    args = {'query': 'RUN', 'mode': 'symbol', 'path': 'entry.py'}

    def matches(**changes):
        return updates(run(tools, 'search', {**args, **changes}))['matches']

    rows = matches()
    assert [(r['line'], r['kind'], r['symbol'], r['scope']) for r in rows] == [
        (2, 'import', '.worker.run', ''), (5, 'async_function', 'First.run', 'First'),
        (8, 'function', 'Second.run', 'Second'), (9, 'attribute_call', '.run', 'Second.run')]
    assert rows[0]['alias'] == 'dispatch'
    assert {r['sha256'] for r in rows} == {hashlib.sha256(source.encode()).hexdigest()}
    assert [r['kind'] for r in matches(query='dispatch')] == ['import', 'call']
    assert [r['line'] for r in matches(query='First.run')] == [5]
    assert [r['kind'] for r in matches(query='First')] == ['class']
    assert not matches(ignore_case=False)


def test_symbol_locations_match_read_lines_and_snapshot_changes(setup):
    root, tools = setup
    path = root / 'sample.pyi'
    # read_lines 也把字符串中的 Unicode 行分隔符计作新行。
    raw = "note = 'before\u2028after'\r\ndef index(): ...\r\nindex()\r\n"
    path.write_bytes(raw.encode('utf-8-sig'))
    args = {'mode': 'symbol', 'query': 'index', 'path': path.name, 'limit': 1}
    page = updates(run(tools, 'search', args))
    line = page['matches'][0]['line']
    assert updates(run(tools, 'read_lines', {'path': path.name, 'start_line': line, 'line_count': 1}))['text'].startswith('def index')
    following = {**args, 'offset': page['next_offset'], 'snapshot': page['snapshot']}
    assert updates(run(tools, 'search', following))['matches'][0]['line'] == line + 1
    path.write_text('\n' + raw)
    assert 'search_snapshot_changed_restart' in str(run(tools, 'search', following))
    assert updates(run(tools, 'search', args))['matches'][0]['line'] == line + 1


def test_symbol_bounds_directory_enumeration_then_supports_complete_search(setup, monkeypatch):
    from shinku.tools import workspace_search
    root, tools = setup
    for i in range(8):
        (root / f'm{i}.py').write_text('def target(): pass\n')
    monkeypatch.setattr(workspace_search, 'QUICK_ENTRIES', 3)
    args = {'mode': 'symbol', 'query': 'target'}
    short = updates(run(tools, 'search', args))
    assert short['search_status'] == 'partial' and short['scanned_entries'] == 3
    assert short['snapshot'] is short['total_matches'] is None and not short['scan_complete']
    assert len(short['matches']) == short['scanned_files'] == 3
    full = updates(run(tools, 'search', {**args, 'complete': True, 'limit': 1}))
    assert full['scan_complete'] and full['total_matches'] == 8 and full['next_offset'] == 1
    assert full['matches'][0]['path'] == 'm0.py'


def test_symbol_search_skips_invalid_files_and_excluded_sources(setup):
    root, tools = setup
    for name in ('project', 'private', 'environment'):
        (root / name).mkdir()
        (root / name / 'a.py').write_text('def target(): pass')
    (root / 'environment' / 'pyvenv.cfg').touch()
    (root / 'broken.py').write_text('def target(')
    (root / 'id_rsa_fixture.py').write_text('def target(): pass')
    (root / 'linked.py').symlink_to(root / 'private/a.py')
    args = {'mode': 'symbol', 'query': 'target', 'complete': True}
    result = updates(run(tools, 'search', args))
    assert [r['path'] for r in result['matches']] == ['project/a.py']
    assert result['search_status'] == 'completed_with_skips'
    assert result['skipped_counts'] == {'python_parse_failed': 1, 'sensitive_path_blocked': 1}
    assert run(tools, 'search', {**args, 'path': 'private/a.py'}).status == 'error'
    assert run(tools, 'search', {**args, 'path': 'linked.py'}).status == 'error'


@pytest.mark.parametrize('mode', ['symbol', 'map'])
def test_symbol_scan_honors_revocation_during_ast_walk(mapped_workspace, monkeypatch, mode):
    root, tools = mapped_workspace
    (root / 'sample.py').write_text('target()\n' * 1000)
    access = tools['workspace_search'].access
    authorize = access.authorize
    checks = 0

    def revoke(ctx, write):
        nonlocal checks
        checks += 1
        return checks < 8 and authorize(ctx, write)

    monkeypatch.setattr(access, 'authorize', revoke)
    result = run(tools, 'search', {'path': 'sample.py', 'query': 'target', 'mode': mode})
    assert result.status == 'error' and 'workspace_not_authorized' in str(result)
    assert 'matches' not in result.data.get('state_updates', {})


@pytest.mark.parametrize('mode', ['symbol', 'map'])
def test_external_symbol_scope_and_paging_follow_authorized_root(mapped_workspace, tmp_path_factory, mode):
    root, tools = mapped_workspace
    one = tmp_path_factory.mktemp('first')
    two = tmp_path_factory.mktemp('second')
    for directory in (one, two):
        (directory / 'example.py').write_text('def probe(): pass\nprobe()\n')
    args = {'mode': mode, 'query': 'probe', 'path': str(one), 'limit': 1}
    tool = tools['workspace_search']
    assert run(tools, 'search', args).status == 'error'
    tool.access.allow_external_read = True
    page = updates(run(tools, 'search', args))
    assert page['matches'][0]['path'] == str(one / 'example.py')
    second = {**args, 'offset': 1, 'snapshot': page['snapshot']}
    kinds = [page['matches'][0]['kind'], updates(run(tools, 'search', second))['matches'][0]['kind']]
    assert kinds == (['call', 'function'] if mode == 'map' else ['function', 'call'])
    assert 'search_snapshot_changed_restart' in str(run(tools, 'search', {**second, 'path': str(two)}))
    assert updates(run(tools, 'search', {**args, 'path': str(one / 'example.py')}))['total_matches'] == 2
    (one / 'link.py').symlink_to(two / 'example.py')
    assert run(tools, 'search', {**args, 'path': str(one / 'link.py')}).status == 'error'


@pytest.fixture
def mapped_workspace(setup):
    from shinku.tools.workspace import WorkspaceTool
    root, tools = setup
    ordinary = tools['workspace_search']
    assert 'map' not in ordinary.tool_metadata().input_schema['properties']['mode']['enum']
    assert ordinary.normalize_call({'mode': 'map', 'query': 'observer'}) is None
    tools['workspace_search'] = WorkspaceTool(ordinary.access, 'search', python_map=True)
    return root, tools


def test_map_browse_then_rank_bindings_or_calls_across_files(mapped_workspace):
    root, tools = mapped_workspace
    (root / 'a.py').write_text('class Screen:\n    def start(self):\n'
                               '        self.observer = None\n        self.observer()\n')
    (root / 'z.py').write_text('def attach(page, live):\n    page.observer = lambda: live.observe()\n')
    args = {'mode': 'map', 'path': '.', 'limit': 1}
    browse = updates(run(tools, 'search', args))
    assert browse['matches'][0]['symbol'] == 'Screen' and browse['total_matches'] == 3
    assert not browse['read_complete'] and browse['search_scope']['focus'] == 'overview'

    args.update(query='observer')
    first = updates(run(tools, 'search', args))
    hit, = first['matches']
    assert (hit['path'], hit['line'], hit['rhs_symbol']) == ('z.py', 2, 'live.observe')
    assert hit['weight'] == 3 and '绑定' in hit['reason'] and '短名' in hit['reason']
    assert hit['sha256'] == hashlib.sha256((root / hit['path']).read_bytes()).hexdigest()
    second = {**args, 'offset': first['next_offset'], 'snapshot': first['snapshot']}
    assert updates(run(tools, 'search', second))['matches'][0]['kind'] == 'attribute_call'
    calls = updates(run(tools, 'search', {**args, 'focus': 'calls'}))
    assert calls['matches'][0]['symbol'] == 'self.observer'
    assert '类型待核实' in calls['matches'][0]['reason']
    assert 'search_snapshot_changed_restart' in str(run(tools, 'search', {**second, 'focus': 'calls'}))
    (root / 'z.py').write_text('def attach(): pass\n')
    assert 'search_snapshot_changed_restart' in str(run(tools, 'search', second))


def test_map_boundaries_and_invalid_query_modes(mapped_workspace, monkeypatch):
    from shinku.tools import workspace_search
    root, tools = mapped_workspace
    for i in range(6):
        (root / f'entry{i}.py').write_text('def entry(): pass\n')
    monkeypatch.setattr(workspace_search, 'QUICK_ENTRIES', 2)
    args = {'mode': 'map'}
    partial = updates(run(tools, 'search', args))
    assert partial['search_status'] == 'partial' and partial['total_matches'] is None
    (root / 'bad.py').write_text('def ')
    (root / 'private').mkdir()
    (root / 'private' / 'secret.py').write_text('class Secret: pass')
    (root / 'link.py').symlink_to(root / 'private' / 'secret.py')
    result = updates(run(tools, 'search', {**args, 'complete': True}))
    assert result['total_matches'] == 6 and result['skipped_counts'] == {'python_parse_failed': 1}
    for invalid in ({'mode': 'symbol'}, {'mode': 'content'}, {**args, 'focus': 'calls'},
                    {'query': 'entry', 'focus': 'bindings'}, {**args, 'path': 'private/secret.py'},
                    {**args, 'path': 'link.py'}):
        assert run(tools, 'search', invalid).status == 'error'


def test_map_explicit_assignment_preserves_receiver_without_guessing_type(mapped_workspace):
    root, tools = mapped_workspace
    (root / 'x.py').write_text('box.handler()\nother.handler: Handler = producer.run\n')
    args = {'mode': 'map', 'query': 'handler'}
    bound, called = updates(run(tools, 'search', args))['matches']
    assert (bound['symbol'], bound['rhs_symbol'], bound['kind']) == (
        'other.handler', 'producer.run', 'reference_assignment')
    assert called['symbol'] == 'box.handler' and '短名' in called['reason']
    assert updates(run(tools, 'search', {**args, 'query': 'other.handler'}))['matches'][0]['reason'] == '把源码中的名称赋给目标'


def test_map_keeps_offset_across_large_weight_groups(mapped_workspace):
    root, tools = mapped_workspace
    (root / 'x.py').write_text('x.cb = None\nx.cb()\nx.cb = lambda: f()\n' * 10)
    args = {'mode': 'map', 'query': 'cb', 'limit': 4}
    first = updates(run(tools, 'search', args))
    result = updates(run(tools, 'search', {**args, 'offset': 8, 'snapshot': first['snapshot']}))
    assert [r['weight'] for r in result['matches']] == [3, 3, 2, 2]
    assert [r['line'] for r in result['matches']] == [27, 30, 2, 5]


@pytest.mark.parametrize('query', ['*.h', '*'])
def test_literal_path_miss_does_not_mean_empty_workspace(setup, query):
    root, tools = setup
    for filename in ['entry.h', 'entry.cpp', 'main.cpp', 'README', 'a', 'b', 'c']:
        (root / filename).touch()
    missed = updates(run(tools, 'search', {'mode': 'path', 'query': query}))
    assert missed['matches'] == [] and missed['scanned_entries'] == 7
    assert '不能说明目录为空' in missed['guidance'] and 'glob' in missed['guidance']
    found = updates(run(tools, 'search', {'mode': 'path', 'query': '.h', 'glob': '*.h'}))
    assert found['matches'] == [{'path': 'entry.h', 'kind': 'file'}]


def test_workbench_quick_path_miss_explains_literal_query(tmp_path):
    from test_angelos_workspace_tools import workbench, conversation, send, call, final
    from test_angelos import wait
    root = tmp_path / 'headers'
    root.mkdir()
    (root / 'util.h').touch()

    def respond(kw, count, service):
        if count == 1:
            return call('search', mode='path', query='*.h')
        if count == 2:
            return call('search', mode='path', query='.h', glob='*.h')
        return final()

    with workbench(tmp_path, respond) as (client, _, _, calls):
        cid = conversation(client, root)
        send(client, cid)
        assert wait(client, cid)['turns'][-1]['view']['status'] == 'completed'
        assert '不能说明目录为空' in calls[1]['user_prompt']
        assert 'util.h' in calls[2]['user_prompt']
