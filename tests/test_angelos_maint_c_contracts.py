"""C2 通用契约迁移验收：固定旧提示、真实注册表和宿主无关导入。

用例先在固定旧版本运行，再在公共入口运行；元数据替身只枚举能力边界，
文件能力使用实际 WorkspaceTool。执行/恢复/送达由既有整链路用例验收。
"""

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from shinku.agent.loop import AgentDecision
from shinku.agent.task_state import TaskContractError
from shinku.agent_runtime import task_contracts as contracts
from shinku.agent_runtime.demo import DemoFileTool
from shinku.tools.invocation import ToolInvocation
from shinku.tools.registry import ToolRegistry
from shinku.tools.workspace import build_workspace_tools


def dependencies(registry):
    deps = SimpleNamespace(registry_handlers=registry.view)
    deps.task_effect_catalog = lambda: contracts.task_effect_catalog(deps=deps)
    return deps


def requirement(effect, targets=(), **extra):
    return {'id': 'r1', 'description': '合成契约条件', 'effect': effect,
            'targets': list(targets), 'checks': {}, **extra}


def task_for(rows, message=''):
    return {'contract': {'goal': '合成目标', 'deliverables': [], 'scope': [], 'requirements': rows},
            'requests': [{'text': message}]}


def test_guidance_matches_frozen_pre_extraction_bytes():
    # a1f7b35 的原函数返回值，避免以新旧别名互相比较充当提示等价证据。
    raw = contracts.task_guidance().encode('utf-8')
    assert len(raw) == 6172
    assert hashlib.sha256(raw).hexdigest() == '993f3acc125fd230c5c0ae173651df09689159d046258af9255a2ff9987b8f9e'


@pytest.mark.parametrize('name', [
    'task_guidance', 'validate_task_effects', 'task_target_coverage_gaps', 'task_effect_catalog',
])
def test_qq_legacy_entry_is_the_same_public_function(name):
    from shinku.qq import task_contracts as legacy
    assert getattr(legacy, name) is getattr(contracts, name)
    assert getattr(legacy, name).__module__ == 'shinku.agent_runtime.task_contracts'


def test_public_contracts_load_and_run_with_all_qq_imports_blocked(tmp_path):
    src = Path(contracts.__file__).resolve().parents[2]
    code = textwrap.dedent('''
        import importlib.abc
        import pathlib
        import sys
        from types import SimpleNamespace
        class NoQQ(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'shinku.qq' or fullname.startswith('shinku.qq.'):
                    raise AssertionError('public contract imported QQ: ' + fullname)
        sys.meta_path.insert(0, NoQQ())
        def audit(event, args):
            if event == 'socket.connect':
                raise AssertionError('independent import must not connect')
        sys.addaudithook(audit)
        from shinku.agent_runtime import task_contracts as c
        from shinku.agent.loop import AgentDecision
        assert pathlib.Path(c.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()
        deps = SimpleNamespace(registry_handlers=lambda: {}, task_effect_catalog=lambda: {})
        assert c.task_guidance()
        assert c.task_effect_catalog(deps=deps) == {}
        contract = {'requirements': []}
        assert c.validate_task_effects(contract, deps=deps) is None
        assert c.task_target_coverage_gaps({'contract': contract}, AgentDecision.final(''), deps=deps) == []
        assert not any(n == 'shinku.qq' or n.startswith('shinku.qq.') for n in sys.modules)
        print('QQ_IMPORTS_BLOCKED_OK')
    ''')
    result = subprocess.run([sys.executable, '-c', code, contracts.__file__], cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(src), 'SHINKU_ENV_FILE': '/dev/null'},
        text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'QQ_IMPORTS_BLOCKED_OK'


def test_real_registry_catalog_is_live_without_execution_or_handler_mutation(tmp_path):
    authorizations = []
    tools = build_workspace_tools(tmp_path, authorize=lambda *args: authorizations.append(args) or False)
    registry = ToolRegistry({tool.tool_type: tool for tool in tools})
    deps = dependencies(registry)
    expected = {
        'workspace_search': ['tool:workspace_search'],
        'workspace_read_lines': ['read', 'tool:workspace_read_lines', 'local_answer'],
        'workspace_preview_patch': ['tool:workspace_preview_patch'],
        'workspace_apply_patch': ['write'],
    }
    assert deps.task_effect_catalog() == expected
    writer = DemoFileTool(tmp_path)
    registry.register(writer)
    expected['demo_file'] = ['write']
    assert deps.task_effect_catalog() == expected
    # 调用方修改一次返回值，不能污染下次目录或真实工具的能力声明。
    deps.task_effect_catalog()['workspace_read_lines'].append('send')
    assert deps.task_effect_catalog() == expected
    contract = task_for([requirement(effect) for effect in (
        'read', 'local_answer', 'tool:workspace_search', 'write')])['contract']
    assert contracts.validate_task_effects(contract, deps=deps) is None
    with pytest.raises(TaskContractError, match='^named_tool_condition_requires_observation_tool$'):
        contracts.validate_task_effects(task_for([requirement('tool:demo_file')])['contract'], deps=deps)
    reader = registry.get('workspace_read_lines')
    assert registry.unregister('workspace_read_lines', expected=reader)
    assert 'workspace_read_lines' not in deps.task_effect_catalog()
    for effect, error in [('read', 'read_condition_requires_observation_tool'),
                          ('local_answer', 'local_answer_requires_registered_file_reader')]:
        with pytest.raises(TaskContractError, match='^' + error + '$'):
            contracts.validate_task_effects(task_for([requirement(effect)])['contract'], deps=deps)
    assert reader.agent_completion_effects == ('read',)
    assert writer.calls == 0 and not writer.path.exists() and authorizations == []


class CapabilityOnly:
    """只供声明资格的合成 handler；误触发执行立即失败。"""

    tool_type = 'fixture'

    def __init__(self, **capabilities):
        self.__dict__.update(capabilities)

    def normalize_call(self, call):
        return dict(call)

    def execute(self, *, call, context):
        raise AssertionError('contract preflight cannot execute tools')


READ = {'agent_permission_class': 'read', 'agent_completion_effects': ('read',),
        'agent_verify_result': lambda **kwargs: {}}
SELECTOR = {'target_selector': {'kind': 'file_name', 'value': 'sample.txt'}}


@pytest.mark.parametrize('effect,capabilities,extra,error', [
    ('command_run', {}, {}, 'command_run_requires_registered_executor'),
    ('command_run', {'agent_completion_effects': ('command_run',)}, {}, None),
    ('local_answer', READ, {}, 'local_answer_requires_registered_file_reader'),
    ('local_answer', {**READ, 'agent_local_answer_source': True}, {}, None),
    ('local_answer', {**READ, 'agent_local_answer_source': True, 'agent_completion_effects': ('read', 'write')}, {}, 'local_answer_requires_registered_file_reader'),
    ('history_answer', {'agent_history_answer_source': 1}, {}, 'history_answer_requires_registered_history_reader'),
    ('history_answer', {'agent_history_answer_source': True}, {}, None),
    ('read', READ, {}, None),
    ('read', {**READ, 'agent_verify_result': None}, {}, 'read_condition_requires_observation_tool'),
    ('read', {**READ, 'agent_permission_class': 'change', 'agent_progress_class': 'observe'}, {}, 'read_condition_requires_observation_tool'),
    ('tool:fixture', {'agent_permission_class': 'read'}, {}, None),
    ('tool:fixture', {'agent_progress_class': 'observe'}, {}, None),
    ('tool:fixture', {'agent_permission_class': 'change'}, {}, 'named_tool_condition_requires_observation_tool'),
    ('tool:fixture', {**READ, 'agent_completion_effects': ('read', 'write')}, {}, 'named_tool_condition_requires_observation_tool'),
    ('tool:fixture', {**READ, 'agent_completion_effects': ('process_stop',)}, {}, 'named_tool_condition_requires_observation_tool'),
    ('tool:missing', READ, {}, 'named_tool_condition_requires_observation_tool'),
    ('tool:fixture', {**READ, 'agent_execution_evidence': False}, {}, 'internal_plan_is_not_execution_evidence'),
    ('read', READ, SELECTOR, 'invalid_target_selector'),
    ('tool:fixture', READ, SELECTOR, 'invalid_target_selector'),
    ('write', {}, SELECTOR, None),
    ('delete', {}, SELECTOR, None),
    ('send', {}, SELECTOR, None),
])
def test_effect_acceptance_and_exact_rejection_metadata(effect, capabilities, extra, error):
    registry = ToolRegistry({'fixture': CapabilityOnly(**capabilities)})
    contract = task_for([requirement(effect, **deepcopy(extra))])['contract']
    original = deepcopy(contract)
    if error:
        with pytest.raises(TaskContractError) as caught:
            contracts.validate_task_effects(contract, deps=dependencies(registry))
        assert (str(caught.value), caught.value.field_path, caught.value.phase) == (error, '', 'validation')
    else:
        assert contracts.validate_task_effects(contract, deps=dependencies(registry)) is None
    assert contract == original


@pytest.mark.parametrize('capabilities,effects', [
    ({}, None),
    ({'agent_progress_class': 'observe'}, ['tool:fixture']),
    ({'agent_completion_effects': 'write'}, ['write']),
    ({**READ, 'agent_completion_effects': ('delete',)}, ['delete']),
    ({**READ, 'agent_completion_effects': ('send',)}, ['send']),
    ({**READ, 'agent_completion_effects': ('process_stop',)}, ['process_stop']),
    ({**READ, 'agent_execution_evidence': False}, None),
    ({**READ, 'agent_local_answer_source': True}, ['read', 'tool:fixture', 'local_answer']),
    ({'agent_permission_class': 'read', 'agent_completion_effects': ('browser_access',),
      'agent_research_content_field': 'body'}, ['browser_access', 'tool:fixture', 'research_answer']),
])
def test_catalog_keeps_effect_order_and_excludes_internal_plan(capabilities, effects):
    registry = ToolRegistry({'fixture': CapabilityOnly(**capabilities)})
    expected = {} if effects is None else {'fixture': effects}
    assert contracts.task_effect_catalog(deps=dependencies(registry)) == expected


@pytest.mark.parametrize('mode', ['covered', 'wrong_input_role', 'missing_output', 'missing_send'])
def test_real_file_capabilities_preserve_target_roles_and_delivery_gap(tmp_path, mode):
    source, output = str(tmp_path / 'source.txt'), str(tmp_path / 'output.txt')
    tools = build_workspace_tools(tmp_path, authorize=lambda *args: False)
    registry = ToolRegistry({t.tool_type: t for t in tools})
    rows = [requirement('write' if mode == 'wrong_input_role' else 'read', [source])]
    if mode != 'missing_output':
        rows.append({**requirement('write', [output]), 'id': 'output'})
    message = f'读取输入文件 {source}，输出文件 {output}'
    if mode == 'missing_send':
        message += '，并作为文件发送给我。'
    task = task_for(rows, message)
    original = deepcopy(task)
    expected = {
        'covered': [], 'wrong_input_role': [{'target': source, 'effects': ['read']}],
        'missing_output': [{'target': output, 'effects': ['write']}],
        'missing_send': [{'target': '', 'effects': ['send'], 'reason': 'requested_file_delivery_missing'}],
    }[mode]
    assert contracts.task_target_coverage_gaps(task, AgentDecision.final(''), deps=dependencies(registry)) == expected
    assert task == original and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('binding', ['single', 'batch', 'receipt', 'absent', 'wrong_tool', 'modify_source'])
def test_document_input_binding_is_only_preflight_and_preserves_original_wording_gate(binding):
    source, output = 'C:/synthetic/source.pdf', 'C:/synthetic/output.txt'
    handler = CapabilityOnly(agent_completion_effects=('document_translation',),
        agent_completion_target_arguments=('output',), agent_completion_input_arguments=('source',))
    deps = dependencies(ToolRegistry({'fixture': handler}))
    task = task_for([requirement('document_translation', [output])], f'输入文件 {source}，输出文件 {output}')
    call = ToolInvocation('other' if binding == 'wrong_tool' else 'fixture', {'source': source, 'output': output})
    decision = AgentDecision.final('')
    if binding in {'single', 'wrong_tool', 'modify_source'}:
        decision = AgentDecision(kind='tool', invocation=call)
    elif binding == 'batch':
        decision = AgentDecision(kind='tool', invocations=(call,))
    elif binding == 'receipt':
        task['tool_calls'] = [{'name': 'fixture', 'data': {'state_updates': {'source_path': source}}}]
    if binding == 'modify_source':
        task['requests'][0]['text'] += '，修改原文。'
    original = deepcopy(task)
    # 旧验收器按既有 Windows 目标规则返回小写盘符和反斜杠，预期保留该规范形状。
    expected = [] if binding in {'single', 'batch', 'receipt'} else [
        {'target': r'c:\synthetic\source.pdf', 'effects': ['read']}]
    assert contracts.task_target_coverage_gaps(task, decision, deps=deps) == expected
    assert task == original
