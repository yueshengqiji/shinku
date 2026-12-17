"""验证工作区只读放宽与敏感脱敏防护机制。"""
import hashlib
from pathlib import Path
import pytest

from shinku.agent.request_scope import RequestScope
from shinku.tools.execution import execute_invocation
from shinku.tools.invocation import ToolInvocation
from shinku.tools.workspace import build_workspace_tools, WorkspaceAccess, WorkspaceTool


def context(session='session', primary='turn', mode='read'):
    return {'agent_request_scope': RequestScope('owner', session, primary, ((primary, 'read fixture'),)),
            'agent_permission_mode': mode}


@pytest.fixture
def relaxed_setup(tmp_path):
    # 工作区 A
    ws_root = tmp_path / 'workspace_a'
    ws_root.mkdir()
    (ws_root / 'local_file.txt').write_text('local content\napi_key: "sk-1234567890abcdef1234567890abcdef"\n')

    # 外部工作区 B
    external_dir = tmp_path / 'project_b'
    external_dir.mkdir()
    ext_file = external_dir / 'external_code.py'
    ext_file.write_text('def external_fn():\n    secret_token = "ghp_123456789012345678901234567890123456"\n    return True\n')

    # 敏感外部目录
    sensitive_dir = tmp_path / '.ssh'
    sensitive_dir.mkdir()
    (sensitive_dir / 'id_rsa').write_text('PRIVATE KEY CONTENT')

    tools = build_workspace_tools(
        ws_root,
        authorize=lambda ctx, write: ctx.get('agent_permission_mode') == 'full' or (not write and ctx.get('agent_permission_mode') == 'read'),
        allow_external_read=True
    )
    return {
        'root': ws_root,
        'external_dir': external_dir,
        'external_file': ext_file,
        'sensitive_dir': sensitive_dir,
        'tools': {t.tool_type: t for t in tools}
    }


def run(tools, op, args, ctx=None):
    _, envelope = execute_invocation(ToolInvocation('workspace_' + op, args), handlers=tools,
                                    context=ctx or context())
    return envelope


def test_external_read_lines_success_and_sanitization(relaxed_setup):
    tools = relaxed_setup['tools']
    ext_file = relaxed_setup['external_file']

    # 读取外部绝对路径
    envelope = run(tools, 'read_lines', {'path': str(ext_file), 'start_line': 1, 'line_count': 10})
    assert envelope.status == 'ok'
    data = envelope.data['state_updates']
    assert data['path'] == str(ext_file)
    assert data['source_path'] == str(ext_file)
    assert data['total_lines'] == 3
    # 确认敏感 Token 已脱敏
    assert 'ghp_[REDACTED_SECRET]' in data['text']
    assert '123456789012345678901234567890123456' not in data['text']

    # 验证完成门检查
    handler = tools['workspace_read_lines']
    verify = handler.agent_verify_result(receipt=data, context=context())
    assert verify['result_valid'] is True
    assert 'ghp_[REDACTED_SECRET]' in verify['file_text']

    # 外部文件被篡改后验证应失败
    ext_file.write_text('modified content')
    verify_tampered = handler.agent_verify_result(receipt=data, context=context())
    assert verify_tampered['result_valid'] is False


def test_external_read_blocks_sensitive_path(relaxed_setup):
    tools = relaxed_setup['tools']
    sensitive_file = relaxed_setup['sensitive_dir'] / 'id_rsa'

    # 直接读取敏感外部文件应被拦截
    envelope = run(tools, 'read_lines', {'path': str(sensitive_file)})
    assert envelope.status == 'error'
    assert envelope.data['state_updates']['error_code'] == 'sensitive_path_blocked'


def test_external_search_success_and_sanitization(relaxed_setup):
    tools = relaxed_setup['tools']
    external_dir = relaxed_setup['external_dir']

    # 搜索外部绝对目录
    envelope = run(tools, 'search', {'path': str(external_dir), 'query': 'external_fn'})
    assert envelope.status == 'ok'
    data = envelope.data['state_updates']
    assert len(data['matches']) == 1
    match = data['matches'][0]
    assert match['path'] == str(relaxed_setup['external_file'])
    assert 'def external_fn():' in match['text']

    # 搜索包含敏感 token 的行，确保搜索返回也脱敏
    envelope_token = run(tools, 'search', {'path': str(external_dir), 'query': 'secret_token'})
    assert envelope_token.status == 'ok'
    match_token = envelope_token.data['state_updates']['matches'][0]
    assert 'ghp_[REDACTED_SECRET]' in match_token['text']
    assert '123456789012345678901234567890123456' not in match_token['text']


def test_external_search_blocks_sensitive_dir(relaxed_setup):
    tools = relaxed_setup['tools']
    sensitive_dir = relaxed_setup['sensitive_dir']

    envelope = run(tools, 'search', {'path': str(sensitive_dir), 'query': 'key'})
    assert envelope.status == 'error'
    assert envelope.data['state_updates']['error_code'] == 'sensitive_path_blocked'


def test_writes_strictly_forbidden_outside_workspace(relaxed_setup):
    tools = relaxed_setup['tools']
    ext_file = relaxed_setup['external_file']

    # 尝试对外部文件生成 preview patch
    envelope_prev = run(tools, 'preview_patch', {
        'path': str(ext_file),
        'expected_sha256': hashlib.sha256(ext_file.read_bytes()).hexdigest(),
        'edits': [{'old': 'return True', 'new': 'return False'}]
    }, ctx=context(mode='full'))
    assert envelope_prev.status == 'error'
    assert envelope_prev.data['state_updates']['error_code'] == 'workspace_write_outside_scope'

    # 尝试对外部文件应用 patch
    envelope_apply = run(tools, 'apply_patch', {
        'path': str(ext_file),
        'expected_sha256': 'fake_sha',
        'preview_id': 'fake_preview'
    }, ctx=context(mode='full'))
    assert envelope_apply.status == 'error'
    assert envelope_apply.data['state_updates']['error_code'] == 'workspace_write_outside_scope'


def test_local_read_lines_also_sanitizes(relaxed_setup):
    tools = relaxed_setup['tools']

    # 验证工作区内部的文件读取也享有脱敏保护
    envelope = run(tools, 'read_lines', {'path': 'local_file.txt'})
    assert envelope.status == 'ok'
    data = envelope.data['state_updates']
    assert '[REDACTED_SECRET]' in data['text']
    assert '1234567890abcdef1234567890abcdef' not in data['text']
