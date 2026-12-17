"""CLI6-A2 已登记的旧范围。用于兼容既有任务、命名检查和持久化回执。"""
import os
import shlex
import sys


# 一期仅登记已知计划。命令、目标与超时由宿主维护，模型只能申请启动。
TARGETS = ('src/shinku/angelos_cli/interactive.py', 'tests/test_angelos_cli_terminal.py')
TESTS = tuple(f'tests/test_angelos_cli{suffix}.py' for suffix in
              ('', '_terminal', '_install', '_markdown', '_models'))
CHECK_NAMES = ('cli-tests', 'stdlib')
CHECK_GUIDANCE = '用 private_shell 单独提交 {"check":"cli-tests"} 或 {"check":"stdlib"}，宿主填入已登记参数。'
RUNNER = 'scripts/run_desktop_batch.py'
SOURCES = tuple(f'src/shinku/angelos_cli/{module}.py' for module in
                ('__init__', '__main__', 'cli', 'client', 'display', 'interactive', 'markdown_view',
                 'line_editor', 'prompt_input', 'blocking_watch', 'model_catalog', 'session', 'startup_picker', 'state', 'workspace_picker'))
WATCHED = tuple(dict.fromkeys((*TARGETS, *TESTS, RUNNER, *SOURCES, 'pyproject.toml', 'scripts/install_angelos_cli.py')))


def checks(root):
    """固定工作目录与 argv。原 shell 路径负责批准、取消、超时及进程回执。"""
    registry = {}
    python = os.environ.get('SHINKU_ANGELOS_CLOSEOUT_PYTHON') or sys.executable
    commands = {
        'cli-tests': ([python, '-c', 'import prompt_toolkit, pytest, rich; raise SystemExit(pytest.main())',
                       '-p', 'no:cacheprovider', *TESTS], 120),
        'stdlib': ([sys.executable, '-S', '-c',
                    'import importlib.util, os, runpy, sys; '
                    'assert importlib.util.find_spec("prompt_toolkit") is None; '
                    'assert importlib.util.find_spec("rich") is None; '
                    'from shinku.angelos_cli import interactive; '
                    'reader, writer = os.pipe(); '
                    'os.write(writer, b"x"); os.close(writer); '
                    'assert interactive._read_byte(reader) == b"x"; os.close(reader); '
                    'sys.argv = ["angelos", "--help"]; '
                    'runpy.run_module("shinku.angelos_cli", run_name="__main__")'], 30),
    }
    for name, (argv, timeout) in commands.items():
        command = shlex.join(['env', 'PYTHONPATH=src', 'PYTHONDONTWRITEBYTECODE=1', sys.executable, RUNNER, '--', *argv])
        registry[name] = {'action': 'start', 'command': command, 'cwd': root, 'timeout_seconds': timeout}
    return registry


def approval_scope(context):
    workspace = context.get('angelos_workspace_binding') or {}
    return {'stage': 'CLI6-A2', 'workspace': workspace, 'paths': list(TARGETS),
            'checks': checks(workspace['root']) if workspace.get('root') else {}}
