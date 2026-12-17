"""宿主登记的收尾。使用同一任务的真实回执，不改变工作区与 Shell 工具权限。"""
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import sys
from types import SimpleNamespace

from shinku.agent.execution_sessions import execution_event
from shinku.agent_runtime.contracts import AgentBoundaryError, canonical_hash
from shinku.agent_runtime.information import safe_text
from shinku.tools.invocation import ToolInvocation, legacy_tool_call_to_invocation
from shinku.tools.workspace import WorkspaceAccess, _file_stamp, tool_result
from .closeout_cli6 import CHECK_GUIDANCE, CHECK_NAMES, RUNNER, TARGETS, TESTS, WATCHED, approval_scope, checks
from .task_checkpoint import (BatchAdmission, _authority_id, _bound, _closing_call, _excluded_paths,
                              _path, _requested_edits, _requested_paths, _succeeded, _updates)


NAME = 'prepare_task_closeout'
APPROVAL_STOPPED = 'task_closeout_approval_stopped'
SHELL = 'private_shell'
PREVIEW = 'workspace_preview_patch'
APPLY = 'workspace_apply_patch'
READ = 'workspace_read_lines'
TOOLS = frozenset({SHELL, PREVIEW, APPLY, READ})

TARGET_READ_LIMIT = 4
MAX_EXTRA_CHECKS = 2
MAX_AMENDS_PER_ATTEMPT = 1
TASK_CHECK_NAMES = ('verify', 'verify_2', 'verify_3')
ALL_CHECK_NAMES = (*CHECK_NAMES, *TASK_CHECK_NAMES)
_FIELDS = {'reason': 280, 'stop_when': 220}
CLOSEOUT_PYTHON_ENV = 'SHINKU_ANGELOS_CLOSEOUT_PYTHON'
_VENV_DIRS = ('.venv-linux', '.venv')


def _is_executable_file(path):
    """仅接受存在且可执行的常规文件（允许指向可执行文件的符号链接），排除目录与悬空链接。"""
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _venv_has_pytest(venv_dir):
    """纯文件系统检查虚拟环境是否包含 pytest，避免范围校验与审批重验时同步拉起子进程。"""
    if _is_executable_file(venv_dir / 'bin' / 'pytest'):
        return True
    for lib_name in ('lib', 'lib64'):
        lib_dir = venv_dir / lib_name
        try:
            if lib_dir.is_dir() and any(lib_dir.glob('python*/site-packages/pytest/__init__.py')):
                return True
        except OSError:
            continue
    return False


def _resolve_pytest_python(root):
    """按确定顺序解析收尾默认 pytest 解释器。

    优先级：
    1. 宿主环境变量 SHINKU_ANGELOS_CLOSEOUT_PYTHON（指向可执行文件时生效）；
    2. 工作区根目录及最多向上 1 层父目录中含 pytest 的 .venv-linux / .venv
       （保留 bin/python 符号链接路径本身，避免 resolve 破坏 pyvenv.cfg 激活）；
    3. 回退当前宿主进程 sys.executable。
    """
    env_python = os.environ.get(CLOSEOUT_PYTHON_ENV, '').strip()
    if env_python and '\x00' not in env_python and '\n' not in env_python and '\r' not in env_python:
        if os.sep in env_python or (os.altsep and os.altsep in env_python):
            candidate = (Path(env_python) if os.path.isabs(env_python)
                         else Path(os.path.abspath(os.path.join(root, env_python))))
            if _is_executable_file(candidate):
                return str(candidate)
        else:
            found = shutil.which(env_python)
            if found and _is_executable_file(Path(found)):
                return found
    # 最多向上查找 1 层父目录以兼容兄弟目录共享虚拟环境的布局（如 ../.venv-linux），
    # 不做无界上溯，防止工作区无独立 venv 时误命中更高层无关项目的虚拟环境。
    base = Path(os.path.abspath(str(root)))
    search_dirs = [base]
    if base.parent != base:
        search_dirs.append(base.parent)
    for directory in search_dirs:
        for venv_name in _VENV_DIRS:
            venv_dir = directory / venv_name
            python = venv_dir / 'bin' / 'python'
            if _is_executable_file(python) and _venv_has_pytest(venv_dir):
                return str(python)
    return sys.executable


def _pytest_command(root, tests):
    """构造仅传 test_paths 时的默认 pytest 验收命令；工作区存在 src/ 目录时自动注入 PYTHONPATH=src。"""
    python = _resolve_pytest_python(root)
    argv = [python, '-m', 'pytest', '-p', 'no:cacheprovider', '--', *tests]
    try:
        has_src = (Path(root) / 'src').is_dir()
    except OSError:
        has_src = False
    if has_src:
        argv = ['env', 'PYTHONPATH=src', *argv]
    return shlex.join(argv)


def _plans(task):
    for row in task.get('tool_calls', ()):
        if row.get('name') == NAME and _succeeded(row) and _bound(row, task, current=False):
            plan = _updates(row).get('task_closeout')
            if isinstance(plan, dict):
                yield row, plan


def _registered_scope(plan, context):
    """旧回执只存固定方案的摘要；新回执保存获批范围，用当前工作区重新验签。"""
    recorded = _updates(plan or {}).get('task_closeout', {}).get('scope')
    if recorded is None:
        return approval_scope(context)
    return {**recorded, 'workspace': context.get('angelos_workspace_binding') or {}}


def _format_paths(paths, limit=6):
    """清洗并截断路径展示列表，避免把控制字符或过长清单直接拼进拒绝文案。"""
    labels = [safe_text(''.join(c for c in str(path) if c.isprintable()))[:120] for path in paths[:limit]]
    text = '、'.join(f'「{label}」' for label in labels)
    return f'{text} 等 {len(paths)} 项' if len(paths) > limit else text


def _amend_count(task):
    """统计当前执行尝试内已成功入账的收尾范围增补次数。"""
    return sum(1 for row, plan in _plans(task) if _bound(row, task) and plan.get('amended') is True)


def _plan_origin(task, plan):
    """沿同尝试内增补链回溯首个收尾登记回执，衔接增补前后的写入、检查与读取历史。"""
    by_id = {row['id']: row for row, _ in _plans(task) if _bound(row, task) and row.get('id')}
    current = plan
    visited = set()
    while current is not None:
        ident = current.get('id')
        if ident in visited:
            break
        visited.add(ident)
        base_id = (_updates(current).get('task_closeout') or {}).get('base_plan_id')
        parent = by_id.get(base_id) if isinstance(base_id, str) else None
        if parent is None:
            break
        current = parent
    return current


def _collect_task_observations(task):
    """收集同任务已成功读取路径（允许跨尝试）与当前尝试补丁路径。"""
    patched = set()
    observed = set()
    for row in task.get('tool_calls', ()):
        if not _succeeded(row):
            continue
        path = _updates(row).get('path')
        if not path:
            continue
        # 只读定位回执允许跨执行尝试沿用，与跨尝试累计的 tool_count 口径一致；
        # 写入/预览回执仍限当前尝试，避免把旧修改当成本轮依据。
        if row['name'] == READ and _bound(row, task, current=False):
            observed.add(path)
        if row['name'] in {PREVIEW, APPLY} and _bound(row, task):
            patched.add(path)
    return observed, patched


def _validate_target_additions(paths, tests, task, context, *, stem_paths=None):
    """核对一批新增写入目标与测试文件的边界、排除项、读取/补丁回执与测试命名规则。"""
    excluded = _excluded_paths(task, context)
    all_targets = list(paths) + list(tests)
    invalid_count = sum(_path({'path': path}, context) != path for path in all_targets)
    if invalid_count:
        return None, f'无法核对收尾范围：有 {invalid_count} 项路径超出工作区、非规范相对路径或属于受限敏感路径。'
    blocked = list(dict.fromkeys(path for path in all_targets if path in excluded))
    if blocked:
        return None, f'无法核对收尾范围：以下路径已被用户明确排除：{_format_paths(blocked)}。'
    known = _requested_paths(task, context)
    observed, patched = _collect_task_observations(task)
    confirm_paths = []
    unobserved_paths = []
    for path in paths:
        if path in patched or _closing_call(task, context, ToolInvocation(PREVIEW, {'path': path})):
            continue
        if path not in observed:
            unobserved_paths.append(path)
            continue
        # confirm_paths 沿用旧回执字段，记录由读取定位的额外路径；是否要人工批准由当前授权决定。
        confirm_paths.append(path)
    stems = {PurePosixPath(path).stem for path in (stem_paths if stem_paths is not None else paths)}
    invalid_tests = []
    unobserved_tests = []
    for test in tests:
        file = PurePosixPath(test)
        if file.suffix != '.py' or not (file.name.startswith('test_') or file.name.endswith('_test.py')):
            invalid_tests.append(test)
            continue
        if test in known or any(file.stem in {f'test_{stem}', f'{stem}_test'} for stem in stems):
            continue
        # 跨模块验收常与目标不同名。同任务读取回执能定位测试，执行范围仍随原登记一起确认。
        if test not in observed:
            unobserved_tests.append(test)
            continue
        if test not in confirm_paths:
            confirm_paths.append(test)
    issues = []
    if unobserved_paths:
        issues.append(f'以下写入目标缺少当前任务的读取或补丁回执（需先读取或由用户原话点名）：{_format_paths(unobserved_paths)}')
    if invalid_tests:
        issues.append(f'以下 test_paths 不符合 pytest 文件命名要求（需为 test_*.py 或 *_test.py）：{_format_paths(invalid_tests)}')
    if unobserved_tests:
        issues.append(f'以下不同名测试文件缺少当前任务的读取回执：{_format_paths(unobserved_tests)}')
    if issues:
        return None, '无法核对收尾范围：' + '；'.join(issues) + '。'
    return confirm_paths, ''


def _resolve_scope_for_task(args, task, context, *, base_scope=None):
    """核对并构造收尾范围；支持首次登记与基于已有动态计划的严格增量增补。"""
    workspace = context.get('angelos_workspace_binding') or {}
    if base_scope is not None:
        if base_scope.get('stage') != 'task':
            return None, '仅支持对当前任务动态登记的收尾范围进行增量增补。'
        if not workspace.get('root'):
            return None, '无法核对收尾范围：当前任务未绑定有效工作区根目录。'
        base_paths = list(base_scope.get('paths', ()))
        base_tests = list(base_scope.get('test_paths', ()))
        req_paths = args.get('paths', [])
        req_tests = args.get('test_paths', [])
        extra_checks = args.get('extra_checks', [])
        added_paths = [path for path in req_paths if path not in base_paths]
        added_tests = [test for test in req_tests if test not in base_tests]
        if not added_paths and not added_tests and not extra_checks:
            return None, '无法增补收尾范围：至少需新增一项未登记的写入目标、测试文件或验收命令。'
        merged_paths = base_paths + added_paths
        merged_tests = base_tests + added_tests
        if len(merged_paths) > 16 or len(merged_tests) > 16:
            return None, '无法增补收尾范围：合并后的 paths 或 test_paths 数量超过上限（16 项）。'
        new_confirm_paths, error = _validate_target_additions(
            added_paths, added_tests, task, context, stem_paths=merged_paths)
        if error:
            return None, error
        # 严格增量追加新验收命令，不修改也不覆盖已有检查槽位；新增测试文件分配至下一空闲检查名。
        merged_checks = dict(base_scope.get('checks') or {})
        new_commands = []
        if added_tests:
            new_commands.append(_pytest_command(workspace['root'], added_tests))
        for extra in extra_checks:
            new_commands.append(shlex.join(extra))
        free_slots = [name for name in TASK_CHECK_NAMES if name not in merged_checks]
        if len(new_commands) > len(free_slots):
            return None, '无法增补收尾范围：验收命令总数超过上限（最多 3 条：verify / verify_2 / verify_3）。'
        for name, command in zip(free_slots, new_commands):
            merged_checks[name] = {'action': 'start', 'command': command, 'cwd': workspace['root'], 'timeout_seconds': 120}
        merged_confirm = list(dict.fromkeys((*base_scope.get('confirm_paths', ()), *new_confirm_paths)))
        return {'stage': 'task', 'workspace': workspace, 'paths': merged_paths, 'test_paths': merged_tests,
                'checks': merged_checks, 'confirm_paths': merged_confirm}, ''

    if 'paths' not in args:
        # 兼容旧模型调用及已有任务：须有原阶段名或同任务真实读取过旧目标（允许跨执行尝试）。
        linked = any('CLI6-A2' in row['text'] for row in task.get('requests', ())) or any(
            row['name'] == READ and _succeeded(row) and _bound(row, task, current=False)
            and _updates(row).get('path') in TARGETS for row in task.get('tool_calls', ()))
        if linked:
            return approval_scope(context), ''
        return None, '无法核对旧收尾范围：当前请求未提及 CLI6-A2，且任务尚未读取对应默认目标文件。'
    paths = args['paths']
    tests = args.get('test_paths', [])
    extra_checks = args.get('extra_checks', [])
    if not workspace.get('root'):
        return None, '无法核对收尾范围：当前任务未绑定有效工作区根目录。'
    if not paths:
        return None, '无法核对收尾范围：paths 不能为空，至少登记一个写入目标文件。'
    confirm_paths, error = _validate_target_additions(paths, tests, task, context)
    if error:
        return None, error
    commands = []
    if args.get('check_argv'):
        # 自定义项目命令随本次范围展示并登记；不把模型填写的命令当作既有验收。
        commands.append(shlex.join(args['check_argv']))
    elif tests:
        commands.append(_pytest_command(workspace['root'], tests))
    for extra in extra_checks:
        commands.append(shlex.join(extra))
    if len(commands) > len(TASK_CHECK_NAMES):
        return None, '无法核对收尾范围：验收命令总数超过上限（最多 3 条：verify / verify_2 / verify_3）。'
    checks_by_name = {
        name: {'action': 'start', 'command': command, 'cwd': workspace['root'], 'timeout_seconds': 120}
        for name, command in zip(TASK_CHECK_NAMES, commands)
    }
    return {'stage': 'task', 'workspace': workspace, 'paths': paths, 'test_paths': tests, 'checks': checks_by_name,
            'confirm_paths': confirm_paths}, ''


def _scope_for_task(args, task, context, *, base_scope=None):
    scope, _ = _resolve_scope_for_task(args, task, context, base_scope=base_scope)
    return scope


def check_guidance(scope):
    if scope['stage'] != 'task':
        return CHECK_GUIDANCE
    if scope['checks']:
        names = list(scope['checks'])
        if names == ['verify']:
            return '用 private_shell 单独提交 {"check":"verify"}，启动本任务登记的验收。'
        choices = ' 或 '.join(f'{{"check":"{name}"}}' for name in names)
        return f'用 private_shell 单独提交 {choices}，启动本任务登记的验收。'
    return '完成登记补丁后，按写入回执核对目标文件。'


def _watched(scope):
    if scope['stage'] != 'task':
        return WATCHED
    return tuple(dict.fromkeys((*scope['paths'], *scope['test_paths'])))


def _readable_paths(scope):
    """收尾阶段允许读取已登记的写入目标与测试文件（去重保留顺序）；写入边界仍仅限 scope['paths']。"""
    # 旧版 CLI6-A2 回执不含 test_paths 字段，使用 get 保持向后兼容。
    return tuple(dict.fromkeys((*scope['paths'], *scope.get('test_paths', ()))))


def _target_read_limit(scope):
    """收尾新读页数上限：保留默认下限，并按去重后的可读登记文件总数线性放宽。"""
    return max(TARGET_READ_LIMIT, len(_readable_paths(scope)))


def _plan_binding(context, scope):
    # 执行尝试由工具回执绑定；用户补充文字只能更新任务输入，不能改变这份审批范围。
    return {'authority': _authority_id(context.get('agent_authority_revision')),
            'scope': canonical_hash(scope)}


def active_plan(task, context):
    for row, plan in reversed(list(_plans(task))):
        # 旧人工审批回执只有 approval_id；自动登记只认当前 ALEPH 下绑定的宿主回执。
        authorized = plan.get('approval_id') or (
            plan.get('registration_mode') == 'aleph' and context.get('angelos_permission_level') == 'aleph')
        scope = _registered_scope(row, context)
        if (_bound(row, task) and authorized and plan['binding'] == _plan_binding(context, scope)
                and not (_excluded_paths(task, context) & set(_watched(scope)))):
            return row
    return None


def available(turn):
    grant = turn.grant
    return (sys.platform == 'linux' and callable(grant.tool_context.get('angelos_check_operation'))
            and {READ, PREVIEW, APPLY} <= grant.allowed_tools
            and all(grant.policy.accepts(name) for name in (READ, PREVIEW, APPLY)))


def _snapshot(turn, context, scope):
    # 用现有路由的真实授权和目录 fd 核对，不读取工作区以外的文件。
    read = turn.handlers[READ]
    try:
        root = read.agent_workspace_root(context)
        if not root or root != context.get('angelos_workspace_binding', {}).get('root'):
            return None
        access = WorkspaceAccess(root, authorize=lambda *_: True)
        result = {}
        for path in _watched(scope):
            raw, info = access.read(path)
            stamp = _file_stamp(info)
            if access.file_stamp(path) != stamp:
                return None
            result[path] = [sha256(raw).hexdigest(), *stamp]
    except (AgentBoundaryError, AttributeError, OSError, ValueError):
        return None
    # 完整指纹保证执行期间的稳定性，内容摘要用于跨轮复验；只单列登记写入目标。
    checksum = sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    content = canonical_hash({path: version[0] for path, version in result.items()})
    return {'files': checksum, 'content': content, 'targets': {path: result[path][0] for path in scope['paths']}}


def _same_version(current, recorded, *, strict=False):
    """审批和执行期间使用完整文件指纹；复验使用内容摘要。旧回执沿用完整指纹。"""
    key = 'files' if strict or 'content' not in recorded else 'content'
    return bool(current and recorded.get(key) and current.get(key) == recorded[key])


class PrepareTaskCloseout:
    """记录可见理由和固定登记项，确认入账后才允许后续执行。"""
    tool_type = NAME
    agent_permission_class = 'read'
    agent_progress_class = 'change'
    agent_execution_evidence = False
    agent_observation_receipt_fields = ('task_closeout', 'closeout_retry')

    def __init__(self, turn):
        self.turn = turn

    def build_prompt_instruction(self):
        return ('到检查点需要继续落盘或验收时，单独登记理由、停止条件、写入目标 paths 和需要运行的 '
                'pytest 文件 test_paths。其他项目可用 check_argv 登记主验收命令，也可用 extra_checks 额外登记最多 2 条验收命令'
                '（依次映射为 verify / verify_2 / verify_3），执行时沿用当前权限。可先运行验收。'
                '已登记动态范围如需补充遗漏路径或附加命令，可在无运行中检查时用 amend=true 严格增量增补（单次尝试最多 1 次）。'
                '相同内容验收失败后，若外部条件已改变，用 retry_check 单独登记检查名和具体原因。')

    def tool_metadata(self):
        fields = {key: {'type': 'string', 'minLength': 1, 'maxLength': size} for key, size in _FIELDS.items()}
        fields['retry_check'] = {'type': 'string', 'enum': list(ALL_CHECK_NAMES)}
        fields['amend'] = {'type': 'boolean'}
        for name in ('paths', 'test_paths', 'check_argv'):
            fields[name] = {'type': 'array', 'maxItems': 16, 'items': {'type': 'string', 'maxLength': 360}}
        fields['extra_checks'] = {
            'type': 'array',
            'maxItems': MAX_EXTRA_CHECKS,
            'items': {'type': 'array', 'minItems': 1, 'maxItems': 16,
                      'items': {'type': 'string', 'minLength': 1, 'maxLength': 360}},
        }
        return SimpleNamespace(input_schema={'type': 'object', 'additionalProperties': False,
                                            'properties': fields, 'required': list(_FIELDS)})

    def normalize_call(self, call):
        args = {key: call.get(key) for key in _FIELDS}
        if not all(isinstance(value, str) and value.strip() and len(value) <= _FIELDS[key] for key, value in args.items()):
            return None
        if 'retry_check' in call:
            if (call['retry_check'] not in ALL_CHECK_NAMES
                    or {'paths', 'test_paths', 'check_argv', 'extra_checks', 'amend'}.intersection(call)):
                return None
            return {**args, 'retry_check': call['retry_check']}
        if 'amend' in call:
            if type(call['amend']) is not bool:
                return None
            if call['amend']:
                args['amend'] = True
        for key in ('paths', 'test_paths', 'check_argv'):
            if key in call:
                values = call[key]
                if (not isinstance(values, list) or len(values) > 16
                        or any(not isinstance(v, str) or not 0 < len(v) <= 360 for v in values)
                        or any('\x00' in v or not v.isprintable() for v in values)
                        or key != 'check_argv' and len(set(values)) != len(values)):
                    return None
                args[key] = values
        if 'extra_checks' in call:
            extras = call['extra_checks']
            if not isinstance(extras, list) or len(extras) > MAX_EXTRA_CHECKS:
                return None
            for argv in extras:
                if (not isinstance(argv, list) or not 0 < len(argv) <= 16
                        or any(not isinstance(v, str) or not 0 < len(v) <= 360 for v in argv)
                        or any('\x00' in v or not v.isprintable() for v in argv)):
                    return None
            args['extra_checks'] = extras
        if 'check_argv' in args and (not args['check_argv'] or args.get('test_paths') or args.get('amend')):
            return None
        if args.get('amend'):
            # 增补不允许空调用或使用 check_argv 覆盖主检查槽位；至少提供一项候选增量。
            if not (args.get('paths') or args.get('test_paths') or args.get('extra_checks')):
                return None
            return args
        return args if 'paths' in args or not {'test_paths', 'check_argv', 'extra_checks'}.intersection(args) else None

    def execute(self, *, call, context):
        task, grant = self.turn.current(context)
        args = self.normalize_call(call)
        if not args:
            return refused(NAME, '请说明收尾理由和停止条件。')
        reason, stop = (safe_text(''.join(c for c in ' '.join(args[key].split()) if c.isprintable()).rstrip('。'))
                        for key in _FIELDS)
        if not reason or not stop:
            return refused(NAME, '理由和停止条件需要可见文字。')
        plan = active_plan(task, context)
        if 'retry_check' in args:
            if plan is None:
                return refused(NAME, '请先登记本次验收范围。')
            return _register_retry(self.turn, task, context, plan, args['retry_check'], reason, stop)
        amending = bool(args.get('amend'))
        base_scope = None
        if amending:
            if plan is None:
                return refused(NAME, '当前尚无已登记的收尾范围，请直接登记收尾范围。')
            if _amend_count(task) >= MAX_AMENDS_PER_ATTEMPT:
                return refused(NAME, f'本次执行尝试最多允许增补收尾范围 {MAX_AMENDS_PER_ATTEMPT} 次。')
            latest_checks = {row['check']: row for row in _check_rows(_history(task, plan))}
            if any(row['status'] in {'running', 'unverified', 'interrupted'} for row in latest_checks.values()):
                return refused(NAME, '存在尚未终态的登记检查进程，请先等待或核对终态后再增补收尾范围。')
            base_scope = _registered_scope(plan, context)
            scope, scope_error = _resolve_scope_for_task(args, task, context, base_scope=base_scope)
        else:
            if plan:
                return refused(NAME, '已记录收尾范围。请沿用现有回执。')
            scope, scope_error = _resolve_scope_for_task(args, task, context)
        if not scope:
            return refused(NAME, scope_error)
        excluded_watched = sorted(_excluded_paths(task, context) & set(_watched(scope)))
        if excluded_watched:
            return refused(NAME, f'无法核对收尾范围：以下路径已被用户明确排除：{_format_paths(excluded_watched)}。')
        covered = TOOLS if scope['checks'] else TOOLS - {SHELL}
        if not all(name in grant.allowed_tools and grant.policy.accepts(name) for name in covered):
            return refused(NAME, '当前权限未开放登记操作。')
        authorize = grant.tool_context.get('angelos_check_operation')
        if not callable(authorize) or _snapshot(self.turn, context, scope) is None:
            return refused(NAME, '无法核对选中工作区的登记范围。')
        # 理由、范围和命令一起登记。按实际档位及来源授权审批，命令启动时仍复核 shell 权限。
        # 用户指定了写入目标时，再纳入清单外的已读写入目标属于扩围；仅用于验收的不同名
        # 测试不增加写权限。任务未指定文件时，由模型依据读取回执选定并公开登记。
        _, requested = _requested_edits(task, context)
        discovered_writes = set(scope.get('confirm_paths', ())).intersection(scope.get('paths', ()))
        expands_writes = bool(requested and discovered_writes.difference(requested))
        approval_payload = {**scope, 'reason': reason, 'stop_when': stop}
        if amending:
            approval_payload['amend'] = True
        try:
            approval_id = authorize(NAME, approval_payload, context,
                                    read=False, covered_tools=covered, confirm_scope=expands_writes)
            latest_task, fresh = self.turn.current(context, read_only=True)
            if (fresh.tool_context.get('angelos_workspace_binding') != scope['workspace']
                    or active_plan(latest_task, context) != (plan if amending else None)
                    or _scope_for_task(args, latest_task, context, base_scope=base_scope) != scope
                    or not all(name in fresh.allowed_tools and fresh.policy.accepts(name) for name in covered)):
                raise AgentBoundaryError('workspace_binding_changed')
        except AgentBoundaryError as exc:
            if exc.code == 'user_input_changed':
                # 新指令取代本次登记；让原循环消费输入，不能将它误当成人工拒绝而终止任务。
                return refused(NAME, '新指令已取代这次收尾登记，请按最新要求继续。', code=exc.code)
            return refused(NAME, '收尾范围未获有效批准（' + exc.code + '）。', code=APPROVAL_STOPPED)
        decision = '用户已批准' if approval_id else 'ALEPH 自动登记'
        checks_text = '、'.join(scope['checks']) or '按写入回执核对文件内容'
        if scope['stage'] == 'task' and scope['checks']:
            if list(scope['checks']) == ['verify']:
                checks_text = scope['checks']['verify']['command']
            else:
                checks_text = '；'.join(f'{name}: {item["command"]}' for name, item in scope['checks'].items())
        heading = '收尾增补说明' if amending else '收尾说明'
        text = (f'{heading}｜{decision}。理由：{reason}。写入范围：{"、".join(scope["paths"])}。'
                f'验收：{checks_text}。停止条件：{stop}。')
        plan_record = {'binding': _plan_binding(context, scope), 'registration_mode': 'user' if approval_id else 'aleph',
                       'approval_id': approval_id, 'scope': scope,
                       'text': text, 'created': self.turn.service.task_store.clock()}
        if amending:
            plan_record.update(amended=True, amend_count=_amend_count(task) + 1, base_plan_id=plan['id'])
        return tool_result(NAME, {'task_closeout': plan_record, 'paths': scope['paths'], 'checks': scope['checks'],
            'target_reads': {'tool': READ, 'fresh_page_limit': _target_read_limit(scope),
                             'guidance': '缺少原文或版本时，单独读取已登记目标或测试文件的缺失行段。'}})


def refused(name, message, *, code='task_closeout_rejected'):
    # 拒绝仍经原调用入账，明确无副作用。
    return {'status': 'blocked', 'code': code, 'followup_context': message,
            'tool_type': name, 'state_updates': {'executed': False, 'information_gap': code}}


def _history(task, plan):
    # 从同尝试收尾链起点之后找原写入、检查与收尾读取回执，确保 amend 衔接保留已有记录。
    calls = task.get('tool_calls', ())
    origin = _plan_origin(task, plan)
    return [row for row in calls[calls.index(origin) + 1:] if _bound(row, task)
            and row.get('executed') is not False and _updates(row).get('executed') is not False]


def _prior_patches(task, plan, scope):
    """保留同一尝试在首次收尾登记前的旧补丁回执；失败写入也占用其凭据，只有成功写入可用于交付。"""
    if scope['stage'] != 'task':
        return []
    origin = _plan_origin(task, plan)
    prior = task['tool_calls'][:task['tool_calls'].index(origin)]
    return [row for row in prior if row['name'] in {PREVIEW, APPLY} and _bound(row, task)
            and row.get('executed') is True and _updates(row).get('executed') is not False]


def target_read_admission(task, plan, context, calls):
    """从已入账的收尾回执核对批次读取范围；正文和版本仍由正常工作区工具生成。"""
    excluded = _excluded_paths(task, context)
    # 检查整批的路径后再决定，调用方才能区分触发拒绝的读取与随批跳过的读取。
    issues = {}
    scope = _registered_scope(plan, context)
    readable = set(_readable_paths(scope))
    for position, call in enumerate(calls, 1):
        path = _path(call.arguments, context)
        if call.protocol_error or call.name != READ or path is None:
            issues[position] = '无法核对本项读取的工具参数或工作区路径。'
        elif path in excluded:
            issues[position] = '本项路径已被用户排除。'
        elif path not in readable:
            label = safe_text(''.join(c for c in path if c.isprintable()))[:240]
            issues[position] = f'路径「{label}」超出已登记的收尾读取范围。'
    if issues:
        reason = ' '.join(f'第 {n} 项：{message}' for n, message in issues.items())
        return BatchAdmission('', reason, issues)
    used = sum(row['name'] == READ and _updates(row).get('reused_read') is not True for row in _history(task, plan))
    limit = _target_read_limit(scope)
    if used + len(calls) > limit:
        return BatchAdmission('', f'收尾阶段还可新读 {max(0, limit - used)} 页。请缩减本批或取回已读内容。')
    return BatchAdmission('registered_closeout')


def _check_rows(history):
    return [data for row in history if isinstance(data := _updates(row).get('closeout_check'), dict)]


def _patch_allowed(call, context, history, check_rows, targets, prior):
    target = _path(call.arguments, context)
    if target not in targets:
        return '写入范围仅限本任务登记的文件。'
    latest = {row['check']: row for row in check_rows}
    if any(row['status'] in {'running', 'unverified', 'interrupted'} for row in latest.values()):
        return '先核对登记进程的终态，再修改验收中的文件。'
    if call.name == APPLY:
        preview_id = call.arguments.get('preview_id')
        patches = prior + history
        if any(row['name'] == APPLY and row.get('arguments', {}).get('preview_id') == preview_id for row in patches):
            return '此凭据已有写入尝试。核对文件内容后，需要修改时重新预览。'
        if not any(row['name'] == PREVIEW and _succeeded(row)
                   and _updates(row).get('path') == target and _updates(row).get('preview_id') == preview_id
                   and _updates(row).get('sha256') == call.arguments.get('expected_sha256') for row in patches):
            return '请用该目标当前版本的已登记预览凭据。'
    return ''


def named_check(args):
    return set(args) == {'check'} and args['check'] in ALL_CHECK_NAMES


def stop_summary(context, reason):
    """只报告当前收尾计划下的真实写入和检查回执。普通检查点沿用原说明。"""
    task = context['agent_task_state']
    plan = active_plan(task, context)
    if not plan:
        return '已暂停额外操作。' + reason
    scope = _registered_scope(plan, context)
    history = _prior_patches(task, plan, scope) + _history(task, plan)
    applied = {_updates(row).get('path') for row in history if row['name'] == APPLY and _succeeded(row)}
    latest = {row['check']: row['status'] for row in _check_rows(history)}
    states = {'pending': '未启动', 'running': '已启动', 'passed': '已有通过回执', 'failed': '失败',
              'stale': '文件版本已变更', 'unverified': '结果待核对'}
    details = '，'.join(f"{name} {states.get(latest.get(name, 'pending'), '状态待核对')}" for name in scope['checks'])
    return f"已暂停额外操作。已写入 {len(applied.intersection(scope['paths']))}/{len(scope['paths'])} 个登记文件。{details}。{reason}"


def _check_start(turn, context, call, history, check_rows, scope):
    options = scope['checks']
    name = (call.arguments['check'] if named_check(call.arguments)
            else next((key for key, args in options.items() if args == call.arguments), None))
    if name not in options:
        return check_guidance(scope), None
    latest = {row['check']: row for row in check_rows}
    if any(row['status'] == 'running' for row in latest.values()):
        return '先等待已登记的检查进程结束。', None
    if any(row['status'] in {'unverified', 'interrupted'} for row in latest.values()):
        return '上一次检查的启动结果无法确认，请先交付这一缺口。', None
    versions = _snapshot(turn, context, scope)
    if versions is None:
        return '无法核对被验收文件的当前版本。', None
    previous = latest.get(name)
    if previous and _same_version(versions, previous['versions']):
        if previous['status'] == 'passed':
            return '', {**previous, 'action': 'reuse'}
        if previous['status'] in {'failed', 'timed_out', 'cancelled'} and not any(
                retry.get('session_id') == previous.get('session_id') and retry['check'] == name
                for row in history if (retry := _updates(row).get('closeout_retry'))):
            return '当前内容已有失败回执。修改后可复验；外部条件已改变时用 retry_check 登记具体理由。', None
    return '', {'check': name, 'action': 'start', 'versions': versions, 'status': 'unverified',
                'previous_session': previous.get('session_id') if previous else None}


def _register_retry(turn, task, context, plan, name, reason, stop):
    """同一内容的环境复验只给一次，绑定实际失败进程；下一次失败不能复用旧说明。"""
    scope = _registered_scope(plan, context)
    history = _history(task, plan)
    latest = {row['check']: row for row in _check_rows(history)}
    failed = latest.get(name)
    current = _snapshot(turn, context, scope)
    if (name not in scope['checks'] or not failed or failed['status'] not in {'failed', 'timed_out', 'cancelled'}
            or not failed.get('session_id') or not _same_version(current, failed['versions'])):
        return refused(NAME, '只有当前内容的已确认失败进程可登记环境复验。')
    if any(retry['check'] == name and retry['content'] == current['content']
           for row in history if (retry := _updates(row).get('closeout_retry'))):
        return refused(NAME, '这份内容已登记过环境复验。请核对失败结果或修改相关文件。')
    note = {'check': name, 'session_id': failed['session_id'], 'content': current['content'],
            'text': f'复验 {name}。环境变化理由：{reason}。停止条件：{stop}。',
            'created': turn.service.task_store.clock()}
    return tool_result(NAME, {'closeout_retry': note})


def _poll_record(call, rows):
    args = call.arguments
    if set(args) - {'action', 'session_id', 'cursor', 'wait_seconds'} or args.get('action') != 'poll':
        return None
    session = args.get('session_id')
    pending = next((row for row in reversed(rows) if session and row.get('session_id') == session), None)
    cursor = args.get('cursor', 0)
    return pending if (pending and pending['status'] == 'running'
                       and type(cursor) is int and cursor == pending['cursor']) else None


def evaluate_call(turn, task, context, call):
    """返回拒绝理由与待登记进程信息。调用点用任务库当前原件重复核对。"""
    plan = active_plan(task, context)
    if not plan:
        return '当前输入或工作区需要先登记收尾范围。', None
    history = _history(task, plan)
    scope = _registered_scope(plan, context)
    prior = _prior_patches(task, plan, scope)
    check_rows = _check_rows(history)
    if call.name in {PREVIEW, APPLY}:
        return _patch_allowed(call, context, history, check_rows, scope['paths'], prior), None
    if call.name == SHELL:
        if call.arguments.get('action') == 'poll':
            pending = _poll_record(call, check_rows)
            if pending and pending['owner'] == [str(context.get('agent_work_id') or ''), context.get('agent_work_attempt', 0)]:
                return '', {**pending, 'action': 'poll'}
            return '只能轮询本次执行中由已登记检查启动的进程。', None
        return _check_start(turn, context, call, prior + history, check_rows, scope)
    return '收尾范围已登记。' + check_guidance(scope), None


def call_shell(handler, turn, task, context, call):
    """保留执行器原回执，检查状态只从经认证的命令、进程及文件版本派生。"""
    invocation = legacy_tool_call_to_invocation(call)
    # 原执行器在 Ultra 档自动添 confirm，派发层已核对模型提交的精确参数。
    if invocation.arguments.get('confirm') is True:
        invocation.arguments.pop('confirm')
    args = invocation.arguments
    reason, record = evaluate_call(turn, task, context, invocation)
    if reason:
        return refused(SHELL, reason)
    if record['action'] == 'reuse':
        # 返回已验真的原进程编号，不能再造一条进程完成或写入回执。
        return tool_result(SHELL, {'executed': False, 'reused_check': {'check': record['check'], 'status': 'passed',
                                                                       'session_id': record['session_id']},
                                   'message': '当前内容已有通过回执，已复用。'})
    record.pop('previous_session', None)
    scope = _registered_scope(active_plan(task, context), context)
    if named_check(args):
        # 始终使用当前绑定的宿主命令。审批展示、进程启动和摘要核对共用同一份参数。
        args = scope['checks'][record['check']]
        call = {'type': SHELL, **args}
        if context.get('agent_permission_mode') in {'full', 'ultra'} and getattr(handler, 'agent_auto_confirm_in_full_access', False):
            call['confirm'] = True
    from .permissions import ControlledTool

    def after_approval():
        if not _same_version(_snapshot(turn, context, scope), record['versions'], strict=True):
            return refused(SHELL, '批准期间验收文件发生变化，检查未启动。')
        return None

    try:
        if isinstance(handler, ControlledTool) and record['action'] == 'start':
            result = handler.execute(call=call, context=context, before_execute=after_approval)
        else:
            result = handler.execute(call=call, context=context)
    except Exception:
        result = {'status': 'error', 'tool_type': SHELL, 'code': 'closeout_shell_outcome_unknown',
                  'followup_context': '检查进程的执行结果无法确认。'}
    if not isinstance(result, dict):
        result = {'status': 'error', 'tool_type': SHELL, 'code': 'closeout_shell_outcome_unknown'}
    updates = result.get('state_updates', {})
    if updates.get('executed') is False:
        return result
    event = execution_event(handler, updates, context)
    session = updates.get('execution_session', {})
    expected = (sha256(args['command'].encode()).hexdigest() if record['action'] == 'start'
                else record['command_sha256'])
    status = 'unverified'
    if (event and event['command_sha256'] == expected
            and session.get('cwd') == context['angelos_workspace_binding']['root']
            and (record['action'] == 'start' or event['session_id'] == record['session_id'])):
        record.update(session_id=event['session_id'], command_sha256=expected, cursor=event['cursor'])
        status = session['status']
        if status != 'running':
            if not _same_version(_snapshot(turn, context, scope), record['versions'], strict=True):
                status = 'stale'
            else:
                exit_code = session.get('returncode')
                if status == 'completed' and type(exit_code) is int:
                    status = 'passed' if exit_code == 0 else 'failed'
                elif status == 'completed':
                    status = 'unverified'
    record.update(status=status, owner=[str(context.get('agent_work_id') or ''), context.get('agent_work_attempt', 0)])
    return {**result, 'state_updates': {**updates, 'closeout_check': record},
            'followup_context': f'{result.get("followup_context", "")}\n登记检查 {record["check"]}：{status}。'}


def notices(task):
    return [{'id': f'closeout:{row["execution_binding"]["attempt"]}:{row["id"]}',
             'created': plan['created'], 'text': plan['text'], 'source': 'host_task_checkpoint'}
            for row in task.get('tool_calls', ()) if row['name'] == NAME and _succeeded(row) and _bound(row, task, current=False)
            if (plan := _updates(row).get('task_closeout') or _updates(row).get('closeout_retry'))]


def verification(turn, task, context):
    plan = active_plan(task, context)
    if plan is None:
        for row, old in reversed(list(_plans(task))):
            if _bound(row, task):
                scope = _registered_scope(row, context)
                return {'registered_checks': dict.fromkeys(scope['checks'], 'pending'),
                        'registered_writes': dict.fromkeys(scope['paths'], 'pending')}
        return None
    history = _history(task, plan)
    latest = {row['check']: row for row in _check_rows(history)}
    scope = _registered_scope(plan, context)
    current = _snapshot(turn, context, scope)
    # 写入须有本尝试的成功回执，且其结果仍是磁盘现值。通过测试不抵销欠交文件。
    applied = {}
    for row in _prior_patches(task, plan, scope) + history:
        if row['name'] == APPLY and _succeeded(row):
            data = _updates(row)
            if any(artifact.get('applied') is True and artifact.get('path') == data.get('path')
                   and artifact.get('sha256') == data.get('sha256') for artifact in data.get('artifact_receipts', ())):
                applied[data['path']] = data['sha256']
    writes = {path: 'passed' if current and applied.get(path) == current['targets'][path] else 'pending'
              for path in scope['paths']}
    checks = {name: ('pending' if name not in latest else 'stale' if latest[name]['status'] in {'passed', 'failed'}
                     and not _same_version(current, latest[name]['versions']) else latest[name]['status'])
              for name in scope['checks']}
    return {'registered_checks': checks, 'registered_writes': writes}
