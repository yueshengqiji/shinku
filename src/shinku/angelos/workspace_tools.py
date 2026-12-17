"""把已有文件工具接到当前工作台任务，不让模型参数决定授权根目录。

工作台保存用户选定的目录及提交时快照；AgentService持有真实任务/授权。
本模块只在二者一致时分发到WorkspaceTool，预览按任务尝试隔离，所有读取、
写入与验收都会重新检查。四档权限仍由外层PermissionControls负责。
"""
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import sqlite3
from threading import RLock
from types import SimpleNamespace

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.angelos.host_capabilities import PreparedCapability, register_tools
from shinku.tools.workspace import WorkspaceAccess, WorkspaceTool, scope_key, tool_result
from .tool_batches import workspace_read_slot, workspace_read_target


class WorkbenchTools:
    def __init__(self, service, requester):
        self.service, self.requester = service, requester
        self.store = None
        self.lock = RLock()
        self.adapters = OrderedDict()
        self.tools = []

    def bind(self, store, permissions):
        """工作台绑定后才注册；兼容无工作台宿主自行安装的固定目录适配器。"""
        with self.lock:
            if self.store is not None:
                if self.store.path != store.path:
                    raise AgentBoundaryError('workspace_store_changed')
                return
            from .permissions import ControlledTool
            registry = self.service.executor.tool_host.registry
            tools = [WorkspaceInfo(self), *(RoutedWorkspaceTool(self, op)
                for op in ('search', 'read_lines', 'preview_patch', 'apply_patch'))]
            # 不覆盖旧根目录/预览状态，也不给旧工具补回原宿主未授予的权限。
            self.tools = [tool for tool in tools if registry.get(tool.tool_type) is None]
            registered = [ControlledTool(tool, permissions) if permissions is not None else tool for tool in self.tools]
            register_tools(registry, registered)
            # 注册与权限包装完成之后才允许授权，避免初始化中的裸工具被使用。
            self.store = store

    def binding(self, scope, task):
        """仅取工作台提交时快照；约束文字、模型路径或其他会话不能创建绑定。"""
        if self.store is None or scope.requester != self.requester or not scope.session.startswith('angelos:'):
            return None
        family = getattr(self.service, 'subagents', None)
        link = family.link(task.get('task_id', '')) if family is not None else None
        if link:
            if (scope.requester, scope.session) != (link['requester'], link['session']):
                return None
            task = self.service.task_store.read_current(link['parent_id'], requester=scope.requester, session=scope.session)
            if not task:
                return None
        requests = task.get('requests') or []
        if not requests:
            return None
        try:
            # 绑定仍核对同一时点的会话/工作区/原轮次；只读目标原件，不读取无关历史或申请写锁。
            with self.store.reading() as db:
                c = self.store.conversation_meta(scope.session[8:], db=db)
                w = self.store.get(db, 'workspace', c['workspaceId'])
                turn = self.store.turn(scope.session[8:], requests[0]['message_id'], db=db)
            snapshot = (turn or {}).get('workspace_snapshot', {})
            if (not turn or turn.get('task_id') != task.get('task_id')
                    or snapshot.get('id') != w['id'] or snapshot.get('path') != w['path']):
                return None
            path = w['path']
            if path and (not Path(path).is_dir() or str(Path(path).resolve()) != path):
                return None
            binding = {'id': w['id'], 'root': path}
            roots = sorted(set(snapshot.get('extra_write_roots', ())).intersection(w.get('extra_write_roots', ())))
            if roots:
                binding['extra_write_roots'] = roots
            if turn.get('workspace_description_role') == 'background' and snapshot.get('description'):
                binding['description'] = snapshot['description']
            if link or 'read_only' in {snapshot.get('access'), w.get('access')}:
                binding['access'] = 'read_only'
            return binding
        except (ValueError, OSError, KeyError):
            return None

    def current(self, context, name):
        """再次核验真实任务、尝试、消息绑定和最新授权；不相信旧工具上下文。"""
        requester, session, message = scope_key(context)
        old = context.get('agent_task_state', {})
        if requester != self.requester or not session.startswith('angelos:') or not message:
            raise AgentBoundaryError('workspace_not_authorized')
        # 单任务鉴权不需要分页计数，也不应为读取状态申请 SQLite 写锁。
        task = self.service.task_store.read_current(old.get('task_id', ''), requester=requester, session=session)
        if (not task or task.get('execution_attempt') != old.get('execution_attempt')
                or task.get('cancel_requested') or task.get('status') == 'canceled'):
            raise AgentBoundaryError('workspace_task_changed')
        if tuple((r['message_id'], r['text']) for r in task['requests']) != context['agent_request_scope'].requests:
            raise AgentBoundaryError('workspace_task_changed')
        scope = AgentScope(requester, session)
        grant = self.service._grant(scope, task, 'inspect')
        if (name not in grant.allowed_tools or not grant.policy.accepts(name)
                or grant.authorization_ref != context.get('agent_authority_revision')):
            raise AgentBoundaryError('workspace_not_authorized')
        binding = self.binding(scope, task)
        if binding is None or binding != context.get('angelos_workspace_binding'):
            raise AgentBoundaryError('workspace_binding_changed')
        return task, binding

    def search_liveness(self, context):
        """运行中的工作区搜索可以使用当前权限和协调器状态作轻量检查。"""
        work_id = context.get('agent_work_id')
        attempt = context.get('agent_work_attempt')
        allowed = context.get('agent_host_still_authorized')
        if not work_id or type(attempt) is not int or not callable(allowed):
            return None
        requester, session, _ = scope_key(context)
        coordinator = self.service.coordinator

        worker = coordinator.get(work_id, profile_user_id=requester, session_id=session)
        if not worker or not worker['worker_active']:
            return None  # 兼容非执行线程调用，仍逐次走原完整鉴权。

        def live():
            return allowed() and coordinator.worker_is_live(work_id, attempt=attempt,
                                                           profile_user_id=requester, session_id=session)

        return live

    def tool(self, context, operation, *, extra_root=None):
        name = 'workspace_' + operation
        task, binding = self.current(context, name)
        root = binding.get('root') if binding else ''
        if not root:
            if operation in {'preview_patch', 'apply_patch'}:
                raise AgentBoundaryError('workspace_directory_not_selected')
            root = str(Path.cwd().resolve())
        if extra_root:
            if (context.get('angelos_permission_level') != 'aleph' or binding.get('access') == 'read_only'
                    or extra_root not in binding.get('extra_write_roots', ())
                    or Path(extra_root).resolve(strict=True) != Path(extra_root)):
                raise AgentBoundaryError('workspace_write_outside_scope')
            root = extra_root
        key = (task['task_id'], task['execution_attempt'], root, context['agent_authority_revision'])
        with self.lock:
            if key not in self.adapters:
                def authorized(ctx, write):
                    _, latest = self.current(ctx, 'workspace_apply_patch' if write else ctx['_angelos_workspace_operation'])
                    return not extra_root or (extra_root in latest.get('extra_write_roots', ())
                        and latest.get('access') != 'read_only' and Path(extra_root).resolve(strict=True) == Path(extra_root))
                # 各操作共享同一任务的预览缓存，其他任务/尝试不能套用预览凭据；放宽只读并开启敏感防护。
                family = getattr(self.service, 'subagents', None)
                child = family.link(task['task_id']) if family is not None else None
                access = WorkspaceAccess(root, authorize=authorized, allow_external_read=not extra_root and not child,
                                         anchor_root=bool(extra_root))
                self.adapters[key] = {op: WorkspaceTool(access, op, reuse_line_reads=(op == 'read_lines'), python_map=True)
                    for op in ('search', 'read_lines', 'preview_patch', 'apply_patch')}
                while len(self.adapters) > 128:
                    self.adapters.popitem(last=False)
            self.adapters.move_to_end(key)
            return self.adapters[key][operation]


class RoutedWorkspaceTool:
    """元数据复用原工具；执行时按可信工作台绑定分发，绝不改全局工具根目录。"""
    def __init__(self, owner, operation):
        self.owner, self.operation = owner, operation
        self.template = WorkspaceTool(None, operation, python_map=True)
        self.agent_observation_receipt_fields = (*self.template.agent_observation_receipt_fields, 'scope_audit')

    def __getattr__(self, name):
        return getattr(self.template, name)

    def tool_metadata(self):
        schema = self.template.tool_metadata().input_schema
        schema['properties']['scope_reason'] = {
            'type': 'string', 'maxLength': 320,
            'description': 'ALEPH 跨目录或定点访问 private 内文件时，说明此操作与当前任务的关系及所需最小范围。'}
        return SimpleNamespace(input_schema=schema)

    def build_prompt_instruction(self):
        return self.template.build_prompt_instruction(patch_scope='工作区内用相对路径，ALEPH 额外可写根内用绝对路径。') + (
            ' ALEPH 跨区时选最小目标，先在 scope_reason 写明用途；一次理由只随本次调用，'
            '在当前授权内直接执行。遇到真实拒绝请报告具体回执，勿改用 Shell 绕行。')

    def normalize_call(self, call):
        if not isinstance(call, dict):
            return None
        reason = call.get('scope_reason')
        args = self.template.normalize_call({k: v for k, v in call.items() if k != 'scope_reason'})
        if args is None or reason is None:
            return args
        if not isinstance(reason, str) or len(reason) > 320 or not reason.strip():
            return None
        return {**args, 'scope_reason': reason.strip()}

    @staticmethod
    def extra_root(context, target):
        """只选择快照中明确登记的根；最长匹配保证嵌套目录的预览和验收使用同一适配器。"""
        roots = (context.get('angelos_workspace_binding') or {}).get('extra_write_roots', ())
        return max((r for r in roots if target.is_relative_to(r)), key=len, default=None)

    def agent_workspace_root(self, context):
        return self.owner.current(context, self.tool_type)[1]['root']

    def agent_parallel_read_target(self, arguments, context):
        if self.operation == 'read_lines':
            return workspace_read_target(arguments, context)
        return None

    def agent_previous_observation_changed(self, *, invocation, context):
        if self.operation != 'read_lines':
            return False
        context = {**context, '_angelos_workspace_operation': self.tool_type}
        tool = self.owner.tool(context, self.operation)
        return tool.previous_line_read_changed({k: v for k, v in invocation.arguments.items() if k != 'scope_reason'}, context)

    def agent_cached_read_available(self, arguments, context):
        if self.operation != 'read_lines':
            return False
        context = {**context, '_angelos_workspace_operation': self.tool_type}
        tool = self.owner.tool(context, self.operation)
        return tool.cached_line_read_available({k: v for k, v in arguments.items() if k != 'scope_reason'}, context)

    def execute(self, *, call, context):
        context = {**context, '_angelos_workspace_operation': self.tool_type}
        try:
            with workspace_read_slot() if self.operation == 'read_lines' else nullcontext():
                tool = self.owner.tool(context, self.operation)
                if self.operation == 'search':
                    context['_angelos_search_live'] = self.owner.search_liveness(context)
                args = self.normalize_call(call)
                if args is None:
                    return tool_result(self.tool_type, {'code': 'invalid_workspace_arguments'}, error='invalid_workspace_arguments')
                reason = args.pop('scope_reason', '')
                path = Path(args.get('path', '.'))
                target = tool.access.root / path
                external = not target.is_relative_to(tool.access.root)
                protected = not external and target.relative_to(tool.access.root).parts[:1] == ('private',)
                if context.get('angelos_permission_level') != 'aleph' or not (external or protected):
                    result = tool.execute(call=args, context=context)
                else:
                    result = self.execute_scoped(tool, args, context, target, external, reason)
                binding = context['angelos_workspace_binding']
                if not external and binding['root']:
                    return self._manual_edit_hint(result, binding, target)
                return result
        except AgentBoundaryError as exc:
            code = str(exc) or 'workspace_boundary_error'
            messages = {
                'workspace_directory_not_selected': '当前任务未选定工作区目录，无法执行修改操作。',
                'workspace_not_authorized': '当前任务没有操作工作区的授权。',
                'workspace_task_changed': '任务状态或授权版本已更新，请重新发起操作。',
                'workspace_binding_changed': '工作区绑定已变更，请重新确认。',
            }
            msg = messages.get(code, f'工作区边界拦截: {code}')
            return tool_result(self.tool_type, {'code': code, 'message': msg}, error=code)
        except ValueError as exc:
            code = str(exc) or 'invalid_workspace_request'
            if code == 'sensitive_path_blocked':
                msg = '所选路径属于受保护的敏感凭据或系统目录，已拦截读取。'
            elif code == 'workspace_write_outside_scope':
                msg = '工作区写操作严禁越界，仅限工作区根目录内的文件。'
            else:
                msg = f'工作区请求参数错误: {code}'
            return tool_result(self.tool_type, {'code': code, 'message': msg}, error=code)
        except OSError as exc:
            return tool_result(self.tool_type, {'code': 'workspace_os_error', 'message': f'文件系统访问失败: {exc}'}, error='workspace_os_error')

    def _manual_edit_hint(self, result, binding, target):
        """人工写入只作为文件版本说明；不计入模型自己的写入或验收证据。"""
        state = result.get('state_updates') or {}
        conflict = state.get('error_code') == 'file_version_conflict'
        if not conflict and (self.operation != 'read_lines' or not state.get('sha256')):
            return result
        from .files import manual_version_key
        relative = str(target.relative_to(binding['root']))
        try:
            saved = self.owner.store.read('manual_file_version',
                manual_version_key(binding['id'], binding['root'], relative))
        except (ValueError, OSError, sqlite3.Error):
            return result
        if not conflict and saved['version'] != state['sha256']:
            return result
        note = ('该文件有人工编辑记录，旧版本已失效，请重读相关行再生成补丁。' if conflict
                else '此版本由用户在工作台编辑器保存，本次读取已核对当前版本。')
        result['state_updates']['user_edit_notice'] = note
        result['followup_context'] += '\n' + note
        return result

    def execute_scoped(self, tool, args, context, target, external, reason):
        """记录本次请求的理由和目标。拒绝先于 I/O；改写仍走原来的预览、版本及授权复查。"""
        from shinku.tools.workspace_security import is_sensitive_path
        audit = {'target': str(target), 'operation': self.operation, 'reason': reason,
                 'boundary': 'external' if external else 'private'}

        def refused(code, message):
            return tool_result(self.tool_type, {'code': code, 'message': message, 'scope_audit': audit,
                                               'executed': False}, error=code)

        if '..' in target.parts or '.git' in target.parts or is_sensitive_path(target):
            return refused('sensitive_path_blocked', '目标路径受保护。')
        if external and self.operation in {'preview_patch', 'apply_patch'}:
            root = self.extra_root(context, target)
            if not root or context['angelos_workspace_binding'].get('access') == 'read_only':
                return refused('workspace_write_outside_scope', '当前工作区未授权对目标执行跨区补丁。')
            tool = self.owner.tool(context, self.operation, extra_root=root)
        if not reason:
            return refused('workspace_scope_reason_required', '请为本次最小目标填写 scope_reason 后继续。')
        if self.operation == 'search':
            context['_angelos_scope_search'] = True
        result = tool.execute(call=args, context=context)
        result['state_updates']['scope_audit'] = audit
        return result

    def agent_verify_result(self, *, receipt, context):
        context = {**context, '_angelos_workspace_operation': self.tool_type}
        try:
            extra_root = None
            if self.operation in {'preview_patch', 'apply_patch'} and receipt.get('path'):
                extra_root = self.extra_root(context, Path(receipt['path']))
            return self.owner.tool(context, self.operation, extra_root=extra_root).agent_verify_result(receipt=receipt, context=context)
        except (AgentBoundaryError, OSError, ValueError):
            return {'result_valid': False}


class WorkspaceInfo:
    tool_type = 'workspace_info'
    agent_permission_class = 'read'
    agent_progress_class = 'observe'
    agent_execution_evidence = False
    agent_observation_receipt_fields = ('path', 'kind')

    def __init__(self, owner):
        self.owner = owner

    def build_prompt_instruction(self):
        return ('知道文件或目录路径时，传 path 直接检查类型和是否存在，沿用已定位的子项目路径。'
                '不传 path 时读取工作区绑定和Angelos自身运行源码位置。'
                '目录为空时没有工作区文件授权；运行源码位置仅作定位线索，不代表已读或其他服务的加载位置。')

    def tool_metadata(self):
        return SimpleNamespace(input_schema={'type': 'object', 'properties': {
            'path': {'type': 'string', 'minLength': 1, 'maxLength': 4096,
                     'description': '工作区相对路径或工作区内绝对路径。仅检查此路径，不枚举目录。'},
        }, 'additionalProperties': False})

    def normalize_call(self, call):
        if not isinstance(call, dict):
            return None
        args = {k: v for k, v in call.items() if k != 'type' and not k.startswith('_tool_')}
        if not args:
            return args
        path = args.get('path')
        if set(args) == {'path'} and isinstance(path, str) and path.strip() and len(path) <= 4096:
            return args
        return None

    def agent_parallel_read_target(self, arguments, context):
        return workspace_read_target(arguments, context)

    @staticmethod
    def _source_candidates():
        """列出可能的源码目录并标注置信度；不扫描磁盘、不读其他服务状态。"""
        out = []
        try:
            shinku_pkg = Path(__file__).resolve().parents[1]
            out.append({'role': 'shinku_package', 'path': str(shinku_pkg),
                        'confidence': 'observed_loaded_module',
                        'note': '本模块实际加载所在的 shinku 包目录'})
            private_src = shinku_pkg.parents[1] / 'private' / 'src' if shinku_pkg.name == 'shinku' else None
            if private_src is not None and (private_src / 'shinku_private').is_dir():
                out.append({'role': 'shinku_private_package', 'path': str(private_src / 'shinku_private'),
                            'confidence': 'observed_sibling_tree',
                            'note': '同层 private/src 下的私有实现包'})
        except (IndexError, OSError):
            pass
        if not any(c['path'] == str(Path(__file__).resolve().parents[1]) for c in out):
            out.append({'role': 'shinku_package', 'path': str(Path(__file__).resolve().parents[1]),
                        'confidence': 'observed_loaded_module', 'note': '本模块加载目录'})
        home = Path.home()
        releases = home / '.local' / 'share' / 'angelos-cli' / 'releases'
        if releases.is_dir():
            out.append({'role': 'cli_release_dir', 'path': str(releases),
                        'confidence': 'observed_existence',
                        'note': 'CLI 发布副本目录，~/.local/bin/angelos 可指向其中某个哈希目录'})
        return out

    def execute(self, *, call, context):
        args = self.normalize_call(call)
        if args is None:
            return tool_result(self.tool_type, {'code': 'invalid_workspace_arguments'}, error='invalid_workspace_arguments')
        try:
            _, binding = self.owner.current(context, self.tool_type)
            if 'path' in args:
                if not binding['root']:
                    raise ValueError('workspace_directory_not_selected')
                # 路径参数只能选中绑定根内的对象；访问前沿用工作台的实时授权复查。
                def authorized(ctx, write):
                    return not write and self.owner.current(ctx, self.tool_type)[1] == binding

                access = WorkspaceAccess(binding['root'], authorize=authorized)
                if str(access.root) != binding['root']:
                    raise AgentBoundaryError('workspace_binding_changed')
                with workspace_read_slot():
                    location = access.inspect_path(args['path'], context)
                return tool_result(self.tool_type, {**location, 'is_execution_evidence': False})
            candidates = self._source_candidates()
            return tool_result(self.tool_type, {'workspace': binding,
                'angelos_source_directory': candidates[0]['path'],
                'angelos_source_candidates': candidates,
                'process_working_directory': str(Path.cwd()), 'is_execution_evidence': False})
        except AgentBoundaryError:
            return tool_result(self.tool_type, {'code': 'workspace_unavailable'}, error='workspace_unavailable')
        except (OSError, ValueError) as exc:
            code = str(exc) if isinstance(exc, ValueError) else 'workspace_access_failed'
            return tool_result(self.tool_type, {'kind': 'unavailable', 'code': code}, error=code)


def prepare_workspace_tools(service, requester):
    """构造/注册内置能力并返回授权变换，不修改 service.authorize。"""
    owner = WorkbenchTools(service, requester)

    def extend_grant(grant, scope, task, operation):
        if grant is None or scope.requester != requester or not scope.session.startswith('angelos:'):
            return grant
        binding = owner.binding(scope, task)
        names = {t.tool_type for t in owner.tools if binding is not None
                 and (binding.get('root') or t.tool_type == 'workspace_info')
                 and grant.policy.accepts(t.tool_type)}
        if grant.permission_mode in {'read', 'readonly'}:
            names.discard('workspace_apply_patch')
        # 历史任务恢复仍沿用提交时能力上界；加载新版本不能给旧任务追加权限，
        # 否则既扩大旧授权，也会触发原恢复门的resume_permission_expansion。
        previous = task.get('host_grant')
        if isinstance(previous, dict):
            names.intersection_update(previous.get('allowed_tools', ()))
        risks = {t.tool_type: 'low' for t in owner.tools if t.tool_type != 'workspace_apply_patch'}
        policy = replace(grant.policy, risk_by_tool={**risks, **grant.policy.risk_by_tool})
        # 每次执行/恢复重读规则，放在单独宿主上下文，不变成必读附件或硬验收项。
        instructions = None
        if binding is not None:
            from .workspace_instructions import read_instructions
            instructions = read_instructions({'path': binding['root']})
            if binding.get('extra_write_roots'):
                instructions['aleph_extra_write_roots'] = binding['extra_write_roots']
            if binding.get('description'):
                instructions['workspace_description'] = binding['description']
                instructions['guidance'] += ' 工作区简介供理解项目及适用任务；当前请求决定任务，实际权限以宿主为准。'
        allowed = grant.allowed_tools | names
        if binding is not None and binding.get('access') == 'read_only':
            # 使用原只读档位的工具分类，覆盖已授权的 Shell 和插件，不能仅移除补丁入口。
            from .permissions import read_only
            registry = service.executor.tool_host.registry
            writes = {name for name in allowed if not read_only(registry.get(name))}
            allowed -= writes
            policy = replace(policy, blocked=policy.blocked | writes)
        return replace(grant, allowed_tools=allowed, policy=policy,
            tool_context={**grant.tool_context, 'angelos_workspace_binding': binding,
                          'angelos_workspace_instructions': instructions,
                          'angelos_investigation_guidance': True})
    return PreparedCapability(owner, extend_grant)


def install_workspace_tools(service, requester):
    """旧安装入口：复用准备结果，保持原返回值、冲突规则和独立接线行为。"""
    prepared = prepare_workspace_tools(service, requester)
    service.authorize = prepared.authorizer(service.authorize)
    return prepared.value
