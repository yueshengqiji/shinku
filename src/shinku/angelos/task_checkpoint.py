"""Angelos 软预算检查。续跑凭据来自本轮任务库的真实回执，原授权和硬预算仍由原宿主持有。"""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import PurePosixPath
import re
from types import SimpleNamespace

from shinku.agent.budget import current_task_budget
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.information import safe_text
from shinku.tools.workspace import tool_result
from shinku.tools.workspace_security import is_sensitive_path
from .tool_batches import DOC_TOOL_CALL_SOFT_LIMIT, document_edit, local_edit, workspace_read_target


EXTENSION_TOOL = 'request_task_extension'
CLOSEOUT_LIMIT = 4
_LINE_PAGE = 120
_FILE = re.compile(r'(?<![\w./-])(?:[\w.~/-]+/)?[\w.-]+\.[a-zA-Z][a-zA-Z0-9]{0,11}(?![a-zA-Z0-9_./-])')
_DOCS = re.compile(r'(?<![a-z])docs(?![a-z])', re.I)
_NEGATED = re.compile(r'禁止|不得|不要|别碰|别读|别改|别动|不(?:要)?(?:读取|读|查看|修改|改|触碰|碰|动)|'
                      r'\b(?:do not|don\x27t|never|exclude|skip)\b', re.I)
_CLAUSE = re.compile(r'[，,。；;！!？?\n]|然后|\bthen\b', re.I)
_WORKSPACE_TOOLS = {'workspace_info', 'workspace_read_lines', 'workspace_preview_patch', 'workspace_apply_patch'}


# 查账、接续与规划共享有限豁免；连续空转最终仍会触发检查点。
_NAVIGATION_TOOLS = frozenset({'read_task_records', 'read_work_context', 'update_work_plan',
                               'link_prior_request', 'task_material_read'})
_NAVIGATION_DISCOUNT_LIMIT = 8


def tool_count(task):
    budget = current_task_budget()
    total = budget.tool_usage()['tools'] if budget is not None else task.get('budget', {}).get('tools', 0)
    return checkpoint_counts(task, total)['used']


def checkpoint_counts(task, total):
    """运行中与历史快照共用抵扣算法，历史快照只用持久化计数。"""
    # 保留原有缓存复读口径。同一回执只能扣一次，跨尝试须仍属于同任务；不写硬预算。
    references = _workspace_read_references(task)
    reused = navigation = 0
    for row in task.get('tool_calls', ()):
        cached = _reused_read(row, references)
        if not _succeeded(row) or not (cached or row.get('name') in _NAVIGATION_TOOLS):
            continue
        if _bound(row, task, current=False):
            if cached:
                reused += 1
            else:
                navigation += 1
    discount = min(navigation, _NAVIGATION_DISCOUNT_LIMIT)
    return {'total': total, 'used': max(0, total - reused - discount),
            'cached': reused, 'navigation_discount': discount}


def first_limit(context):
    """由原始用户请求选择首段额度，模型计划或随后的恢复不能修改这段分类。"""
    requests = context.get('agent_task_state', {}).get('requests', ())
    text = requests[0]['text'] if requests else ''
    if document_edit(text):
        return DOC_TOOL_CALL_SOFT_LIMIT
    if local_edit(text) and len(set(_FILE.findall(text))) == 1:
        return 8
    # 仅放宽没有工具硬上限的托管通用任务，剩余额度为零不是无限。
    budget = current_task_budget()
    return 64 if budget is not None and budget.managed and budget.tool_remaining() is None else 32


def _path(args, context):
    target = workspace_read_target(args, context)
    if target is None or is_sensitive_path(target, resolve_links=False):
        return None
    return str(target.relative_to(context['angelos_workspace_binding']['root']))


def _paths_in(text, context):
    return {_path({'path': match}, context) for match in _FILE.findall(text)} - {None}


def _requested_paths(task, context):
    # 只取原始用户路径；模型填写的 objective、计划状态和工具参数不能定义交付目标。
    return {path for row in task.get('requests', ()) for path in _paths_in(row['text'], context)} - _excluded_paths(task, context)


def _excluded_paths(task, context):
    """用户提到路径也可能是在排除它；续跑不能用这种提及或旧回执放行。"""
    paths = set()
    for row in task.get('requests', ()):
        for clause in _CLAUSE.split(row['text']):
            marker = _NEGATED.search(clause)
            if marker:
                paths.update(_paths_in(clause[marker.end():], context))
    return paths


def _bound(row, task, *, current=True):
    binding = row.get('execution_binding') or {}
    return (all(binding.get(key) == task[key] for key in ('task_id', 'requester', 'session'))
            and (not current or binding.get('attempt') == task['execution_attempt']))


def _updates(row):
    return row.get('data', {}).get('state_updates') or {}


def _succeeded(row):
    return row.get('status') == 'ok' and row.get('executed') is True


def _workspace_read_references(task):
    return {locator['reference']: _updates(row).get('path') for row in task.get('tool_calls', ())
            if row.get('name') == 'workspace_read_lines' and _succeeded(row)
            and isinstance((locator := row.get('material_reference') or {}).get('reference'), str)
            and locator.get('complete') is True and _bound(row, task, current=False)}


def _task_material_references(task):
    """收集同任务已完成工具（含跨尝试与非零退出进程）产出的完整材料引用及可选文件路径。"""
    refs = {}
    for row in task.get('tool_calls', ()):
        if not (_bound(row, task, current=False) and row.get('executed') is True):
            continue
        locator = row.get('material_reference') or {}
        ref = locator.get('reference')
        if isinstance(ref, str) and ref and locator.get('complete') is True:
            refs[ref] = (row.get('name'), _updates(row).get('path'))
    return refs


def _reused_read(row, references):
    if row.get('name') == 'workspace_read_lines':
        return _updates(row).get('reused_read') is True
    if row.get('name') == 'task_material_read':
        receipt = _updates(row).get('material_read_receipt') or {}
        return receipt.get('reference') in references
    return False


def _read_spec(args, context):
    path = _path(args, context)
    start, count = args.get('start_line', 1), args.get('line_count', _LINE_PAGE)
    if path and type(start) is int and 1 <= start <= 100000 and type(count) is int and 1 <= count <= _LINE_PAGE:
        return {'path': path, 'start_line': start, 'line_count': count}
    return None


def _spec_key(spec):
    return spec['path'], spec['start_line'], spec['line_count']


def _authority_id(value):
    return sha256(str(value).encode()).hexdigest()


def _search_matched_paths(view, context):
    """从 workspace_search 回执提取规范工作区文件路径，兼容持久化 matched_paths 与完整 matches。"""
    raw_paths = []
    summary = view.get('matched_paths')
    if isinstance(summary, list):
        raw_paths.extend(item for item in summary if isinstance(item, str))
    matches = view.get('matches')
    if isinstance(matches, list):
        for item in matches:
            if isinstance(item, dict) and item.get('kind') != 'directory' and isinstance(item.get('path'), str):
                raw_paths.append(item['path'])
    return {_path({'path': item}, context) for item in raw_paths} - {None}


def _anchor(task, context, ref, spec):
    """同任务回执须直接定位目标文件；支持 workspace_search 命中定位与已读文件的非相邻未覆盖行段补读。"""
    path = spec['path']
    if path in _excluded_paths(task, context):
        return None
    if any(row['message_id'] == ref and path in _paths_in(row['text'], context) for row in task['requests']):
        return '用户明确指定了该文件'
    # 只读定位回执允许跨执行尝试沿用，与跨尝试累计的 tool_count 口径一致；排除项与授权仍按当前上下文核对。
    matches = [row for row in task.get('tool_calls', ()) if row.get('id') == ref
               and _bound(row, task, current=False) and _succeeded(row)]
    if len(matches) != 1:
        return False
    row = matches[0]
    view = _updates(row)
    if row['name'] == 'workspace_search':
        return '本任务搜索结果已定位该文件' if path in _search_matched_paths(view, context) else None
    if view.get('path') != path:
        return False
    if row['name'] == 'workspace_info':
        return '本轮已定位该文件' if view.get('kind') == 'file' else None
    if row['name'] == 'workspace_read_lines' and view.get('reused_read') is not True:
        start, end, total = (view.get(key) for key in ('start_line', 'end_line', 'total_lines'))
        spec_end = spec['start_line'] + spec['line_count'] - 1
        if (view.get('read_complete') is not True
                and all(type(n) is int for n in (start, end, total))
                and 1 <= spec['start_line'] <= total
                and not (start <= spec_end and spec['start_line'] <= end)):
            # 取消必须严格相邻行的限制，允许跳读同一文件其他未覆盖函数；与已读页的重叠仍由 _used_or_covered 拦截。
            if spec['start_line'] == end + 1 or spec['start_line'] + spec['line_count'] == start:
                return f'本轮已读第 {start}–{end} 行，本次补读相邻范围'
            return f'本轮已读第 {start}–{end} 行，本次补读第 {spec["start_line"]}–{min(total, spec_end)} 行'
    return None


def _extension_rows(task):
    for row in task.get('tool_calls', ()):
        if row.get('name') == EXTENSION_TOOL and _succeeded(row) and _bound(row, task, current=False):
            data = _updates(row).get('task_extension')
            if isinstance(data, dict):
                yield row, data


def _used_or_covered(task, context, spec):
    start = spec['start_line']
    end = start + spec['line_count'] - 1
    for row in task.get('tool_calls', ()):
        if (row.get('name') != 'workspace_read_lines' or not _bound(row, task)
                or not _succeeded(row) or _path(row.get('arguments', {}), context) != spec['path']):
            continue
        view = _updates(row)
        first, last = view.get('start_line'), view.get('end_line')
        if view.get('read_complete') is True or (type(first) is int and type(last) is int and first <= end and start <= last):
            return True
    return False


def _pending_extension(task, context):
    """只承认同次执行、当前输入和授权下已落盘的理由。实际调用一旦开始即不能在恢复后重放。"""
    seen = set()
    active_auth = _authority_id(context.get('agent_authority_revision'))
    last_input = task['requests'][-1]['message_id']
    for row in reversed(task.get('tool_calls', ())):
        if not _bound(row, task):
            continue
        if row['name'] == 'workspace_read_lines' and row.get('executed') is not False:
            target = _read_spec(row.get('arguments', {}), context)
            if target:
                seen.add(_spec_key(target))
        if row['name'] != EXTENSION_TOOL or not _succeeded(row):
            continue
        data = _updates(row).get('task_extension')
        if (isinstance(data, dict) and data['authority'] == active_auth and data['input'] == last_input
                and row['execution_binding'].get('work_id') == str(context.get('agent_work_id') or '')
                and row['execution_binding'].get('work_attempt') == context.get('agent_work_attempt', 0)):
            return data if _spec_key(data['read']) not in seen else None
    return None


def _requested_edits(task, context):
    """复用检查点原有的用户修改目标，只从任务请求中取路径。"""
    edits = [clause for row in task['requests'] for clause in _CLAUSE.split(row['text'])
             if not _NEGATED.search(clause) and local_edit(clause)]
    return edits, {target for clause in edits for target in _paths_in(clause, context)}


def _closing_call(task, context, invocation):
    if invocation.name not in _WORKSPACE_TOOLS:
        return False
    path = _path(invocation.arguments, context)
    if path is None or path in _excluded_paths(task, context):
        return False
    calls = [row for row in task.get('tool_calls', ()) if _bound(row, task) and _succeeded(row)]
    previews = [row for row in calls if row['name'] == 'workspace_preview_patch' and _updates(row).get('path') == path]
    text = task['requests'][0]['text']
    known_doc = (document_edit(text) and _DOCS.search(text) is not None and PurePosixPath(path).suffix.lower() == '.md'
            and 'docs' in PurePosixPath(path).parts[:-1]
            and any(row['name'] == 'workspace_read_lines' and _updates(row).get('path') == path for row in calls))
    if invocation.name in {'workspace_info', 'workspace_read_lines'}:
        return path in _requested_paths(task, context) or bool(previews) or known_doc
    edits, targets = _requested_edits(task, context)
    if not (path in targets or known_doc or (not targets and edits and previews)):
        return False
    if invocation.name == 'workspace_apply_patch':
        # 原预览、版本和权限仍由现有写适配器实时重验。
        return any(_updates(row).get('preview_id') == invocation.arguments.get('preview_id') for row in previews)
    return True


def closeout_guidance(context):
    """只投影已登记的收尾操作，首段计数与跨界条件留给准入层。"""
    from .task_closeout import NAME as CLOSEOUT_TOOL, active_plan, check_guidance, _registered_scope
    from shinku.agent_runtime.reply_delivery import delivery_turn
    turn = delivery_turn(context)
    task = context['agent_task_state']
    if turn is not None and CLOSEOUT_TOOL in turn.admitted_tool_names:
        plan = active_plan(task, context)
        if plan:
            return '已登记收尾范围。缺原文或版本时，定点读取登记目标。' + check_guidance(_registered_scope(plan, context))
    return ''


def checkpoint_feedback(turn):
    """仅在操作被拒时解释下一步；没有的工具不能引导模型调用。"""
    from .task_closeout import NAME as CLOSEOUT_TOOL
    guidance = '本次操作不在当前可执行范围内。'
    if turn is not None and CLOSEOUT_TOOL in turn.admitted_tool_names:
        guidance += '需要落盘或验收时，单独用 prepare_task_closeout 登记理由、目标和检查。'
    if turn is not None and EXTENSION_TOOL in turn.admitted_tool_names:
        return guidance + f'定点补读可在读取参数中提供 investigation_reason，或单独使用 {EXTENSION_TOOL}。'
    return guidance + '当前任务没有额外定点读取入口。'


def _cached_batch(context, invocations):
    """越过软阈值允许复用缓存读取，以及读取本任务已完成工具产出的合法材料；原权限与排除项仍实时校验。"""
    if any(call.name not in {'workspace_read_lines', 'task_material_read'} for call in invocations):
        return False
    from shinku.agent_runtime.reply_delivery import delivery_turn
    turn = delivery_turn(context)
    if turn is None:
        return False
    task = context['agent_task_state']
    checker = getattr(turn.handlers.get('workspace_read_lines'), 'agent_cached_read_available', None)
    references = _task_material_references(task) if 'task_material_read' in turn.admitted_tool_names else {}
    excluded = _excluded_paths(task, context)
    try:
        for call in invocations:
            if call.name == 'workspace_read_lines':
                if 'workspace_read_lines' not in turn.admitted_tool_names:
                    return False
                path = _path(call.arguments, context)
                if not path or path in excluded or not callable(checker) or not checker(call.arguments, context):
                    return False
            else:
                reference = call.arguments.get('reference')
                if not isinstance(reference, str) or reference not in references:
                    return False
                source_tool, raw_path = references[reference]
                if source_tool in _WORKSPACE_TOOLS:
                    path = _path({'path': raw_path}, context) if isinstance(raw_path, str) else None
                    if not path or path in excluded:
                        return False
                elif isinstance(raw_path, str):
                    path = _path({'path': raw_path}, context)
                    if path and path in excluded:
                        return False
    except (AgentBoundaryError, OSError, ValueError):
        return False
    return True


@dataclass
class BatchAdmission:
    """批次只作一次准入决定；可归因到单项的拒绝按原调用顺序登记（从 1 起）。"""
    kind: str
    reason: str = ''
    read_issues: dict[int, str] = field(default_factory=dict)
    correction: bool = False
    extension: dict | None = None

    def rejection_receipt(self, position, code):
        if not self.read_issues:
            return self.reason, {'code': code, **({'correction': True, 'detail': self.reason} if self.correction else {})}
        blockers = list(self.read_issues)
        if position in self.read_issues:
            disposition = 'rejected'
            message = self.read_issues[position]
        else:
            disposition = 'skipped'
            indices = '、'.join(map(str, blockers))
            message = f'因同批第 {indices} 项被拒，本项未执行，可重新提交。'
        return message, {'code': code, 'batch_disposition': disposition,
                         'blocking_positions': blockers, 'detail': message}


def admission(context, invocations):
    """返回允许类型或拒绝原因。阈值附近整批判定，防止并行或混合批次提前越线。"""
    budget = current_task_budget()
    if budget is not None and budget.tool_remaining() == 0:
        return BatchAdmission('normal')  # 已用尽的硬额度由原预算门报告，无续跑例外。
    task = context['agent_task_state']
    from shinku.agent_runtime.reply_delivery import delivery_turn
    from .task_closeout import (NAME as CLOSEOUT_TOOL, READ as CLOSEOUT_READ, check_guidance, _registered_scope, active_plan, evaluate_call,
                                target_read_admission)
    turn = delivery_turn(context)
    if turn is not None and CLOSEOUT_TOOL in turn.admitted_tool_names:
        plan = active_plan(task, context)
        if any(call.name == CLOSEOUT_TOOL and not call.protocol_error for call in invocations):
            # 登记单独派发，避免等待范围批准时执行同批写入或命令。
            if len(invocations) != 1:
                return BatchAdmission('', '请单独登记收尾说明，再提交补丁或验收。', correction=True)
            if plan is None:
                return BatchAdmission('normal')
            if invocations[0].arguments.get('retry_check'):
                # 复验说明按失败进程和内容版本绑定，不能用理由的字面重复判断额度。
                return BatchAdmission('registered_retry_reason')
            if invocations[0].arguments.get('amend') is True:
                # 受限增量增补由 PrepareTaskCloseout.execute 实时核验次数上限、检查终态与增量边界。
                return BatchAdmission('registered_closeout')
            return BatchAdmission('', '收尾说明已经登记。' + check_guidance(_registered_scope(plan, context)))
        if plan is not None:
            if _cached_batch(context, invocations):
                return BatchAdmission('cache_only')
            reading = all(call.name == CLOSEOUT_READ for call in invocations)
            if len(invocations) != 1 and not reading:
                return BatchAdmission('', '请单独提交登记目标的分行读取，补丁和检查请逐项执行。', correction=True)
            stored = turn.service.task_store.read_current(turn.task_id, requester=turn.scope.requester,
                                                          session=turn.scope.session)
            if not stored or active_plan(stored, context) != plan:
                return BatchAdmission('', '收尾说明尚未写入任务进度，操作未执行。')
            if reading:
                return target_read_admission(stored, plan, context, invocations)
            call = invocations[0]
            reason, record = evaluate_call(turn, stored, context, call)
            if reason:
                return BatchAdmission('', reason)
            if record and (record['action'] == 'reuse' or record['action'] == 'start' and record.get('previous_session')):
                return BatchAdmission('registered_recheck')
            if call.name == 'workspace_preview_patch':
                return BatchAdmission('registered_preview')
            return BatchAdmission('registered_closeout')
    used, limit = tool_count(task), first_limit(context)
    if len(invocations) > 1 and any(call.name == EXTENSION_TOOL for call in invocations):
        return BatchAdmission('', '旧式 request_task_extension 需单独提交。批量补读请直接提交 workspace_read_lines，'
                              '在其中一项填写 investigation_reason（gap、impact）。本批未执行。', correction=True)
    if used < limit:
        if len(invocations) <= limit - used and all(call.name != EXTENSION_TOOL for call in invocations):
            return BatchAdmission('normal')
        if _cached_batch(context, invocations):
            return BatchAdmission('cache_only')
        if invocations[0].name == EXTENSION_TOOL:
            return BatchAdmission('', '当前可直接读取，无需预先申请。', correction=True)
        if turn is None or not all(call.name == 'workspace_read_lines' for call in invocations):
            return BatchAdmission('', '本批跨越调查检查点，尚未执行。请拆分提交，定点补读可同批说明。', correction=True)
    if len(invocations) == 1:
        call = invocations[0]
        if call.name == EXTENSION_TOOL:
            return BatchAdmission('normal')
        # 单独从可信任务库核对理由，确保记录失败时不会因内存副本中的事件而继续。
        if call.name == 'workspace_read_lines':
            permit = _pending_extension(task, context)
            if permit is not None and _read_spec(call.arguments, context) == permit['read']:
                if turn is None:
                    return BatchAdmission('', '无当前宿主绑定，额外读取未执行。')
                stored = turn.service.task_store.read_current(turn.task_id, requester=turn.scope.requester,
                                                              session=turn.scope.session)
                if stored and _pending_extension(stored, context) == permit:
                    return BatchAdmission('extension')
                return BatchAdmission('', '续跑理由尚未写入任务进度，额外读取未执行。')
    if _cached_batch(context, invocations):
        return BatchAdmission('cache_only')
    if len(invocations) == 1:
        call = invocations[0]
        closing = sum(row.get('checkpoint_closeout') is True for row in task.get('tool_calls', ()))
        if closing < CLOSEOUT_LIMIT and _closing_call(task, context, call):
            return BatchAdmission('closeout')
    if all(call.name == 'workspace_read_lines' for call in invocations) and turn is not None:
        from .checkpoint_reads import admit_reads
        return admit_reads(turn, context, invocations, max(0, limit - used))
    return BatchAdmission('', checkpoint_feedback(turn))


class RequestTaskExtension:
    """内部控制工具只保存理由和一个精确读取范围，不执行读取也不授予权限。"""
    tool_type = EXTENSION_TOOL
    agent_permission_class = 'read'
    agent_progress_class = 'change'
    agent_execution_evidence = False
    agent_observation_receipt_fields = ('task_extension',)
    _text = {'missing': 300, 'reference': 160, 'path': 360, 'stop_when': 220}

    def __init__(self, turn):
        self.turn = turn

    def build_prompt_instruction(self):
        return '单独登记一处补读，提交缺口、回执或原请求 ID、行范围和停止条件。多处补读可直接在读取批次附 investigation_reason。'

    def tool_metadata(self):
        fields = {key: {'type': 'string', 'minLength': 1, 'maxLength': limit} for key, limit in self._text.items()}
        fields.update(start_line={'type': 'integer', 'minimum': 1, 'maximum': 100000},
                      line_count={'type': 'integer', 'minimum': 1, 'maximum': _LINE_PAGE})
        return SimpleNamespace(input_schema={'type': 'object', 'additionalProperties': False,
                                             'properties': fields, 'required': list(fields)})

    def normalize_call(self, call):
        if not isinstance(call, dict):
            return None
        args = {key: value for key, value in call.items()
                if key not in {'type', '_native_tool_call'} and not key.startswith('_tool_')}
        if set(args) != {*self._text, 'start_line', 'line_count'} or any(
                not isinstance(args[key], str) or not args[key].strip() or len(args[key]) > limit
                for key, limit in self._text.items()):
            return None
        return args if type(args['start_line']) is int and type(args['line_count']) is int else None

    def execute(self, *, call, context):
        try:
            task, fresh = self.turn.current(context)
        except AgentBoundaryError:
            return self._refuse('当前任务或授权已变化。')
        args = self.normalize_call(call)
        if not args or not fresh.policy.accepts(self.tool_type) or 'workspace_read_lines' not in fresh.allowed_tools:
            return self._refuse('需要当前授权内的具体文件和读取范围。')
        if not fresh.policy.accepts('workspace_read_lines') or tool_count(task) <= first_limit(context):
            return self._refuse('当前尚未达到检查点或原授权不允许读取。')
        spec = _read_spec(args, context)
        basis = _anchor(task, context, args['reference'], spec) if spec is not None else None
        if not basis:
            return self._refuse('请引用当前任务中直接定位该文件的回执或明确指定该文件的用户请求。')
        if _pending_extension(task, context) is not None:
            return self._refuse('已记录一项待执行的定点读取，先完成它或直接交付。')
        if _used_or_covered(task, context, spec) or any(
                data['reference'] == args['reference'] or data['read'] == spec for _, data in _extension_rows(task)):
            return self._refuse('该范围与已读内容重叠，或这一依据已经用于续跑。')
        def display(text):
            return safe_text(''.join(c for c in ' '.join(text.split()) if c.isprintable()))

        missing, stop = (display(args[key]) for key in ('missing', 'stop_when'))
        if not missing or not stop:
            return self._refuse('缺口和停止条件需要可见文字。')
        text = ('续跑说明｜'
                f'交付缺口：{missing}。依据：{basis}（{display(args["reference"])}）。'
                f'只读取 {display(spec["path"])} 第 {spec["start_line"]}–{spec["start_line"] + spec["line_count"] - 1} 行。'
                f'停止条件：{stop}。')
        data = {'reference': args['reference'], 'read': spec, 'text': text,
                'authority': _authority_id(fresh.authorization_ref), 'input': task['requests'][-1]['message_id'],
                'created': self.turn.service.task_store.clock()}
        return tool_result(self.tool_type, {'task_extension': data, 'note': '理由已提交。下一轮仅使用记录的精确读取参数。'})

    def _refuse(self, reason):
        return tool_result(self.tool_type, {'code': 'task_extension_rejected', 'message': reason},
                           error='task_extension_rejected')


def extension_updates(task):
    """同一任务中已公开的前序尝试也随重连回看，旧凭据仍不能派发新操作。"""
    return [{'id': f'extension:{row["execution_binding"]["attempt"]}:{row["id"]}',
             'created': data['created'], 'text': data['text'], 'source': 'host_task_checkpoint'}
            for row, data in _extension_rows(task)]
