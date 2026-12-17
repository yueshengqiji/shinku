"""限定工作区的搜索、分行读取和预览后修改，复用 ToolRegistry 执行边界。

宿主提供固定根目录与实时授权回调；读取兼容根内绝对路径，模型不能选择授权根。
修改仍使用相对路径及原预览凭据，不借读取兼容扩大写入协议。
文件版本是原始字节 SHA256，读取回执不把分页冒充全文。预览计划只存在于
本 handler，绑定请求作用域；原文不写入全局缓存。替换使用目录 fd、拒绝符号
链接，并在落盘前复查版本。锁协调本进程；外部编辑器应在预览后重新确认，
不能把普通文件系统的版本检查宣传为对任意外部写入者的跨进程事务。
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import difflib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import threading
import time
from types import SimpleNamespace
import uuid

from .workspace_security import is_sensitive_path, sanitize_text


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _line_spans(start, end, pages):
    """按行顺序切分已覆盖片段和缺口。pages 已按起始行排序。"""
    cursor = start
    for page in pages:
        if cursor > end or page['start_line'] > end:
            break
        if page['end_line'] < cursor:
            continue
        first, last = max(cursor, page['start_line']), min(end, page['end_line'])
        if cursor < first:
            yield cursor, first - 1, None
        yield first, last, page
        cursor = last + 1
    if cursor <= end:
        yield cursor, end, None


def scope_key(context):
    scope = context.get('agent_request_scope') if isinstance(context, dict) else None
    return (str(getattr(scope, 'requester', '')), str(getattr(scope, 'session', '')),
            str(getattr(scope, 'primary_message_id', '')))


def tool_result(name, data, *, error=''):
    return {'tool_type': name, 'followup_context': json.dumps(data, ensure_ascii=False),
            'state_updates': {**data, **({'tool_error': True, 'error_code': error} if error else {})},
            **({'status': 'error', 'error': error} if error else {})}


class WorkspaceAccess:
    """路径与授权边界由宿主持有，所有操作（含预览）每次重新检查。"""
    max_bytes = 4 * 1024 * 1024

    def __init__(self, root, *, authorize, allow_external_read=False, anchor_root=False):
        self.anchor_root = anchor_root
        self.root = Path(root) if anchor_root else Path(root).resolve(strict=True)
        if anchor_root and (not self.root.is_absolute() or '..' in self.root.parts):
            raise ValueError('invalid_workspace_host_configuration')
        if not self.root.is_dir() or not callable(authorize):
            raise ValueError('invalid_workspace_host_configuration')
        self.authorize = authorize
        self.allow_external_read = allow_external_read
        self.lock = threading.RLock()
        self.previews = OrderedDict()

    def check(self, context, write=False):
        if not self.authorize(context, write) or not all(scope_key(context)):
            raise PermissionError('workspace_not_authorized')

    def is_external_path(self, path):
        """判定给定路径是否属于工作区根目录之外的绝对路径。"""
        if not isinstance(path, str) or '\\' in path or '\x00' in path:
            return False
        candidate = PurePosixPath(path)
        if not candidate.is_absolute():
            return False
        try:
            candidate.relative_to(self.root.as_posix())
            return False
        except ValueError:
            return True

    def parts(self, path):
        if not isinstance(path, str) or '\\' in path or '\x00' in path:
            raise ValueError('invalid_workspace_path')
        p = PurePosixPath(path)
        if p.is_absolute() or not p.parts or any(x in {'.', '..', '.git'} for x in p.parts):
            raise ValueError('workspace_path_outside_scope')
        return p.parts

    def relative_read_path(self, path):
        """只把固定根内的绝对读取路径转为相对路径；放宽只读时允许外部非敏感绝对路径。"""
        if not isinstance(path, str) or '\\' in path or '\x00' in path:
            raise ValueError('invalid_workspace_path')
        candidate = PurePosixPath(path)
        if candidate.is_absolute():
            try:
                # 按路径段比较，拒绝同名前缀的兄弟目录；不能用 resolve 先走一遍
                # 不可信路径。后续仍由原 openat/O_NOFOLLOW 边界访问和核验。
                candidate = candidate.relative_to(self.root.as_posix())
            except ValueError:
                if not self.allow_external_read:
                    raise ValueError('workspace_path_outside_scope') from None
                if is_sensitive_path(path):
                    raise ValueError('sensitive_path_blocked')
                try:
                    resolved = Path(path).resolve(strict=True)
                except OSError:
                    raise ValueError('workspace_access_failed') from None
                if is_sensitive_path(resolved):
                    raise ValueError('sensitive_path_blocked')
                if resolved != Path(path):
                    raise ValueError('workspace_path_outside_scope')
                return resolved.as_posix()
        return PurePosixPath(*self.parts(candidate.as_posix())).as_posix()

    def read_external(self, path):
        """安全读取工作区外的外部绝对文件，复用底层 openat 与防符号链接机制。"""
        if not self.allow_external_read:
            raise ValueError('workspace_path_outside_scope')
        if is_sensitive_path(path):
            raise ValueError('sensitive_path_blocked')
        try:
            target = Path(path).resolve(strict=True)
        except OSError:
            raise ValueError('workspace_access_failed') from None
        if is_sensitive_path(target):
            raise ValueError('sensitive_path_blocked')
        if target != Path(path):
            raise ValueError('workspace_path_outside_scope')
        if not target.is_file():
            raise ValueError('unsupported_or_oversized_file')
        temp_access = WorkspaceAccess(target.parent, authorize=self.authorize, anchor_root=True)
        return temp_access.read(target.name)

    def open_root(self):
        """扩展目录从文件系统根逐段打开，祖先替换成链接也不能改变操作目标。"""
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        if not self.anchor_root:
            return os.open(self.root, flags)
        fd = os.open(self.root.anchor, flags)
        try:
            for part in self.root.parts[1:]:
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    @contextmanager
    def parent(self, path):
        # 逐层 openat 且禁跟随链接，防止检查后目录被换成越界链接。
        parts = self.parts(path)
        fd = self.open_root()
        try:
            for part in parts[:-1]:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = nxt
            yield fd, parts[-1]
        finally:
            os.close(fd)

    def read(self, path):
        with self.parent(path) as (parent, name):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode) or before.st_size > self.max_bytes:
                    raise ValueError('unsupported_or_oversized_file')
                with os.fdopen(fd, 'rb', closefd=False) as stream:
                    raw = stream.read(self.max_bytes + 1)
                after = os.fstat(fd)
                if len(raw) > self.max_bytes or _file_stamp(before) != _file_stamp(after):
                    raise ValueError('file_changed_during_read')
                return raw, after
            finally:
                os.close(fd)

    def file_stamp(self, path):
        """只核对根内常规文件版本；沿用目录 fd 边界，不跟随最后一段链接。"""
        try:
            with self.parent(path) as (parent, name):
                info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except OSError:
            return None
        return _file_stamp(info) if stat.S_ISREG(info.st_mode) else None

    def inspect_path(self, path, context):
        """只检查工作区内的目标类型；沿目标路径逐层打开目录，不枚举条目或读取正文。"""
        self.check(context)
        if self.is_external_path(path):
            raise ValueError('workspace_path_outside_scope')
        if PurePosixPath(path) in (PurePosixPath('.'), self.root):
            return {'path': '.', 'kind': 'directory'}
        relative = self.relative_read_path(path)
        if is_sensitive_path(self.root / relative, resolve_links=False):
            raise ValueError('sensitive_path_blocked')
        try:
            with self.parent(relative) as (parent, name):
                mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return {'path': relative, 'kind': 'missing'}
        if stat.S_ISDIR(mode):
            return {'path': relative, 'kind': 'directory'}
        if stat.S_ISREG(mode):
            return {'path': relative, 'kind': 'file'}
        raise ValueError('workspace_path_unsupported')

    def entries(self, parts):
        """使用目录 fd 枚举，路径被换成链接时失败，连越界文件名也不暴露。"""
        return sorted(self.iter_entries(parts))

    def iter_entries(self, parts, *, skip_virtualenv=False):
        """逐条返回目录项，供快速定位在达到预算时关闭目录流。"""
        fd = self.open_root()
        try:
            for part in parts:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = nxt
            if skip_virtualenv:
                # 只确认环境标记是否存在，不打开正文，也不跟随标记文件的符号链接。
                try:
                    if stat.S_ISREG(os.stat('pyvenv.cfg', dir_fd=fd, follow_symlinks=False).st_mode):
                        return
                except FileNotFoundError:
                    pass
            with os.scandir(fd) as stream:
                for entry in stream:
                    yield entry.name, entry.is_dir(follow_symlinks=False), entry.is_file(follow_symlinks=False)
        finally:
            os.close(fd)

    def replace(self, path, expected, raw, context):
        self.check(context, True)
        old, oldstat = self.read(path)
        if digest(old) != expected:
            raise ValueError('file_version_conflict')
        with self.parent(path) as (parent, name):
            temp = '.agent-patch-' + uuid.uuid4().hex
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, 'wb', closefd=False) as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(fd)
                os.fchmod(fd, stat.S_IMODE(oldstat.st_mode) & 0o777)
                current, currentstat = self.read(path)
                if digest(current) != expected or currentstat.st_ino != oldstat.st_ino:
                    raise ValueError('file_version_conflict')
                self.check(context, True)
                os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
                os.fsync(parent)
            finally:
                os.close(fd)
                try:
                    os.unlink(temp, dir_fd=parent)
                except FileNotFoundError:
                    pass


class WorkspaceTool:
    """四个明确权限的 handler，共用受控路径访问与结果协议。"""
    agent_permission_class = 'read'
    agent_progress_class = 'observe'
    agent_observation_receipt_fields = ('observation', 'path', 'sha256', 'preview_id')

    def __init__(self, access, operation, *, reuse_line_reads=False, python_map=False):
        self.python_map = python_map and operation == 'search'
        self.access, self.operation = access, operation
        from .observation_receipts import ObservationReceipts
        self.observations = ObservationReceipts()
        self.tool_type = 'workspace_' + operation
        self.line_reads = OrderedDict() if operation == 'read_lines' and reuse_line_reads else None
        self.line_read_stamps = OrderedDict() if self.line_reads is not None else None
        if operation == 'search':
            # 进度投影只需要覆盖状态、错误分类与受限命中路径摘要；命中正文仍由材料回执持有。
            self.agent_observation_receipt_fields += ('search_status', 'total_matches', 'error_code', 'matched_paths')
        if operation == 'apply_patch':
            self.agent_observation_receipt_fields += ('error_code',)
            self.agent_permission_class, self.agent_progress_class = 'change', 'change'
            self.agent_completion_effects = ('write',)
        elif operation == 'read_lines':
            self.agent_completion_effects = ('read',)
            # 只有覆盖全文且当前字节仍匹配的结果能进入本地分析账本；分页结果
            # 仍由 read_complete=False 拦住，不能借新接口绕过必需原文读取。
            self.agent_local_answer_source = True
            self.agent_local_answer_path_field = 'source_path'
            self.agent_observation_receipt_fields += ('reused_read', 'start_line', 'end_line', 'total_lines')
        self.agent_completion_target_arguments = ('path',)

    def build_prompt_instruction(self, *, patch_scope='仅限工作区内部文件。'):
        instruction = {'read_lines': '按行读取工作区或指定绝对路径的 UTF-8 文本（支持只读查看外部合法代码，敏感凭据自动脱敏并拦截敏感目录），返回行号、原始字节版本与是否全文；不跟随链接。'
                    'path可用工作区相对路径或合法绝对路径；回执统一返回相对path（或规范绝对path）与绝对source_path。'
                    '精确引用使用实际start_line与偏移核对；长文可先用workspace_search定位。已有正文只补未读行。',
                'search': '检查路径是否存在用workspace_info；已有文件和行号直接用workspace_read_lines。搜索时path设为最小相关范围。'
                          'mode=path快速定位；partial且无命中时，缩小目录或用complete=true确认。'
                          'mode=content查正文；mode=symbol按Python标识符查定义、导入和调用位置，属性调用仅表示源码写法。'
                          '符号搜索可指定文件或目录；目录首查有界，partial时缩小path或设complete=true。按next_offset和snapshot翻页。'
                          '搜索范围、排除项和读取错误随结果返回；无命中只说明该范围，不证明整个项目不存在。',
                'preview_patch': '用文件 SHA256 和唯一原文片段生成局部替换差异及预览凭据，不修改文件。' + patch_scope,
                'apply_patch': '应用本请求已预览的局部补丁；需原路径、SHA256 和预览凭据，版本变化即拒绝。' + patch_scope}[self.operation]

        if self.python_map:
            instruction += (' 未知代码入口可用mode=map只给path浏览Python定义；已知符号时用query，'
                            'focus=bindings查赋值，calls查调用。按weight与reason选择要读的行。')
        return instruction

    def tool_metadata(self):
        props = {
            'read_lines': {'path': {'type': 'string', 'description': '工作区相对路径，或外部合法绝对文件路径（敏感凭据自动拦截）；禁止越界逃逸和符号链接。'},
                           'start_line': {'type': 'integer', 'minimum': 1},
                           'line_count': {'type': 'integer', 'minimum': 1, 'maximum': 400}},
            'search': {'query': {'type': 'string', 'minLength': 1,
                                'description': '必填非空字面关键词；mode=path按字面匹配相对路径，通配符放在glob；mode=symbol精确匹配简单名或点分名。glob只过滤文件，不替代query。'},
                       'glob': {'type': 'string', 'description': '过滤模式，支持文件名或含目录的工作区相对路径。'},
                       'path': {'type': 'string', 'description': '工作区内的文件或目录，支持相对或绝对路径。默认工作区根，也支持已授权的外部绝对目录。'},
                       'ignore_case': {'type': 'boolean', 'description': '默认true；false为区分大小写的字面匹配。'},
                       'mode': {'type': 'string', 'enum': ['content', 'path', 'symbol']},
                       'complete': {'type': 'boolean', 'description': '需要完整计数或分页时设为true。'},
                       'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100},
                       'snapshot': {'type': 'string'}},
            'preview_patch': {'path': {'type': 'string'}, 'expected_sha256': {'type': 'string'},
                              'edits': {'type': 'array', 'minItems': 1, 'maxItems': 50, 'items': {'type': 'object',
                                  'properties': {'old': {'type': 'string'}, 'new': {'type': 'string'}},
                                  'required': ['old', 'new'], 'additionalProperties': False}}},
            'apply_patch': {'path': {'type': 'string'}, 'expected_sha256': {'type': 'string'}, 'preview_id': {'type': 'string'}},
        }[self.operation]
        required = {'read_lines': ['path'], 'search': ['query'],
                    'preview_patch': ['path', 'expected_sha256', 'edits'],
                    'apply_patch': ['path', 'expected_sha256', 'preview_id']}[self.operation]
        if self.python_map:
            props['mode']['enum'].append('map')
            props['query']['description'] = 'map概览可省略；其他模式需非空关键词。symbol和map支持简单名或点分名。'
            props['focus'] = {'type': 'string', 'enum': ['overview', 'bindings', 'calls'],
                              'description': '仅map使用；省略query时浏览概览，有query时默认查绑定。'}
            required = []
        return SimpleNamespace(input_schema={'type': 'object', 'properties': props, 'required': required,
                                             'additionalProperties': False})

    def normalize_call(self, call):
        if not isinstance(call, dict):
            return None
        args = {k: v for k, v in call.items() if k != 'type' and not k.startswith('_tool_')}
        schema = self.tool_metadata().input_schema
        if set(args) - schema['properties'].keys() or any(k not in args for k in schema['required']):
            return None
        if self.operation == 'search':
            if args.get('mode') == 'map' and not self.python_map:
                return None
            if args.get('mode') != 'map' and 'query' not in args:
                return None
        for key, value in args.items():
            kind = schema['properties'][key]['type']
            if kind == 'string' and (not isinstance(value, str) or len(value) > 4096):
                return None
            if kind == 'boolean' and type(value) is not bool:
                return None
            maximum = schema['properties'][key].get('maximum',
                float('inf') if self.operation == 'search' and key == 'offset' else 100000)
            if kind == 'integer' and (type(value) is not int or value < schema['properties'][key].get('minimum', 0)
                                      or value > maximum):
                return None
        return args

    def execute(self, *, call, context):
        from .workspace_search import SearchAuthorizationLost
        args = self.normalize_call(call)
        try:
            if args is None:
                raise ValueError('invalid_workspace_arguments')
            self.access.check(context, self.operation == 'apply_patch')
            if self.line_reads is not None:
                # Angelos 的独立只读文件 I/O 可并发，只有缓存元数据需要加锁。
                data = self._read_lines(args, context)
            else:
                with self.access.lock:
                    data = getattr(self, '_' + self.operation)(args, context)
                    if self.operation in {'search', 'preview_patch'}:
                        data['observation'] = self.observations.issue(data, tool=self.tool_type, context=context)
            return tool_result(self.tool_type, data)
        except SearchAuthorizationLost:
            return tool_result(self.tool_type, {'status': 'error', 'code': 'workspace_not_authorized'},
                               error='workspace_not_authorized')
        except (ValueError, OSError, UnicodeError) as exc:
            # 不把异常路径、权限配置或原文泄露到跨作用域错误中。
            code = str(exc) if isinstance(exc, ValueError) else 'workspace_access_failed'
            return tool_result(self.tool_type, {'status': 'error', 'code': code}, error=code)

    def agent_verify_result(self, *, receipt, context):
        """完成门重读实际文件；预览永远不能证明 write，分页不能证明全文 read。"""
        try:
            self.access.check(context, self.operation == 'apply_patch')
            if self.operation == 'search':
                return {'result_valid': self.observations.verify(receipt, tool=self.tool_type, context=context)}
            if self.operation == 'preview_patch' and not self.observations.verify(receipt, tool=self.tool_type, context=context):
                return {'result_valid': False}
            if self.operation == 'read_lines':
                if receipt.get('source_path') is not None:
                    expected_source = receipt['path'] if self.access.is_external_path(receipt['path']) else str(self.access.root / receipt['path'])
                    if receipt['source_path'] != expected_source:
                        return {'result_valid': False}
            if self.access.is_external_path(receipt['path']):
                raw, _ = self.access.read_external(receipt['path'])
            else:
                raw, _ = self.access.read(self.access.relative_read_path(receipt['path']))
            valid = digest(raw) == receipt.get('sha256')
            if self.operation == 'read_lines':
                valid = valid and receipt.get('read_complete') is True
            elif self.operation == 'apply_patch':
                # 循环只保留公共紧凑回执字段；applied 随独立 artifact 回执保留。
                applied = receipt.get('applied') is True or any(
                    isinstance(r, dict) and r.get('applied') is True and r.get('path') == receipt.get('path')
                    and r.get('sha256') == receipt.get('sha256') for r in receipt.get('artifact_receipts', []))
                valid = valid and applied
            elif self.operation == 'preview_patch':
                preview = self.access.previews.get(receipt.get('preview_id'))
                valid = valid and bool(preview and preview[0] == scope_key(context) and preview[4] >= time.monotonic())
            result = {'result_valid': valid, 'sha256': digest(raw), 'bytes': len(raw),
                      'file_text': sanitize_text(raw.decode('utf-8')) if valid else ''}
            if 'artifact_receipts' in receipt:
                result['artifact_receipts'] = [{**r, **result} for r in receipt['artifact_receipts']]
            return result
        except (KeyError, ValueError, OSError, UnicodeError):
            return {'result_valid': False}

    def _remember_line_read(self, key, stamp, data):
        self.line_reads[key] = (stamp, dict(data))
        self.line_reads.move_to_end(key)
        # 文档修改常在再次请求目标片段前穿插多个相邻文件的读取。
        if len(self.line_reads) > 16:
            self.line_reads.popitem(last=False)

    def _cached_line_pages(self, key, stamp):
        if stamp is None:
            return []
        return sorted((data for previous_key, (version, data) in self.line_reads.items()
                       if previous_key[:2] == key[:2] and version == stamp),
                      key=lambda data: (data['start_line'], -data['end_line']))

    def _reuse_line_range(self, key, pages):
        """只拼接当前版本的宿主原始回执。派生切片不占用原页缓存。"""
        if not pages:
            return None
        _, _, start, count = key
        original = pages[0]
        if any(page['sha256'] != original['sha256'] for page in pages):
            return None
        total = original['total_lines']
        if start > total + 1:
            return None
        end = min(start + count - 1, total)
        fragments = []
        for first, last, page in _line_spans(start, end, pages):
            if page is None:
                return None
            origin = page['start_line']
            fragments.extend(page['text'].splitlines(keepends=True)[first-origin:last-origin+1])
        text = sanitize_text(''.join(fragments))
        if len(text) > 40000:
            raise ValueError('line_range_too_large_reduce_count')
        complete = start == 1 and end == total
        return {**{name: value for name, value in original.items() if name != 'new_line_ranges'},
                'start_line': start, 'end_line': end, 'text': text,
                'read_complete': complete, 'verified_effects': ['read'] if complete else [],
                'reused_read': True}

    def cached_line_read_available(self, arguments, context):
        """检查点只预判已缓存范围，真正执行仍校验当前文件版本及授权。"""
        if self.line_reads is None:
            return False
        args = self.normalize_call(dict(arguments))
        if args is None:
            return False
        self.access.check(context)
        path = self.access.relative_read_path(args['path'])
        if self.access.is_external_path(path):
            return False
        key = (scope_key(context), path, args.get('start_line', 1), args.get('line_count', 120))
        with self.access.lock:
            pages = self._cached_line_pages(key, self.access.file_stamp(path))
            return self._reuse_line_range(key, pages) is not None

    def _remember_line_stamp(self, key, stamp):
        # 相同参数的旧请求仍可检测外部改写；派生结果只留版本，不复制正文。
        self.line_read_stamps[key] = stamp
        self.line_read_stamps.move_to_end(key)
        if len(self.line_read_stamps) > 64:
            self.line_read_stamps.popitem(last=False)

    def previous_line_read_changed(self, arguments, context):
        """允许通用重复调用门在已知文件版本变化后重新执行同参数读取。"""
        if self.line_reads is None:
            return False
        args = self.normalize_call(dict(arguments))
        if args is None:
            return False
        self.access.check(context)
        path = self.access.relative_read_path(args['path'])
        key = (scope_key(context), path, args.get('start_line', 1), args.get('line_count', 120))
        with self.access.lock:
            previous = self.line_read_stamps.get(key)
            return previous is not None and self.access.file_stamp(path) != previous

    def _read_lines(self, args, context):
        # 原生调用参数保留原貌；规范路径只进入真实读取回执和原完成门。
        path = self.access.relative_read_path(args['path'])
        start, count = args.get('start_line', 1), args.get('line_count', 120)
        key = None
        cache_only = context.get('_angelos_cache_only_read') is True
        if self.access.is_external_path(path):
            if cache_only:
                raise ValueError('workspace_cached_range_unavailable')
            raw, _ = self.access.read_external(path)
            source_path = path
        else:
            if self.line_reads is not None:
                key = (scope_key(context), path, start, count)
                with self.access.lock:
                    stamp = self.access.file_stamp(path)
                    reused = self._reuse_line_range(key, self._cached_line_pages(key, stamp))
                if reused is not None:
                    self.access.check(context)
                    with self.access.lock:
                        if self.access.file_stamp(path) == stamp:
                            self._remember_line_stamp(key, stamp)
                            return reused
            if cache_only:
                raise ValueError('workspace_cached_range_unavailable')
            raw, info = self.access.read(path)
            source_path = str(self.access.root / path)
        lines = raw.decode('utf-8').splitlines(keepends=True)
        if start > len(lines) + 1:
            raise ValueError('line_range_outside_file')
        selected = lines[start-1:start-1+count]
        original = ''.join(selected)
        text = sanitize_text(original)
        if len(text) > 40000:
            raise ValueError('line_range_too_large_reduce_count')
        complete = start == 1 and len(selected) == len(lines)
        data = {'path': path, 'source_path': source_path,
                'sha256': digest(raw), 'start_line': start,
                'end_line': start + len(selected) - 1, 'total_lines': len(lines), 'text': text,
                'read_complete': complete, 'bytes': len(raw),
                'verified_effects': ['read'] if complete else [],
                'completion_targets': [path, source_path]}
        # 仅保留同任务回执中的原文；脱敏可能合并多行，不能从这类回执安全切片。
        if key is not None:
            self.access.check(context)
            with self.access.lock:
                stamp = _file_stamp(info)
                self._remember_line_stamp(key, stamp)
                if text == original:
                    # 部分复用仍保留完整宿主回执。模型视图只在原件可回读时裁掉已读行。
                    pages = [page for page in self._cached_line_pages(key, stamp)
                             if page['sha256'] == data['sha256']]
                    if pages:
                        gaps = [[lo, hi] for lo, hi, page in _line_spans(start, data['end_line'], pages)
                                if page is None]
                        if gaps and gaps != [[start, data['end_line']]]:
                            data['new_line_ranges'] = gaps
                    self._remember_line_read(key, stamp, data)
        return data

    def _search(self, args, context):
        # 搜索使用流式读取，不继承原文读取/补丁大小限制；路径授权仍复用本适配器。
        from .workspace_search import search
        routed = context.get('_angelos_workspace_operation') == self.tool_type
        quick = routed and args.get('mode') == 'path' and not (args.get('complete') or args.get('offset') or args.get('snapshot'))
        live = context.get('_angelos_search_live') if routed else None
        result = search(self.access, args, context, quick=quick, live_check=live)
        if isinstance(result, dict) and 'matches' in result:
            if args.get('mode') == 'path' and not result['matches'] and not result.get('total_matches'):
                # query 保持字面语义，避免把通配符零命中误报成空目录，也不覆盖原扫描范围提示。
                result['guidance'] += (' 路径关键词按字面匹配，零命中不能说明目录为空。'
                                       '通配符请放入 glob，例如 query=".h", glob="*.h"。')
            # 仅保留去重后的命中文件路径摘要供任务库持久化与检查点锚定，不把匹配正文写入账本。
            matched_paths = []
            seen = set()
            for item in result.get('matches') or ():
                if not isinstance(item, dict) or item.get('kind') == 'directory':
                    continue
                path = item.get('path')
                if isinstance(path, str) and path and path not in seen:
                    seen.add(path)
                    matched_paths.append(path)
                    if len(matched_paths) >= 100:
                        break
            result = {**result, 'matched_paths': matched_paths}
        return result

    def _patch_path(self, path):
        # 原工具继续只接受相对写路径。已锚定的额外根另允许用绝对目标绑定预览和验收。
        if self.access.is_external_path(path):
            raise ValueError('workspace_write_outside_scope')
        return self.access.relative_read_path(path) if self.access.anchor_root else path

    def _preview_patch(self, args, context):
        raw, _ = self.access.read(self._patch_path(args['path']))
        version = digest(raw)
        if args['expected_sha256'] != version:
            raise ValueError('file_version_conflict')
        text = raw.decode('utf-8')
        edits = args['edits']
        if not isinstance(edits, list) or not 1 <= len(edits) <= 50:
            raise ValueError('invalid_patch_edits')
        updated = text
        for edit in edits:
            if (not isinstance(edit, dict) or set(edit) != {'old', 'new'}
                    or not all(isinstance(v, str) for v in edit.values()) or not edit['old']):
                raise ValueError('invalid_patch_edit')
            if updated.count(edit['old']) != 1:
                raise ValueError('patch_original_not_unique')
            updated = updated.replace(edit['old'], edit['new'], 1)
        encoded = updated.encode('utf-8')
        if len(encoded) > self.access.max_bytes or text == updated:
            raise ValueError('patch_oversized_or_unchanged')
        diff = ''.join(difflib.unified_diff(text.splitlines(keepends=True), updated.splitlines(keepends=True),
                                          fromfile=args['path'], tofile=args['path']))
        if len(diff) > 40000:
            raise ValueError('patch_diff_too_large')
        # execute 持有工作区锁。等价差异复用当前任务的有效凭据，过期或被逐出的预览重新签发。
        identity = (scope_key(context), args['path'], version, encoded)
        now = time.monotonic()
        identifier = next((key for key, item in self.access.previews.items()
                           if item[:4] == identity and item[4] >= now), None)
        if identifier is None:
            identifier = uuid.uuid4().hex
            self.access.previews[identifier] = (*identity, now + 300)
        # 受限的进程内待应用数据，不保留跨会话授权；重启后须重新预览。
        while len(self.access.previews) > 16:
            self.access.previews.popitem(last=False)
        return {'path': args['path'], 'sha256': version, 'new_sha256': digest(encoded),
                'preview_id': identifier, 'diff': diff, 'applied': False}

    def _apply_patch(self, args, context):
        if self.access.is_external_path(args['path']):
            raise ValueError('workspace_write_outside_scope')
        preview = self.access.previews.get(args['preview_id'])
        if not preview or preview[:3] != (scope_key(context), args['path'], args['expected_sha256']) or preview[4] < time.monotonic():
            raise ValueError('patch_preview_expired_or_wrong_scope')
        # 已进入写入阶段的凭据只消费一次。异常后重新预览会核对当前原件，再签发新凭据。
        del self.access.previews[args['preview_id']]
        relative = self._patch_path(args['path'])
        self.access.replace(relative, args['expected_sha256'], preview[3], context)
        current, _ = self.access.read(relative)
        if digest(current) != digest(preview[3]):
            raise ValueError('file_changed_after_patch')
        receipt = {'path': args['path'], 'previous_sha256': args['expected_sha256'], 'sha256': digest(current),
                   'bytes': len(current), 'applied': True, 'result_valid': True, 'verified_effects': ['write'],
                   'completion_targets': [args['path'], str(self.access.root / args['path'])]}
        return {**receipt, 'changed': True, 'artifact_receipts': [receipt]}


def build_workspace_tools(root, *, authorize, allow_external_read=False):
    """构建不执行副作用的可选装配；未注册、未获授权时没有任何新能力。"""
    access = WorkspaceAccess(root, authorize=authorize, allow_external_read=allow_external_read)
    return tuple(WorkspaceTool(access, op) for op in ('search', 'read_lines', 'preview_patch', 'apply_patch'))
