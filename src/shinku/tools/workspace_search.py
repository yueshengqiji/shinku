"""工作区完整搜索：流式扫描、分页交付，复用WorkspaceAccess的openat授权边界。

正文和路径的完整搜索无扫描截止。符号导航默认有界，显式完整搜索会标注无法解析的文件。
结果只保留当前页和少量诊断；
翻页重新扫描并核对摘要，来源变化须重新开始，不把过时分页拼成一次完整结果。
每个目录、条目和读取块核对宿主授权。Angelos 执行线程内的搜索可按时间窗口核验账本，同时逐条检查在途取消和撤权。
不读取私用、隐藏目录或跟随符号链接；这些是明确的搜索范围，不是整台机器的结论。
"""
import codecs
from collections import Counter, deque
from contextlib import closing
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from .workspace_security import is_sensitive_path, sanitize_text
from .workspace_map import MapPage
from .workspace_symbols import search_file as search_symbols


EXCLUDED = frozenset({'.git', '.venv', 'node_modules', '__pycache__', 'private', 'logs', 'data', 'tmp'})
BREAKS = re.compile(r'\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]')
CHUNK = 64 * 1024
QUICK_ENTRIES = 256
QUICK_SECONDS = 1.5
SEARCH_REVALIDATE_SECONDS = 0.1


class SearchAuthorizationLost(RuntimeError):
    """与单文件读取错误分开，避免吞掉取消或撤权。"""


def _matches_glob(path, pattern):
    # 保留工作区相对路径的原有匹配；无目录段的模式也可直接匹配文件名。
    return fnmatch.fnmatch(path, pattern) or (
        '/' not in pattern and fnmatch.fnmatch(path.rsplit('/', 1)[-1], pattern))


def _file(access, path, needle, ignore_case, offset, limit, check):
    """大文件和超长单行按块匹配；只保留本页片段，SHA256覆盖原始文件全部字节。"""
    count, rows, line_no, length, prefix, tail, matched = 0, [], 1, 0, '', '', False

    def segment(text):
        nonlocal length, prefix, tail, matched
        length += len(text)
        prefix += text[:max(0, 400 - len(prefix))]
        folded = text.casefold() if ignore_case else text
        combined = tail + folded
        matched = matched or needle in combined
        tail = combined[-(len(needle) - 1):] if len(needle) > 1 else ''

    def end_line():
        nonlocal count, line_no, length, prefix, tail, matched
        if matched:
            if offset <= count < offset + limit:
                rows.append({'path': path, 'line': line_no, 'text': prefix,
                             'omitted_chars': max(0, length - 400)})
            count += 1
        line_no += 1
        length, prefix, tail, matched = 0, '', '', False

    with access.parent(path) as (parent, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError('unsupported_file')
            sha, total, decoder, previous_cr = hashlib.sha256(), 0, codecs.getincrementaldecoder('utf-8')(), False
            while True:
                check()
                raw = os.read(fd, CHUNK)
                sha.update(raw)
                total += len(raw)
                text = decoder.decode(raw, final=not raw)
                if '\x00' in text:
                    raise ValueError('binary_file')
                # CRLF可以跨块；行号与read_lines使用的splitlines保持一致。
                if text:
                    if previous_cr and text.startswith('\n'):
                        text = text[1:]
                    previous_cr = text.endswith('\r')
                    pos = 0
                    for match in BREAKS.finditer(text):
                        segment(text[pos:match.start()])
                        end_line()
                        pos = match.end()
                    segment(text[pos:])
                if not raw:
                    break
            if length:
                end_line()
            after = os.fstat(fd)
            if (before.st_mtime_ns, before.st_ctime_ns, before.st_size) != (after.st_mtime_ns, after.st_ctime_ns, after.st_size):
                raise ValueError('file_changed_during_read')
            for row in rows:
                row['sha256'] = sha.hexdigest()
            return count, rows, sha.hexdigest(), total
        finally:
            os.close(fd)


def _quick_paths(access, parts, scope, needle, pattern, limit, check, *, scoped=False):
    """按层定位目录；时间、条目或结果达限时交回已经观测到的部分。"""
    deadline = time.monotonic() + QUICK_SECONDS
    directories, matches, skipped = deque([parts]), [], Counter()
    remaining = QUICK_ENTRIES
    finished = True
    while directories and finished:
        if not remaining or time.monotonic() >= deadline or len(matches) >= limit:
            finished = False
            break
        directory = directories.popleft()
        check()
        try:
            with closing(access.iter_entries(directory, skip_virtualenv=directory != parts)) as entries:
                for name, is_dir, is_file in entries:
                    if not remaining or time.monotonic() >= deadline or len(matches) >= limit:
                        finished = False
                        break
                    remaining -= 1
                    check()
                    if name in EXCLUDED or name.startswith('.') or not (is_dir or is_file):
                        continue
                    components = (*directory, name)
                    path = '/'.join(components)
                    if scoped and is_sensitive_path(access.root / path, resolve_links=False):
                        skipped['sensitive_path_blocked'] += 1
                        continue
                    if _matches_glob(path, pattern) and needle in (path.casefold() if scope['ignore_case'] else path):
                        matches.append({'path': path, 'kind': 'directory' if is_dir else 'file'})
                    if is_dir:
                        directories.append(components)
        except OSError:
            if directory == parts:
                raise
            skipped['directory_unreadable'] += 1
    check(force=True)
    complete = finished and not skipped
    return {'matches': matches, 'total_matches': len(matches) if complete else None,
        'snapshot': None, 'next_offset': None, 'scan_complete': complete, 'scan_bounded': True,
        'search_scope': scope, 'search_status': 'complete' if complete else 'partial',
        'scanned_entries': QUICK_ENTRIES - remaining, 'skipped_counts': dict(skipped), 'read_complete': False,
        'guidance': '已检查指定范围。' if complete else
                    '快速定位未覆盖整个范围，零命中仍不能判断目标是否存在。请缩小 path 或用 complete=true 确认。'}


def search(access, args, context, *, quick=False, live_check=None):
    """完成所选范围后返回一页；找不到与未能完整读取分别报告。"""
    revalidate_at = 0.0

    def check(*, force=False):
        nonlocal revalidate_at
        try:
            if live_check is None:
                access.check(context)
                return
            if not live_check():
                raise PermissionError('workspace_not_authorized')
            # 路径和正文搜索均逐项检查执行资格；仅在本次扫描内复用最近核验的账本绑定。
            if force or time.monotonic() >= revalidate_at:
                access.check(context)
                revalidate_at = time.monotonic() + SEARCH_REVALIDATE_SECONDS
        except Exception as exc:
            raise SearchAuthorizationLost() from exc

    check(force=True)
    query, mode = args.get('query', ''), args.get('mode', 'content')
    mapping = mode == 'map'
    if (not query and ('query' in args or not mapping)) or mode not in {'content', 'path', 'symbol', 'map'}:
        raise ValueError('invalid_search_query')
    start = args.get('path', '.')
    if start == str(access.root):
        start = '.'
    if access.is_external_path(start):
        if not access.allow_external_read:
            raise ValueError('workspace_path_outside_scope')
        if is_sensitive_path(start):
            raise ValueError('sensitive_path_blocked')
        try:
            resolved_start = Path(start).resolve(strict=True)
        except OSError:
            raise ValueError('directory_unreadable') from None
        if is_sensitive_path(resolved_start):
            raise ValueError('sensitive_path_blocked')
        if Path(start) != resolved_start:
            raise ValueError('search_path_unsupported')
        external_file = mode in {'symbol', 'map'} and resolved_start.is_file()
        if not external_file and not resolved_start.is_dir():
            raise ValueError('directory_unreadable')
        external_root = resolved_start.parent if external_file else resolved_start
        from .workspace import WorkspaceAccess
        external_access = WorkspaceAccess(external_root, authorize=access.authorize, allow_external_read=True, anchor_root=True)
        nested = {**args, 'path': resolved_start.name if external_file else '.'}
        res = search(external_access, nested, context, quick=quick, live_check=live_check)
        for m in res.get('matches', []):
            m['path'] = str(external_root / m['path'])
            if 'text' in m:
                m['text'] = sanitize_text(m['text'])
        res['search_scope']['path'] = str(resolved_start)
        return res
    parts = () if start == '.' else access.parts(access.relative_read_path(start))
    # 明确指向维护快照时允许从该子目录开始；递归枚举仍沿用排除项。
    checked_parts = parts[1:] if context.get('_angelos_scope_search') and parts[:2] == ('private', 'maintenance') else parts
    if any(p in EXCLUDED or p.startswith('.') for p in checked_parts):
        raise ValueError('search_path_excluded')
    ignore_case, pattern = args.get('ignore_case', True), args.get('glob', '*')
    needle = query.casefold() if ignore_case else query
    offset, limit = args.get('offset', 0), args.get('limit', 12 if mapping else 50)
    scope = {'path': '/'.join(parts) or '.', 'mode': mode, 'glob': pattern, 'ignore_case': ignore_case,
             'excluded_directories': sorted(EXCLUDED), 'hidden_paths_excluded': True, 'follow_symlinks': False}
    single_file = False
    if parts:
        # 显式文件只搜这一个目标；逐段沿用目录 fd，末段检查和读取都不跟随链接。
        try:
            with access.parent(scope['path']) as (parent, name):
                file_mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        except FileNotFoundError:
            raise ValueError('search_path_not_found') from None
        single_file = stat.S_ISREG(file_mode)
        if not single_file and not stat.S_ISDIR(file_mode):
            raise ValueError('search_path_unsupported')
        if single_file and is_sensitive_path(access.root / scope['path'], resolve_links=False):
            raise ValueError('sensitive_path_blocked')
    symbol = mode in {'symbol', 'map'}
    map_page = None
    if mapping:
        focus = args.get('focus', 'bindings' if query else 'overview')
        if focus not in {'overview', 'bindings', 'calls'} or (focus == 'overview') != (not query):
            raise ValueError('invalid_map_focus')
        scope['focus'] = focus
        map_page = MapPage(focus, offset, limit)
    elif 'focus' in args:
        raise ValueError('invalid_map_focus')
    if symbol:
        scope.update(language='python', exclude_nested_virtualenvs=True)
        if single_file and not scope['path'].endswith(('.py', '.pyi')):
            raise ValueError('python_file_required')
    if quick and mode == 'path' and not single_file:
        scope['exclude_nested_virtualenvs'] = True
        return _quick_paths(access, parts, scope, needle, pattern, limit, check,
                            scoped=bool(context.get('_angelos_scope_search')))
    sha = hashlib.sha256()

    def record(value):
        sha.update(json.dumps(value, ensure_ascii=False, sort_keys=True).encode() + b'\n')

    record([scope, query])
    if symbol:
        # 外部只读目录会临时成为搜索根；分页快照也要区分内容相同的不同根。
        record(str(access.root))
    scan_file = search_symbols if symbol else _file
    options = {'map_page': map_page} if mapping else {}
    rows, total, scanned, files = [], 0, 0, 0
    skipped, examples = Counter(), []

    def skip(path, reason):
        skipped[reason] += 1
        record(['skipped', path, reason])
        if len(examples) < 5:
            examples.append({'path': path, 'reason': reason})

    # 首次符号查询逐项枚举，禁止先完整列出大目录再截取结果。完整分页按路径稳定排序。
    bounded = symbol and not single_file and not (args.get('complete') or offset or args.get('snapshot'))
    deadline = time.monotonic() + QUICK_SECONDS if bounded else None
    enumerated = int(single_file)
    truncated = False

    def listing(directory):
        nonlocal enumerated, truncated
        if not symbol:
            entries = access.entries(directory)
            enumerated += len(entries)
            return entries
        items = []
        with closing(access.iter_entries(directory, skip_virtualenv=directory != parts)) as entries:
            for item in entries:
                check()
                if bounded and (enumerated >= QUICK_ENTRIES or time.monotonic() >= deadline):
                    truncated = True
                    break
                enumerated += 1
                items.append(item)
        return sorted(items)

    # 明确起点不存在/不可读应报错，不能以空搜索结果冒充成功。
    first = [(parts[:-1], parts[-1], False, True)] if single_file else [
        (parts, *entry) for entry in listing(parts)]
    stack = [iter(first)]
    while stack:
        check()
        if bounded and time.monotonic() >= deadline:
            truncated = True
            break
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        directory, name, is_dir, is_file = entry
        if name in EXCLUDED or name.startswith('.') or not (is_dir or is_file):
            continue
        components = (*directory, name)
        path = '/'.join(components)
        if (symbol or context.get('_angelos_scope_search')) and is_sensitive_path(access.root / path, resolve_links=False):
            skip(path, 'sensitive_path_blocked')
            continue
        if mode == 'path' and _matches_glob(path, pattern):
            record(['path', path, is_dir])
            if needle in (path.casefold() if ignore_case else path):
                if offset <= total < offset + limit:
                    rows.append({'path': path, 'kind': 'directory' if is_dir else 'file'})
                total += 1
        if is_dir:
            try:
                if bounded and enumerated >= QUICK_ENTRIES:
                    truncated = True
                    continue
                entries = listing(components)
            except OSError:
                skip(path, 'directory_unreadable')
                continue
            stack.append(iter([(components, *entry) for entry in entries]))
            continue
        if mode == 'path' or not _matches_glob(path, pattern):
            continue
        if symbol and not path.endswith(('.py', '.pyi')):
            continue
        files += 1
        try:
            count, page, version, size = scan_file(access, path, needle, ignore_case,
                max(0, offset - total), min(limit, max(0, offset + limit - total)), check, **options)
        except UnicodeError:
            skip(path, 'non_utf8')
            continue
        except ValueError as exc:
            skip(path, str(exc))
            continue
        except OSError:
            skip(path, 'file_unreadable')
            continue
        record(['file', path, version])
        total += count
        rows.extend(page)
        scanned += size
    check(force=True)
    if mapping:
        rows = map_page.page()
    # 提前结束的扫描同样可能已经摘录文件正文，返回任一页前统一脱敏。
    for row in rows:
        if 'text' in row:
            row['text'] = sanitize_text(row['text'])
    if truncated:
        return {'matches': rows, 'total_matches': None, 'snapshot': None, 'next_offset': None,
                'scan_complete': False, 'scan_bounded': True, 'search_status': 'partial',
                'search_scope': scope, 'scanned_entries': enumerated, 'scanned_files': files,
                'scanned_bytes': scanned, 'skipped_counts': dict(skipped), 'skipped_examples': examples,
                'read_complete': False, 'guidance': '只检查了部分范围。请缩小 path，或用 complete=true 取得完整分页。'}
    snapshot = sha.hexdigest()
    if offset and args.get('snapshot') != snapshot:
        raise ValueError('search_snapshot_changed_restart')
    complete = not skipped
    return {'matches': rows, 'total_matches': total, 'snapshot': snapshot,
            'next_offset': offset + len(rows) if offset + len(rows) < total else None,
            'scan_complete': complete, 'scan_bounded': bounded,
            'search_scope': scope, 'excluded_directories': sorted(EXCLUDED), 'hidden_paths_excluded': True,
            'skipped_counts': dict(skipped), 'skipped_paths': [e['path'] for e in examples],
            'skipped_examples': examples, 'scanned_bytes': scanned, 'scanned_files': files,
            'scanned_entries': enumerated,
            'search_status': 'complete' if complete else 'completed_with_skips',
            'guidance': '搜索已结束；结论仅限search_scope。' if complete else
                        '搜索已结束，但存在未读取文件；不能以空结果断言目标不存在。可定位目录后读取相关文件。',
            'read_complete': False}
