"""从一次受控读取的 Python 源码中定位符号。只看语法，不导入模块或推断运行时类型。"""
import ast
import hashlib
import re

from .workspace_security import sanitize_text


_DEFINITIONS = {ast.ClassDef: 'class', ast.FunctionDef: 'function', ast.AsyncFunctionDef: 'async_function'}


def _dotted_name(node):
    """保留源码里显式的接收者；表达式的返回类型未知时只保留属性后缀。"""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    names.append(node.id if isinstance(node, ast.Name) else '')
    return '.'.join(reversed(names))


def _locations(tree, check, *, assignments=False):
    # 用显式栈带上源码中的外层声明；循环内也检查在途取消，避免长 AST 阻塞撤权。
    pending = [(tree, '')]
    visited = 0
    while pending:
        node, owner = pending.pop()
        if visited % 128 == 0:
            check()
        visited += 1
        if type(node) in _DEFINITIONS:
            kind = _DEFINITIONS[type(node)]
            name = f'{owner}.{node.name}' if owner else node.name
            yield node.lineno, kind, name, owner, '', ''
            owner = name
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = ''
            if isinstance(node, ast.ImportFrom):
                prefix = '.' * node.level + (node.module + '.' if node.module else '')
            for item in node.names:
                yield item.lineno, 'import', prefix + item.name, owner, item.asname or '', ''
        elif assignments and isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            # 只把显式 lambda 标成回调；赋入名称可能是方法，也可能只是普通数据。
            kind, rhs = 'assignment', ''
            if isinstance(node.value, ast.Lambda):
                kind = 'lambda_binding'
                if isinstance(node.value.body, ast.Call):
                    rhs = _dotted_name(node.value.body.func)
            elif isinstance(node.value, (ast.Name, ast.Attribute)):
                kind, rhs = 'reference_assignment', _dotted_name(node.value)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Name, ast.Attribute)):
                    yield target.end_lineno, kind, _dotted_name(target), owner, '', rhs
        elif isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            kind = 'attribute_call' if isinstance(node.func, ast.Attribute) else 'call'
            yield node.func.end_lineno, kind, _dotted_name(node.func), owner, '', ''
        pending.extend((child, owner) for child in reversed(list(ast.iter_child_nodes(node))))


def search_file(access, path, needle, ignore_case, offset, limit, check, *, map_page=None):
    """返回与正文搜索相同的分页/版本协议；位置指向 read_lines 实际显示的行。"""
    raw, _ = access.read(path)
    text = raw.decode('utf-8-sig')
    check()
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError('python_parse_failed') from None
    check()
    line_map = None
    if re.search(r'[\v\f\x1c-\x1e\x85\u2028\u2029]', text):
        # AST 按物理换行计数，read_lines 使用 splitlines，含换页符等字符时两者不同。
        line_map = [0]
        line = 1
        for physical in re.split(r'\r\n|\r|\n', text):
            line_map.append(line)
            line += len((physical + '\n').splitlines())
    version = hashlib.sha256(raw).hexdigest()
    count, rows = 0, []
    include_assignments = map_page is not None and bool(needle)
    for line, kind, name, owner, alias, rhs in _locations(tree, check, assignments=include_assignments):
        candidates = (name, name.rsplit('.', 1)[-1], alias)
        if ignore_case:
            candidates = tuple(s.casefold() for s in candidates)
        if needle and needle not in candidates:
            continue
        line = line_map[line] if line_map else line
        if map_page is not None:
            if map_page.add(path, line, kind, name, owner, alias, rhs, version,
                            exact=needle in (candidates[0], candidates[2])):
                count += 1
            continue
        if offset <= count < offset + limit:
            row = {'path': path, 'line': line, 'sha256': version,
                   'kind': kind, 'symbol': sanitize_text(name), 'scope': sanitize_text(owner)}
            if alias:
                row['alias'] = sanitize_text(alias)
            rows.append(row)
        count += 1
    return count, rows, version, len(raw)
