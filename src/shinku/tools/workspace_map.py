"""把本次受控 Python 扫描得到的位置按查询目的排成一页；不保存索引或推断对象类型。"""
from collections import defaultdict

from .workspace_security import sanitize_text


_DEFS = {'class', 'function', 'async_function'}
_ROLES = {
    'lambda_binding': '绑定 lambda 回调',
    'assignment': '为该名称赋值',
    'reference_assignment': '把源码中的名称赋给目标',
    'attribute_call': '调用该属性，接收者类型待核实',
    'call': '调用该名称',
    'import': '导入该名称',
}


class MapPage:
    """按有限的优先级分组，每组最多保留 offset + limit 条；跨文件排完再取页。"""

    def __init__(self, focus, offset, limit):
        self.focus = focus
        self.offset = offset
        self.limit = limit
        self.groups = defaultdict(list)

    def add(self, path, line, kind, name, owner, alias, rhs, version, exact):
        if self.focus == 'overview':
            if kind not in _DEFS:
                return False
            public = not name.rsplit('.', 1)[-1].startswith('_')
            if kind == 'class' and not owner and public:
                rank, reason = 4, '模块级公开类'
            elif not owner and public:
                rank, reason = 3, '模块级公开定义'
            elif public:
                rank, reason = 2, '作用域内的公开定义'
            else:
                rank, reason = 1, '内部定义'
        else:
            reason = _ROLES.get(kind, '定义该符号')
            if self.focus == 'calls':
                rank = 3 if kind in {'call', 'attribute_call'} else 1
            elif kind in {'lambda_binding', 'reference_assignment'}:
                rank = 3
            elif kind in {'call', 'attribute_call'}:
                rank = 2
            else:
                rank = 1
            if not exact:
                reason += '（按短名匹配）'

        bucket = self.groups[rank]
        if len(bucket) < self.offset + self.limit:
            row = dict(path=path, line=line, kind=kind, symbol=sanitize_text(name),
                       scope=sanitize_text(owner), sha256=version, weight=rank, reason=reason)
            if rhs:
                row['rhs_symbol'] = sanitize_text(rhs)
            if alias:
                row['alias'] = sanitize_text(alias)
            bucket.append(row)
        return True

    def page(self):
        offset, page = self.offset, []
        for rank in sorted(self.groups, reverse=True):
            bucket = self.groups[rank]
            if offset < len(bucket):
                page.extend(bucket[offset:offset + self.limit - len(page)])
            offset = max(0, offset - len(bucket))
            if len(page) == self.limit:
                break
        return page
