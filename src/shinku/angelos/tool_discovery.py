"""工作台直接任务的工具发现。只改变规划请求的可见定义，执行仍使用原授权和适配器。"""
from collections.abc import Mapping
from types import SimpleNamespace

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.tools.workspace import tool_result


GROUPS = {
    'media_info': ('读取媒体时长、编码和尺寸', ('private_media_info',)),
    'media_convert': ('转换媒体文件', ('private_media_convert',)),
    'pdf_translation': ('翻译 PDF、查看翻译状态', ('private_pdf_translate', 'private_pdf_translate_status')),
    'music_search': ('搜索音乐', ('private_netease_music_search',)),
}
EXPANDED = 'expanded_tool_names'


class DiscoverTools:
    tool_type = 'discover_tools'
    agent_permission_class = 'read'
    agent_progress_class = 'observe'
    agent_execution_evidence = False
    agent_tool_discovery = True

    def __init__(self, turn, allowed):
        self.turn = turn
        self.groups = {}
        for key, (_, names) in GROUPS.items():
            admitted = tuple(name for name in names if name in allowed)
            if admitted:
                self.groups[key] = admitted
        self.deferred = {name for names in self.groups.values() for name in names}

    def tool_metadata(self):
        directory = '；'.join(f'{key}：{GROUPS[key][0]}' for key in self.groups)
        return SimpleNamespace(input_schema={
            'description': '按需展开一组工具，下一轮即可按原生参数调用。' + directory,
            'type': 'object', 'properties': {'group': {'type': 'string', 'enum': list(self.groups)}},
            'required': ['group'], 'additionalProperties': False,
        })

    def restore(self, state):
        """续跑可复用旧名称；当前授权和注册表决定本次实际可见的交集。"""
        saved = state.context['agent_task_state'].get('progress', {})
        previous = state.progress.get(EXPANDED, saved.get(EXPANDED, []))
        if not isinstance(previous, list):
            previous = []
        state.progress[EXPANDED] = list(dict.fromkeys(
            name for name in previous if isinstance(name, str) and name in self.deferred
        ))

    def visible_specs(self, specs, state):
        # 常驻工具顺序不变。只在尾部追加首次展开的工具，并复用已变换的原始 schema。
        by_name = {spec['function']['name']: spec for spec in specs}
        names = [name for name in by_name if name not in self.deferred]
        names.extend(name for name in state.progress.get(EXPANDED, ()) if name in by_name)
        return [by_name[name] for name in names]

    def normalize_call(self, call):
        if isinstance(call, Mapping) and isinstance(call.get('group'), str) and call['group'] in self.groups:
            return {'group': call['group']}
        return None

    def execute(self, *, call, context):
        try:
            _, grant = self.turn.current(context)
            args = self.normalize_call(call)
            if not args or not grant.policy.accepts(self.tool_type):
                raise AgentBoundaryError('tool_discovery_unavailable')
            names = [n for n in self.groups[args['group']] if n in self.turn.admitted_tool_names
                     and n in grant.allowed_tools and grant.policy.accepts(n)]
            if not names:
                raise AgentBoundaryError('tool_discovery_unavailable')
            expanded = self.turn.state.progress.setdefault(EXPANDED, [])
            added = [n for n in names if n not in expanded]
            expanded.extend(added)
            return tool_result(self.tool_type, {'group': args['group'], 'available': names, 'added': added})
        except AgentBoundaryError as exc:
            return tool_result(self.tool_type, {'code': str(exc)}, error=str(exc))
