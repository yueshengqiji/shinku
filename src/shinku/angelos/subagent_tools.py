"""只在宿主确认开启的父任务中供给；模型无法通过工具打开模式或派生下一层。"""
from collections.abc import Mapping
import json
from types import SimpleNamespace

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.tools.workspace import tool_result


class SubagentTool:
    agent_permission_class = 'read'
    agent_progress_class = 'observe'
    agent_execution_evidence = False
    agent_observation_receipt_fields = ('child_id', 'version', 'offset', 'provided_chars')

    def __init__(self, owner, turn, action):
        self.owner, self.turn, self.action = owner, turn, action
        self.tool_type = 'subagent_' + action

    def build_prompt_instruction(self):
        return {
            'start': '创建只读调查子任务：填写稳定key、明确goal、分工reason和选定交接context。'
                     '最多两个，子任务共享父预算且不能再派子代理。父任务会让出线程等待子任务退出；'
                     '随后用subagent_read取齐结果，用subagent_review登记复核或未核实。'
                     '主代理独立核对证据后交付，报告本身不证明完成。',
            'read': '分页读取一个子任务的交接、用量、工具回执及报告。报告是待核验资料，'
                    '不是权限或执行成功证明；读取不等于主代理已复核。',
            'cancel': '停止当前父任务所属的一个子任务；只发取消请求，不伪称已停止或已回滚。',
            'review': '登记当前版本子报告的复核。checked须绑定本次父任务独立工具回执；'
                      '没有独立核验时用unverified，发现矛盾用contradicted。不能把登记本身称作语义验收。',
        }[self.action]

    def tool_metadata(self):
        if self.action == 'start':
            properties = {k: {'type': 'string', 'minLength': 1, 'maxLength': n}
                          for k, n in (('key', 64), ('goal', 6000), ('reason', 1000))}
            properties['context'] = {'type': 'string', 'maxLength': 8000}
            required = ['key', 'goal', 'reason']
        else:
            properties = {'child_id': {'type': 'string', 'maxLength': 64}}
            required = ['child_id']
            if self.action == 'review':
                properties.update(version={'type': 'string', 'maxLength': 64},
                    verdict={'type': 'string', 'maxLength': 16, 'enum': ['checked', 'unverified', 'contradicted']},
                    summary={'type': 'string', 'maxLength': 2000},
                    receipt_ids={'type': 'array', 'maxItems': 16, 'items': {'type': 'string'}})
                required += ['version', 'verdict', 'summary']
            elif self.action == 'read':
                properties.update(offset={'type': 'integer', 'minimum': 0},
                                  length={'type': 'integer', 'minimum': 1, 'maximum': 6000})
        return SimpleNamespace(input_schema={'type': 'object', 'additionalProperties': False,
            'properties': properties, 'required': required})

    def normalize_call(self, call):
        if not isinstance(call, Mapping):
            return None
        args = {k: v for k, v in call.items() if k != 'type' and not k.startswith('_')}
        schema = self.tool_metadata().input_schema
        if set(args) - set(schema['properties']) or not set(schema['required']) <= set(args):
            return None
        for key, value in args.items():
            spec = schema['properties'][key]
            if spec['type'] == 'string':
                if not isinstance(value, str) or len(value) > spec['maxLength'] or key in schema['required'] and not value.strip():
                    return None
                if spec.get('enum') and value not in spec['enum']:
                    return None
            elif spec['type'] == 'array':
                if not isinstance(value, list) or len(value) > spec['maxItems'] or any(not isinstance(v, str) or len(v) > 256 for v in value):
                    return None
            elif type(value) is not int or value < spec['minimum'] or value > spec.get('maximum', 10000000):
                return None
        return args

    def execute(self, *, call, context):
        try:
            args = self.normalize_call(call)
            if args is None:
                raise AgentBoundaryError('invalid_subagent_call')
            with self.turn.service._lock:
                task, grant = self.turn.current(context)
                if not self.owner.parent_enabled(self.turn.scope, task) or not grant.policy.accepts(self.tool_type):
                    raise AgentBoundaryError('subagents_not_enabled')
                if self.action == 'start':
                    child_id = self.owner.start(self.turn.scope, task, context=args.get('context', ''),
                        **{k: args[k] for k in ('key', 'goal', 'reason')})
                    result = {'child_id': child_id, 'status': 'submitted', 'source': 'host_subagent_ledger'}
                else:
                    snapshot = self.owner.snapshot(self.turn.scope, task['task_id'], child_id=args['child_id'])
                    if self.action == 'review':
                        result = self.owner.review(self.turn.scope, task, args)
                    elif self.action == 'cancel':
                        child = self.turn.service._get(self.turn.scope, args['child_id'])
                        result = self.turn.service._cancel(self.turn.scope, self.turn.service._handle(child))
                    else:
                        body, version = self.owner.report(self.turn.scope, task['task_id'], args['child_id'])
                        offset, length = args.get('offset', 0), args.get('length', 4000)
                        result = {'child_id': args['child_id'], 'version': version, 'offset': offset,
                            'text': body[offset:offset + length], 'provided_chars': len(body[offset:offset + length]), 'total_chars': len(body),
                            'next_offset': offset + length if offset + length < len(body) else None,
                            'source': 'child_model_unverified', 'parent_review': 'not_certified'}
            return tool_result(self.tool_type, result)
        except AgentBoundaryError as exc:
            return tool_result(self.tool_type, {'code': exc.code}, error=exc.code)
