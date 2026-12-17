"""真红终端和模型之间的工作台操作提议。正文、历史及模型都不能提供执行回执。"""
import re
import uuid

NAME = 'terminal_angelos'
SHORT = {'type': 'string', 'minLength': 1, 'maxLength': 96}
TEXT = {'type': 'string', 'minLength': 1, 'maxLength': 12000}
BRANCH = {'type': 'object', 'properties': {'title': SHORT, 'workspace': SHORT, 'text': TEXT},
          'required': ['title'], 'additionalProperties': False}
SPEC = {'type': 'function', 'function': {'name': NAME,
    'description': '管理当前真红终端下的 Angelos 工作台会话。create 一次创建一到四个分支，'
    '每项给标题和本分支完整任务原话；所有分支共用的限制逐字填 shared。开空会话省略 text。指定工作区填原名。'
    'status 查询一个或全部分支，open 切换查看，start 给空分支下任务，supplement 补充当前轮，'
    'answer 回答待答问题。target 使用当前会话目录中的编号。目标不清时询问。日常聊天直接回答。',
    'parameters': {'type': 'object', 'properties': {
        'operation': {'type': 'string', 'enum': ['create', 'status', 'open', 'start', 'supplement', 'answer']},
        'branches': {'type': 'array', 'items': BRANCH, 'minItems': 1, 'maxItems': 4},
        'target': SHORT, 'text': TEXT, 'shared': TEXT}, 'required': ['operation'], 'additionalProperties': False}}}


def conversation_id(key):
    """两端用同一建会话键取得地址；响应丢失后仍能只读定位。"""
    return uuid.uuid5(uuid.NAMESPACE_URL, 'shinku-terminal:' + key).hex


def catalogue(value):
    """客户端目录只提供本轮目标提示，不能变成工具、命令行、任务状态或授权。"""
    if not isinstance(value, list) or len(value) > 100:
        raise ValueError('invalid_branch_catalogue')
    result = []
    for row in value:
        if (not isinstance(row, dict) or set(row) not in ({'id', 'title'}, {'id', 'title', 'last_receipt'})
                or not isinstance(row['id'], str) or not re.fullmatch(r'[1-9][0-9]{0,17}', row['id'])
                or not isinstance(row['title'], str) or not 0 < len(row['title']) <= 96):
            raise ValueError('invalid_branch_catalogue')
        if 'last_receipt' in row and (not isinstance(row['last_receipt'], str) or len(row['last_receipt']) > 480):
            raise ValueError('invalid_branch_catalogue')
        result.append(dict(row))
    return result


def checked_action(args, rows, original):
    """两端分别检查参数。操作只能针对已列分支，任务和补充需来自本轮原话。"""
    from .qq.interaction_tools import validate_arguments
    if not validate_arguments(args, SPEC['function']['parameters']):
        raise ValueError('invalid_branch_operation')
    op = args['operation']
    fields = {'create': {'branches'}, 'open': {'target'}, 'status': set(),
              'start': {'target', 'text'}, 'answer': {'target', 'text'}, 'supplement': {'target', 'text'}}
    expected = fields[op] | {'operation'}
    if op == 'create' and 'shared' in args:
        expected.add('shared')
        if not args['shared'].strip() or args['shared'] not in original:
            raise ValueError('branch_source_mismatch')
    if op == 'status' and 'target' in args:
        expected.add('target')
    if set(args) != expected:
        raise ValueError('invalid_branch_operation')
    if 'target' in args and args['target'] not in {row['id'] for row in rows}:
        raise ValueError('unknown_branch')
    for row in args.get('branches', [args]):
        for key in ('text', 'workspace'):
            if key in row and (not row[key].strip() or row[key] not in original):
                raise ValueError('branch_source_mismatch')
    return args
