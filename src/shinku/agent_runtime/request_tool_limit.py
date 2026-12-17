"""把原始用户明确的次数指令收紧为本任务工具上限，不解释任意自然语言。

Service在接纳/续接直接交付任务时调用；只读用户requests/confirmed_constraints，
不读取模型计划、资料、历史摘要或工具输出。只支持独立句首的明确数字指令；
引用、代码、条件句、讨论限制的句子不作授权解释。它只能收紧，不能增加额度。
"""
import re


_LITERALS = re.compile(r'```.*?(?:```|$)|~~~.*?(?:~~~|$)|`[^`]*(?:`|$)|'
                       r'“[^”]*(?:”|$)|‘[^’]*(?:’|$)|"(?:\\.|[^"\\])*(?:"|$)|'
                       r"'(?:\\.|[^'\\])*(?:'|$)", re.S)
_DIRECTIVE = re.compile(
    r'(?:^|[。！？!?;；\n])\s*(?:[-*]\s+)?(?:请)?(?:本次(?:任务)?|本轮|本任务)?\s*'
    r'(?:最多(?:使用)?\s*([0-9]{1,6})\s*次工具调用|工具调用(?:最多|不超过)\s*([0-9]{1,6})\s*次)'
    r'(?=\s*(?:$|[，,。；;！!\n]))|'
    r'(?:^|[.!?;\n])\s*(?:please\s+)?use\s+at\s+most\s+([0-9]{1,6})\s+tool\s+calls?'
    r'(?=\s*(?:$|[,.!;\n]))', re.I)


def apply_request_tool_limit(budget, task):
    """额度归现有TaskBudget持有并持久化；新输入只会收紧旧累计额度。"""
    texts = [row.get('text', '') for row in task.get('requests', ()) if isinstance(row, dict)]
    texts.extend(task.get('confirmed_constraints', ()))
    for text in texts:
        if not isinstance(text, str):
            continue
        # 引用替换为不可匹配占位，而不是删除后拼成一条新的指令。
        instructions = _LITERALS.sub(' [quoted] ', text)
        instructions = re.sub(r'(?m)^(?: {4}|\t)[^\n]*', ' [quoted] ', instructions)
        for match in _DIRECTIVE.finditer(instructions):
            budget.restrict_tools(int(next(value for value in match.groups() if value is not None)))
