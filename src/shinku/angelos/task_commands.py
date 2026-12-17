"""识别独立的任务追问。组合请求和普通对话继续由原执行入口解释。"""


def _standalone(text):
    return text.strip().rstrip('。？！.!?').strip()


def is_progress_query(text):
    body = _standalone(text)
    for prefix in ('跟我说一下', '跟我说说', '告诉我', '汇报一下', '看一下'):
        if body.startswith(prefix):
            body = body[len(prefix):].strip()
            break
    return body in {'/status', '进度', '任务进度', '当前任务进度', '现在进度如何', '进度怎么样了',
                    '进行多少了', '完成多少了', '做到哪了', '做到哪一步了', '这次做到哪了',
                    '这么长时间你在干什么', '这么长时间你做了什么', '现在做到哪一步了'}
