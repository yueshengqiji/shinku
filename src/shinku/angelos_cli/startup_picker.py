"""启动时浏览宿主会话；只有用户选择新建时才处理当前目录的工作区绑定。"""
from .client import CLIError
from .display import notice
from .landing import choose_session


def pick_startup_session(session, *, pending=(), title=None):
    """返回现有会话 ID 或 None；接回时仍由原入口校验会话和工作区。"""
    selected = choose_session(session, pending, title=title)
    if selected:
        return selected

    # 接回历史会话不需要选择当前目录；新会话继续按原规则，避免任选一个同目录工作区。
    if not session.workspace_id and len(matches := session.workspace_matches()) > 1:
        for number, workspace in enumerate(matches, 1):
            notice(f"{number}. 工作区 {workspace['name']} · {workspace['id']}")
        notice('0. 为当前目录新建独立工作区')
        choice = input('同一目录有多个工作区，请选择序号：').strip()
        if not choice.isdecimal() or not 0 <= int(choice) <= len(matches):
            raise CLIError('invalid_workspace_choice', exit_code=2)
        if choice == '0':
            session.create_workspace()
        else:
            session.workspace_id = matches[int(choice)-1]['id']
    return None
