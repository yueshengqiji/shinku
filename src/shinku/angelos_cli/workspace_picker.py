"""显式选择宿主已登记的工作区；不迁移、取消或提交已有会话任务。"""
from pathlib import Path

from .client import CLIError
from .display import notice


def choose_workspace(session, argument='', *, boot=None):
    """编号只用于本次新列表；带参只接受稳定 ID，不猜目录或工作区名字。"""
    if boot is None:
        boot = session.client.bootstrap()
    rows = boot['workspaces']
    selected = next((row for row in rows if row['id'] == argument), None) if argument else None
    if not argument:
        for number, row in enumerate(rows, 1):
            notice(f"{number}. 工作区 {row['name']} · {row['id']} · {row.get('path') or '未绑定目录'}")
        if not rows:
            notice('宿主还没有登记工作区。')
            return False
        choice = input('选择工作区序号，Enter 取消：').strip()
        if not choice:
            return False
        if not choice.isdecimal() or not 1 <= int(choice) <= len(rows):
            raise CLIError('invalid_workspace_choice', exit_code=2)
        selected = rows[int(choice)-1]
    if selected is None:
        raise CLIError('workspace_unavailable')
    # 选择成功后一次性更新本客户端状态；取消或错误不丢失原会话。
    session.boot = boot
    session.workspace_id = selected['id']
    if selected.get('path'):
        session.directory = Path(selected['path'])
    notice(f"已选择工作区 {selected['name']} · {selected['id']}")
    notice('下一条普通消息将在该工作区新建会话；已有会话和后台任务保留。')
    return True
