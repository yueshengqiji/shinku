"""终端代码入口。Vim 只持有本地草稿，原件定位和人工保存由宿主按轮次复核。"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import unquote

from .client import CLIError, component
from .display import notice, safe_text


KINDS = {'read': '读取', 'preview': '预览', 'patch': '修改'}


def _code_api(value):
    return f"/conversations/{component(value['conversation_id'])}/code/{component(value['turn_id'])}"


def with_patch_steps(client, value):
    """终态才读 /code 的步骤索引，避免轮询时反复拉取整份账本或补丁原文。"""
    if (not value.get('task_id') or value.get('active') or type(value.get('attempt')) is not int
            or value.get('status') not in {'completed', 'partial', 'failed', 'blocked', 'canceled', 'unverified'}
            or 'patch_steps' in value):
        return value
    try:
        listing = client.get(_code_api(value), attempt=value['attempt'])['code']
        if listing['attempt'] != value['attempt']:
            raise CLIError('code_attempt_changed')
    except CLIError as exc:
        # 附加索引失败时照常交付正文及已有产物；再次查看时会向宿主重取。
        return {**value, 'patch_steps_error': exc.code}
    paths = {}
    for row in listing['rows']:
        if row['kind'] == 'patch':
            paths.setdefault(row['path'], []).append(row['step'])
    return {**value, 'patch_steps': paths}


def _choose(rows, argument):
    if not rows:
        raise CLIError('code_step_unavailable', '本轮暂无已成功的文件读取或补丁。')
    if not argument:
        for row in rows:
            print(f"[{row['step']}] {KINDS[row['kind']]}  {safe_text(row['path'])}")
        default = next((r for r in reversed(rows) if r['kind'] == 'patch'), rows[-1])
        argument = input(f"步骤号（Enter 打开 {default['step']}，q 返回）：").strip()
        if argument.lower() == 'q':
            return None
        argument = argument or str(default['step'])
    for row in rows:
        if str(row['step']) == argument:
            return row
    raise CLIError('code_step_unavailable', '该步骤没有可查看的代码，用 /code 查看本轮列表。')


def _location(detail, current):
    line = detail['line']
    if detail.get('version') and detail['version'] == current['version']:
        return line
    # 文件已变时只信唯一匹配。预览看修改前一侧，已应用补丁看修改后一侧。
    snippet = (detail.get('text') or '').splitlines()
    if detail['kind'] != 'read':
        wanted = '-' if detail['kind'] == 'preview' else '+'
        anchor = []
        for s in snippet[next((i + 1 for i, s in enumerate(snippet) if s.startswith('@@ ')), len(snippet)):]:
            if s.startswith('@@ '):
                break
            if s.startswith((' ', wanted)):
                anchor.append(s[1:])
        snippet = anchor
    lines = current['content'].splitlines()
    if snippet and any(s.strip() for s in snippet):
        matches = [i+1 for i, s in enumerate(lines) if s == snippet[0] and lines[i:i+len(snippet)] == snippet]
        if len(matches) == 1:
            return matches[0]
    notice('当前版本已变化，历史片段无法唯一定位，从文件开头打开。', 'warn')
    return 1


def _vim(args):
    try:
        result = subprocess.run(['vim', *args], check=False)
    except OSError as exc:
        raise CLIError('vim_unavailable', '无法启动本机 Vim。') from exc
    if result.returncode:
        raise CLIError('vim_interrupted', f'Vim 已退出（{result.returncode}）。')


def _filename(detail):
    # 保留原文件名以支持 Makefile 等无扩展名文件，父路径仅由私有草稿目录提供。
    name = Path(detail['path']).name
    return name if re.fullmatch(r'[\w. -][\w. +@-]{0,200}', name) and name not in {'.', '..'} else 'code.txt'


def _view_current(detail):
    """Vim 只打开私有临时副本，标记脚本只接收宿主给出的数值行号。"""
    location = detail['location']
    line = int(location['line'])
    groups = {'read': ('>', 109, 'DarkCyan', '#72999e'), 'change': ('~', 179, 'DarkYellow', '#ba995e'),
              'boundary': ('-', 167, 'DarkRed', '#c16d6d')}
    if location['before']:
        groups['boundary'] = ('+', 108, 'DarkGreen', '#83a380')
    # 标记只画在固定边栏。SignColumn 也用正文底色，避免浅色主题出现整条亮色背景。
    commands = ['setlocal number signcolumn=yes', 'highlight! link SignColumn Normal',
                'nnoremap <buffer> q :q<CR>']
    for kind, (symbol, color, basic, rgb) in groups.items():
        name = 'Angelos' + kind
        commands.extend([f"execute 'highlight {name} term=NONE cterm=NONE gui=NONE guifg={rgb} ctermfg='"
                         f" . (&t_Co >= 256 ? '{color}' : '{basic}')",
                         f'sign define {name} text={symbol} texthl={name}'])
    for start, end, kind in location['ranges']:
        # 删除边界可能与修改行重叠；让更难从源码判断的边界符号显示在前。
        symbol_priority = 20 if kind == 'boundary' else 10
        if kind in groups:
            commands.extend([f'for lnum in range({int(start)}, {int(end)})',
                             f"  call sign_place(0, 'angelos', 'Angelos{kind}', bufnr(), "
                             f"{{'lnum': lnum, 'priority': {symbol_priority}}})", 'endfor'])
    commands.extend([f'call cursor({line}, 1)', 'normal! zz'])
    label = f'第 {line} 行'
    if not location['ranges']:
        label += '（位置未核实，无标记）'
    elif any(kind == 'boundary' for _, _, kind in location['ranges']):
        label += '（+ 标出待插入处）' if location['before'] else '（- 标出删除处的相邻行）'
    if location['partial']:
        label += ' · 部分改动无法定位'
    # 状态栏只插入固定文案和数字；Vim 用 %t 显示文件名，文件名不进入脚本。
    commands.extend(['set laststatus=2', f"let &l:statusline = ' %t · {label} · q 返回 %=%l/%L '"])
    notice(f"步骤 {detail['step']} · {safe_text(detail['path'])} · 当前完整文件 · {label} · q 返回")
    with tempfile.TemporaryDirectory(prefix='angelos-view-') as directory:
        # 脚本和文件分目录，工作区即便有同名文件也不会覆盖 Vim 指令。
        scratch = Path(directory) / 'file'
        scratch.mkdir()
        file = scratch / _filename(detail)
        file.write_bytes(detail['file']['content'].encode())
        script = Path(directory) / 'view.vim'
        script.write_text('\n'.join(commands) + '\n')
        _vim(['-Nu', 'NONE', '-i', 'NONE', '-n', '-M', '--cmd', 'set nomodeline',
              '-c', 'syntax on', '-S', str(script), '--', str(file)])


def _view(detail):
    if 'location' in detail:
        return _view_current(detail)
    text = detail.get('text')
    if text is None:
        raise CLIError('code_original_unavailable', '当前文件无法读取，这一步的归档原文也不可用。')
    if detail['kind'] == 'read':
        text = ''.join(f'{n:>5} │ {s}\n' for n, s in enumerate(text.splitlines(), detail['line']))
    with tempfile.TemporaryDirectory(prefix='angelos-view-') as directory:
        file = Path(directory) / (_filename(detail) if detail['kind'] == 'read' else 'change.diff')
        file.write_bytes(text.encode())
        notice(f"步骤 {detail['step']} · {safe_text(detail['path'])} · "
               + ('部分归档片段' if detail['partial'] else '归档片段') + ' · q 返回')
        _vim(['-Nu', 'NONE', '-i', 'NONE', '-n', '-M', '--cmd', 'set nomodeline', '-c', 'syntax on',
              '-c', 'nnoremap <buffer> q :q<CR>', '--', str(file)])


def _edit(client, api, detail):
    current = detail['file']
    if not current.get('editable'):
        raise CLIError('file_edit_not_permitted', '当前工作区或权限档位不允许保存修改。')
    initial = current['content'].encode()
    line = _location(detail, current)
    directory = Path(tempfile.mkdtemp(prefix='angelos-edit-'))
    file = directory / _filename(detail)
    keep = False
    try:
        file.write_bytes(initial)
        notice(f"编辑 {safe_text(detail['path'])} · 第 {line} 行 · :wq 保存返回，:q! 放弃")
        try:
            _vim(['--cmd', 'set nomodeline', '-c', 'setlocal number nofixendofline',
                  f'+{line}', '--', str(file)])
            changed = file.read_bytes()
            if changed == initial:
                return
            client.post(api, {'step': detail['step'], 'attempt': detail['attempt'], 'id': detail['id'],
                              'content': changed.decode('utf-8'), 'version': current['version']})
        except (CLIError, OSError, UnicodeError, KeyboardInterrupt):
            # 保存冲突、断线或编辑器异常时不删用户的修改，也不重放写操作。
            if file.exists() and file.read_bytes() != initial:
                keep = True
                notice(f'草稿已保留在 {file}；可与工作区文件对照。', 'warn')
            raise
        notice('已登记人工修改 · ' + safe_text(detail['path']))
    finally:
        if not keep:
            shutil.rmtree(directory)


def show_code(client, value, argument, *, edit):
    # 历史清单的步骤始终绑定原轮和尝试，避免新任务的同号步骤被误打开。
    if not edit and ':' in argument:
        ref = re.fullmatch(r'([^:\s]+):([1-9][0-9]{0,17}):([1-9][0-9]{0,17})', argument.strip())
        if not ref:
            raise CLIError('code_step_unavailable', '请使用清单中显示的 /code 指令。')
        value = {**value, 'turn_id': unquote(ref[1]), 'attempt': int(ref[2])}
        argument = ref[3]
    api = _code_api(value)
    listing = client.get(api, **({'attempt': value['attempt']} if value.get('attempt') is not None else {}))['code']
    row = _choose(listing['rows'], argument.strip())
    if row is None:
        return
    detail = client.get(api, step=row['step'], attempt=listing['attempt'], edit=str(edit).lower(), full=str(not edit).lower())['code']
    if detail['id'] != row['id']:
        raise CLIError('code_step_changed', '任务步骤已变化，请重新打开列表。')
    try:
        if edit:
            _edit(client, api, detail)
        else:
            _view(detail)
    except (OSError, UnicodeError) as exc:
        raise CLIError('code_file_error', '无法处理本次 Vim 草稿。') from exc
