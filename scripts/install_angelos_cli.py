"""安装基础客户端仅依赖标准库的CLI快照；不安装/启动宿主、不修改shell或生产配置。

终端Markdown排版与内联多行输入箱分别复用可选的Rich与prompt_toolkit；若执行本安装器的
Python环境缺少任一项，按固定顺序探测仓库旁已有的本地虚拟环境，不自动联网下载依赖。

复制公开客户端和顶层包标识到按内容寻址的用户目录，命令指向固定字节。保留旧版本
和受管理启动器备份；已有非本安装器的同名命令拒绝覆盖。pip 包安装仍可使用console script。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


MARKER = '# Angelos CLI managed launcher v1'
_PROBE_SNIPPET = (
    'import importlib.util, json; '
    'print(json.dumps([importlib.util.find_spec(m) is not None for m in ("rich", "prompt_toolkit")]))'
)


def _capability_score(capabilities):
    """为解释器可选依赖能力打分：两者齐全 > 仅rich > 仅prompt_toolkit > 纯标准库。"""
    has_rich, has_prompt_toolkit = bool(capabilities[0]), bool(capabilities[1])
    if has_rich and has_prompt_toolkit:
        return 3
    if has_rich:
        return 2
    if has_prompt_toolkit:
        return 1
    return 0


def _probe_python_capabilities(python_bin):
    """探测目标解释器是否可导入可选依赖 (rich, prompt_toolkit)，失败视为均不可用。"""
    # 与当前安装器同一解释器时直接进程内探测，避免额外拉起子进程。
    if str(python_bin) == sys.executable:
        has_rich = False
        has_prompt_toolkit = False
        try:
            import rich  # noqa: F401
            has_rich = True
        except Exception:
            pass
        try:
            import prompt_toolkit  # noqa: F401
            has_prompt_toolkit = True
        except Exception:
            pass
        return (has_rich, has_prompt_toolkit)
    try:
        res = subprocess.run(
            [str(python_bin), '-c', _PROBE_SNIPPET],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0:
            parsed = json.loads(res.stdout.strip())
            if isinstance(parsed, list) and len(parsed) == 2:
                return (bool(parsed[0]), bool(parsed[1]))
    except Exception:
        pass
    return (False, False)


def _select_python_executable(source, current_python=None, probe=None):
    """选择写入启动器 shebang 的本机解释器；仅在当前环境缺可选依赖时探测本地 .venv。

    只读探测已知本地候选路径，不联网安装；优先选择同时具备 rich 与 prompt_toolkit
    的解释器，其次保留/回退至至少具备 rich 或 prompt_toolkit 的解释器，最后保持原值。
    """
    current = str(current_python or sys.executable)
    probe_fn = probe or _probe_python_capabilities
    best_python = current
    best_score = _capability_score(probe_fn(current))
    if best_score >= 3:
        return best_python

    candidate_venvs = [
        source.parent / '.venv-linux' / 'bin' / 'python',
        source.parent / '.venv' / 'bin' / 'python',
        source / '.venv' / 'bin' / 'python',
    ]
    seen = {current}
    for candidate in candidate_venvs:
        cand_str = str(candidate)
        if cand_str in seen:
            continue
        seen.add(cand_str)
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            continue
        score = _capability_score(probe_fn(cand_str))
        if score > best_score:
            best_python = cand_str
            best_score = score
            if best_score >= 3:
                break
    return best_python


def install(source, prefix):
    files = [source/'src/shinku/__init__.py', *sorted((source/'src/shinku/angelos_cli').glob('*.py'))]
    if len(files) < 3 or not (source/'src/shinku/angelos_cli/cli.py').is_file():
        raise ValueError('client_source_missing')
    contents = {str(path.relative_to(source/'src')): path.read_bytes() for path in files}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    release = prefix/'share/angelos-cli/releases'/digest[:16]
    launcher = prefix/'bin/angelos'
    old = None
    if launcher.is_symlink():
        raise ValueError('existing_launcher_symlink')
    if launcher.exists():
        old = launcher.read_bytes()
        if MARKER.encode() not in old.splitlines()[:3]:
            raise ValueError('existing_unmanaged_angelos_command')
    if release.exists():
        for name, data in contents.items():
            if (release/name).is_symlink() or (release/name).read_bytes() != data:
                raise ValueError('installed_snapshot_changed')
    else:
        release.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.install-', dir=release.parent))
        try:
            for name, data in contents.items():
                path = stage/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (stage/'manifest.json').write_text(json.dumps({'sha256': digest, 'files': hashes}, indent=2)+'\n')
            stage.rename(release)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    python_bin = _select_python_executable(source)

    body = (f'#!{python_bin}\n{MARKER}\nimport sys\nsys.path.insert(0, {str(release)!r})\n'
            'from shinku.angelos_cli.cli import main\nraise SystemExit(main())\n').encode()
    launcher.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if old is not None and old != body:
        backup = prefix/'share/angelos-cli/launcher-backups'/hashlib.sha256(old).hexdigest()
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_bytes(old)
            backup.chmod(0o700)
    fd, temporary = tempfile.mkstemp(prefix='.angelos-', dir=launcher.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o755)
        os.replace(temporary, launcher)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {'command': str(launcher), 'release': str(release), 'sha256': digest,
            'backup': str(backup) if backup else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=Path.home()/'.local')
    args = parser.parse_args()
    try:
        value = install(Path(__file__).resolve().parents[1], args.prefix.expanduser().resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, 'CLI安装未完成：' + str(exc) + '\n')
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
