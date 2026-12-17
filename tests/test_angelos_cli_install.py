"""独立安装验收：复制后的CLI脱离源码目录可运行，不覆盖已有同名程序。"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('install_angelos_cli', ROOT/'scripts/install_angelos_cli.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def test_install_runs_from_frozen_bytes_and_reuses_same_release(tmp_path):
    first = installer.install(ROOT, tmp_path/'local')
    again = installer.install(ROOT, tmp_path/'local')
    assert first == again
    result = subprocess.run([first['command'], '--help'], cwd=tmp_path, capture_output=True, text=True,
                            env={k:v for k,v in os.environ.items() if k != 'PYTHONPATH'}, timeout=5)
    assert result.returncode == 0 and 'attach' in result.stdout
    manifest = json.loads((Path(first['release'])/'manifest.json').read_text())
    assert manifest['sha256'] == first['sha256']
    assert all(p.startswith('shinku/angelos_cli/') or p == 'shinku/__init__.py' for p in manifest['files'])


def test_install_preserves_unmanaged_command(tmp_path):
    command = tmp_path/'bin/angelos'; command.parent.mkdir(); command.write_text('user program')
    with pytest.raises(ValueError, match='existing_unmanaged'):
        installer.install(ROOT, tmp_path)
    assert command.read_text() == 'user program'


def test_install_refuses_tampered_frozen_release(tmp_path):
    first = installer.install(ROOT, tmp_path)
    path = Path(first['release'])/'shinku/angelos_cli/cli.py'; path.write_text('changed')
    with pytest.raises(ValueError, match='installed_snapshot_changed'):
        installer.install(ROOT, tmp_path)
    assert path.read_text() == 'changed'


def _make_fake_python(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\nexit 0\n')
    path.chmod(0o755)
    return path


def test_select_python_keeps_current_when_both_optional_deps_exist(tmp_path):
    source = tmp_path / 'repo'
    source.mkdir()
    cand = _make_fake_python(tmp_path / '.venv-linux/bin/python')
    probed = []

    def probe(py):
        probed.append(py)
        return (True, True) if py == '/current/python' else (False, False)

    selected = installer._select_python_executable(source, current_python='/current/python', probe=probe)
    assert selected == '/current/python'
    assert probed == ['/current/python']
    assert str(cand) not in probed


def test_select_python_prefers_venv_with_both_rich_and_prompt_toolkit(tmp_path):
    source = tmp_path / 'repo'
    source.mkdir()
    rich_only = _make_fake_python(tmp_path / '.venv-linux/bin/python')
    both = _make_fake_python(tmp_path / '.venv/bin/python')
    pt_only = _make_fake_python(source / '.venv/bin/python')
    caps = {
        '/current/python': (True, False),
        str(rich_only): (True, False),
        str(both): (True, True),
        str(pt_only): (False, True),
    }

    selected = installer._select_python_executable(
        source, current_python='/current/python', probe=lambda py: caps.get(py, (False, False))
    )
    assert selected == str(both)


def test_select_python_fallback_order_when_none_has_both(tmp_path):
    source = tmp_path / 'repo'
    source.mkdir()
    pt_only = _make_fake_python(tmp_path / '.venv-linux/bin/python')
    rich_only = _make_fake_python(tmp_path / '.venv/bin/python')
    empty = _make_fake_python(source / '.venv/bin/python')

    # 无双全时，优先至少具备 rich 的解释器
    caps = {
        '/current/python': (False, False),
        str(pt_only): (False, True),
        str(rich_only): (True, False),
        str(empty): (False, False),
    }
    assert installer._select_python_executable(
        source, current_python='/current/python', probe=lambda py: caps[py]
    ) == str(rich_only)

    # 均无 rich 时，回退至具备 prompt_toolkit 的解释器
    caps[str(rich_only)] = (False, False)
    assert installer._select_python_executable(
        source, current_python='/current/python', probe=lambda py: caps[py]
    ) == str(pt_only)

    # 所有候选均无可选依赖时，保持当前解释器
    caps[str(pt_only)] = (False, False)
    assert installer._select_python_executable(
        source, current_python='/current/python', probe=lambda py: caps[py]
    ) == '/current/python'


def test_install_writes_selected_python_into_launcher_shebang(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, '_select_python_executable', lambda _source: '/custom/venv/bin/python')
    installed = installer.install(ROOT, tmp_path / 'local')
    first_line = Path(installed['command']).read_text().splitlines()[0]
    assert first_line == '#!/custom/venv/bin/python'
