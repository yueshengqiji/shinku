"""候选文件与加载记录的独立核验；不启动服务，不导入候选代码。"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_runtime_candidate import capture, verify, main


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "candidate"
    (root / "src").mkdir(parents=True)
    (root / "src/module.py").write_text("raise RuntimeError('must never import')")
    (root / "src/other.py").write_text("value = 2")
    return root


@pytest.mark.parametrize("change", ["added", "changed", "missing"])
def test_manifest_detects_exact_scope_drift(candidate, change):
    manifest = capture(candidate, ["src"])
    assert verify(manifest)["ok"]
    p = candidate / "src/module.py"
    if change == "added":
        (candidate / "src/new.py").write_text("new")
    elif change == "changed":
        p.write_text("changed")
    else:
        p.unlink()
    result = verify(manifest)
    assert not result["ok"] and result[change]


def test_generated_files_excluded_but_explicit_report_changes_detected(candidate, tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"secret": "synthetic-secret"}')
    report = tmp_path / "result.json"
    report.write_text('{"passed": 3}')
    manifest = capture(candidate, ["src"], config_files=[config], validation_reports=[report])
    (candidate / "src/__pycache__").mkdir()
    (candidate / "src/__pycache__/cache.pyc").write_bytes(b"cache")
    assert verify(manifest)["ok"] and "synthetic-secret" not in json.dumps(manifest)
    report.write_text('{"passed": 4}')
    result = verify(manifest)
    assert not result["ok"] and result["changed_references"][0]["kind"] == "validation_report"
    assert result["validation"] == "reports_referenced_not_interpreted"


@pytest.mark.parametrize("include", ["../outside", "/etc/passwd", "src/../src", "src//module.py"])
def test_outside_or_ambiguous_paths_rejected(candidate, include):
    with pytest.raises(ValueError):
        capture(candidate, [include])


def test_symlink_rejected_at_capture_and_after_capture(candidate, tmp_path):
    manifest = capture(candidate, ["src"])
    outside = tmp_path / "outside.py"
    outside.write_text("outside")
    (candidate / "src/module.py").unlink()
    (candidate / "src/module.py").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        verify(manifest)
    with pytest.raises(ValueError, match="symlink"):
        capture(candidate, ["src"])


def test_manifest_cannot_be_edited_without_binding_failure(candidate):
    manifest = capture(candidate, ["src"])
    manifest["files"]["src/module.py"] = "0" * 64
    with pytest.raises(ValueError, match="binding"):
        verify(manifest)


def test_empty_or_deleted_declared_directory_reports_missing(candidate):
    manifest = capture(candidate, ["src"])
    for p in (candidate / "src").iterdir():
        p.unlink()
    assert len(verify(manifest)["missing"]) == 2
    (candidate / "src").rmdir()
    result = verify(manifest)
    assert not result["ok"] and result["missing_includes"] == ["src"]


def test_loaded_evidence_separates_partial_coverage_pid_and_file_drift(candidate):
    manifest = capture(candidate, ["src"])
    loaded = {"pid": 123, "modules": {
        "module": {"path": str(candidate / "src/module.py"), "sha256": manifest["files"]["src/module.py"]},
        "outside": {"path": "/untracked/extension.py", "sha256": "0" * 64},
    }}
    result = verify(manifest, loaded=loaded, expected_pid=123)
    assert result["ok"] and result["loaded"]["coverage"] == "partial"
    assert not result["loaded"]["live_imports_verified"]
    assert result["loaded"]["untracked_modules"] == ["outside"]
    assert not verify(manifest, loaded=loaded, expected_pid=124)["ok"]
    loaded["modules"]["module"]["sha256"] = "0" * 64
    assert not verify(manifest, loaded=loaded, expected_pid=123)["ok"]


def test_cli_rejects_malformed_loaded_record_without_traceback(candidate, tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(capture(candidate, ["src"])))
    loaded = tmp_path / "loaded.json"
    loaded.write_text("[]")
    assert main(["verify", "--manifest", str(manifest), "--loaded-sources", str(loaded),
                 "--expected-pid", "123"]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "invalid_loaded_sources"


def test_cli_entry_never_overwrites_manifest_and_returns_drift_status(candidate, tmp_path):
    output = tmp_path / "manifest.json"
    args = ["capture", "--root", str(candidate), "--include", "src", "--output", str(output)]
    assert main(args) == 0 and output.stat().st_mode & 0o777 == 0o600
    original = output.read_bytes()
    assert main(args) == 2 and output.read_bytes() == original
    script = Path(__file__).resolve().parents[1] / "scripts/check_runtime_candidate.py"
    result = subprocess.run([sys.executable, str(script), "verify", "--manifest", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0 and json.loads(result.stdout)["ok"]
    (candidate / "src/module.py").write_text("drift")
    assert main(["verify", "--manifest", str(output)]) == 1
