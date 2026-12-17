"""用合成归档验证搬迁后的读取、缺失语义与可重复导航，不接触运行资料。"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.docs_maintenance import archive_entries, check_archive_links, main, render_index, resolve_artifact


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "docs/archive_locations.json").write_text(json.dumps({
        "schema_version": 1, "entries": [{"original": "docs/OLD_RUN",
        "archived": "private/docs-archive/synthetic/OLD_RUN"}]}))
    return root


def put(root, relative, data=b"synthetic evidence"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("location", ["docs/OLD_RUN", "private/docs-archive/synthetic/OLD_RUN"])
def test_resolve_original_and_archived_without_creating_or_changing_files(tree, location):
    expected = put(tree, location + "/run/task.sqlite3")
    before = {p.relative_to(tree): p.read_bytes() for p in tree.rglob("*") if p.is_file()}
    assert resolve_artifact(tree, "docs/OLD_RUN/run/task.sqlite3") == expected
    assert before == {p.relative_to(tree): p.read_bytes() for p in tree.rglob("*") if p.is_file()}


def test_missing_input_stays_missing(tree):
    before = sorted(tree.rglob("*"))
    with pytest.raises(FileNotFoundError, match="历史资料缺失"):
        resolve_artifact(tree, "docs/OLD_RUN/run/task.sqlite3")
    assert sorted(tree.rglob("*")) == before


def test_conflicting_copies_stop_instead_of_silently_selecting_database(tree):
    put(tree, "docs/OLD_RUN/run/task.sqlite3", b"older database")
    archived = put(tree, "private/docs-archive/synthetic/OLD_RUN/run/task.sqlite3", b"newer database")
    with pytest.raises(ValueError, match="conflicting_artifact_copies"):
        resolve_artifact(tree, "docs/OLD_RUN/run/task.sqlite3")
    archived.write_bytes(b"older database")
    assert resolve_artifact(tree, "docs/OLD_RUN/run/task.sqlite3") == archived


@pytest.mark.parametrize("name", ["../outside", "/outside", "docs/OLD_RUN/../../outside", "docs\\OLD_RUN\\task.sqlite3", "docs/UNMAPPED/task.sqlite3"])
def test_unmapped_or_escaping_input_is_rejected(tree, name):
    with pytest.raises(ValueError):
        resolve_artifact(tree, name)


def test_symlink_cannot_redirect_reader_outside_repository(tree, tmp_path):
    outside = put(tmp_path, "outside.sqlite3")
    destination = tree / "private/docs-archive/synthetic/OLD_RUN/run/task.sqlite3"
    destination.parent.mkdir(parents=True)
    destination.symlink_to(outside)
    with pytest.raises(ValueError, match="archive_outside_repository"):
        resolve_artifact(tree, "docs/OLD_RUN/run/task.sqlite3")


@pytest.mark.parametrize("value", [[], {"schema_version": 2, "entries": []},
    {"schema_version": 1, "entries": [{"original": "docs/../outside", "archived": "private/docs-archive/run"}]},
    {"schema_version": 1, "entries": [{"original": "docs/run", "archived": "/outside"}]}])
def test_invalid_map_fails_closed(tree, value):
    (tree / "docs/archive_locations.json").write_text(json.dumps(value))
    with pytest.raises(ValueError):
        archive_entries(tree)


def test_link_checker_distinguishes_stale_link_from_missing_private_original(tree):
    doc = tree / "docs/report.md"
    doc.write_text("[old](OLD_RUN/report.json)\n")
    assert check_archive_links(tree)["errors"] == ["legacy_link:docs/report.md:1"]
    doc.write_text("[current](../private/docs-archive/synthetic/OLD_RUN/report.json)\n")
    result = check_archive_links(tree)
    assert result == {"checked": 1, "errors": [], "unavailable_local_targets": [
        "private/docs-archive/synthetic/OLD_RUN/report.json"]}
    assert main(["--root", str(tree), "check-archive"]) == 0
    assert main(["--root", str(tree), "check-archive", "--require-local"]) == 1
    put(tree, "private/docs-archive/synthetic/OLD_RUN/report.json")
    assert main(["--root", str(tree), "check-archive", "--require-local"]) == 0


def test_nested_document_links_keep_fragments_and_ignore_remote_links(tree):
    put(tree, "docs/plans/plan.md", b"[source](../../private/docs-archive/synthetic/OLD_RUN/report.md#result)\n[remote](https://example.invalid/docs/OLD_RUN/report.md)")
    put(tree, "private/docs-archive/synthetic/OLD_RUN/report.md")
    assert check_archive_links(tree) == {"checked": 1, "errors": [], "unavailable_local_targets": []}


def test_index_is_repeatable_does_not_index_itself_and_detects_new_documents(tree):
    put(tree, "docs/INDEX.md", b"# Main")
    put(tree, "docs/GETTING_STARTED.md", b"# Getting started")
    put(tree, "docs/REPORT_2026-10-02.md", "# 合成报告\n".encode())
    expected = render_index(tree)
    assert "[GETTING_STARTED.md](GETTING_STARTED.md)" in expected
    assert "## 2026-10" in expected and "合成报告" in expected
    assert "| [INDEX.md]" not in expected and "| [INDEX_HISTORY.md]" not in expected
    assert main(["--root", str(tree), "index"]) == 0
    assert (tree / "docs/INDEX_HISTORY.md").read_text() == expected
    assert render_index(tree) == expected
    assert main(["--root", str(tree), "index", "--check"]) == 0
    put(tree, "docs/ADDED.md", b"# Added")
    assert main(["--root", str(tree), "index", "--check"]) == 1
    assert (tree / "docs/INDEX_HISTORY.md").read_text() == expected


def test_cli_runs_in_public_only_tree_without_private_implementation(tree):
    # 复制的唯一实现是公开维护入口；没有 src、私用包或数据库时仍能生成和检查导航。
    source = Path(__file__).resolve().parents[1] / "scripts/docs_maintenance.py"
    script = put(tree, "scripts/docs_maintenance.py", source.read_bytes())
    for command in (["index"], ["index", "--check"], ["check-archive"]):
        result = subprocess.run([sys.executable, "-I", str(script), *command], cwd=tree,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    assert not (tree / "private").exists()
