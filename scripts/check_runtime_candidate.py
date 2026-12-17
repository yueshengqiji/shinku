"""生成和核对本机运行候选清单；不复制、导入、部署源码或访问业务数据库。

capture 明确指定候选目录/文件及配置、验证报告引用；verify 重新枚举同一范围，
检查新增、缺失与内容漂移。启动加载记录只证明当时记录的路径/摘要，不能冒称
当前解释器内存或真实模型行为已经验证。清单含本机路径，应留在私用维护目录。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess

if __package__:
    from .build_shinku_release_manifest import EXCLUDED_PARTS
else:
    from build_shinku_release_manifest import EXCLUDED_PARTS

VERSION = "runtime-candidate-v1"
ERROR_CODES = frozenset({"candidate_regular_file_required", "invalid_candidate_path",
    "candidate_symlink_forbidden", "candidate_includes_required", "candidate_include_missing",
    "candidate_inputs_empty", "invalid_loaded_sources", "invalid_candidate_manifest",
    "candidate_manifest_binding_mismatch"})


def digest_file(path):
    """只接受普通文件，避免候选中的链接把读取扩展到未声明范围。"""
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("candidate_regular_file_required")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("invalid_candidate_path")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or relative != path.as_posix() or relative == ".":
        raise ValueError("invalid_candidate_path")
    current = root
    for part in path.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("candidate_symlink_forbidden")
    return current


def inventory(root, includes, *, allow_empty=False):
    """使用公开清单的生成物排除规则；内容范围仍由调用者显式指定。"""
    if not isinstance(includes, list) or not includes or len(includes) > 128:
        raise ValueError("candidate_includes_required")
    paths = {}
    for relative in includes:
        base = checked_path(root, relative)
        if not base.exists():
            raise ValueError("candidate_include_missing")
        children = [base] if base.is_file() else sorted(base.rglob("*"))
        for child in children:
            rel = child.relative_to(root).as_posix()
            if any(p in EXCLUDED_PARTS or p.endswith(".egg-info") for p in PurePosixPath(rel).parts):
                continue
            checked_path(root, rel)
            if child.is_file():
                paths[rel] = digest_file(child)
            elif not child.is_dir():
                raise ValueError("candidate_regular_file_required")
    if not paths and not allow_empty:
        raise ValueError("candidate_inputs_empty")
    return dict(sorted(paths.items()))


def binding(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def capture(root, includes, *, source_repo=None, config_files=(), validation_reports=()):
    root = Path(root).resolve(strict=True)
    source = {"state": "unspecified"}
    if source_repo is not None:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(source_repo), *args], text=True).strip()
        source = {"state": "reference_only", "commit": git("rev-parse", "HEAD"),
                  "tree": git("rev-parse", "HEAD^{tree}"), "dirty": bool(git("status", "--porcelain"))}
    references = []
    for kind, paths in (("config", config_files), ("validation_report", validation_reports)):
        for name in paths:
            path = Path(name).absolute()
            references.append({"kind": kind, "path": str(path), "sha256": digest_file(path)})
    payload = {"version": VERSION, "root": str(root), "includes": includes,
               "coverage": "declared_inputs_only", "files": inventory(root, includes),
               "source": source, "references": references,
               "validation": "reports_referenced_not_interpreted"}
    return {**payload, "manifest_id": binding(payload)}


def compare_loaded(manifest, loaded, expected_pid):
    """核对现有 console/angelos 启动记录；范围外模块明确列为未覆盖。"""
    if not isinstance(loaded, dict):
        raise ValueError("invalid_loaded_sources")
    modules = loaded.get("modules")
    if not isinstance(modules, dict) or not modules or type(expected_pid) is not int or expected_pid <= 0:
        raise ValueError("invalid_loaded_sources")
    root = Path(manifest["root"])
    matched, changed, untracked = [], [], []
    for name, row in modules.items():
        if not isinstance(name, str) or not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("invalid_loaded_sources")
        path = Path(row["path"])
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            untracked.append(name)
            continue
        if relative not in manifest["files"]:
            untracked.append(name)
        elif row.get("sha256") != manifest["files"][relative]:
            changed.append(name)
        else:
            matched.append(name)
    pid_matches = type(loaded.get("pid")) is int and loaded["pid"] == expected_pid
    return {"ok": pid_matches and bool(matched) and not changed,
            "pid_matches": pid_matches, "matched_modules": sorted(matched),
            "changed_modules": sorted(changed), "untracked_modules": sorted(untracked),
            "coverage": "partial" if untracked else "reported_modules_only",
            "evidence": "startup_report_only", "live_imports_verified": False}


def verify(manifest, *, loaded=None, expected_pid=None):
    if not isinstance(manifest, dict) or manifest.get("version") != VERSION:
        raise ValueError("invalid_candidate_manifest")
    payload = {k: v for k, v in manifest.items() if k != "manifest_id"}
    if binding(payload) != manifest.get("manifest_id"):
        raise ValueError("candidate_manifest_binding_mismatch")
    root = Path(manifest["root"])
    expected = manifest["files"]
    if not root.is_absolute() or not isinstance(expected, dict) or not expected:
        raise ValueError("invalid_candidate_manifest")
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("candidate_symlink_forbidden")
    for relative in expected:
        checked_path(root, relative)
    # 整个声明目录被删除时仍给出缺失清单，不把它当作空候选重新通过。
    missing_includes = [p for p in manifest["includes"] if not checked_path(root, p).exists()]
    present = [p for p in manifest["includes"] if p not in missing_includes]
    actual = inventory(root, present, allow_empty=True) if present else {}
    added, missing = sorted(actual.keys() - expected.keys()), sorted(expected.keys() - actual.keys())
    changed = sorted(p for p in actual.keys() & expected.keys() if actual[p] != expected[p])
    reference_changes = []
    for ref in manifest["references"]:
        try:
            matches = digest_file(Path(ref["path"])) == ref["sha256"]
        except OSError:
            matches = False
        if not matches:
            reference_changes.append({"kind": ref["kind"], "path": ref["path"]})
    result = {"ok": not (added or missing or changed or missing_includes or reference_changes),
              "manifest_id": manifest["manifest_id"], "coverage": manifest["coverage"],
              "added": added, "missing": missing, "changed": changed,
              "missing_includes": missing_includes, "changed_references": reference_changes,
              "validation": "reports_referenced_not_interpreted"}
    if loaded is not None:
        result["loaded"] = compare_loaded(manifest, loaded, expected_pid)
        result["ok"] = result["ok"] and result["loaded"]["ok"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("capture", help="记录显式候选范围；输出文件必须尚不存在")
    build.add_argument("--root", type=Path, required=True)
    build.add_argument("--include", action="append", required=True)
    build.add_argument("--source-repo", type=Path)
    build.add_argument("--config-file", type=Path, action="append", default=[])
    build.add_argument("--validation-report", type=Path, action="append", default=[])
    build.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify", help="只读核对文件及可选启动加载记录")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--loaded-sources", type=Path)
    check.add_argument("--expected-pid", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            report = capture(args.root, args.include, source_repo=args.source_repo,
                             config_files=args.config_file, validation_reports=args.validation_report)
            # O_EXCL避免覆盖其他验收产物；本机路径/配置摘要只写入所有者可读文件。
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
            print(json.dumps({"ok": True, "manifest_id": report["manifest_id"],
                              "files": len(report["files"]), "coverage": report["coverage"]}))
            return 0
        manifest = json.loads(args.manifest.read_text())
        loaded = json.loads(args.loaded_sources.read_text()) if args.loaded_sources else None
        report = verify(manifest, loaded=loaded, expected_pid=args.expected_pid)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__,
                          "reason": str(exc) if str(exc) in ERROR_CODES else "candidate_input_unavailable"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
