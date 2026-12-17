"""文档维护入口：历史导航、只读归档映射与链接核对。

映射只描述维护者本机资料的位置，不授权执行旧任务。读取入口不能新建数据库、
恢复预算或从同名文件猜测身份；两份不同的原件并存时拒绝自动选择。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]


def archive_entries(root: Path) -> list[dict[str, str]]:
    value = json.loads((root / "docs/archive_locations.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("entries"), list):
        raise ValueError("invalid_archive_map")
    entries = value["entries"]
    seen = set()
    for row in entries:
        if not isinstance(row, dict) or set(row) != {"original", "archived"}:
            raise ValueError("invalid_archive_entry")
        for key, prefix in (("original", "docs/"), ("archived", "private/docs-archive/")):
            name = row[key]
            if (not isinstance(name, str) or not name.startswith(prefix) or "\\" in name
                    or ".." in PurePosixPath(name).parts or PurePosixPath(name).is_absolute()):
                raise ValueError("invalid_archive_path")
        if row["original"] in seen:
            raise ValueError("duplicate_archive_path")
        seen.add(row["original"])
    return entries


def resolve_artifact(root: Path, original: str) -> Path:
    """只定位已有文件；显式映射和原路径冲突时停止，不默默打开另一份任务库。"""
    root = root.resolve()
    name = PurePosixPath(original)
    if name.is_absolute() or ".." in name.parts or "\\" in original:
        raise ValueError("invalid_original_path")
    legacy = root / name
    row = next((row for row in archive_entries(root)
                if original.startswith(row["original"] + "/")), None)
    if row is None:
        raise ValueError("artifact_not_mapped")
    archived = root / row["archived"] / original[len(row["original"]) + 1:]
    found = [p for p in (legacy, archived) if p.is_file()]
    if not found:
        raise FileNotFoundError(f"历史资料缺失：{original}；本机归档：{row['archived']}")
    if any(not p.resolve().is_relative_to(root) for p in found):
        raise ValueError("archive_outside_repository")
    if len(found) == 2 and hashlib.sha256(legacy.read_bytes()).digest() != hashlib.sha256(archived.read_bytes()).digest():
        raise ValueError("conflicting_artifact_copies")
    return archived if archived in found else legacy


def render_index(root: Path) -> str:
    """按文件日期和原始标题生成导航，不根据引用数推断契约或完成状态。"""
    groups: dict[str, list[Path]] = {}
    for path in sorted((root / "docs").glob("*.md")):
        if path.name in {"INDEX.md", "INDEX_HISTORY.md"}:
            continue
        date = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
        groups.setdefault(date.group()[:7] if date else "专题说明与接口入口", []).append(path)
    lines = ["# 历史与专题文档索引", "", "[返回主导航](INDEX.md) · [本机归档与缺失证据](operations/local_artifacts.md#历史资料迁移与缺口)", "",
        "> 本页只提供导航。日期不表示文档已失效，引用数量不证明契约仍生效；完成、部署与验收状态均以原文和实际版本为准。", "",
        "生成与检查：`python scripts/docs_maintenance.py index`；`python scripts/docs_maintenance.py index --check`。",
        "仅列 docs 根目录 Markdown，排除本索引和主导航；计划、运行资料仍按主导航进入，不复制私用原件。", ""]
    for group in sorted(groups, key=lambda k: (k != "专题说明与接口入口", k)):
        lines += [f"## {group}", "", "| 文档 | 原始标题 |", "| --- | --- |"]
        for path in groups[group]:
            text = path.read_text(encoding="utf-8")
            title = next((line.lstrip("# ") for line in text.splitlines() if line.startswith("# ")), path.stem)
            title = title.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
            lines.append(f"| [{path.name}]({quote(path.name)}) | {title} |")
        lines.append("")
    return "\n".join(lines)


def check_archive_links(root: Path) -> dict:
    """检查此次映射涉及的链接；公共检出可以缺少本机原件，但不能隐瞒这一缺口。"""
    root = root.resolve()
    entries = archive_entries(root)
    errors, unavailable, checked = [], [], 0
    for path in sorted((root / "docs").rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\(([^\s)]+)\)", text):
            target = unquote(match.group(1).split("#")[0])
            if not target or re.match(r"[a-zA-Z]+:", target):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.is_relative_to(root):
                continue
            relative = resolved.relative_to(root).as_posix()
            for row in entries:
                if relative == row["original"] or relative.startswith(row["original"] + "/"):
                    errors.append(f"legacy_link:{path.relative_to(root)}:{text.count(chr(10), 0, match.start()) + 1}")
                if relative == row["archived"] or relative.startswith(row["archived"] + "/"):
                    checked += 1
                    if not resolved.exists():
                        unavailable.append(relative)
    return {"checked": checked, "errors": errors, "unavailable_local_targets": sorted(set(unavailable))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index").add_argument("--check", action="store_true")
    commands.add_parser("check-archive").add_argument("--require-local", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "index":
        path = args.root / "docs/INDEX_HISTORY.md"
        text = render_index(args.root)
        if args.check:
            ok = path.exists() and path.read_text(encoding="utf-8") == text
            print("index_current" if ok else "index_outdated")
            return 0 if ok else 1
        path.write_text(text, encoding="utf-8")
        print(path)
        return 0
    result = check_archive_links(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["errors"] or args.require_local and result["unavailable_local_targets"]))


if __name__ == "__main__":
    raise SystemExit(main())
