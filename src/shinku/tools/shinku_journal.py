"""真红日记工具：把日记写入 Hugo 内容目录。

目标目录由环境变量 ``SHINKU_JOURNAL_DIR`` 指定，默认为
``~/.local/share/shinku/journal``。
每次调用生成一个带 Front Matter 的 Markdown 文件，文件名由日期和 slug 派生。

工具不做网络请求，不修改已有文件，不执行 Hugo 构建命令。
写入路径严格限制在配置目录内，拒绝路径穿越。
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .workspace import tool_result

__all__ = ["ShinkuJournalTool"]


_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_TITLE_RE = re.compile(r"[\x00-\x1f\x7f]")
_TAG_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fff -]{1,40}$")

_MAX_TITLE_LEN = 200
_MAX_CONTENT_LEN = 100_000
_MAX_TAGS = 20
_MAX_SLUG_LEN = 80

_DEFAULT_DIR = str(
    Path.home() / ".local" / "share" / "shinku" / "journal"
)


def _safe_slug(text: str, fallback: str) -> str:
    """把任意文本转成文件名安全的 slug；空则用 fallback。"""

    raw = _SLUG_RE.sub("-", text).strip("-")
    if not raw:
        raw = fallback
    return raw[:_MAX_SLUG_LEN]


def _format_front_matter(title: str, date_iso: str, tags: list[str]) -> str:
    """生成 Hugo Front Matter（YAML）。"""

    lines = ["---", f'title: "{title}"', f"date: {date_iso}", "draft: false"]
    if tags:
        quoted = ", ".join(f'"{t}"' for t in tags)
        lines.append(f"tags: [{quoted}]")
    lines.append("---")
    return "\n".join(lines)


class ShinkuJournalTool:
    """日记写入工具。

    把 title/content 组装为带 Hugo Front Matter 的 Markdown 文件，
    写入配置的日记目录。支持可选的 date 和 tags 参数。
    """

    tool_type = "tool_shinku_journal"
    agent_permission_class = "write"
    agent_progress_class = "change"

    def __init__(self, journal_dir: str | None = None) -> None:
        raw = str(journal_dir or os.environ.get("SHINKU_JOURNAL_DIR", "") or "").strip()
        self.journal_dir = Path(raw or _DEFAULT_DIR).expanduser()
        if not self.journal_dir.is_absolute():
            raise ValueError("journal_dir must be an absolute path")

    # ------------------------------------------------------------------
    # handler 协议
    # ------------------------------------------------------------------

    def build_prompt_instruction(self) -> str:
        return (
            "写入一篇真红日记到 Hugo 内容目录。"
            "需要 title（标题）和 content（正文 Markdown）。"
            "可选 date（ISO 8601 带时区，默认当前时间）和 tags（标签列表）。"
            "生成带 Front Matter 的 .md 文件，不修改已有文件。"
        )

    def tool_metadata(self) -> SimpleNamespace:
        return SimpleNamespace(
            description=(
                "写入一篇真红日记到 Hugo 内容目录。需要 title 和 content，"
                "可选 date 和 tags。生成带 Front Matter 的 .md 文件。"
            ),
            input_schema={
                "type": "object",
                "description": "写入真红日记，生成 Hugo Markdown 文件。",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "日记标题，非空，最长 200 字符。",
                    },
                    "content": {
                        "type": "string",
                        "description": "日记正文，Markdown 格式，最长 100000 字符。",
                    },
                    "date": {
                        "type": "string",
                        "description": "日记日期，ISO 8601 带时区，如 2026-06-27T14:47:16+08:00。默认当前时间。",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "标签列表，最多 20 个，每个最长 40 字符。",
                    },
                },
                "required": ["title", "content"],
                "additionalProperties": False,
            },
        )

    def normalize_call(self, call: dict[str, Any]) -> dict[str, Any] | None:
        """白名单校验参数；只接受 title/content/date/tags 四个字段。"""

        if not isinstance(call, dict):
            return None
        allowed = {"title", "content", "date", "tags"}
        args = {
            k: v
            for k, v in call.items()
            if k != "type" and not k.startswith("_tool_")
        }
        unknown = set(args) - allowed
        if unknown:
            return None

        # title
        title = args.get("title")
        if not isinstance(title, str) or not title.strip():
            return None
        if len(title) > _MAX_TITLE_LEN:
            return None
        if _TITLE_RE.search(title):
            return None

        # content
        content = args.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        if len(content) > _MAX_CONTENT_LEN:
            return None

        # date（可选）
        date_val = args.get("date")
        if date_val is not None:
            if not isinstance(date_val, str) or not date_val.strip():
                return None
            try:
                datetime.fromisoformat(date_val)
            except ValueError:
                return None

        # tags（可选）
        tags = args.get("tags")
        if tags is not None:
            if not isinstance(tags, list):
                return None
            if len(tags) > _MAX_TAGS:
                return None
            for tag in tags:
                if not isinstance(tag, str) or not _TAG_RE.match(tag):
                    return None

        return args

    def execute(self, *, call: dict[str, Any], context: Any) -> dict[str, Any]:
        args = self.normalize_call(call)
        if args is None:
            return tool_result(
                self.tool_type,
                {"ok": False, "code": "invalid_arguments"},
                error="invalid_arguments",
            )

        title = args["title"].strip()
        content = args["content"].strip()
        date_raw = args.get("date")
        tags = [str(t).strip() for t in (args.get("tags") or []) if str(t).strip()]

        # 解析日期
        if date_raw:
            try:
                dt = datetime.fromisoformat(date_raw)
            except ValueError:
                return tool_result(
                    self.tool_type,
                    {"ok": False, "code": "invalid_date"},
                    error="invalid_date",
                )
        else:
            dt = datetime.now().astimezone()

        date_iso = dt.isoformat()

        # 确保目录存在
        try:
            self.journal_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return tool_result(
                self.tool_type,
                {"ok": False, "code": "directory_not_writable"},
                error="directory_not_writable",
            )

        # 生成文件名：YYYY-MM-DD_slug.md
        date_prefix = dt.strftime("%Y-%m-%d")
        slug = _safe_slug(title, "journal")
        filename = f"{date_prefix}-{slug}.md"

        # 安全检查：文件名不含路径分隔符
        if os.sep in filename or "/" in filename or "\\" in filename or "\x00" in filename:
            return tool_result(
                self.tool_type,
                {"ok": False, "code": "invalid_filename"},
                error="invalid_filename",
            )

        file_path = self.journal_dir / filename

        # 不覆盖已有文件
        if file_path.exists():
            counter = 1
            stem = file_path.stem
            while True:
                filename = f"{stem}-{counter}.md"
                candidate = self.journal_dir / filename
                if not candidate.exists():
                    file_path = candidate
                    break
                counter += 1
                if counter > 999:
                    return tool_result(
                        self.tool_type,
                        {"ok": False, "code": "filename_collision"},
                        error="filename_collision",
                    )

        # 组装文件内容
        front_matter = _format_front_matter(title, date_iso, tags)
        file_content = f"{front_matter}\n\n{content}\n"

        # 写入
        try:
            file_path.write_text(file_content, encoding="utf-8")
        except OSError:
            return tool_result(
                self.tool_type,
                {"ok": False, "code": "write_failed"},
                error="write_failed",
            )

        return tool_result(
            self.tool_type,
            {
                "ok": True,
                "path": str(file_path),
                "filename": filename,
                "title": title,
                "date": date_iso,
                "tags": tags,
                "bytes_written": len(file_content.encode("utf-8")),
            },
        )
