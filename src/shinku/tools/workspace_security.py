"""工作区安全与脱敏防护。

提供工作区跨目录只读放宽时的边界防护机制：
1. 敏感路径与系统目录拦截（拦截 .ssh, .gnupg, /proc, /sys 等敏感凭据与虚拟文件系统）；
2. 符号链接穿透检查（防止利用软链接偷渡读取敏感文件）；
3. 输出文本脱敏（自动过滤 API Key、Token、私钥证书、密码等关键机密）。
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import re
from typing import Any

# 系统级敏感前缀
SENSITIVE_PREFIXES = (
    '/proc',
    '/sys',
    '/dev',
    '/run',
    '/var/run',
    '/etc/shadow',
    '/etc/gshadow',
    '/etc/sudoers',
    '/etc/ssl/private',
)

# 敏感目录名称片段（路径任意 component 匹配）
SENSITIVE_DIR_NAMES = frozenset({
    '.ssh',
    '.gnupg',
    '.pki',
    '.aws',
    '.azure',
    '.docker',
    '.kube',
})

# 敏感文件名完全匹配或前缀
SENSITIVE_EXACT_FILES = frozenset({
    'secret',
    'secrets',
    'credentials',
    'password',
    'passwords',
    '.env.private',
    '.env.secret',
    'credentials.json',
    'token.json',
    'known_hosts',
    'authorized_keys',
    'secring.gpg',
    'trustdb.gpg',
})

SENSITIVE_FILE_PREFIXES = (
    'id_rsa',
    'id_dsa',
    'id_ecdsa',
    'id_ed25519',
)

SENSITIVE_EXTENSIONS = frozenset({
    '.pem',
    '.key',
    '.keystore',
    '.pfx',
    '.p12',
})

# 脱敏正则规则
RE_PRIVATE_KEY = re.compile(
    r'-----BEGIN [A-Z0-9_\- ]+PRIVATE KEY[A-Z0-9_\- ]*-----[\s\S]*?-----END [A-Z0-9_\- ]+PRIVATE KEY[A-Z0-9_\- ]*-----'
)
RE_PGP_KEY = re.compile(
    r'-----BEGIN PGP PRIVATE KEY BLOCK-----[\s\S]*?-----END PGP PRIVATE KEY BLOCK-----'
)
RE_ANTHROPIC_KEY = re.compile(r'\bsk-ant-[a-zA-Z0-9_\-]{20,}\b')
RE_OPENAI_KEY = re.compile(r'\bsk-(?!ant-)[a-zA-Z0-9_\-]{20,}\b')
RE_GITHUB_PAT = re.compile(r'\bghp_[a-zA-Z0-9]{36}\b')
RE_GITHUB_FINE = re.compile(r'\bgithub_pat_[a-zA-Z0-9_]{22,}\b')
RE_GOOGLE_KEY = re.compile(r'\bAIza[0-9A-Za-z\-_]{30,40}\b')
RE_SLACK_TOKEN = re.compile(r'\bxox[baprs]-[0-9a-zA-Z]{10,}\b')
RE_AWS_KEY = re.compile(r'\bAKIA[0-9A-Z]{16}\b')
RE_JWT_TOKEN = re.compile(r'\beyJ[a-zA-Z0-9_\-]{10,}\.eyJ[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}\b')

# 键值对形式的密码与凭据：key = value 或 key: value
RE_CREDENTIAL_KV = re.compile(
    r'''(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|bearer[_-]?token|private[_-]?key|password|passwd|pwd)\b(\s*[:=]\s*)(['"][^'"]{6,}['"]|[^\s,;'"`]{6,})'''
)

NON_SECRET_VALUES = frozenset({
    'none', 'null', 'true', 'false', 'undefined', 'test', 'example', 'sample', 'fake',
    'password', 'secret', 'changeme', 'placeholder', 'dummy'
})


def is_sensitive_path(path: str | Path, *, resolve_links: bool = True) -> bool:
    """检查路径是否属于受保护的敏感凭据、私钥或系统虚拟文件系统。

    包含字符串前缀判定、目录段判定、文件名判定，并在路径实际存在时
    解析物理符号链接进行二次检查。已由目录 fd 拒绝链接的调用方可仅检查字面路径。
    """
    if not path or not isinstance(path, (str, Path)):
        return False

    raw_str = str(path).strip()
    if not raw_str:
        return False

    posix = PurePosixPath(raw_str)
    posix_str = posix.as_posix()

    def _check_pure(p: PurePosixPath, p_str: str) -> bool:
        # 1. 系统级特殊路径前缀
        for prefix in SENSITIVE_PREFIXES:
            if p_str == prefix or p_str.startswith(prefix + '/'):
                return True

        # 2. 敏感目录名称片段
        parts = set(p.parts)
        if parts & SENSITIVE_DIR_NAMES:
            return True

        # gcloud 凭据目录 (.config/gcloud)
        for i in range(len(p.parts) - 1):
            if p.parts[i] == '.config' and p.parts[i + 1] == 'gcloud':
                return True

        # 3. 敏感文件名或前缀
        filename = p.name
        if filename in SENSITIVE_EXACT_FILES or filename == '.env' or filename.startswith('.env.'):
            return True

        for pfx in SENSITIVE_FILE_PREFIXES:
            if filename.startswith(pfx):
                return True

        # 敏感扩展名（针对密钥、证书文件）
        if p.suffix.lower() in SENSITIVE_EXTENSIONS:
            return True

        return False

    if _check_pure(posix, posix_str):
        return True
    if not resolve_links:
        return False

    # 4. 如果目标在文件系统上存在，解析真实路径核查符号链接目标
    try:
        real_path = Path(raw_str).resolve()
        real_posix = PurePosixPath(real_path.as_posix())
        if _check_pure(real_posix, real_posix.as_posix()):
            return True
    except (OSError, RuntimeError, ValueError):
        pass

    return False


def _redact_kv(match: re.Match) -> str:
    """脱敏键值对中的机密值，保留变量占位符与非机密常量。"""
    key, sep, val = match.group(1), match.group(2), match.group(3)
    val_clean = val.strip('\'"')
    # 忽略占位符、环境变量引用、过短或测试样板
    if val_clean.startswith(('$', '{', '<', 'process.env', 'os.environ')) or val_clean.endswith(('}', '>')):
        return match.group(0)
    if val_clean.lower() in NON_SECRET_VALUES:
        return match.group(0)
    # 替换为脱敏标签，保留原外层引号格式
    quote = val[0] if val[0] in ('\'', '"') else ''
    redacted = f'{quote}[REDACTED_SECRET]{quote}' if quote else '[REDACTED_SECRET]'
    return f'{key}{sep}{redacted}'


def sanitize_text(text: str) -> str:
    """对代码或日志正文中的敏感密钥、令牌、私钥进行全量脱敏替换。"""
    if not text or not isinstance(text, str):
        return text

    # 1. 替换私钥块
    text = RE_PRIVATE_KEY.sub('[REDACTED_PRIVATE_KEY]', text)
    text = RE_PGP_KEY.sub('[REDACTED_PRIVATE_KEY]', text)

    # 2. 替换特定格式 Token / API Key
    text = RE_ANTHROPIC_KEY.sub('sk-ant-[REDACTED_SECRET]', text)
    text = RE_OPENAI_KEY.sub('sk-[REDACTED_SECRET]', text)
    text = RE_GITHUB_PAT.sub('ghp_[REDACTED_SECRET]', text)
    text = RE_GITHUB_FINE.sub('github_pat_[REDACTED_SECRET]', text)
    text = RE_GOOGLE_KEY.sub('AIza[REDACTED_SECRET]', text)
    text = RE_SLACK_TOKEN.sub('xox-[REDACTED_SECRET]', text)
    text = RE_AWS_KEY.sub('AKIA[REDACTED_SECRET]', text)
    text = RE_JWT_TOKEN.sub('eyJ[REDACTED_JWT]', text)

    # 3. 替换通用敏感键值对
    text = RE_CREDENTIAL_KV.sub(_redact_kv, text)

    return text
