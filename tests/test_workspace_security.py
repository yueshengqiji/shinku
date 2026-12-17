"""验证工作区安全与脱敏防护。"""
import pytest
from pathlib import Path

from shinku.tools.workspace_security import is_sensitive_path, sanitize_text


def test_sensitive_path_detection(tmp_path):
    # 系统虚拟文件系统
    assert is_sensitive_path('/proc/cpuinfo')
    assert is_sensitive_path('/sys/class/net')
    assert is_sensitive_path('/dev/sda')
    assert is_sensitive_path('/etc/shadow')
    assert is_sensitive_path('/etc/sudoers')

    # 凭据目录与文件
    assert is_sensitive_path('/home/user/.ssh/id_rsa')
    assert is_sensitive_path('/home/user/.ssh/authorized_keys')
    assert is_sensitive_path('/home/user/.gnupg/secring.gpg')
    assert is_sensitive_path('/home/user/.aws/credentials')
    assert is_sensitive_path('/home/user/.config/gcloud/credentials.db')
    assert is_sensitive_path('/app/.env.private')
    assert is_sensitive_path('/app/server.key')
    assert is_sensitive_path('/app/cert.pem')

    # 普通工程文件不应被误判
    assert not is_sensitive_path('/home/user/project/src/main.py')
    assert not is_sensitive_path('/home/user/project/README.md')
    assert not is_sensitive_path('/home/user/project/config.json')


def test_symlink_escape_detection(tmp_path):
    safe_dir = tmp_path / 'safe'
    safe_dir.mkdir()
    secret_dir = tmp_path / '.ssh'
    secret_dir.mkdir()
    secret_file = secret_dir / 'id_rsa'
    secret_file.write_text('SECRET')

    # 创建指向敏感文件的符号链接
    link_file = safe_dir / 'my_link.txt'
    link_file.symlink_to(secret_file)

    assert is_sensitive_path(link_file)


def test_sanitize_text_private_keys():
    pem = """-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Y3J
-----END RSA PRIVATE KEY-----"""
    sanitized = sanitize_text(pem)
    assert '[REDACTED_PRIVATE_KEY]' in sanitized
    assert 'MIIEowIBAAKCAQEA0Y3J' not in sanitized


def test_sanitize_text_api_tokens():
    text = (
        'openai_val = "sk-1234567890abcdef1234567890abcdef"\n'
        'anthropic = "sk-ant-api03-1234567890abcdef1234567890"\n'
        'gh = "ghp_123456789012345678901234567890123456"\n'
        'google = "AIzaSyD-1234567890abcdef1234567890123"\n'
        'aws = "AKIAIOSFODNN7EXAMPLE"\n'
    )
    res = sanitize_text(text)
    assert 'sk-[REDACTED_SECRET]' in res
    assert 'sk-ant-[REDACTED_SECRET]' in res
    assert 'ghp_[REDACTED_SECRET]' in res
    assert 'AIza[REDACTED_SECRET]' in res
    assert 'AKIA[REDACTED_SECRET]' in res
    assert '1234567890abcdef' not in res


def test_sanitize_text_credential_kv():
    text = (
        'password: "mySuperSecretPassword123!"\n'
        'api_key = super_secret_token_value_999\n'
        'dummy_var = "placeholder"\n'
        'env_var = os.environ["MY_PASSWORD"]\n'
    )
    res = sanitize_text(text)
    assert '[REDACTED_SECRET]' in res
    assert 'mySuperSecretPassword123!' not in res
    assert 'super_secret_token_value_999' not in res
    # 占位符与环境变量引用不应被破坏
    assert 'dummy_var = "placeholder"' in res
    assert 'os.environ["MY_PASSWORD"]' in res
