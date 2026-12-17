"""启动页的用户配色。配置只接受十六进制 RGB，终端控制序列由客户端生成。"""
import json
import os
import re
from pathlib import Path

DEFAULTS = {
    'accent': '#82ADFF', 'attention': '#F4C34F', 'error': '#F08080', 'muted': '#929EAF',
    'wing_shadow': '#152955', 'wing_blue': '#25469A', 'wing_gold': '#F4C34F',
    'wordmark': '#E3EBF6',
}


def theme_path():
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'angelos' / 'theme.json'


def load_theme():
    palette = DEFAULTS.copy()
    try:
        values = json.loads(theme_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return palette
    if isinstance(values, dict):
        for key in palette:
            value = values.get(key)
            if isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value):
                palette[key] = value
    return palette


def rgb(value):
    return ';'.join(str(int(value[i:i + 2], 16)) for i in (1, 3, 5))
