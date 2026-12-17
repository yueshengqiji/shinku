"""将原话保存时间转换为宿主本地范围，并为明确的分时对话回顾补齐范围。"""
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
import re


_DIALOGUE_PERIOD = re.compile(
    r"(?:你(?:还)?记得[，,]?\s*)?(?:请)?(?:回顾(?:一下)?\s*)?"
    r"(?:(?:我和你|你和我|我们)\s*)?"
    r"(?P<day>今天|昨天|前天)\s*(?P<period>早上|上午|下午|晚上)\s*"
    r"(?:(?:我和你|你和我|我们)\s*)?"
    r"(?:聊|说|谈|讨论)(?:过|了)?\s*些?(?:什么|啥)(?:内容)?(?:吗|么|呢)?[？?。！!]*"
)
_DAY_OFFSETS = {"今天": 0, "昨天": 1, "前天": 2}
_PERIOD_HOURS = {"早上": (6, 12), "上午": (0, 12), "下午": (12, 18), "晚上": (18, 24)}


def recorded_time_schema():
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "start": {"type": "string", "maxLength": 16,
                      "description": "包含起点，本地 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM；无下界填空字符串。"},
            "end": {"type": "string", "maxLength": 16,
                    "description": "不包含终点，本地 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM；无上界填空字符串。"},
        },
        "required": ["start", "end"],
        "description": "原话保存时间的筛选范围，必须显式填写。不限保存时间时start/end均为空。"
        "事件发生时间和寒暄日期留在query中，不自动限制原话保存时间。"
        "查询某段时间的聊天原话时，按宿主日期填写日期或时刻，例如下午为当天T12:00至T18:00。"
        "recent、activity及task_id精确读取时start/end均为空。",
    }


def normalize_recorded_time(value):
    if not isinstance(value, Mapping) or set(value) != {"start", "end"}:
        raise ValueError("invalid_recorded_time")
    result, local_order = {}, {}
    for name in ("start", "end"):
        text = value[name]
        if not isinstance(text, str) or len(text) not in (0, 10, 16):
            raise ValueError("invalid_recorded_time")
        if text:
            try:
                if len(text) == 10:
                    canonical = date.fromisoformat(text).isoformat()
                else:
                    canonical = datetime.fromisoformat(text).isoformat(timespec="minutes")
            except ValueError as exc:
                raise ValueError("invalid_recorded_time") from exc
            if canonical != text:
                raise ValueError("invalid_recorded_time")
            # 日期等同本地零点，避免同一时刻的两种写法绕过空范围校验。
            local_order[name] = text + "T00:00" if len(text) == 10 else text
        result[name] = text
    if len(local_order) == 2 and local_order["start"] >= local_order["end"]:
        raise ValueError("invalid_recorded_time_order")
    return result


def recorded_time_window(value):
    """两端独立按宿主时区转换，保留跨夏令时日期的实际长度。"""
    normalized = normalize_recorded_time(value)
    bounds = []
    for name in ("start", "end"):
        text = normalized[name]
        if not text:
            bounds.append(None)
            continue
        try:
            if len(text) == 10:
                local = datetime.combine(date.fromisoformat(text), time.min)
            else:
                local = datetime.fromisoformat(text)
            stamp = int(local.astimezone().timestamp())
            if len(text) == 16 and datetime.fromtimestamp(stamp) != local:
                raise ValueError("nonexistent_local_time")
            bounds.append(stamp)
        except (ValueError, OverflowError, OSError) as exc:
            raise ValueError("recorded_time_out_of_range") from exc
    if None not in bounds and bounds[0] >= bounds[1]:
        raise ValueError("invalid_recorded_time_order")
    return tuple(bounds)


def dialogue_period(user_text: str, *, now: int) -> dict[str, str] | None:
    """只处理整句明确回顾对话的请求，避免把事件日期或引述误作保存时间。"""
    match = _DIALOGUE_PERIOD.fullmatch(user_text.strip())
    if match is None:
        return None
    day = date.fromtimestamp(now) - timedelta(days=_DAY_OFFSETS[match["day"]])
    midnight = datetime.combine(day, time.min)
    start_hour, end_hour = _PERIOD_HOURS[match["period"]]
    return {"start": (midnight + timedelta(hours=start_hour)).isoformat(timespec="minutes"),
            "end": (midnight + timedelta(hours=end_hour)).isoformat(timespec="minutes")}
