"""真红多端表情映射与连续情绪状态机（三层解耦架构）。

职责与上下游：
- 职责：提供与渲染端解耦的三层表情映射能力：
  1. 信号归一化层（Signal Normalization）：融合确定性宿主事件、模型流式/JSON 透传的
     `emotion` 字段、可插拔语义分类器以及轻量文本关键词兜底，统一转为 `EmotionSignal`；
  2. 宿主连续状态机（`CharacterExpressionStateMachine`）：按会话持有连续二维情绪底色
     （`valence` 效价 + `arousal` 唤醒度）、指数时间衰减、迟滞与最小保持时间防抖、
     角色性格调制及带 TTL 的瞬时演出槽；
  3. 统一表现协议与端侧降级映射（`ExpressionPresentation` / `resolve_terminal_expression`）：
     向 `/api/pet/chat`、`/api/pet/turn` 输出规范表现指令，并由各端按自身素材能力降级。
- 上游：`src/shinku/api/pet.py` 在桌面宠与终端聊天响应阶段调用；模型语义情绪由
  `src/shinku/qq/chat_decision.py` -> `turn_routing.py` -> `reply_delivery.py` ->
  `local_delivery.py` 透传到 `QQAgentReply.emotion`。
- 下游：Live2D 桌宠消费 `presentation` 与兼容顶层字段；`src/shinku/terminal_chat.py`
  通过 `resolve_terminal_expression` 与 `TERMINAL_EXPRESSION_LABELS` 映射到顶栏文字与像素立绘。

状态归属与并发边界：
- `CharacterExpressionStateMachine` 独占各会话的易失内存情绪状态，不写数据库、不持久化
  对话正文，也不影响记忆写入或宿主任务完成判定。
- 内部使用 `threading.Lock` 保护跨请求并发读写，并对会话数做上限淘汰，防止长期运行内存增长。
- 时间来源默认使用 `time.monotonic`，允许测试注入可控假时钟以精确验证衰减、保持与过期。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Protocol


# 统一规范表情白名单：所有上游模型标签、宿主事件和文本兜底都必须收敛到此集合。
CANONICAL_EXPRESSIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "smile",
    "shy",
    "thinking",
    "sleepy",
    "annoyed",
    "helpless",
    "sad",
    "surprised",
    "angry",
    "blank",
)

# 各表情对应的连续情绪目标点与默认表现属性：(valence, arousal, mood, default_motion)
_EXPRESSION_PROFILES: dict[str, tuple[float, float, str, str]] = {
    "neutral": (0.05, 0.25, "calm", "Talk"),
    "happy": (0.80, 0.72, "joyful", "Joy"),
    "smile": (0.48, 0.42, "warm", "Smile"),
    "shy": (0.36, 0.68, "flustered", "Pout"),
    "thinking": (0.00, 0.45, "focused", "Thinking"),
    "sleepy": (-0.15, 0.08, "drowsy", "Tired"),
    "annoyed": (-0.55, 0.62, "displeased", "Displeased"),
    "helpless": (-0.28, 0.30, "resigned", "Shrug"),
    "sad": (-0.68, 0.25, "melancholy", "Sad"),
    "surprised": (0.15, 0.88, "startled", "Surprised"),
    "angry": (-0.85, 0.85, "angry", "Angry"),
    "blank": (-0.08, 0.12, "flat", "Idle"),
}

# 模型常见近义词/中英文漂移标签归一化表，防止枚举外自由词直接穿透到前端。
_EMOTION_ALIASES: dict[str, str] = {
    "neutral": "neutral",
    "normal": "neutral",
    "calm": "neutral",
    "default": "neutral",
    "none": "neutral",
    "平静": "neutral",
    "自然": "neutral",
    "日常": "neutral",
    "happy": "happy",
    "joy": "happy",
    "joyful": "happy",
    "cheerful": "happy",
    "excited": "happy",
    "delighted": "happy",
    "glad": "happy",
    "开心": "happy",
    "高兴": "happy",
    "愉快": "happy",
    "喜悦": "happy",
    "smile": "smile",
    "warm": "smile",
    "gentle": "smile",
    "amused": "smile",
    "pleased": "smile",
    "soft": "smile",
    "微笑": "smile",
    "温和": "smile",
    "笑意": "smile",
    "宠溺": "smile",
    "shy": "shy",
    "blush": "shy",
    "embarrassed": "shy",
    "flustered": "shy",
    "tsundere": "shy",
    "pout": "shy",
    "害羞": "shy",
    "别扭": "shy",
    "傲娇": "shy",
    "不好意思": "shy",
    "thinking": "thinking",
    "curious": "thinking",
    "pondering": "thinking",
    "confused": "thinking",
    "wondering": "thinking",
    "serious": "thinking",
    "focused": "thinking",
    "思考": "thinking",
    "疑惑": "thinking",
    "困惑": "thinking",
    "认真": "thinking",
    "sleepy": "sleepy",
    "tired": "sleepy",
    "drowsy": "sleepy",
    "exhausted": "sleepy",
    "yawn": "sleepy",
    "困": "sleepy",
    "困倦": "sleepy",
    "疲惫": "sleepy",
    "犯困": "sleepy",
    "annoyed": "annoyed",
    "displeased": "annoyed",
    "irritated": "annoyed",
    "grumpy": "annoyed",
    "frustrated": "annoyed",
    "烦躁": "annoyed",
    "不耐烦": "annoyed",
    "无语": "annoyed",
    "嫌弃": "annoyed",
    "helpless": "helpless",
    "resigned": "helpless",
    "awkward": "helpless",
    "sigh": "helpless",
    "speechless": "helpless",
    "无奈": "helpless",
    "叹气": "helpless",
    "没辙": "helpless",
    "sad": "sad",
    "down": "sad",
    "melancholy": "sad",
    "lonely": "sad",
    "sorry": "sad",
    "worried": "sad",
    "低落": "sad",
    "难过": "sad",
    "失落": "sad",
    "伤心": "sad",
    "surprised": "surprised",
    "shocked": "surprised",
    "startled": "surprised",
    "amazed": "surprised",
    "惊讶": "surprised",
    "吃惊": "surprised",
    "震惊": "surprised",
    "angry": "angry",
    "mad": "angry",
    "furious": "angry",
    "upset": "angry",
    "生气": "angry",
    "愤怒": "angry",
    "气恼": "angry",
    "blank": "blank",
    "bored": "blank",
    "flat": "blank",
    "indifferent": "blank",
    "发呆": "blank",
    "面无表情": "blank",
    "放空": "blank",
}

# 端侧能力降级表（终端客户端顶栏文案）。neutral 不额外占顶栏，保持界面简洁。
TERMINAL_EXPRESSION_LABELS: dict[str, str] = {
    "happy": "带着笑意",
    "smile": "带着笑意",
    "shy": "有些害羞",
    "sad": "有点低落",
    "thinking": "若有所思",
    "sleepy": "有点困",
    "surprised": "有些惊讶",
    "angry": "有些生气",
    "annoyed": "有点不耐烦",
    "helpless": "有点无奈",
    "blank": "面无表情",
}

# 旧客户端用这一布尔分类选择微笑；具有完整像素帧的 CLI 直接使用规范标签。
TERMINAL_CHEERFUL_EXPRESSIONS: frozenset[str] = frozenset({"happy", "smile", "shy"})


@dataclass(frozen=True)
class EmotionSignal:
    """第 1 层输出的归一化情绪信号。只描述事件/语义倾向，不直接覆盖前端表现。"""

    source: str
    tag: str
    intensity: float = 0.65
    confidence: float = 0.75
    transient: bool = False
    ttl_ms: int = 0
    motion: str = ""


@dataclass(frozen=True)
class ExpressionPresentation:
    """第 3 层输出的统一规范表现指令，供 Live2D、终端和语音等端侧按需消费或降级。"""

    mood: str
    expression: str
    intensity: float
    motion: str
    ttl_ms: int = 0
    source: str = "state_machine"
    valence: float = 0.05
    arousal: float = 0.25

    def as_dict(self) -> dict[str, Any]:
        return {
            "mood": self.mood,
            "expression": self.expression,
            "intensity": round(self.intensity, 3),
            "motion": self.motion,
            "ttl_ms": int(self.ttl_ms),
            "source": self.source,
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
        }


class SemanticEmotionExtractor(Protocol):
    """可插拔语义情绪提取器接口（如未来的本地小分类头），替换时无需改动状态机或端侧。"""

    def __call__(self, text: str) -> EmotionSignal | str | None: ...


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_emotion_tag(raw: Any) -> str:
    """将上游模型标签或别名收敛到规范白名单；无法识别时返回空串，避免污染状态机。"""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return ""
    if cleaned in _EMOTION_ALIASES:
        return _EMOTION_ALIASES[cleaned]
    # 兼容模型输出形如 "happy/warm" 或 "shy (pout)" 的复合词，仅匹配首个明确语义词。
    for sep in ("/", "|", ",", ";", "(", "（"):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip("_ ")
            if head in _EMOTION_ALIASES:
                return _EMOTION_ALIASES[head]
    return ""


def extract_fallback_text_signal(text: str) -> EmotionSignal:
    """纯文本模式或模型未输出 emotion 时的轻量规则兜底，覆盖原有 Live2D 关键词档位。"""
    normalized = str(text or "").lower()
    if any(k in normalized for k in ("早八", "困", "睡", "累", "歇着")):
        return EmotionSignal("text_fallback", "sleepy", intensity=0.65, confidence=0.68, motion="Tired")
    if any(k in normalized for k in ("幸福", "喜欢", "真好", "温暖", "抱")):
        return EmotionSignal("text_fallback", "happy", intensity=0.72, confidence=0.70, motion="Joy")
    if any(k in normalized for k in ("笑", "哈哈", "噗", "有趣")):
        return EmotionSignal("text_fallback", "smile", intensity=0.62, confidence=0.66, motion="Smile")
    if any(k in normalized for k in ("生气", "气死", "讨厌死了", "过分")):
        return EmotionSignal("text_fallback", "angry", intensity=0.75, confidence=0.70, motion="Angry")
    if any(k in normalized for k in ("做梦", "恶心", "离我远点", "闭嘴", "少贫嘴")):
        return EmotionSignal("text_fallback", "annoyed", intensity=0.70, confidence=0.72, motion="Displeased")
    if any(k in normalized for k in ("笨蛋", "别扭", "想得美", "不行就是不行", "才没有", "哼")):
        return EmotionSignal("text_fallback", "shy", intensity=0.68, confidence=0.70, motion="Pout")
    if any(k in normalized for k in ("难过", "失落", "低落", "抱歉", "对不起")):
        return EmotionSignal("text_fallback", "sad", intensity=0.64, confidence=0.66, motion="Sad")
    if any(k in normalized for k in ("居然", "竟然", "真的吗", "惊讶", "吓一跳")):
        return EmotionSignal("text_fallback", "surprised", intensity=0.70, confidence=0.66, motion="Surprised")
    if any(k in normalized for k in ("没办法", "耸肩", "摊手", "老实待着")):
        return EmotionSignal("text_fallback", "helpless", intensity=0.62, confidence=0.68, motion="Shrug")
    if any(k in normalized for k in ("？", "吗", "为什么", "怎么", "思考", "看看")):
        return EmotionSignal("text_fallback", "thinking", intensity=0.55, confidence=0.60, motion="Thinking")
    if any(k in normalized for k in ("无聊", "装傻", "糊弄")):
        return EmotionSignal("text_fallback", "blank", intensity=0.55, confidence=0.62, motion="Idle")
    return EmotionSignal("text_fallback", "neutral", intensity=0.35, confidence=0.50, motion="Talk")


def resolve_legacy_live2d_state(text: str) -> dict[str, str]:
    """保留给旧调用方/测试的无状态关键词推断兼容接口。"""
    signal = extract_fallback_text_signal(text)
    _, _, _, default_motion = _EXPRESSION_PROFILES[signal.tag]
    return {"expression": signal.tag, "motion": signal.motion or default_motion}


def normalize_turn_signal(
    *,
    text: str,
    model_emotion: str = "",
    agent_status: str = "completed",
    reason: str = "",
    semantic_extractor: SemanticEmotionExtractor | None = None,
) -> EmotionSignal:
    """第 1 层总入口：按“确定性宿主事件 > 模型语义标签 > 可插拔提取器 > 文本兜底”归一化信号。"""
    status = str(agent_status or "").strip().lower()
    # 通道 A：确定性宿主事件优先级最高，防止后端出错或阻塞时表情仍误显开心。
    if status in {"failed", "blocked", "canceled", "rejected"}:
        return EmotionSignal(
            source="host_event",
            tag="helpless",
            intensity=0.72,
            confidence=0.95,
            transient=False,
            motion="Shrug",
        )
    if status in {"waiting_user", "waiting_background", "queued"}:
        return EmotionSignal(
            source="host_event",
            tag="thinking",
            intensity=0.65,
            confidence=0.95,
            transient=True,
            ttl_ms=3500,
            motion="Thinking",
        )

    # 通道 B1：复用模型 JSON/流式阶段透传的 emotion，并收敛到规范白名单。
    normalized_model = normalize_emotion_tag(model_emotion)
    if normalized_model:
        _, _, _, default_motion = _EXPRESSION_PROFILES[normalized_model]
        return EmotionSignal(
            source="model_emotion",
            tag=normalized_model,
            intensity=0.75 if normalized_model != "neutral" else 0.40,
            confidence=0.88,
            transient=False,
            motion=default_motion,
        )

    # 通道 B2：预留的可插拔语义分类器槽（例如后续接入本地小分类模型）。
    if semantic_extractor is not None:
        extracted = semantic_extractor(text)
        if isinstance(extracted, EmotionSignal):
            valid_tag = normalize_emotion_tag(extracted.tag)
            if valid_tag:
                _, _, _, default_motion = _EXPRESSION_PROFILES[valid_tag]
                return EmotionSignal(
                    source=extracted.source or "text_extractor",
                    tag=valid_tag,
                    intensity=_clamp(float(extracted.intensity), 0.0, 1.0),
                    confidence=_clamp(float(extracted.confidence), 0.0, 1.0),
                    transient=bool(extracted.transient),
                    ttl_ms=max(0, int(extracted.ttl_ms)),
                    motion=extracted.motion or default_motion,
                )
        elif isinstance(extracted, str):
            valid_tag = normalize_emotion_tag(extracted)
            if valid_tag:
                _, _, _, default_motion = _EXPRESSION_PROFILES[valid_tag]
                return EmotionSignal(
                    source="text_extractor",
                    tag=valid_tag,
                    intensity=0.70 if valid_tag != "neutral" else 0.40,
                    confidence=0.82,
                    transient=False,
                    motion=default_motion,
                )

    # 通道 B3：纯文本模式或模型缺省时的轻量关键词兜底。
    return extract_fallback_text_signal(text)


@dataclass
class _ConversationMoodState:
    """单个会话在宿主内持有的连续情绪状态。"""

    valence: float
    arousal: float
    current_expression: str
    expression_since: float
    last_updated: float
    consecutive_positive: int = 0
    transient_expression: str = ""
    transient_motion: str = ""
    transient_intensity: float = 0.0
    transient_expires_at: float = 0.0
    transient_source: str = ""


class CharacterExpressionStateMachine:
    """第 2 层：宿主按会话持有的连续情绪状态机。

    关键设计原因：
    1. 连续底色 + 指数时间衰减：避免上一轮强烈情绪在长时间静默后永久卡死，
       也让短时间内的连续对话保有情绪惯性，不会每轮硬跳回 neutral；
    2. 迟滞与最小保持时间：防止相邻两轮轻微波动造成前端“表情抽风”，
       同时允许明确的强反转信号（如宿主故障、明显效价翻转或高置信度模型情绪）及时响应；
    3. 瞬时演出槽与长期底色分离：思考、错误提示、互动反馈等短时动作不污染长期心情，
       过期后自动露出当前底色表情。
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        baseline_valence: float = 0.05,
        baseline_arousal: float = 0.25,
        decay_half_life_seconds: float = 90.0,
        min_dwell_seconds: float = 2.5,
        hysteresis_margin: float = 0.14,
        semantic_extractor: SemanticEmotionExtractor | None = None,
        max_conversations: int = 256,
    ) -> None:
        self._clock = clock or time.monotonic
        self._baseline_valence = _clamp(baseline_valence, -1.0, 1.0)
        self._baseline_arousal = _clamp(baseline_arousal, 0.0, 1.0)
        self._decay_half_life = max(1.0, float(decay_half_life_seconds))
        self._min_dwell_seconds = max(0.0, float(min_dwell_seconds))
        self._hysteresis_margin = max(0.0, float(hysteresis_margin))
        self._semantic_extractor = semantic_extractor
        self._max_conversations = max(1, int(max_conversations))
        self._states: OrderedDict[str, _ConversationMoodState] = OrderedDict()
        self._lock = threading.Lock()

    def _now(self, explicit_now: float | None) -> float:
        return float(self._clock() if explicit_now is None else explicit_now)

    def _get_or_create(self, conversation_id: str, now: float) -> _ConversationMoodState:
        key = str(conversation_id or "default").strip() or "default"
        state = self._states.get(key)
        if state is not None:
            self._states.move_to_end(key)
            return state
        state = _ConversationMoodState(
            valence=self._baseline_valence,
            arousal=self._baseline_arousal,
            current_expression="neutral",
            expression_since=now - self._min_dwell_seconds,
            last_updated=now,
        )
        self._states[key] = state
        while len(self._states) > self._max_conversations:
            self._states.popitem(last=False)
        return state

    def _apply_decay(self, state: _ConversationMoodState, now: float) -> None:
        dt = max(0.0, now - state.last_updated)
        if dt > 0.0:
            factor = math.pow(0.5, dt / self._decay_half_life)
            state.valence = self._baseline_valence + (state.valence - self._baseline_valence) * factor
            state.arousal = self._baseline_arousal + (state.arousal - self._baseline_arousal) * factor
            # 长时间无交互后重置连续正向计数，并在情绪回到基线附近时自动回落到 neutral。
            if dt >= self._decay_half_life:
                state.consecutive_positive = 0
            if (
                state.current_expression != "neutral"
                and abs(state.valence - self._baseline_valence) < 0.14
                and abs(state.arousal - self._baseline_arousal) < 0.14
            ):
                state.current_expression = "neutral"
                state.expression_since = now
            state.last_updated = now
        if state.transient_expression and now >= state.transient_expires_at:
            state.transient_expression = ""
            state.transient_motion = ""
            state.transient_intensity = 0.0
            state.transient_expires_at = 0.0
            state.transient_source = ""

    def _distance(self, valence: float, arousal: float, tag: str) -> float:
        target_v, target_a, _, _ = _EXPRESSION_PROFILES[tag]
        return math.hypot(valence - target_v, arousal - target_a)

    def _apply_character_temperament(
        self, state: _ConversationMoodState, signal: EmotionSignal, prev_valence: float
    ) -> str:
        """真红性格调制：初见暖意先落 smile/shy，连续正向互动后自然升格为 happy。"""
        tag = signal.tag
        if tag in {"happy", "smile", "shy"}:
            state.consecutive_positive += 1
        elif tag != "neutral":
            state.consecutive_positive = 0

        if tag == "happy" and prev_valence < 0.35 and state.consecutive_positive < 2 and signal.intensity < 0.90:
            return "smile"
        return tag

    def _select_base_expression(
        self,
        state: _ConversationMoodState,
        signal: EmotionSignal,
        proposed_tag: str,
        prev_valence: float,
        now: float,
    ) -> str:
        current = state.current_expression
        if proposed_tag == current:
            return current

        elapsed_since_switch = max(0.0, now - state.expression_since)
        target_v, _, _, _ = _EXPRESSION_PROFILES[proposed_tag]
        strong_reversal = (
            signal.source == "host_event"
            or (prev_valence * target_v < -0.04 and abs(target_v - prev_valence) >= 0.65)
            or (signal.confidence >= 0.85 and signal.intensity >= 0.72 and proposed_tag != "neutral")
        )

        # 1. 最小保持时间闸门：短时间内阻止非强反转的微弱跳变。
        if elapsed_since_switch < self._min_dwell_seconds and not strong_reversal:
            return current

        # 2. 退回 neutral 的迟滞门槛：必须等连续底色确实接近基线才退出情绪，防止一句话瞬间清零。
        if proposed_tag == "neutral":
            if (
                abs(state.valence - self._baseline_valence) < 0.22
                and abs(state.arousal - self._baseline_arousal) < 0.22
            ):
                state.current_expression = "neutral"
                state.expression_since = now
                return "neutral"
            return current

        # 3. 离散非中性目标切换：高置信度信号或坐标明显更贴近目标时切换，低置信度噪声受迟滞拦截。
        if current == "neutral":
            if signal.confidence >= 0.60:
                state.current_expression = proposed_tag
                state.expression_since = now
                return proposed_tag
            return current

        dist_current = self._distance(state.valence, state.arousal, current)
        dist_proposed = self._distance(state.valence, state.arousal, proposed_tag)
        if strong_reversal or (dist_proposed + self._hysteresis_margin < dist_current):
            state.current_expression = proposed_tag
            state.expression_since = now
            return proposed_tag
        return current

    def _build_presentation(
        self,
        state: _ConversationMoodState,
        now: float,
        *,
        source: str,
        motion_override: str = "",
        intensity_override: float | None = None,
    ) -> ExpressionPresentation:
        if state.transient_expression and now < state.transient_expires_at:
            _, _, mood, default_motion = _EXPRESSION_PROFILES[state.transient_expression]
            remaining_ms = max(0, int(round((state.transient_expires_at - now) * 1000)))
            return ExpressionPresentation(
                mood=mood,
                expression=state.transient_expression,
                intensity=_clamp(state.transient_intensity, 0.0, 1.0),
                motion=state.transient_motion or default_motion,
                ttl_ms=remaining_ms,
                source=state.transient_source or "host_event",
                valence=state.valence,
                arousal=state.arousal,
            )

        expr = state.current_expression
        _, _, mood, default_motion = _EXPRESSION_PROFILES[expr]
        derived_intensity = _clamp(
            math.hypot(state.valence - self._baseline_valence, state.arousal - self._baseline_arousal),
            0.15 if expr == "neutral" else 0.35,
            1.0,
        )
        return ExpressionPresentation(
            mood=mood,
            expression=expr,
            intensity=derived_intensity if intensity_override is None else _clamp(intensity_override, 0.0, 1.0),
            motion=motion_override or default_motion,
            ttl_ms=0,
            source=source,
            valence=state.valence,
            arousal=state.arousal,
        )

    def apply_signal(
        self,
        conversation_id: str,
        signal: EmotionSignal,
        *,
        now: float | None = None,
    ) -> ExpressionPresentation:
        """向指定会话投递一条归一化信号并返回当前最新表现指令。"""
        ts = self._now(now)
        valid_tag = normalize_emotion_tag(signal.tag) or "neutral"
        normalized_signal = EmotionSignal(
            source=signal.source or "unknown",
            tag=valid_tag,
            intensity=_clamp(float(signal.intensity), 0.0, 1.0),
            confidence=_clamp(float(signal.confidence), 0.0, 1.0),
            transient=bool(signal.transient),
            ttl_ms=max(0, int(signal.ttl_ms)),
            motion=signal.motion,
        )
        with self._lock:
            state = self._get_or_create(conversation_id, ts)
            self._apply_decay(state, ts)

            # 瞬时演出槽：不污染长期效价/唤醒度，到期自动回落到底色表情。
            if normalized_signal.transient and normalized_signal.ttl_ms > 0:
                _, _, _, default_motion = _EXPRESSION_PROFILES[normalized_signal.tag]
                state.transient_expression = normalized_signal.tag
                state.transient_motion = normalized_signal.motion or default_motion
                state.transient_intensity = normalized_signal.intensity
                state.transient_expires_at = ts + (normalized_signal.ttl_ms / 1000.0)
                state.transient_source = normalized_signal.source
                return self._build_presentation(state, ts, source=normalized_signal.source)

            # 新的正式回复到来时，清除之前残留的“思考中”等瞬时覆盖，直接呈现新状态。
            state.transient_expression = ""
            state.transient_motion = ""
            state.transient_intensity = 0.0
            state.transient_expires_at = 0.0
            state.transient_source = ""

            prev_valence = state.valence
            proposed_tag = self._apply_character_temperament(state, normalized_signal, prev_valence)
            target_v, target_a, _, default_motion = _EXPRESSION_PROFILES[proposed_tag]

            # 按信号强度与置信度融合连续底色，保留跨轮情绪惯性。
            if proposed_tag == "neutral":
                blend = 0.22 * normalized_signal.confidence
            else:
                blend = _clamp(0.35 + 0.45 * normalized_signal.confidence * normalized_signal.intensity, 0.25, 0.85)
            state.valence = _clamp(state.valence + (target_v - state.valence) * blend, -1.0, 1.0)
            state.arousal = _clamp(state.arousal + (target_a - state.arousal) * blend, 0.0, 1.0)

            chosen = self._select_base_expression(state, normalized_signal, proposed_tag, prev_valence, ts)
            motion_override = normalized_signal.motion if chosen == normalized_signal.tag else ""
            if chosen == proposed_tag and not motion_override:
                motion_override = default_motion
            return self._build_presentation(state, ts, source=normalized_signal.source, motion_override=motion_override)

    def record_turn(
        self,
        conversation_id: str,
        *,
        text: str,
        model_emotion: str = "",
        agent_status: str = "completed",
        reason: str = "",
        now: float | None = None,
    ) -> ExpressionPresentation:
        """面向路由层的便捷入口：归一化本轮信号并推进状态机。"""
        signal = normalize_turn_signal(
            text=text,
            model_emotion=model_emotion,
            agent_status=agent_status,
            reason=reason,
            semantic_extractor=self._semantic_extractor,
        )
        return self.apply_signal(conversation_id, signal, now=now)

    def record_host_event(
        self,
        conversation_id: str,
        event_kind: str,
        *,
        now: float | None = None,
    ) -> ExpressionPresentation:
        """记录确定性宿主事件（如思考中、桥接错误、收到回复闪光）。"""
        kind = str(event_kind or "").strip().lower()
        if kind == "thinking":
            signal = EmotionSignal("host_event", "thinking", intensity=0.65, confidence=1.0, transient=True, ttl_ms=4000, motion="Thinking")
        elif kind == "bridge_error":
            signal = EmotionSignal("host_event", "thinking", intensity=0.70, confidence=1.0, transient=True, ttl_ms=3500, motion="Thinking")
        elif kind == "poke":
            signal = EmotionSignal("host_event", "surprised", intensity=0.60, confidence=0.90, transient=True, ttl_ms=2200, motion="Surprised")
        else:
            signal = EmotionSignal("host_event", "neutral", intensity=0.35, confidence=0.70, transient=False, motion="Talk")
        return self.apply_signal(conversation_id, signal, now=now)

    def snapshot(
        self,
        conversation_id: str,
        *,
        now: float | None = None,
    ) -> ExpressionPresentation:
        """读取指定会话在当前时刻（应用时间衰减与瞬时槽过期后）的表现快照。"""
        ts = self._now(now)
        with self._lock:
            state = self._get_or_create(conversation_id, ts)
            self._apply_decay(state, ts)
            return self._build_presentation(state, ts, source="state_snapshot")


def resolve_terminal_expression(payload: Mapping[str, Any] | str) -> tuple[str, str, bool]:
    """第 3 层端侧降级映射（终端客户端）：优先读 `presentation`，兼容旧顶层 `expression`。

    返回 `(canonical_expression, header_label, cheerful_portrait)`：
    - `canonical_expression`: 规范白名单标签（未知时为空串）
    - `header_label`: 顶栏中文情绪提示（`neutral` 或未知为空串）
    - `cheerful_portrait`: 供旧版终端降级到 `smile` 的兼容提示
    """
    raw_expr: Any = ""
    if isinstance(payload, Mapping):
        presentation = payload.get("presentation")
        if isinstance(presentation, Mapping) and isinstance(presentation.get("expression"), str):
            raw_expr = presentation.get("expression")
        elif isinstance(payload.get("expression"), str):
            raw_expr = payload.get("expression")
    elif isinstance(payload, str):
        raw_expr = payload

    canonical = normalize_emotion_tag(raw_expr)
    if not canonical:
        return "", "", False
    label = TERMINAL_EXPRESSION_LABELS.get(canonical, "")
    return canonical, label, canonical in TERMINAL_CHEERFUL_EXPRESSIONS
