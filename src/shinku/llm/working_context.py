"""Angelos的工作输入预算；与供应商容量分开，不持有权限或模型调用状态。

ContextCompactor拥有整理、原件和失败记录；本模块只给其计算触发线与目标。
未知模型容量仍记为0，工作上限不能冒充供应商已核实的最大窗口。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkingContextPolicy:
    target_tokens: int = 48_000
    trigger_tokens: int = 64_000
    max_input_tokens: int = 96_000
    summary_tokens: int = 3_000
    mode: str = 'enforce'

    def __post_init__(self):
        values = (self.target_tokens, self.trigger_tokens, self.max_input_tokens, self.summary_tokens)
        if (any(type(v) is not int or v < 1 for v in values)
                or not self.target_tokens < self.trigger_tokens <= self.max_input_tokens <= 2_000_000
                or self.summary_tokens >= self.target_tokens or self.mode not in {'observe', 'enforce'}):
            raise ValueError('invalid_working_context_policy')

    @staticmethod
    def repeat_history_minimum(effective_trigger):
        # 普通续跑默认累计 8k 再换摘要；较小工作预算按触发线同比缩放。
        return min(8_000, max(512, effective_trigger // 8))

    @staticmethod
    def can_wait_for_growth(status):
        """当前输入尚未触线。按同样增幅再增长一次，仍应低于本线路的可用上限。"""
        predicted = status['working_predicted_tokens']
        return (status['estimated_tokens'] < status['working_trigger_tokens'] <= predicted
                and predicted + status['next_growth_tokens'] < status['working_input_limit'])

    def assess(self, *, used, growth, provider_window, output, margin):
        # 上限是完整输入（含工具定义/图片估算）；输出和安全余量只从真实窗口中预留。
        if provider_window:
            ceiling = max(0, provider_window - output - margin)
            # 向上取整触发点，达到可用输入的九成才整理；七成目标留出后续完整调用组的空间。
            trigger = (ceiling * 9 + 9) // 10
            target = ceiling * 7 // 10
        else:
            ceiling, trigger, target = self.max_input_tokens, self.trigger_tokens, self.target_tokens
        predicted = used + growth
        state = 'over_budget' if used > ceiling else 'compact_before_next_request' if predicted >= trigger else 'within_budget'
        return {'working_target_tokens': target, 'working_trigger_tokens': trigger,
                'working_input_limit': ceiling, 'working_remaining_tokens': max(0, ceiling - predicted),
                'working_predicted_tokens': predicted, 'working_status': state, 'working_mode': self.mode,
                'working_budget_source': 'model_window' if provider_window else 'unknown_window_fallback'}
