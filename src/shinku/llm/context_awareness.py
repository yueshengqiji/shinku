"""上下文容量提示与增长预测；不持有任务权限，不修改供应商输出上限。

ContextCompactor持有校准和整理状态；本模块仅作无副作用估算。实际用量只说明
上一物理请求，下一请求始终标为估算。缓存命中量不从上下文占用中扣除。
"""
import copy
import json
import math

from .context_budget import ContextBudgetPolicy, measure_payload
from .model_limits import model_limits

ADVISORY = '[Host context budget advisory; historical readings are not requirements]\n'
GUIDANCE = (
    '宿主提供输入估算与工作预算。先定位再按范围读取，已有有效引用可继续使用。'
    '阶段结束时可调用request_context_compaction整理旧背景，不必每轮整理或重读。'
    '整理后按当前目标、证据引用和未完成项继续；最终输入由宿主检查。'
)


def projected_payload(kwargs):
    """预览当前原生链；SDK仍会对最终payload作独立硬检查。"""
    messages = [{'role': 'system', 'content': '\n\n'.join(
        [kwargs.get('system_prompt', ''), *(kwargs.get('system_extra_blocks') or [])])}]
    messages += copy.deepcopy(kwargs.get('history_turns') or [])
    content = kwargs.get('user_prompt', '')
    images = kwargs.get('user_images') or []
    if images:
        content = [{'type': 'text', 'text': content}, *copy.deepcopy(images)]
    messages.append({'role': 'user', 'content': content})
    messages += copy.deepcopy(kwargs.get('native_history') or [])
    return {'messages': messages, 'tools': kwargs.get('native_tools') or []}


def capacity(payload, bundle, previous=None, *, working_policy=None):
    """保守输出/增长预留只参与调度；不生成max_tokens/max_completion_tokens参数。"""
    previous = previous or {}
    limits = model_limits(bundle);window = limits['window_tokens']
    # 同一任务可在两次请求间换模型或修订窗口。旧线路的增长量、输出和分词校准不沿用。
    if (previous.get('budget_model', bundle.model) != bundle.model
            or previous.get('window_tokens', window) != window):
        previous = {}
    breakdown = measure_payload(payload, ContextBudgetPolicy())
    raw = breakdown['total']
    multiplier = previous.get('estimate_multiplier', 1.0)
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier < 1:
        multiplier = 1.0
    used = math.ceil(raw * multiplier)
    policy = ContextBudgetPolicy.from_environment()
    observed_output = previous.get('provider_output_tokens')
    observed_output = observed_output if type(observed_output) is int and observed_output >= 0 else 0
    observed_growth = previous.get('observed_growth_tokens')
    observed_growth = observed_growth if type(observed_growth) is int and observed_growth >= 0 else 0
    basis = window or (working_policy.max_input_tokens if working_policy else 0)
    output = max(basis // 50, min(policy.output_reserve_tokens, basis // 10), observed_output * 2)
    if limits['max_output_tokens']:
        output = min(output, limits['max_output_tokens'])
    margin = max(basis // 100, min(policy.safety_margin_tokens, max(1, basis // 50)))
    growth = max(basis // 100, min(basis // 10, observed_growth))
    reserve = output + margin + growth
    result = {'budget_model': bundle.model, 'window_tokens': window, 'estimated_tokens': used, 'raw_estimated_tokens': raw,
            'capacity_source': limits['source'], 'automatic_compaction': bool(window),
            'measurement': 'estimate', 'estimate_multiplier': multiplier,
            'provider_input_tokens': previous.get('provider_input_tokens'),
            'provider_output_tokens': previous.get('provider_output_tokens'),
            'output_reserve_tokens': output, 'safety_margin_tokens': margin,
            'next_growth_tokens': growth, 'remaining_tokens': max(0, window - used - reserve) if window else None,
            'projected_tokens': used + reserve, 'ratio': used/window if window else None, 'threshold': .9,
            'breakdown': breakdown,
            'status': ('compact_before_next_request' if used + reserve >= window*.9 else 'within_budget') if window else 'window_unknown'}
    if working_policy is not None:
        result.update(working_policy.assess(used=used, growth=growth, provider_window=window, output=output, margin=margin))
        if working_policy.mode == 'enforce':
            # 模型看到的预算提示与实际派发判断一致；ratio 仍然是窗口占用估算。
            result['status'] = result['working_status']
        result['automatic_compaction'] = working_policy.mode == 'enforce' or bool(window)
    return result


def advice(snapshot):
    """只输出短元数据，固定键序；旧快照不是待保留的用户硬条件。"""
    fields = ('window_tokens', 'estimated_tokens', 'remaining_tokens', 'output_reserve_tokens',
              'next_growth_tokens', 'measurement', 'status', 'working_target_tokens',
              'working_trigger_tokens', 'working_remaining_tokens', 'working_status')
    return ADVISORY + json.dumps({k: snapshot.get(k) for k in fields}, ensure_ascii=False)
