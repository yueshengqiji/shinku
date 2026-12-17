"""通过现有宿主 API 列目录和显式选模型；不发生成请求、不探测账号、不改配置文件。"""
from datetime import datetime, timezone

from .client import CLIError, component
from .display import emit, notice


def _catalog(session, cid):
    data = session.client.get('/models', **({'conversationId': cid} if cid else {})).get('models')
    if not isinstance(data, dict) or data.get('available') is not True:
        raise CLIError('model_controls_unavailable')
    rows = []
    for provider in data.get('providers', []):
        if not isinstance(provider, dict) or provider.get('configured') is not True:
            continue
        pid = provider.get('id')
        if not isinstance(pid, str):
            continue
        for model in provider.get('models', []):
            mid = model.get('id') if isinstance(model, dict) else None
            if isinstance(mid, str) and mid:
                rows.append({'providerId': pid, 'modelId': mid, 'effort': 'auto'})
    return data, rows


def _badges(data):
    """目录徽标只用于显示和关键词匹配，选择请求仍只发送真实模型 ID。"""
    badges = {}
    for provider in data.get('providers', []):
        if not isinstance(provider, dict):
            continue
        pid = provider.get('id')
        for model in provider.get('models', []):
            if not isinstance(model, dict):
                continue
            mid, badge = model.get('id'), model.get('badge')
            text = badge.get('text') if isinstance(badge, dict) else None
            if isinstance(pid, str) and isinstance(mid, str) and isinstance(text, str) and text:
                badges[(pid, mid)] = text
    return badges


def model_command(session, cid, command, argument):
    """序号只解析上一份可见列表；切换后仍由宿主检查忙碌、能力和当前授权。"""
    target = argument.strip()
    refresh_provider = None
    if command == '/models' and target.startswith('--refresh'):
        parts = target.split()
        if len(parts) != 2 or parts[0] != '--refresh':
            raise CLIError('refresh_provider_required', '用法：/models --refresh providerID', exit_code=2)
        refresh_provider = parts[1]
        # 刷新可能使目录重排；无论成功、失败还是响应未知，都不能沿用旧编号。
        session._visible_models = {}
    data, rows = _catalog(session, cid)
    selected = data.get('selected') or {}
    if command == '/models':
        failed = None
        if refresh_provider is not None:
            providers = {p.get('id') for p in data.get('providers', [])
                         if isinstance(p, dict) and p.get('configured') is True}
            if refresh_provider not in providers:
                raise CLIError('provider_not_configured', '请填写目录中已配置的准确 provider ID。', exit_code=2)
            try:
                session.client.post('/models/refresh', {'providerId': refresh_provider})
                # 刷新是全局目录操作；重新读取当前会话选择，不能把全局默认值显示成会话选择。
                refreshed, refreshed_rows = _catalog(session, cid)
                if not any(p.get('id') == refresh_provider and p.get('discovered') is True
                           for p in refreshed.get('providers', []) if isinstance(p, dict)):
                    raise CLIError('model_refresh_unconfirmed')
                data, rows = refreshed, refreshed_rows
                selected = data.get('selected') or {}
            except CLIError as exc:
                failed = exc
                notice('刷新未确认；下方保留刷新前目录，已标为陈旧，旧编号失效。错误：' + exc.code)
            else:
                when = datetime.now(timezone.utc).isoformat(timespec='seconds')
                notice('目录刷新成功：' + refresh_provider + ' · 本客户端确认时间 ' + when)
            target = refresh_provider
        if target.startswith('--'):
            raise CLIError('unsupported_model_filter',
                '宿主目录不提供账号实测验证状态；请用 /models 或 /models 关键词。', exit_code=2)
        badges = _badges(data)
        def match_key(row):
            key = row['providerId']+'/'+row['modelId']
            badge = badges.get((row['providerId'], row['modelId']))
            return (key + ((' '+badge) if badge else '')).casefold()
        visible = [r for r in rows if target.casefold() in match_key(r)]
        session._visible_models = {'conversation_id': cid, 'rows': visible} if failed is None else {}
        notice('模型目录（配置或网关目录，不代表账号实时可用）；作用域：' + ('当前会话' if cid else '新任务默认值'))
        notice('已选择：' + str(selected.get('providerId', '未知')) + '/' + str(selected.get('modelId', '未知')))
        provider = next((p for p in data.get('providers', []) if p.get('id') == selected.get('providerId')), {})
        if (failed is None and provider.get('discovered') and selected.get('modelId')
                and not any(m['id'] == selected['modelId'] for m in provider['models'])):
            notice('当前选择已不在供应商目录中，请用 /model 选择替代模型。')
        for number, row in enumerate(visible, 1):
            badge = badges.get((row['providerId'], row['modelId']))
            label = f"{row['providerId']}/{row['modelId']}" + (f" [{badge}]" if badge else '')
            notice(f"{number}. {label}")
        if not visible:
            notice('没有匹配的模型。')
        if failed is not None:
            raise CLIError('model_refresh_failed', '刷新失败或结果未确认；未重试，未切换模型。',
                           details={'reason': failed.code}) from None
        return
    if not target:
        emit({'selected': selected, 'scope': 'conversation' if cid else 'global'})
        return
    if target.isdecimal():
        listing = getattr(session, '_visible_models', {})
        visible = listing.get('rows', []) if listing.get('conversation_id') == cid else []
        number = int(target)
        if not 1 <= number <= len(visible):
            raise CLIError('invalid_model_choice', '先用 /models 列表，再选择其中的序号。', exit_code=2)
        chosen = visible[number-1]
        matches = [row for row in rows if row == chosen]
    else:
        matches = [row for row in rows if target in {row['modelId'], row['providerId']+'/'+row['modelId']}]
    if len(matches) != 1:
        raise CLIError('ambiguous_or_missing_model', '请用 /models 查看，再填写唯一的 provider/model 或序号。', exit_code=2)
    chosen = matches[0]
    path = '/conversations/'+component(cid)+'/model' if cid else '/models/select'
    result = session.client.post(path, chosen)
    actual = (result.get('models') or {}).get('selected')
    if actual != chosen:
        raise CLIError('model_selection_unconfirmed', '宿主未回显相同选择，请用 /model 核对。')
    notice('已选择模型：' + chosen['providerId']+'/'+chosen['modelId'] +
           (' · 当前会话后续任务' if cid else ' · 新任务默认值'))
