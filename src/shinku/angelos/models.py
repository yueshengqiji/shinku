"""复用供应商目录，独立保存 Angelos 的模型选择；不写共用注册表或密钥。

仅由本机带令牌的工作台调用。默认实例切换仍要求全局空闲；会话选择由
SessionModels保存，使用create_runtime构建私有客户端，不修改共用环境。
工作台和AgentService锁保护派发，失败时原选择和运行实例保留。
"""
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from shinku.providers.catalog import (apply_model_service_settings, environment_settings_for_provider,
    public_model_services_snapshot, probe_model_ids)
from shinku.llm.client import build_llm_client


def _model_badge(data):
    """解析供应商元数据里的可选展示徽标；不读取其他任意字段，也不改变模型身份。"""
    metadata = data.get('client_metadata')
    harness = metadata.get('deepseek-harness') if isinstance(metadata, dict) else None
    badge = harness.get('badge') if isinstance(harness, dict) else None
    if not isinstance(badge, dict):
        return None
    text = badge.get('text')
    if not isinstance(text, str) or not 0 < len(text) <= 32 or not text.isprintable():
        return None
    result = {'text': text}
    tone = badge.get('tone')
    if isinstance(tone, str) and 0 < len(tone) <= 16 and tone.isprintable():
        result['tone'] = tone
    return result


def discover(settings):
    if settings.protocol != 'openai':
        return [{'id': name, 'effortLevels': []} for name in probe_model_ids(settings)]
    client = build_llm_client(api_key=settings.api_key, base_url=settings.base_url, protocol=settings.protocol,
        timeout=min(10, settings.timeout_seconds), max_retries=0)
    try:
        page = client.models.list()
        rows = page.data
        # 未取全的目录不能用于确认模型撤下；不在故障路径隐式翻页。
        if (len(rows) > 512 or getattr(page, 'has_more', False) is True
                or (callable(getattr(page, 'has_next_page', None)) and page.has_next_page())):
            raise ValueError('model_catalog_incomplete')
        result = []
        for row in rows:
            data = row.model_dump() if hasattr(row, 'model_dump') else dict(row)
            name = data.get('id')
            if not isinstance(name, str) or not name or len(name) > 256:
                raise ValueError('model_catalog_incomplete')
            effort = data.get('effort') or {}
            levels = effort.get('supported_levels', []) if isinstance(effort, dict) else []
            row = {'id': name, 'name': str(data.get('name') or name)[:256],
                'effortLevels': [v for v in levels if v in {'minimal','low','medium','high','xhigh','max'}]}
            badge = _model_badge(data)
            if badge is not None:
                row['badge'] = badge
            owner = data.get('owned_by')
            if isinstance(owner, str) and 0 < len(owner) <= 120 and owner.isprintable():
                row['owned_by'] = owner
            # 供应商容量只接收数值元数据，不读取任意描述或凭据；未知仍需宿主配置。
            for target, fields in {'contextWindow': ('context_length', 'context_window', 'context_window_tokens'),
                                   'maxOutputTokens': ('max_output_tokens', 'max_completion_tokens')}.items():
                value = next((data[k] for k in fields if type(data.get(k)) is int and 0 < data[k] <= 2000000), None)
                if value is not None:
                    row[target] = value
            result.append(row)
        return result
    finally:
        client.close()


class ModelControls:
    def __init__(self, controller, path, *, probe=discover, discovery_owners=None):
        self.controller, self.path, self.probe = controller, Path(path), probe
        self.cache = {}
        self._catalog_lock = threading.RLock()
        self.selection = None
        self.context_overrides = {}
        # 本机明确排除项独立于发现缓存；刷新目录不能把已确认故障项重新放回选择器。
        # 这里只维护选择资格，不删除供应商凭据或改写历史会话/在途任务。
        self.excluded_models = {}
        # 网关 owner 与本地 provider ID 的对应关系必须由宿主显式声明，不从模型名猜归属。
        if discovery_owners is None:
            discovery_owners = json.loads(os.environ.get('SHINKU_ANGELOS_DISCOVERY_OWNERS_JSON', '{}'))
        if (not isinstance(discovery_owners, dict) or any(
                not isinstance(pid, str) or not isinstance(owners, list) or not owners
                or any(not isinstance(owner, str) or not 0 < len(owner) <= 120 or not owner.isprintable()
                       for owner in owners) for pid, owners in discovery_owners.items())):
            raise ValueError('invalid_discovery_owners')
        self.discovery_owners = deepcopy(discovery_owners)

    def _scoped_models(self, provider, rows):
        """同一过滤用于刷新、显示、容量和选择；缺少归属的旧缓存不进入已限定路由。"""
        owners = self.discovery_owners.get(provider)
        if owners is not None:
            return [row for row in rows if row.get('owned_by') in owners]
        known = {row.get('owned_by') for row in rows if row.get('owned_by')}
        if len(known) > 1:
            raise ValueError('model_discovery_scope_required')
        return rows

    def _selectable_models(self, provider, rows):
        """先校验来源，再应用本机排除；不能用排除项掩盖混合来源目录。"""
        excluded = self.excluded_models.get(provider, [])
        return [row for row in self._scoped_models(provider, rows) if row.get('id') not in excluded]

    def _metadata(self, provider, model):
        """容量仅属于精确供应商/模型，不随模型名称相似或切换继承。"""
        row = next((r for r in self._scoped_models(provider, self.cache.get(provider, [])) if r.get('id') == model), {})
        override = self.context_overrides.get(provider, {}).get(model, 0)
        return {'model': model, 'contextWindow': override or row.get('contextWindow', 0),
                'maxOutputTokens': row.get('maxOutputTokens', 0),
                'contextSource': 'angelos_override' if override else 'provider_metadata'}

    def _persist(self, *, catalog=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix('.tmp')
        temp.write_text(json.dumps({'selection': self.selection, 'models': self.cache if catalog is None else catalog,
            'contextOverrides': self.context_overrides, 'excludedModels': self.excluded_models}, ensure_ascii=False))
        temp.chmod(0o600)
        os.replace(temp, self.path)

    def set_context_window(self, data):
        """调用方须持有空闲服务锁；只更新容量，不重建客户端或修改模型/权限。"""
        if (set(data) != {'providerId', 'modelId', 'contextWindow'}
                or not all(isinstance(data[k], str) and data[k] for k in ('providerId', 'modelId'))
                or type(data['contextWindow']) is not int or not 0 <= data['contextWindow'] <= 2000000):
            raise ValueError('invalid_context_window')
        provider, model = data['providerId'], data['modelId']
        settings = self.settings(provider)
        if model != settings.chat_model and not any(r['id'] == model for r in self._scoped_models(provider, self.cache.get(provider, []))):
            raise ValueError('model_not_discovered')
        previous = deepcopy(self.context_overrides)
        try:
            rows = self.context_overrides.setdefault(provider, {})
            if data['contextWindow']:
                rows[model] = data['contextWindow']
            else:
                rows.pop(model, None)
            self.bind_runtime_limits()
            self._persist()
        except Exception:
            self.context_overrides = previous
            self.bind_runtime_limits()
            raise
        return self.snapshot()

    def settings(self, provider):
        value = self.controller.store.get_provider(provider) or environment_settings_for_provider(provider, self.controller.config_module)
        if value is None or not value.endpoint_configured:
            raise ValueError('provider_not_configured')
        return value

    def snapshot(self):
        # 只挑选安全字段；共用目录中可能有URL凭据/探测报错，不能原样转给浏览器。
        page = public_model_services_snapshot(self.controller.store, self.controller.config_module)
        providers = []
        for row in page['providers']:
            # 共用注册表的旧 discoveredModels 同样没有 owner；限定路由不能退回这份混合目录。
            fallback = [] if row['id'] in self.discovery_owners else row['models']
            models = self._selectable_models(row['id'], self.cache[row['id']] if row['id'] in self.cache
                      else [{'id': name, 'effortLevels': []} for name in fallback])
            # 初次未发现时兼容已配置模型；已有目录后不得用旧默认值复活撤下的模型。
            if (row['id'] not in self.cache and row['chatModel']
                    and row['chatModel'] not in self.excluded_models.get(row['id'], [])
                    and not any(m['id'] == row['chatModel'] for m in models)):
                models = [*models, {'id': row['chatModel'], 'effortLevels': []}]
            host = urlsplit(row['baseUrl']).hostname or ''
            models = [{**m, 'thinkingControl': row['protocol'] == 'openai' and
                (host == 'api.deepseek.com' or host.endswith('.deepseek.com') or m['id'].startswith('deepseek-'))} for m in models]
            models = [{**m, 'contextWindowOverride': self.context_overrides.get(row['id'], {}).get(m['id'], 0)} for m in models]
            providers.append({'id': row['id'], 'label': row['label'], 'configured': row['endpointConfigured'],
                'models': models, 'discovered': row['id'] in self.cache,
                'discoveryOwners': list(self.discovery_owners.get(row['id'], []))})
        selected = self.selection or {'providerId': page['activeProviderId'], 'modelId': page['activeModel'],
            'effort': 'off' if os.environ.get('SHINKU_LLM_THINKING_MODE', 'disabled') == 'disabled' else 'auto'}
        from shinku.llm.model_limits import model_limits
        bundle = getattr(self.controller.runtime, 'chat', None)
        limits = model_limits(bundle) if bundle is not None else {'window_tokens': 0, 'source': 'unknown'}
        return {'available': True, 'providers': providers, 'selected': selected, 'contextLimits': limits,
                'scope': 'angelos_new_tasks', 'note': '只影响 Angelos 的新任务，密钥沿用已配置供应商。'}

    def _probe_catalog(self, provider):
        discovered = self.probe(self.settings(provider))
        rows = self._scoped_models(provider, discovered)
        # 有来源的完整空目录可以确认撤下；条目缺 owner 导致无法归属时保留旧目录。
        if discovered and not rows and any(not row.get('owned_by') for row in discovered):
            raise ValueError('model_discovery_scope_empty')
        return rows

    def _withdrawn(self, provider, model):
        rows = self.cache.get(provider)
        return rows is not None and all(row['id'] != model for row in rows)

    def reconcile_missing_model(self, provider, model):
        """只在实际客户端收到模型不存在时探测。更新目录，不重绑在途客户端的容量或模型。"""
        with self._catalog_lock:
            if self._withdrawn(provider, model):
                return 'withdrawn'
            rows = self._probe_catalog(provider)
            catalog = {**self.cache, provider: rows}
            # 先持久化再发布；没有全局选择的首次会话也要在重启后记得目录。
            self._persist(catalog=catalog)
            self.cache = catalog
            return 'withdrawn' if self._withdrawn(provider, model) else 'listed'

    def refresh(self, provider):
        with self._catalog_lock:
            return self._refresh_idle(provider)

    def _refresh_idle(self, provider):
        # 与切换相同的宿主锁保护；成功刷新当前路由后立即补绑，避免目录有容量
        # 而客户端仍显示未知。失败恢复缓存/绑定，不能清掉用户确认的覆盖值。
        rows = self._probe_catalog(provider)
        previous = deepcopy(self.cache)
        try:
            self.cache[provider] = rows
            self.bind_runtime_limits()
            if self.selection is not None or self.path.exists():
                self._persist()
        except Exception:
            self.cache = previous
            self.bind_runtime_limits()
            raise
        return self.snapshot()

    def bind_runtime_limits(self):
        """客户端附着后补绑已保存的精确模型容量；恢复配置早于客户端时不丢元数据。

        只使用当前选择对应的缓存，不查询网络或猜测代理容量。未知保持未知，
        不从上一客户端继承窗口；最终SDK预算仍执行九成摘要检查。
        """
        selected = self.selection or self.snapshot()['selected']
        bundle = getattr(self.controller.runtime, 'chat', None)
        if not selected or bundle is None or bundle.model != selected['modelId']:
            return
        bundle.client._shinku_model_limits = self._metadata(selected['providerId'], selected['modelId'])

    def validate(self, data):
        if set(data) != {'providerId', 'modelId', 'effort'} or any(not isinstance(v, str) for v in data.values()):
            raise ValueError('invalid_model_selection')
        provider, model, effort = data['providerId'], data['modelId'], data['effort']
        settings = self.settings(provider)
        rows = self._selectable_models(provider, self.cache.get(provider, []))
        known = {row['id']: row for row in rows}
        if (model in self.excluded_models.get(provider, []) or model not in known
                and (provider in self.cache or model != settings.chat_model)):
            raise ValueError('model_not_discovered')
        host = urlsplit(settings.base_url).hostname or ''
        thinking = settings.protocol == 'openai' and (host == 'api.deepseek.com' or host.endswith('.deepseek.com') or model.startswith('deepseek-'))
        levels = known.get(model, {}).get('effortLevels', []) if thinking else []
        if effort not in {'auto', *(['off'] if thinking else []), *levels}:
            raise ValueError('reasoning_effort_unsupported')
        return settings, levels

    def create_runtime(self, data):
        """构建会话私有客户端；不修改进程环境、共用注册表或默认运行时。"""
        settings, levels = self.validate(data)
        config = SimpleNamespace(**deepcopy(vars(self.controller.config_module)))
        self._configure_model(config, replace(settings, chat_model=data['modelId']))
        from .session_models import SessionRuntime
        runtime = SessionRuntime(settings, data, self._metadata(data["providerId"], data["modelId"]),
            native_tool_allowlist=config.NATIVE_TOOL_PROVIDER_ALLOWLIST)
        if runtime.chat_supports_native_tools() is False:
            runtime.close()
            raise ValueError("model_native_tools_unsupported")
        # 回调只附在本会话选择的 SDK 客户端；另一供应商的回退客户端不能撤销本模型。
        reconcile = partial(self.reconcile_missing_model, data['providerId'])
        for bundle in (runtime.chat, runtime.aux):
            bundle.client._shinku_reconcile_missing_model = reconcile
        return runtime

    def _configure_model(self, config, settings):
        """默认切换和会话构建共用供应商策略；会话只修改局部配置副本。

        native_tools 来自宿主的供应商声明，不从目录命中推断。显式的精确白名单
        是补充，不能覆盖目录层为当前端点/模型生成的策略；也不继承上次选择的策略。
        """
        # 能力从本次声明重算；不保留上次模型写入的派生白名单。
        config.ENABLE_NATIVE_TOOL_DECISION = False
        config.NATIVE_TOOL_PROVIDER_ALLOWLIST = ''
        apply_model_service_settings(config, settings)
        explicit = os.environ.get('SHINKU_ANGELOS_NATIVE_TOOL_PROVIDER_ALLOWLIST', '')
        declared = getattr(config, 'NATIVE_TOOL_PROVIDER_ALLOWLIST', '')
        config.NATIVE_TOOL_PROVIDER_ALLOWLIST = ','.join(dict.fromkeys(
            item.strip() for value in (explicit, declared) for item in value.split(',') if item.strip()))

    def apply(self, data, *, persist=True):
        settings, levels = self.validate(data)
        provider, model, effort = data["providerId"], data["modelId"], data["effort"]
        previous_env, previous_config = dict(os.environ), deepcopy(vars(self.controller.config_module))
        old_selection = self.selection
        try:
            self._configure_model(self.controller.config_module, replace(settings, chat_model=model))
            os.environ['SHINKU_LLM_THINKING_MODE'] = 'disabled' if effort == 'off' else 'auto' if effort == 'auto' else 'enabled'
            os.environ['SHINKU_LLM_REASONING_EFFORT'] = effort if effort in levels else ''
            self.controller.reload_model_services()
            bundle = getattr(self.controller.runtime, 'chat', None)
            if bundle is not None:
                # 元数据绑定到本次新客户端和精确模型；换模型不得继承旧窗口。
                bundle.client._shinku_model_limits = self._metadata(provider, model)
            check = getattr(self.controller.runtime, 'chat_supports_native_tools', None)
            if callable(check) and check() is False:
                raise ValueError('model_native_tools_unsupported')
            self.selection = dict(data)
            if persist:
                self._persist()
        except Exception:
            # 此进程独占模型配置；失败时不能留下UI选项与实际模型不一致。
            os.environ.clear()
            os.environ.update(previous_env)
            vars(self.controller.config_module).clear()
            vars(self.controller.config_module).update(previous_config)
            self.selection = old_selection
            if self.controller.runtime is not None:
                try:
                    self.controller.reload_model_services()
                finally:
                    os.environ.clear()
                    os.environ.update(previous_env)
                    self.bind_runtime_limits()
            raise
        return self.snapshot()

    def restore(self):
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            raw_excluded = saved.get('excludedModels', {})
            self.excluded_models = {p: list(dict.fromkeys(m for m in rows if isinstance(m, str) and m))
                for p, rows in raw_excluded.items() if isinstance(p, str) and isinstance(rows, list)
            } if isinstance(raw_excluded, dict) else {}
            self.cache = saved.get('models', {})
            # 旧版已丢弃 owner，无法从混合目录还原来源：弃用该路由缓存，等待显式刷新。
            # 选择、会话与其他供应商缓存不改写；不在启动时发网络请求。
            for provider in self.discovery_owners:
                rows = self._scoped_models(provider, self.cache.get(provider, []))
                if rows or self.cache.get(provider) == []:
                    self.cache[provider] = rows
                else:
                    self.cache.pop(provider, None)
            raw = saved.get('contextOverrides', {})
            self.context_overrides = {p: {m: v for m, v in rows.items() if isinstance(m, str)
                and type(v) is int and 0 < v <= 2000000} for p, rows in raw.items()
                if isinstance(p, str) and isinstance(rows, dict)} if isinstance(raw, dict) else {}
            if saved.get('selection'):
                selected = saved['selection']
                if self._withdrawn(selected['providerId'], selected['modelId']):
                    # 保留已撤下的默认选择供用户替换；不为它重建 SDK，也不阻塞宿主启动。
                    self.selection = dict(selected)
                else:
                    self.apply(selected, persist=False)
