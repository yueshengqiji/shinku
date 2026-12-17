"""Angelos 独立 ASGI 组合根，没有控制中枢、QQ Webhook 或消息调度器。"""
from contextlib import asynccontextmanager
import asyncio
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from shinku.api.angelos import build_angelos_router


def create_angelos_app(data_root, *, host=None, lifetime=None):
    from .host_lifecycle import HostLifetime, RequestGateMiddleware
    lifetime = lifetime or HostLifetime(host)
    if lifetime.host is not host:
        raise ValueError('app_host_lifetime_conflict')
    router, workbench = build_angelos_router(SimpleNamespace(data_root=Path(data_root)), host=host)
    lifetime.attach_workbench(workbench)
    @asynccontextmanager
    async def lifespan(app):
        original = None
        try:
            workbench.start()
            # 自动维护仅由本机可信工厂显式注入；未配置时无线程、模型或任务。
            maintenance = getattr(host, 'maintenance', None)
            if maintenance is not None:
                maintenance.start()
            yield
        except BaseException as exc:
            original = exc
            raise
        finally:
            # 请求/准备/最后观察/归档按同一协议退出；等待放在线程，SSE 和已进入的
            # HTTP 写入仍能结束。模型/任务库所有权留给外层工厂，不能抢先关闭。
            await asyncio.to_thread(lifetime.finish, original, close_resources=False)
    app = FastAPI(title='Angelos', docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(RequestGateMiddleware, gate=lifetime.gate)
    app.include_router(router)
    gateway = getattr(host, 'delegation', None)
    if gateway is not None:
        from shinku.api.agent_delegation import build_delegation_router
        from .host_lifecycle import DelegationIngress
        lifetime.gate.allow_delegation = True
        app.include_router(build_delegation_router(DelegationIngress(gateway, lifetime.gate)))
    app.state.angelos = workbench
    app.state.angelos_lifetime = lifetime
    @app.get('/')
    def root():
        return RedirectResponse('/angelos')
    return app
