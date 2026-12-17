"""独立工作台启动器；只有显式传入的宿主工厂可以加载模型与工具配置。

工厂是本机可信代码，返回 ServiceHost 或其上下文管理器；环境/私用插件的
生命周期由工厂管理。默认未连接 Agent，绝不隐式加载 QQ 或生产配置。
"""
import argparse
import asyncio
import importlib
from pathlib import Path

from .app import create_angelos_app
from .host import ServiceHost
from .host_lifecycle import HostLifetime


def draining_server(config, lifetime):
    """先在监听仍开放时排空：旧任务的短租约续期/文件回执不能随新输入一起断开。"""
    import uvicorn
    class DrainingServer(uvicorn.Server):
        async def shutdown(self, sockets=None):
            original = None
            try:
                await asyncio.to_thread(lifetime.finish, close_resources=False)
            except BaseException as exc:
                original = exc
            try:
                await super().shutdown(sockets=sockets)
            except BaseException as exc:
                if original is None:
                    raise
                original.add_note('server_cleanup_failed:' + type(exc).__name__)
            if original is not None:
                raise original
    return DrainingServer(config)


def serve(app, *, lifetime, host, port):
    import uvicorn
    server = draining_server(uvicorn.Config(app, host=host, port=port, access_log=False), lifetime)
    server.run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--factory', help='可信本机宿主工厂 module:callable')
    parser.add_argument('--delegation-hosts', type=Path, help='显式启用宿主委托的私用连接配置文件')
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    with HostLifetime() as lifetime:
        host = None
        if args.factory:
            module, separator, name = args.factory.rpartition(':')
            if not separator:
                parser.error('factory must be module:callable')
            candidate = getattr(importlib.import_module(module), name)()
            host = lifetime.enter_factory(candidate) if hasattr(candidate, '__enter__') else candidate
            if not isinstance(host, ServiceHost):
                parser.error('factory must return ServiceHost')
        # 兼容上下文工厂和直接返回宿主的工厂：CLI 总是先排空并关闭宿主自有视图，
        # 然后才退出原工厂。原始模型、任务库/协调器未转交所有权，仍归原工厂。
        if host is not None:
            lifetime.attach_host(host, owned=True)
        if args.delegation_hosts:
            from .delegation_config import install_from_file
            if host is None:
                parser.error('delegation requires a host factory')
            host.configure_delegation(lambda target: install_from_file(target, args.delegation_hosts))
        serve(create_angelos_app(args.data_root, host=host, lifetime=lifetime), lifetime=lifetime,
              host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
