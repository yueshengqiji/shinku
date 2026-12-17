"""内置能力准备结果与有序授权组合，不管理插件或代替真实执行门禁。

各 prepare_* 负责构造/注册本模块工具，返回原返回对象和一个授权变换。
变换只扩展已由来源宿主批准的 grant；具体作用域和风险规则仍归原模块。
ServiceHost 按原安装顺序组合一次，最后交给 PermissionControls 收紧。
旧 install_* 复用同一准备结果；目录登记本身从来不是新的授权凭证。
"""
from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any


@dataclass(frozen=True)
class PreparedCapability:
    """不持有生命周期的新描述；value 是工具/工作区所有者，grant_adapter 可为空。

    空变换用于原任务记录工具的重复安装，必须保留原 authorize 对象身份。
    工作区变换捕获原 WorkbenchTools，绑定后读取它的实时状态，不冻结目录。
    """

    value: Any
    grant_adapter: Callable | None = None

    def authorizer(self, original):
        """供旧安装入口接线；只返回组合结果，不改写服务。"""
        return compose_authorization(original, (self,))


@dataclass(frozen=True)
class CapabilityAuthorization:
    """来源授权只调用一次；各层顺序与原嵌套安装器一致。"""

    original: Callable
    adapters: tuple[Callable, ...]

    def __call__(self, scope, task, operation):
        grant = self.original(scope, task, operation)
        for adapt in self.adapters:
            grant = adapt(grant, scope, task, operation)
        return grant


def compose_authorization(original, capabilities):
    """组合已准备的内置能力；各变换自行保留拒绝、作用域和来源约束。"""
    adapters = tuple(item.grant_adapter for item in capabilities if item.grant_adapter is not None)
    return CapabilityAuthorization(original, adapters) if adapters else original


def register_tools(registry, tools):
    """一组新工具注册失败时只撤回本组身份，保留同名并行替换。

    调用方先按原规则检查冲突；本函数不覆盖注册项。先记录尝试对象再注册，
    也能处理注册表在插入后抛错的情况。清理异常不得掩盖原构造错误。
    """
    attempted = []
    try:
        for tool in tools:
            attempted.append(tool)
            registry.register(tool)
    except BaseException:
        for tool in reversed(attempted):
            try:
                registry.unregister(tool.tool_type, expected=tool)
            except Exception as exc:
                logging.getLogger(__name__).warning('host_registration_cleanup_failed:%s', type(exc).__name__)
        raise


def failed_host_authorization(scope, task, operation):
    """装配已修改服务后失败：拒绝再次使用，交由工厂丢弃并重建。

    既有注册项可能引用已关闭的自有视图，不能靠恢复旧授权继续启动。
    此处不关闭借入模型、不强杀在途任务，也不把失败当作业务回滚。
    """
    return None
