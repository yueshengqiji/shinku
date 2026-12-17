"""源码和安装包共用命令入口，不启动或关闭服务器。"""
from .cli import main

raise SystemExit(main())
