"""Angelos 终端客户端；只用标准库，通过现有 HTTP API 访问宿主。

阅读顺序：cli 解析命令，session 编排会话，client 负责本机传输，display 投影输出，
interactive 处理终端输入。state 只记录提交定位元数据，不拥有任务、权限或模型配置。
"""
