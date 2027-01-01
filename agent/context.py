# 智能体运行时上下文（agent/context.py -> class AgentContext）
#
# 当前登录用户 / 会话信息由服务层在每次提问时注入（ReactAgent 里 context=...），
# 工具通过 ToolRuntime[AgentContext] 读取 —— 不经过模型，模型看不到也改不了。
from dataclasses import dataclass


@dataclass
class AgentContext:
    user_id: str = "guest"          # 当前登录用户编号（真实项目从登录态取）
    user_city: str = "北京"          # 用户所在城市（真实项目可来自定位/IP 解析）
    session_id: str = "default"     # 会话号（记忆按它存取，方便日志串起来）
