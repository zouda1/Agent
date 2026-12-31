# =============================================================
# 智能体运行时上下文（agent/context.py -> class AgentContext）
#
# 解决什么问题（企业级改造第 1 条的核心）：
#   工具函数里如果直接写死"当前用户是 C10086"，等于所有用户共享同一个身份，
#   这是典型的"单用户假设"，上线必出事。
#
# 正确做法：
#   每次提问时，由服务层（登录态/网关/前端）把"当前用户是谁"装进 AgentContext，
#   传给智能体；工具用 ToolRuntime 参数读取它 —— 模型看不到、也改不了这个值，
#   只能由程序注入，安全可靠。
#
# 用法（ReactAgent 里已封装好）：
#   context = AgentContext(user_id="C10086", user_city="北京", session_id="abc123")
#   agent.stream(..., context=context)
#
# 工具里怎么取（见 agent/tools/agent_tools.py）：
#   from langchain.tools import ToolRuntime
#   def get_user_id(runtime: ToolRuntime[AgentContext]) -> str:
#       return runtime.context.user_id
# =============================================================
from dataclasses import dataclass


# 语法：@dataclass 自动生成 __init__/__repr__，写"数据容器"类最方便
@dataclass
class AgentContext:
    user_id: str = "guest"          # 当前登录用户编号（真实项目从登录态取）
    user_city: str = "北京"          # 用户所在城市（真实项目可来自定位/IP 解析）
    session_id: str = "default"     # 会话号（记忆按它存取，方便日志串起来）
