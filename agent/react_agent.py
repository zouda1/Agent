# =============================================================
# ReAct 智能体（agent/react_agent.py -> class ReactAgent）
#
# 对应图里中间最下面那个方框：
#   self.agent = create_agent(...)   组装好的智能体
#   def execute_stream()             流式执行：逐字吐出回答 + 报告工具调用过程
#
# 什么是 ReAct 智能体（先用一句话理解）：
#   Reason(思考) -> Act(调工具) -> Observation(看工具结果) -> 再思考 -> ... -> 回答
#   模型不是一次答完，而是"想一想、查一下、再想一想"地循环，
#   直到它觉得资料够了，才输出最终回答。
#
# 组装一个智能体需要 4 样东西：
#   ① model        大脑：负责思考和决定调哪个工具
#   ② tools        工具箱：rag_summarize 等 6 个工具
#   ③ system_prompt 人设与规则：告诉它什么情况必须查知识库、不许编造
#   ④ middleware   中间件：日志 + 工具监控 + 提示词注入检查 + 耗时/token 统计
#   ⑤ checkpointer 记忆存储器：把对话历史存 SQLite 数据库（关掉程序也不丢）
#
# 【企业级改造 1：去掉单用户假设】
#   重资源（模型 / 记忆库 / RAG 向量库）全部改成进程内共享单例（见 agent/shared_deps.py），
#   ReactAgent 每次创建只带：session_id（会话记忆隔离）+ user_id/user_city（当前登录用户）。
#   当前用户信息包成 AgentContext，通过 context= 传给智能体，工具用 ToolRuntime 读取，
#   模型看不到也改不了，彻底解决"工具里写死用户"的问题。
#
# 【企业级改造 3：可观测性】
#   每次提问 start_trace() 开一个 trace：日志每条带 trace=xxxx，
#   中间件把模型耗时/token/工具耗时累加进去，提问结束打【本轮汇总】，并产出 stats 事件给网页。
# =============================================================
import sys
from pathlib import Path

# ---------- 把项目根目录加进模块搜索路径 ----------
# 这样直接运行 `python agent/react_agent.py` 时，也能正常 import agent/tools/rag/utils 这些包
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from langchain.agents import create_agent
# create_agent：LangChain 1.x 创建智能体的标准入口（模型 + 工具 + 中间件 + 记忆 -> 一个能循环思考的智能体）
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
# AIMessage：模型返回的完整消息；AIMessageChunk：流式返回时的一小段
# ToolMessage：工具执行完返回的结果消息

from agent.context import AgentContext
# AgentContext：本次提问的"当前用户 + 会话"上下文，传给智能体供工具读取
from agent.shared_deps import (
    get_shared_chat_model,
    get_shared_checkpointer,
)
# 共享依赖单例：模型 / 记忆库全进程只建一份，多会话共用（不再每个会话各建一份）
from agent.tools.agent_tools import AGENT_TOOLS
from agent.tools.middleware import AGENT_MIDDLEWARES
from utils.chain_debug import extract_text, show_messages
from utils.config_handler import load_config
from utils.logger_handler import get_logger
from utils.telemetry import TraceMetrics, end_trace, start_trace
# telemetry：trace_id + 耗时/token 统计
from utils.prompt_loader import load_prompt

logger = get_logger("react_agent")


class ReactAgent:
    """智能体外壳：把"模型 + 工具 + 中间件 + 记忆"组装起来，对外只暴露简单方法

    注意：现在创建它很轻（共享依赖都不在这里创建），所以可以"每个会话一个"。
    """

    def __init__(self, session_id: str = "default", user_id: str | None = None,
                 user_city: str | None = None):
        # session_id：会话编号。同一个 session_id 共用一份记忆，不同 session_id 互不干扰
        # user_id / user_city：当前登录用户信息（真实项目应从登录态/网关注入，不能由前端随便改）
        self.session_id = session_id
        cfg = load_config()
        self.user_id = user_id or cfg.get("default_user_id", "C10086")
        self.user_city = user_city or cfg.get("default_user_city", "北京")

        # ---------- ① 共享依赖（全进程只建一份，多会话共用） ----------
        self.checkpointer = get_shared_checkpointer()   # 共享记忆库（SQLite + SqliteSaver）
        self.model = get_shared_chat_model()            # 共享聊天模型

        # ---------- ② 人设与规则：系统提示词从 prompts/main_prompt.txt 读 ----------
        self.system_prompt = load_prompt("main")

        # ---------- ③ 工具、中间件 ----------
        self.tools = AGENT_TOOLS
        self.middlewares = AGENT_MIDDLEWARES

        # ---------- ④ 组装智能体 ----------
        # 语法：create_agent(模型, tools=工具列表, system_prompt=系统提示词,
        #                    middleware=中间件列表, checkpointer=记忆存储器,
        #                    context_schema=运行时上下文的数据类型)
        # context_schema=AgentContext：声明"每次调用会传一个 AgentContext 上下文"，
        # 这样工具里的 runtime.context 就是它
        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=self.system_prompt,
            middleware=self.middlewares,
            checkpointer=self.checkpointer,
            context_schema=AgentContext,
        )

        # 每次调用都要带上的配置：thread_id = 会话编号（记忆按它存取）
        self.runnable_config = {"configurable": {"thread_id": self.session_id}}

        # 本次会话的用户上下文：提问时通过 context= 传进去
        self.context = AgentContext(
            user_id=self.user_id,
            user_city=self.user_city,
            session_id=self.session_id,
        )
        logger.info("智能体已就绪，会话号：%s，用户：%s/%s", self.session_id, self.user_id, self.user_city)

    @staticmethod
    def _log_trace_summary(metrics: TraceMetrics) -> None:
        """把本轮提问的统计汇总打出来（耗时 / 模型调用 / token / 工具）"""
        logger.info(
            "【本轮汇总】耗时 %.2f 秒 | 模型 %s 次 %.2f 秒 | 工具 %s 次 %.2f 秒 | tokens 输入 %s 输出 %s 合计 %s",
            metrics.total_seconds,
            metrics.model_calls,
            metrics.model_seconds,
            metrics.tool_calls,
            metrics.tool_seconds,
            metrics.input_tokens,
            metrics.output_tokens,
            metrics.total_tokens,
        )

    # ---------- 对外方法 1：流式执行（网页用） ----------
    def execute_stream(self, query: str):
        """流式执行：一句话问进去，一件件事件吐出来

        产出（yield）的事件是字典，有四种 type：
          {"type": "token",       "content": "你好"}        模型回答的一个字/一小段
          {"type": "tool_call",   "name": "rag_summarize", "args": {...}}   准备调哪个工具
          {"type": "tool_result", "name": "rag_summarize", "content": "..."} 工具返回了什么
          {"type": "stats",       ...}                      本轮耗时/token 汇总（最后一条）

        语法：yield 让函数变成"生成器"：每产出一个事件就暂停，等外面取了下一次再继续
        """
        # 开一个 trace：之后日志里每条都会带同一个 trace=编号，方便串起来看
        metrics = start_trace(self.session_id)
        logger.info("开始处理问题（会话 %s）：%s", self.session_id, query)

        try:
            # 语法：stream_mode=["messages", "updates"] 同时订阅两种流
            #   messages：模型每吐一个 token、工具每返回一条结果，都会来一次
            #   updates ：每个节点（model / tools）执行完，会给出这一步的完整消息
            # 语法：context=self.context 把"当前用户/会话"上下文传给智能体（工具用 ToolRuntime 读取）
            for mode, data in self.agent.stream(
                {"messages": [{"role": "user", "content": query}]},
                config=self.runnable_config,
                context=self.context,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    message, metadata = data
                    node = metadata.get("langgraph_node", "")

                    if node == "tools" and isinstance(message, ToolMessage):
                        # 工具执行完的结果
                        yield {
                            "type": "tool_result",
                            "name": message.name,
                            "content": extract_text(message.content),
                        }
                    elif isinstance(message, AIMessageChunk):
                        # 模型吐出的文字片段（工具调用参数片段 content 为空，会被 extract_text 处理成空串）
                        text = extract_text(message.content)
                        if text:
                            yield {"type": "token", "content": text}

                elif mode == "updates":
                    # data 形如 {"model": {"messages": [AIMessage, ...]}}
                    for node, update in data.items():
                        if node != "model" or not update:
                            continue
                        # 语法：update.get("messages", []) 取这一步新产生的消息
                        for msg in update.get("messages", []):
                            # 语法：getattr(对象, 属性, 默认值) 取不到属性时给默认值
                            for tool_call in getattr(msg, "tool_calls", None) or []:
                                yield {
                                    "type": "tool_call",
                                    "name": tool_call.get("name", ""),
                                    "args": tool_call.get("args", {}),
                                }

            # 全部回答完：把本轮统计作为最后一条 stats 事件吐给网页（用来显示耗时/token）
            yield {
                "type": "stats",
                "trace_id": metrics.trace_id,
                "elapsed": metrics.total_seconds,
                "model_calls": metrics.model_calls,
                "tool_calls": metrics.tool_calls,
                "input_tokens": metrics.input_tokens,
                "output_tokens": metrics.output_tokens,
            }
        finally:
            # 不管正常结束还是报错，都要：打汇总日志 -> 关掉 trace
            # （先生日志再关 trace，日志里才能带上本次的 trace 编号）
            self._log_trace_summary(metrics)
            end_trace()

    # ---------- 对外方法 2：一次性拿完整回答（命令行 / 测试用） ----------
    def ask(self, query: str) -> str:
        """不流式，等智能体全部想完，直接返回最终回答文字"""
        metrics = start_trace(self.session_id)
        try:
            logger.info("开始处理问题（会话 %s）：%s", self.session_id, query)
            result = self.agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config=self.runnable_config,
                context=self.context,          # 同样要传用户上下文
            )
            # 语法：result["messages"] 是这个会话截至目前的全部消息，[-1] 是最后一条（模型最终回答）
            return extract_text(result["messages"][-1].content)
        finally:
            self._log_trace_summary(metrics)
            end_trace()

    # ---------- 对外方法 3：读历史（网页刷新后要把老对话显示出来） ----------
    def get_history(self) -> list[tuple[str, str]]:
        """从记忆数据库里读出该会话的历史 -> [(角色, 内容), ...]
        只保留"用户说的"和"模型最终文字回答"，工具中间过程不显示在聊天框里
        """
        state = self.agent.get_state(self.runnable_config)
        # 语法：三元表达式 A if 条件 else B：state.values 为空时给空列表
        messages = state.values.get("messages", []) if state.values else []

        history = []
        for msg in messages:
            # 语法：msg.type 是 human(用户) / ai(模型) / tool(工具) / system(系统)
            if getattr(msg, "type", "") not in ("human", "ai"):
                continue
            text = extract_text(getattr(msg, "content", ""))
            # 模型调用工具的中间消息 content 为空，跳过不显示
            if text:
                history.append((msg.type, text))
        return history

    # ---------- 对外方法 4：清空当前会话记忆 ----------
    def clear_memory(self):
        """删除该会话在数据库里的全部记忆（相当于开启一段新对话）"""
        try:
            # 语法：delete_thread(thread_id) 把某个会话的记忆整条删掉
            self.checkpointer.delete_thread(self.session_id)
            logger.info("已清空会话记忆：%s", self.session_id)
        except Exception as e:
            logger.warning("清空记忆失败：%s", e)


# ---------- 直接运行本文件 = 命令行自测整个智能体 ----------
if __name__ == "__main__":
    # 语法：一个固定的 session_id，方便反复运行时接着上次的对话
    # user_id / user_city 模拟"当前登录用户"，工具 get_user_id / get_user_location 会读到它
    agent = ReactAgent(session_id="selftest_001", user_id="C10086", user_city="北京")

    questions = [
        "桶装水多少钱一桶？押桶要多少钱？",          # 应该调 rag_summarize 查知识库
        "最近有什么优惠活动？现在几月份？",           # 应该调 generate_external_data + get_current_month
        "我的客户编号是多少？我这边今天适合送水吗？",  # 应该调 get_user_id + get_user_location + get_weather
    ]
    for q in questions:
        print("\n" + "=" * 60)
        print("用户：", q)
        print("智能体：", end="", flush=True)
        # 语法：for 循环消费生成器，每拿到一个事件就处理一下
        for event in agent.execute_stream(q):
            if event["type"] == "token":
                print(event["content"], end="", flush=True)
            elif event["type"] == "tool_call":
                print(f"\n  [调用工具] {event['name']} 参数={event['args']}")
            elif event["type"] == "tool_result":
                print(f"  [工具返回] {event['name']} -> {event['content'][:60]}...")
            elif event["type"] == "stats":
                print(f"\n  [本轮统计] trace={event['trace_id']} 耗时 {event['elapsed']:.2f} 秒，"
                      f"模型 {event['model_calls']} 次，tokens 输入 {event['input_tokens']} / 输出 {event['output_tokens']}")
        print()

    # 调试：把数据库里这一整段消息打印出来看看（能看到 工具 中间消息）
    show_messages(agent.agent.get_state(agent.runnable_config).values.get("messages", []))
