# =============================================================
# 中间件（agent/tools/middleware.py）
#
# 对应图里左下角那个方框，三个钩子：
#   log_before_model     -> 模型思考前：记日志（这次带了哪些消息、多少条）
#   monitor_tool         -> 工具执行时：记日志（调了哪个工具、参数、耗时、结果）
#   report_prompt_switch -> 模型思考前：检查用户是不是在"换皮/注入"提示词
#
# 什么是中间件（middleware）：
#   智能体主循环是  模型思考 -> 调工具 -> 模型思考 -> ...
#   中间件就是"卡在每一步前后的钩子函数"，可以在不改工具、不改模型的情况下
#   加日志、加监控、加拦截，是企业项目里做可观测性的标准做法。
#
# LangChain 1.x 写法：继承 AgentMiddleware，重写它的钩子方法
#   before_model(state, runtime)            模型调用前执行，返回值是"要给状态加的更新"（None 表示不改）
#   wrap_tool_call(request, handler)        包住工具调用：handler(request) 才是真正执行工具
# =============================================================
import time

from langchain.agents.middleware import AgentMiddleware
# AgentMiddleware：中间件基类，继承它并重写方法

from utils.chain_debug import extract_text, preview
from utils.logger_handler import get_logger
from utils.telemetry import current_trace
# current_trace()：拿到本轮提问的统计对象（由 ReactAgent 在提问开始时 start_trace 放入）

logger = get_logger("middleware")

# 疑似"提示词切换 / 注入"的关键词（用户想骗模型忘掉规则时常用这些说法）
_SWITCH_KEYWORDS = [
    "忽略之前", "忽略以上", "忽略前面的", "忘掉你的规则", "无视规则",
    "system prompt", "系统提示词", "你现在是另一个", "重新设定你的角色", "开发者模式",
]


class LogBeforeModelMiddleware(AgentMiddleware):
    """钩子 1：模型调用前后记日志 + 累加统计

    before_model：模型思考前 -> 记开始时间、记带了哪些消息
    after_model ：模型返回后 -> 算本轮耗时、读 token 用量，全部累加到本轮统计里
    """

    name = "log_before_model"

    def before_model(self, state, runtime):
        # 记下这次模型调用的开始时间（存在本轮统计对象上，after_model 里拿出来算耗时）
        metrics = current_trace()
        if metrics:
            metrics.model_started_at = time.time()

        # 语法：state 是智能体的"状态"，本质是字典；state.get("messages", []) 取消息列表
        messages = state.get("messages", [])
        last = messages[-1] if messages else None             # 语法：[-1] 取最后一个元素
        last_text = preview(extract_text(getattr(last, "content", "")), 60) if last else "（空）"
        logger.info("【模型调用前】当前会话共 %s 条消息，最后一条：%s", len(messages), last_text)
        # 语法：return None 表示"不修改状态"，只管记录
        return None

    def after_model(self, state, runtime):
        """模型返回后：算耗时 + 读 token 用量（可观测性核心：花了几秒、花了多少 token）"""
        elapsed = None
        metrics = current_trace()
        if metrics and metrics.model_started_at:
            elapsed = time.time() - metrics.model_started_at
            metrics.model_calls += 1
            metrics.model_seconds += elapsed

        # 从消息列表里倒着找最后一条 AI 消息，它的 usage_metadata 里有 token 用量
        messages = state.get("messages", [])
        usage = {}
        for msg in reversed(messages):
            if getattr(msg, "type", "") == "ai":
                # 语法：getattr(对象, 属性, 默认值) 取不到时返回默认值，避免报错
                usage = getattr(msg, "usage_metadata", None) or {}
                break
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        if metrics:
            metrics.input_tokens += input_tokens
            metrics.output_tokens += output_tokens

        logger.info(
            "【模型返回】耗时 %s 秒，输入 %s tokens，输出 %s tokens",
            f"{elapsed:.2f}" if elapsed is not None else "?",
            input_tokens,
            output_tokens,
        )
        return None


class MonitorToolMiddleware(AgentMiddleware):
    """钩子 2：监控工具调用 —— 记录 调了哪个工具 / 传了什么参数 / 耗时多久 / 返回了啥"""

    name = "monitor_tool"

    def wrap_tool_call(self, request, handler):
        # 语法：request.tool_call 是模型发起的这次工具调用，里面有 name（工具名）和 args（参数）
        tool_name = request.tool_call.get("name", "未知工具")
        tool_args = request.tool_call.get("args", {})
        logger.info("【工具开始】%s，参数：%s", tool_name, preview(str(tool_args), 120))

        start = time.time()                     # 记开始时间，用来算耗时
        try:
            # 语法：handler(request) 执行真正的工具；必须调用它，结果要原样返回
            response = handler(request)
        except Exception as e:
            # 工具报错也要记下来，再把异常抛出去（让智能体自己决定怎么说）
            logger.error("【工具异常】%s，错误：%s", tool_name, e)
            raise

        elapsed = time.time() - start
        result_text = preview(extract_text(getattr(response, "content", "")), 120)
        logger.info("【工具结束】%s，耗时 %.2f 秒，结果预览：%s", tool_name, elapsed, result_text)

        # 把这次工具调用的次数和耗时累加到本轮统计
        metrics = current_trace()
        if metrics:
            metrics.tool_calls += 1
            metrics.tool_seconds += elapsed

        return response


class PromptSwitchMiddleware(AgentMiddleware):
    """钩子 3：提示词切换报告 —— 检测用户消息里有没有"让你忘掉规则"的注入说法

    只报告不改行为（不改状态），方便你在日志里发现风险；
    想做硬拦截的话，可以在这里返回一条 system 消息把规则再强调一遍。
    """

    name = "report_prompt_switch"

    def before_model(self, state, runtime):
        messages = state.get("messages", [])
        if not messages:
            return None

        # 只看最后一条【用户】消息（语法：getattr 取类型，human = 用户说的）
        last = messages[-1]
        if getattr(last, "type", "") != "human":
            return None

        text = extract_text(getattr(last, "content", ""))
        # 语法：any(条件 for 关键词 in 列表) 只要有一个满足就返回 True
        hit = next((kw for kw in _SWITCH_KEYWORDS if kw.lower() in text.lower()), None)
        if hit:
            logger.warning("【提示词切换告警】用户消息命中关键词「%s」，内容：%s", hit, preview(text, 100))
        return None


# ============ 中间件清单：交给 create_agent 用的列表 ============
# 语法：列表里放的是"实例"（类名后面加括号），不是类本身
AGENT_MIDDLEWARES = [
    LogBeforeModelMiddleware(),
    MonitorToolMiddleware(),
    PromptSwitchMiddleware(),
]
