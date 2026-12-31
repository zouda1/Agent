# =============================================================
# 智能体的工具箱（agent/tools/agent_tools.py）
#
# 对应图里左上角那个方框，里面 6 个工具：
#   rag_summarize()        查知识库并总结回答  <-- 和 RAG 搭配的核心工具
#   get_weather()          查天气（这里用模拟数据，教学用）
#   get_user_location()    取用户所在城市（模拟定位）
#   get_user_id()          取用户编号（模拟登录用户）
#   get_current_month()    取当前月份
#   generate_external_data() 读公司促销活动 csv 文件
#
# 关键知识点：@tool 装饰器
#   - 被 @tool 装饰的函数，就变成了"模型可以调用的工具"
#   - 模型只能看到【函数名 + 文档字符串(说明) + 参数名】
#   - 所以文档字符串要写清楚"什么时候该用它"，模型才会在合适时机调用
#   - 真正的函数体是 Python 代码，模型不会看到，只拿到函数的返回值
# =============================================================
import datetime

from langchain.tools import ToolRuntime
# ToolRuntime：工具函数的"运行时"参数，框架会自动注入（模型看不到、也改不了它）
# 用法：在参数里声明 runtime: ToolRuntime[AgentContext]，函数里用 runtime.context 取用户信息
from langchain_core.tools import tool
# tool：把普通 Python 函数变成 LangChain 工具的装饰器

from agent.context import AgentContext
# AgentContext：每次提问时由 ReactAgent 传入的"当前用户/会话"上下文
from agent.shared_deps import get_shared_rag_service
# 共享 RAG 服务：所有会话共用同一份（向量库很重，不能按会话重复创建）
from utils.config_handler import load_config
from utils.file_handler import read_csv_records
from utils.logger_handler import get_logger

logger = get_logger("agent_tools")


# ============ 工具 1：RAG 知识库检索总结（和你的 RAG 项目对接的地方） ============
@tool
def rag_summarize(query: str) -> str:
    """从"蓝纯山泉"桶装水知识库中检索资料并总结回答。

    当用户询问桶装水的价格、押桶说明、保质期与储存、生产工艺、水质标准、
    配送与客服、饮水机保养等业务知识时，必须调用本工具。

    参数 query：用户要查的问题（尽量保持用户原话，不要自己改写成别的意思）。
    """
    logger.info("工具 rag_summarize 被调用，问题：%s", query)
    # 工具内部其实就一句话：把活交给共享的 RAG 服务（第一次调用时才初始化）
    return get_shared_rag_service().rag_summarize(query)


# ============ 工具 2：查天气（教学用模拟数据，真实项目可换成天气 API） ============
@tool
def get_weather(city: str) -> str:
    """查询指定城市今天的天气情况。

    当用户问到天气、下雨、气温，或者需要判断"今天适不适合送水"时调用。
    参数 city：城市名称，例如"北京"。
    """
    logger.info("工具 get_weather 被调用，城市：%s", city)
    # 语法：字典模拟天气数据；真实项目里这里改成 requests 调第三方天气接口
    mock_weather = {
        "北京": "晴，-2~7℃，北风 3 级，空气干燥",
        "上海": "小雨，6~11℃，东南风 2 级，路面湿滑",
        "广州": "多云，15~22℃，微风，天气舒适",
    }
    # 语法：dict.get(键, 默认值) 查不到这个城市时给一个通用回复
    return mock_weather.get(city, f"{city}：多云，8~16℃，适合正常配送")


# ============ 工具 3：取用户所在城市（从运行时上下文读，不再写死） ============
@tool
def get_user_location(runtime: ToolRuntime[AgentContext]) -> str:
    """获取用户当前所在的城市。

    当用户说"我这里""我这边"但没有说城市名，又需要查本地天气或本地配送政策时调用。
    """
    # 语法：runtime 参数不是模型传的，是框架自动注入的运行时对象
    #      runtime.context 就是 ReactAgent 传进来的 AgentContext（里面有当前登录用户信息）
    #      这样模型既看不到用户编号、也无法伪造，安全可靠
    context = getattr(runtime, "context", None)
    city = context.user_city if context else "北京"
    logger.info("工具 get_user_location 被调用，上下文城市：%s", city)
    return city


# ============ 工具 4：取用户编号（从运行时上下文读，不再写死） ============
@tool
def get_user_id(runtime: ToolRuntime[AgentContext]) -> str:
    """获取当前用户的客户编号。

    当用户询问"我的订单""我的会员情况""我的押桶记录"等个人相关业务时调用。
    """
    context = getattr(runtime, "context", None)
    user_id = context.user_id if context else "guest"
    logger.info("工具 get_user_id 被调用，当前用户：%s", user_id)
    return user_id


# ============ 工具 5：取当前月份 ============
@tool
def get_current_month() -> str:
    """获取当前是几月份。

    当用户问"现在有什么活动""这个月有什么优惠"，需要确定当前月份时调用。
    """
    # 语法：datetime.datetime.now() 取当前的"年-月-日 时:分:秒"对象
    now = datetime.datetime.now()
    logger.info("工具 get_current_month 被调用，当前月份：%s", now.month)
    return f"{now.year}年{now.month}月"


# ============ 工具 6：读取外部业务数据（csv 文件） ============
@tool
def generate_external_data() -> str:
    """读取公司最新的桶装水促销活动数据。

    当用户问"最近有什么优惠活动""订十送二还有吗""团购价格"时调用。
    返回所有活动记录，每条占一行。
    """
    logger.info("工具 generate_external_data 被调用")
    # 找到配置文件里指定的 csv 文件（data/桶装水促销活动.csv）
    records = read_csv_records(load_config()["external_data_file"])
    if not records:
        return "暂时没有查到促销活动数据。"

    # 把每条记录拼成一行文字（语法：列表推导式 + join）
    lines = []
    for rec in records:
        # 语法：rec 是字典，rec.get("列名", "") 取单元格内容
        lines.append(
            f"活动：{rec.get('活动名称', '')}；时间：{rec.get('活动时间', '')}；"
            f"适用产品：{rec.get('适用产品', '')}；优惠：{rec.get('优惠内容', '')}；"
            f"备注：{rec.get('备注', '')}"
        )
    return "\n".join(lines)


# ============ 工具清单：交给 create_agent 用的列表 ============
# 顺序无所谓，模型会按需要的工具名来调
AGENT_TOOLS = [
    rag_summarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    generate_external_data,
]


# ---------- 直接运行本文件 = 单独测试每个工具 ----------
if __name__ == "__main__":
    print("当前月份：", get_current_month.invoke({}))
    # 语法：工具对象.invoke({参数名: 值}) 就是"像普通函数一样调它"
    print("天气：", get_weather.invoke({"city": "上海"}))
    print("促销活动：\n", generate_external_data.invoke({}))
    print("RAG 回答：", rag_summarize.invoke({"query": "桶装水多少钱一桶？"}))
