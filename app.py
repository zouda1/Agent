# =============================================================
# 智能体网页入口（app.py）—— Streamlit 界面
#
# 对应图里最下面那个黄色方框：execute_stream 的产出接到 Streamlit 网页
#
# 启动方式（在 PyCharm 终端、项目根目录执行）：
#   streamlit run 智能体项目/app.py
#
# 数据流：
#   用户输入 -> ReactAgent.execute_stream(问题)
#            -> 智能体循环（思考 -> 调工具 -> 看结果 -> 再思考）
#            -> 一边流式吐出文字，一边显示调用了哪些工具
# =============================================================
import sys
from pathlib import Path

# 把项目根目录加进模块搜索路径（streamlit 运行脚本时默认只把脚本所在目录加进去）
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import uuid

import streamlit as st

from agent.react_agent import ReactAgent
from utils.config_handler import load_config

cfg = load_config()

# 页面标题 / 图标来自 config/agent.yml
st.set_page_config(page_title=cfg["app_title"], page_icon=cfg["app_icon"])
st.title(f"{cfg['app_icon']} {cfg['app_title']}")
st.caption("我能查桶装水知识库、看促销活动、查天气和月份。试试问：桶装水多少钱一桶？")

# ---------- 会话状态：每个浏览器会话一份 ----------
# 语法：st.session_state 是"每个浏览器会话各自一份"的字典，页面刷新不丢
if "session_id" not in st.session_state:
    # 语法：uuid.uuid4().hex 生成随机十六进制串，[:8] 取前 8 位当会话号
    st.session_state["session_id"] = uuid.uuid4().hex[:8]

# ---------- 侧边栏（上）：会话信息 + 模拟"当前登录用户" ----------
with st.sidebar:
    st.subheader("当前会话")
    st.caption(f"会话号：{st.session_state['session_id']}")
    st.caption("记忆保存在 data/agent_memory.db，关掉页面再打开还能接着聊")

    # 企业级改造演示：当前用户信息由外部传入（真实项目 = 登录态/网关注入），
    # 不是写在工具函数里。改了这两个框，重新组装智能体，工具读到的用户就变了。
    user_id = st.text_input("客户编号（当前登录用户）", value=cfg.get("default_user_id", "C10086"))
    user_city = st.text_input("所在城市", value=cfg.get("default_user_city", "北京"))
    st.caption("模型 / 向量库 / 记忆库全进程共享；会话之间只靠 thread_id 隔离")

# ---------- 创建 / 切换用户时重建智能体 ----------
# 共享依赖已经全局单例，所以新建一个 ReactAgent 很轻（只是重新组装一次图结构）
current_user = (user_id, user_city)
if "agent" not in st.session_state or st.session_state.get("agent_user") != current_user:
    with st.spinner("正在初始化智能体（加载知识库）..."):
        st.session_state["agent"] = ReactAgent(
            session_id=st.session_state["session_id"],
            user_id=user_id,
            user_city=user_city,
        )
        st.session_state["agent_user"] = current_user

agent: ReactAgent = st.session_state["agent"]

# ---------- 侧边栏（下）：清空记忆按钮 ----------
with st.sidebar:
    if st.button("清空对话"):
        agent.clear_memory()   # 删掉这个会话在数据库里的记忆
        st.rerun()             # 重新运行页面，刷掉屏幕上的旧对话

# ---------- 先把该会话的历史对话显示出来 ----------
for role, content in agent.get_history():
    with st.chat_message("user" if role == "human" else "assistant"):
        st.write(content)

# ---------- 底部聊天输入框 ----------
question = st.chat_input("请输入你的问题：")
if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        # 记录这次回答里智能体调用了哪些工具，回答完后放进折叠面板展示
        tool_events = []

        def token_stream():
            """把智能体事件流转成"纯文字流"给 st.write_stream 用
            语法：生成器里 yield 字符串，st.write_stream 会边收边打到页面上
            """
            for event in agent.execute_stream(question):
                if event["type"] == "token":
                    yield event["content"]
                else:
                    # 工具调用 / 工具结果事件先攒起来，稍后统一展示
                    tool_events.append(event)

        with st.spinner("智能体正在思考..."):
            st.write_stream(token_stream())

        # 分拣事件：stats 是本轮耗时/token 汇总，其余是工具调用过程
        stats = next((e for e in tool_events if e["type"] == "stats"), None)
        if stats:
            st.caption(
                f"本轮耗时 {stats['elapsed']:.2f} 秒 · 模型调用 {stats['model_calls']} 次 · "
                f"输入 {stats['input_tokens']} tokens · 输出 {stats['output_tokens']} tokens · trace={stats['trace_id']}"
            )

        tool_only = [e for e in tool_events if e["type"] != "stats"]
        # 如果调了工具，用折叠面板展示过程（不展开看不到，不干扰阅读回答）
        if tool_only:
            with st.expander("查看智能体的工具调用过程"):
                for event in tool_only:
                    if event["type"] == "tool_call":
                        st.markdown(f"**调用工具**：`{event['name']}` 参数：`{event['args']}`")
                    elif event["type"] == "tool_result":
                        st.markdown(f"**工具返回**：`{event['name']}`")
                        st.code(event["content"])
