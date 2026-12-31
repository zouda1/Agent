# =============================================================
# 模型工厂（model/factory.py）
#
# 作用：统一创建"模型对象"。整个项目里凡是需要大模型 / 向量模型，
#      都从这里拿，不在别的文件里 new，换来换去只改这个文件。
#
# 对应图里 factory.py 方框里的两个东西：
#   get_chat_model()  -> 聊天模型（大脑，负责思考 + 调工具）
#   get_embed_model() -> 向量模型（把文字变成向量，RAG 检索用）
# =============================================================
import os
import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*", category=DeprecationWarning)

from langchain_community.embeddings import DashScopeEmbeddings
# DashScopeEmbeddings：阿里百炼的向量化模型封装（文字 -> 向量）
from langchain_qwq import ChatQwen
# ChatQwen：通义千问聊天模型（支持 bind_tools，能被 create_agent 当成大脑）

from utils.config_handler import load_config


def get_api_key() -> str:
    """从系统环境变量取 API 密钥（密钥绝不写在代码/配置文件里）"""
    # 语法：os.environ.get("名字") 读环境变量，没有就返回 None
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        # 语法：raise 主动报错，提示用户去配环境变量
        raise RuntimeError("没有找到环境变量 DASHSCOPE_API_KEY，请先配置阿里云百炼的 API Key")
    return api_key


def get_chat_model() -> ChatQwen:
    """创建聊天模型（智能体的"大脑"）

    ChatQwen 会自动读取环境变量 DASHSCOPE_API_KEY 作为密钥
    base_url 用百炼国内站地址（模型名 / 地址都在 config/agent.yml 里）
    """
    cfg = load_config()
    return ChatQwen(
        model=cfg["chat_model"],
        base_url=cfg["base_url"],
    )


def get_embed_model() -> DashScopeEmbeddings:
    """创建向量模型（RAG 入库和检索都要用它，把文字变成一串数字向量）"""
    cfg = load_config()
    return DashScopeEmbeddings(
        model=cfg["embed_model"],
        dashscope_api_key=get_api_key(),   # 这里需要显式传 key
    )
