# =============================================================
# 共享依赖（agent/shared_deps.py）—— 企业级改造第 1 条
#
# 问题：原来每个浏览器会话 new 一个 ReactAgent，就会各建一份：
#         ① 聊天模型客户端  ② SQLite 连接 + checkpointer  ③ RAG 服务（内含 Chroma 向量库 + 向量模型）
#       10 个用户同时在线 = 建 10 份向量库连接，内存和启动时间都浪费。
#
# 做法：重资源做成"进程内单例"（只建一次，所有会话共用）：
#         get_shared_chat_model()   -> 所有会话共用同一个模型对象
#         get_shared_checkpointer() -> 所有会话共用同一个记忆库，会话之间靠 thread_id 区分
#         get_shared_rag_service()  -> 所有会话共用同一个向量库/RAG 服务
#       而 ReactAgent 每次创建只带 session_id + 用户上下文，变得非常轻。
#
# 并发注意：多个线程同时第一次调用时可能"抢着创建"，所以用锁包住（双检锁写法）
# =============================================================
import sqlite3
import threading

from langgraph.checkpoint.sqlite import SqliteSaver

from model.factory import get_chat_model
from rag.rag_service import RagSummarizeService
from utils.config_handler import load_config
from utils.logger_handler import get_logger
from utils.path_tool import resolve_path

logger = get_logger("shared_deps")

# 语法：threading.Lock() 是一把互斥锁，保证同一时刻只有一个线程能进 with 块
_LOCK = threading.Lock()

# 三个单例（模块级变量，进程内唯一一份）
_chat_model = None
_checkpointer: SqliteSaver | None = None
_sqlite_conn = None            # 必须留着全局引用，否则连接对象被回收后 checkpointer 会失效
_rag_service: RagSummarizeService | None = None


def get_shared_chat_model():
    """共享的聊天模型（创建很轻，但统一成一个实例方便管理）"""
    global _chat_model
    if _chat_model is None:                  # 第一次检查（快路径，不用抢锁）
        with _LOCK:
            if _chat_model is None:          # 拿到锁后再检查一次（双检锁）
                logger.info("创建共享聊天模型")
                _chat_model = get_chat_model()
    return _chat_model


def get_shared_checkpointer() -> SqliteSaver:
    """共享的记忆存储器（SQLite 数据库全进程共用一份，会话隔离靠 thread_id）"""
    global _checkpointer, _sqlite_conn
    if _checkpointer is None:
        with _LOCK:
            if _checkpointer is None:
                db_path = resolve_path(load_config()["memory_db"])
                db_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("初始化共享记忆库：%s", db_path)
                # 语法：check_same_thread=False 允许不同线程共用同一个 SQLite 连接
                _sqlite_conn = sqlite3.connect(str(db_path), check_same_thread=False)
                _checkpointer = SqliteSaver(_sqlite_conn)
                _checkpointer.setup()        # 自动建表（表已存在就跳过）
    return _checkpointer


def get_shared_rag_service() -> RagSummarizeService:
    """共享的 RAG 服务（内含 Chroma 向量库，属于重资源，绝对不能按会话重复创建）"""
    global _rag_service
    if _rag_service is None:
        with _LOCK:
            if _rag_service is None:
                logger.info("首次创建共享 RAG 服务（加载向量库）...")
                _rag_service = RagSummarizeService()
    return _rag_service
