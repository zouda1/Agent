# 共享依赖（agent/shared_deps.py）
#
# 重资源做成进程级单例（只初始化一次、所有会话共用）：
#   get_shared_chat_model()   -> 聊天模型
#   get_shared_checkpointer() -> SQLite 记忆库（多会话靠 thread_id 区分）
#   get_shared_rag_service()  -> RAG 服务（内含 Chroma 向量库）
# 并发用双检锁：避免多线程首次调用时重复创建。
import sqlite3
import threading

from langgraph.checkpoint.sqlite import SqliteSaver

from model.factory import get_chat_model
from rag.rag_service import RagSummarizeService
from utils.config_handler import load_config
from utils.logger_handler import get_logger
from utils.path_tool import resolve_path

logger = get_logger("shared_deps")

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
