# =============================================================
# 日志工具（logger_handler.py）
#
# 作用：给每个模块发一个"日志器"，既能打印到终端，也能写进
#      data/logs/agent.log 文件，方便回看智能体每一步干了什么。
#
# 用法：logger = get_logger("react_agent")
#       logger.info("模型开始思考")
# =============================================================
import logging

from utils.config_handler import load_config
from utils.path_tool import resolve_path
from utils.telemetry import current_trace_id

# 日志格式：时间 | 级别 | trace号 | 模块名 | 内容
# %(trace_id)s 不是 logging 自带字段，是下面 _TraceFilter 动态塞进去的
_TRACE_FIELD = "%(asctime)s | %(levelname)s | trace=%(trace_id)s | %(name)s | %(message)s"
_LOG_FORMAT = _TRACE_FIELD
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 语法：模块级变量（前面加下划线）表示"只在本文件内部用"，外部别动它
_LOG_FILE_READY = False


class _TraceFilter(logging.Filter):
    """日志过滤器：给每条日志记录补上"当前 trace_id"字段

    风格：企业里叫 MDC/请求链路ID，配置类日志改一下就能知道是哪个请求打的
    """

    def filter(self, record):
        # 语法：record 是一条日志记录，给它动态加属性，格式串里就能用 %(trace_id)s 引用
        record.trace_id = current_trace_id()
        return True   # 返回 True 表示这条日志保留（返回 False 会被丢弃）


def _init_log_file():
    """首次调用时，把日志文件所在的文件夹建好（目录不存在 logging 会写文件失败）"""
    global _LOG_FILE_READY
    if not _LOG_FILE_READY:
        log_file = resolve_path(load_config()["log_file"])
        # 语法：mkdir(parents=True, exist_ok=True) 连上级目录一起建，已存在不报错
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE_READY = True


def get_logger(name: str = "agent") -> logging.Logger:
    """拿到一个日志器：name 相同时返回同一个，不会重复加 handler（否则日志会打印两遍）"""
    logger = logging.getLogger(name)

    # 语法：if logger.handlers: 说明已经配置过了，直接返回
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    _init_log_file()

    # ① 终端输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    console_handler.addFilter(_TraceFilter())      # 补 trace_id 字段
    logger.addHandler(console_handler)

    # ② 文件输出（语法：mode="a" 追加写，重启程序不会清空旧日志）
    file_handler = logging.FileHandler(resolve_path(load_config()["log_file"]), mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    file_handler.addFilter(_TraceFilter())         # 补 trace_id 字段
    logger.addHandler(file_handler)

    return logger
