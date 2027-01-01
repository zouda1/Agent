# 日志工具（logger_handler.py）
#
# get_logger(name)：控制台 + data/logs/agent.log 双输出；
# 每条日志由 _TraceFilter 自动补上当前 trace_id（见 utils/telemetry.py）。
import logging

from utils.config_handler import load_config
from utils.path_tool import resolve_path
from utils.telemetry import current_trace_id

# 日志格式：时间 | 级别 | trace号 | 模块名 | 内容
# %(trace_id)s 不是 logging 自带字段，是下面 _TraceFilter 动态塞进去的
_TRACE_FIELD = "%(asctime)s | %(levelname)s | trace=%(trace_id)s | %(name)s | %(message)s"
_LOG_FORMAT = _TRACE_FIELD
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_LOG_FILE_READY = False


class _TraceFilter(logging.Filter):
    """日志过滤器：给每条日志记录补上"当前 trace_id"字段

    风格：企业里叫 MDC/请求链路ID，配置类日志改一下就能知道是哪个请求打的
    """

    def filter(self, record):
        record.trace_id = current_trace_id()
        return True   # 返回 True 表示这条日志保留（返回 False 会被丢弃）


def _init_log_file():
    """首次调用时，把日志文件所在的文件夹建好（目录不存在 logging 会写文件失败）"""
    global _LOG_FILE_READY
    if not _LOG_FILE_READY:
        log_file = resolve_path(load_config()["log_file"])
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE_READY = True


def get_logger(name: str = "agent") -> logging.Logger:
    """拿到一个日志器：name 相同时返回同一个，不会重复加 handler（否则日志会打印两遍）"""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    _init_log_file()

    # ① 终端输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    console_handler.addFilter(_TraceFilter())      # 补 trace_id 字段
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(resolve_path(load_config()["log_file"]), mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    file_handler.addFilter(_TraceFilter())         # 补 trace_id 字段
    logger.addHandler(file_handler)

    return logger
