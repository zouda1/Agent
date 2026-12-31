# =============================================================
# 埋点/可观测性工具（utils/telemetry.py）
#
# 企业里说的"可观测性"最基础的三件事：
#   ① trace_id  一次用户提问 = 一条链路，日志里全带同一个编号，方便串起来看
#   ② 耗时      这轮模型想了几秒？工具跑了几秒？
#   ③ token 数  这轮花了多少 token（=多少钱）
#
# 实现原理（很简单）：
#   - 用 contextvars.ContextVar 存"当前这一轮的统计对象"，它在"同一次请求/线程"里到处可取
#   - ReactAgent 每次提问前 start_trace()，提问结束后把汇总结果打出来
#   - 中间件里随时 current_trace() 拿到它，把 耗时/token 累加进去
#   - 日志格式里带 trace_id（见 utils/logger_handler.py），每条日志自动带编号
# =============================================================
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field


# 语法：@dataclass 自动生成 __init__ 等方法，写数据类最省事
@dataclass
class TraceMetrics:
    """一轮提问的统计信息（贯穿整条链路）"""
    session_id: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started_at: float = field(default_factory=time.time)

    # ---- 模型侧 ----
    model_calls: int = 0                 # 模型被调用了几次（一个 ReAct 循环可能调用多次）
    input_tokens: int = 0                # 累计输入 token
    output_tokens: int = 0               # 累计输出 token
    model_seconds: float = 0.0           # 模型累计耗时
    model_started_at: float | None = None  # 当前这一次模型调用的开始时间（内部用）

    # ---- 工具侧 ----
    tool_calls: int = 0
    tool_seconds: float = 0.0

    @property
    def total_seconds(self) -> float:
        """这轮提问从开始到现在一共过了多少秒"""
        return time.time() - self.started_at

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# 语法：ContextVar 可以理解成"每个线程/协程各有一份的全局变量"
#      在这里存"当前正在处理的这一轮统计对象"，没开始追踪时是 None
_current_trace: ContextVar[TraceMetrics | None] = ContextVar("current_trace", default=None)


def start_trace(session_id: str) -> TraceMetrics:
    """开始追踪一轮提问：创建统计对象并放进 ContextVar"""
    metrics = TraceMetrics(session_id=session_id)
    _current_trace.set(metrics)
    return metrics


def end_trace() -> None:
    """结束追踪：把 ContextVar 清空（避免影响下一次提问）"""
    _current_trace.set(None)


def current_trace() -> TraceMetrics | None:
    """取当前这一轮的统计对象（中间件里用；没有追踪时返回 None）"""
    return _current_trace.get()


def current_trace_id() -> str:
    """取当前 trace_id；没有在追踪时返回 "-"（给日志格式用）"""
    metrics = _current_trace.get()
    return metrics.trace_id if metrics else "-"
