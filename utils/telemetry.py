# 遥测工具（utils/telemetry.py）
#
# 一轮提问 = 一个 trace：trace_id + 耗时 + token 统计，用 ContextVar 存当前统计对象；
# 中间件里 current_trace() 累加，日志格式里自动带 trace_id。
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field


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
