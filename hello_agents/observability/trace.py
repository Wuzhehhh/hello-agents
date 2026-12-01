"""trace_id 管理 - 给每一次请求一个唯一编号，贯穿整个调用链。

为什么需要 trace_id？
当并发请求很多时，日志会混在一起。给每次请求发一个唯一编号，
让该请求产生的所有日志都带上这个编号，就能按编号「揪出」某一次
请求的完整经过（grep 这个编号即可）。

实现方式：用 Python 的 contextvars 保存「当前请求的 trace_id」，
这样同一个请求线程里，所有函数都能读到同一个编号，而不同请求
之间互不干扰。
"""

import uuid
from contextvars import ContextVar

# 用 ContextVar 保存当前请求的 trace_id（线程/异步上下文隔离）
_trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")


def new_trace_id() -> str:
    """生成一个新的 trace_id（取 uuid 前 8 位，足够区分且短）。"""
    return uuid.uuid4().hex[:8]


def set_trace_id(trace_id: str) -> None:
    """设置当前上下文的 trace_id（一次请求开始时调用一次）。"""
    _trace_id_var.set(trace_id)


def get_trace_id() -> str:
    """获取当前上下文的 trace_id（没有则为空字符串）。"""
    return _trace_id_var.get()
