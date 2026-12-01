"""指标统计 - 记录 Agent 的整体健康度（不看单次，看整体）。

指标和日志的区别：
- 日志：看「某一次」发生了什么（细粒度、可追溯）。
- 指标：看「整体」好不好（成功率、平均延迟、调用次数、成本）。

这里实现一个轻量级的计数器，不引入 prometheus 等重型组件，
够教学和理解原理即可。
"""

import time
from dataclasses import dataclass, field
from typing import List


@dataclass
class Metrics:
    """一次运行的累计指标。"""

    total_requests: int = 0              # 总请求数
    success_count: int = 0               # 成功次数
    total_llm_calls: int = 0             # 大模型调用总次数
    total_tool_calls: int = 0             # 工具调用总次数
    total_llm_time: float = 0.0          # 大模型累计耗时（秒）
    llm_times: List[float] = field(default_factory=list)  # 每次调用耗时，用于算 P95

    def record_request(self, success: bool) -> None:
        """记录一次请求结束。"""
        self.total_requests += 1
        if success:
            self.success_count += 1

    def record_llm_call(self, elapsed: float) -> None:
        """记录一次大模型调用（耗时秒）。"""
        self.total_llm_calls += 1
        self.total_llm_time += elapsed
        self.llm_times.append(elapsed)

    def record_tool_call(self) -> None:
        """记录一次工具调用。"""
        self.total_tool_calls += 1

    # ---------- 汇总指标 ----------

    @property
    def success_rate(self) -> float:
        """成功率（0~1）。"""
        return self.success_count / self.total_requests if self.total_requests else 0.0

    @property
    def avg_llm_latency(self) -> float:
        """大模型平均延迟（秒）。"""
        return self.total_llm_time / self.total_llm_calls if self.total_llm_calls else 0.0

    def p95_llm_latency(self) -> float:
        """大模型 P95 延迟：95% 的调用都低于这个时间。

        P95 比平均值更能反映「最坏情况」，是生产环境的关键指标。
        """
        if not self.llm_times:
            return 0.0
        sorted_times = sorted(self.llm_times)
        idx = int(len(sorted_times) * 0.95)  # 取第 95 百分位
        idx = min(idx, len(sorted_times) - 1)
        return sorted_times[idx]

    def summary(self) -> str:
        """生成一段可读的指标摘要。"""
        return (
            f"请求总数={self.total_requests}, 成功率={self.success_rate*100:.1f}%, "
            f"LLM调用={self.total_llm_calls}次, 工具调用={self.total_tool_calls}次, "
            f"平均延迟={self.avg_llm_latency:.2f}s, P95延迟={self.p95_llm_latency():.2f}s"
        )
