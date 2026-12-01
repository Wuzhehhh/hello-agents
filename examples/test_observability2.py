"""可观测性演示：trace_id + 指标统计。

展示两个能力：
1. trace_id：每个请求有唯一编号，日志能按编号区分「这是哪次请求」。
2. 指标统计：跑完一批请求后，汇总成功率、延迟、调用次数等整体健康度。

运行：python -m examples.test_observability2
"""
import logging
from dotenv import load_dotenv

from hello_agents import (
    ReActAgent,
    HelloAgentsLLM,
    CalculatorTool,
    Metrics,
)

load_dotenv()


def main() -> None:
    # 配置日志：让 trace_id 出现在日志里
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    metrics = Metrics()
    llm = HelloAgentsLLM(metrics=metrics)  # 把指标器传给 LLM，自动记录耗时/次数
    agent = ReActAgent(
        name="计算助手",
        llm=llm,
        tools=[CalculatorTool()],
        system_prompt="你是一个会调用计算器的助手，遇到计算必须先调用工具。",
    )

    # 模拟多个请求（每个都会生成自己的 trace_id）
    questions = [
        "帮我算 12 加 34",
        "帮我算 100 乘以 7",
        "帮我算 2 的 8 次方",
    ]

    print("=" * 60)
    print("三个请求依次运行，注意每条日志前面的 [编号] 都不同：")
    print("=" * 60)

    for q in questions:
        try:
            answer = agent.run(q)
            metrics.record_request(success=True)
            print(f"  回答：{answer}\n")
        except Exception:
            metrics.record_request(success=False)
            print("  （这次请求失败了）\n")

    # 打印整体指标
    print("=" * 60)
    print("【整体指标汇总】")
    print(metrics.summary())
    print("=" * 60)


if __name__ == "__main__":
    main()
