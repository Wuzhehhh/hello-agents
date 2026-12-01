"""可观测性演示：给 Agent 加日志后，跑一次看真实日志输出。

展示：给 ReActAgent 和 LLM 加上正式日志后，
一次请求的完整"可观测"过程长什么样。

运行：python -m examples.test_observability
"""
import logging

from dotenv import load_dotenv

from hello_agents import ReActAgent, HelloAgentsLLM, CalculatorTool

load_dotenv()


def main() -> None:
    # 配置日志格式：时间 + 级别 + 模块名 + 消息
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    llm = HelloAgentsLLM()
    agent = ReActAgent(
        name="计算助手",
        llm=llm,
        tools=[CalculatorTool()],
        system_prompt="你是一个会调用计算器的助手，遇到计算必须先调用工具。",
    )

    print("=" * 60)
    print("下面是一次 Agent 请求的完整日志（可观测）过程：")
    print("=" * 60)

    answer = agent.run("帮我算 1234 乘以 5678")

    print("=" * 60)
    print(f"最终回答：{answer}")


if __name__ == "__main__":
    main()
