"""ReActAgent 演示：验证 Agent 会自动调用计算器工具。

运行：
    python -m examples.test_react
"""
from dotenv import load_dotenv

from hello_agents import ReActAgent, HelloAgentsLLM, CalculatorTool

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 创建一个「会算数」的 Agent
    agent = ReActAgent(
        name="数学助手",
        llm=llm,
        tools=[CalculatorTool()],
        system_prompt=(
            "你是一个数学助手。凡是涉及数值计算、单位换算、公式代入的问题，"
            "必须先调用 calculator 工具得出准确结果，绝对不要自己心算。"
        ),
    )

    # 一道故意让模型「心算容易错」的题
    question = "请计算 12345 乘以 67890 等于多少？"

    print("=" * 40)
    print(f"用户：{question}")
    print("=" * 40)
    answer = agent.run(question)
    print(f"AI：{answer}")
    print("=" * 40)


if __name__ == "__main__":
    main()
