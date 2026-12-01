"""多工具演示：Agent 同时拥有「计算器」和「天气」两个工具，
能够根据问题内容，自己判断该调用哪个工具。

运行：
    python -m examples.test_multi_tool
"""
from dotenv import load_dotenv

from hello_agents import ReActAgent, HelloAgentsLLM, CalculatorTool, WeatherTool

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 一个 Agent 同时挂两个工具
    agent = ReActAgent(
        name="全能助手",
        llm=llm,
        tools=[CalculatorTool(), WeatherTool()],
        system_prompt=(
            "你是一个全能助手，有两个工具可用：\n"
            "1. calculator：做数学计算\n"
            "2. get_weather：查城市天气\n"
            "请根据用户问题，自己判断该用哪个工具。涉及计算就用 calculator，"
            "涉及天气就用 get_weather。"
        ),
    )

    # 三个不同的问题，考验 Agent 的「工具选择」能力
    questions = [
        "北京今天天气怎么样？",
        "帮我算一下 9876 加 5432 等于多少？",
        "上海天气如何？顺便算算 100 的平方是多少？",
    ]

    for q in questions:
        print("=" * 40)
        print(f"用户：{q}")
        print("-" * 40)
        answer = agent.run(q)
        print(f"AI：{answer}")
    print("=" * 40)


if __name__ == "__main__":
    main()
