"""HelloAgents 框架快速体验脚本。

运行前准备：
1. 复制 .env.example 为 .env，填入你的 DEEPSEEK_API_KEY
2. 安装依赖：pip install openai pydantic python-dotenv

运行：
    python examples/quick_start.py
"""
from dotenv import load_dotenv

from hello_agents import SimpleAgent, HelloAgentsLLM

# 加载 .env 里的环境变量
load_dotenv()


def main() -> None:
    # 创建 LLM 实例 —— 框架自动检测提供商（DeepSeek）
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 创建 SimpleAgent
    agent = SimpleAgent(
        name="AI 助手",
        llm=llm,
        system_prompt="你是一个乐于助人的 AI 助手，回答要简洁清晰。",
    )

    # 第一轮对话
    print("=" * 40)
    reply = agent.run("你好，请用一句话介绍你自己。")
    print(f"AI: {reply}\n")

    # 第二轮对话（验证历史记忆是否生效）
    print("=" * 40)
    reply = agent.run("我上一句话问了你什么？")
    print(f"AI: {reply}\n")

    # 查看历史消息数量
    print("=" * 40)
    print(f"历史消息条数：{len(agent.get_history())}")
    for msg in agent.get_history():
        print(f"  {msg}")


if __name__ == "__main__":
    main()
