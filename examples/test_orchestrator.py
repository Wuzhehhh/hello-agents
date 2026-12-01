"""多 Agent 协作演示：一主多从（Orchestrator-Workers）。

一个「主管（Orchestrator）」带着三个不同专长的「工人（Worker）」：
- 数学专家：擅长算数
- 语文专家：擅长写作和表达
- 翻译专家：擅长中英互译

主管根据用户的任务，自己判断该派哪个（或哪些）工人，然后汇总结果。

运行：python -m examples.test_orchestrator
"""
from dotenv import load_dotenv

from hello_agents import (
    ReActAgent,
    SimpleAgent,
    HelloAgentsLLM,
    AgentTool,
)

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # ---------- 三个工人（各有专长） ----------

    math_worker = SimpleAgent(
        name="数学专家",
        llm=llm,
        system_prompt="你是数学专家，擅长解答数学计算和数学问题，直接给出答案。",
    )

    writing_worker = SimpleAgent(
        name="语文专家",
        llm=llm,
        system_prompt="你是语文专家，擅长写作、润色文字、回答文科类问题，直接给出结果。",
    )

    translate_worker = SimpleAgent(
        name="翻译专家",
        llm=llm,
        system_prompt="你是翻译专家，擅长中英文互译，直接给出翻译结果，不要解释。",
    )

    # ---------- 把三个工人包装成工具 ----------

    tools = [
        AgentTool(math_worker, "擅长数学计算，遇到数学题时调用它。", tool_name="math_expert"),
        AgentTool(writing_worker, "擅长写作和文科问题，遇到写作、润色、文科题时调用它。", tool_name="writing_expert"),
        AgentTool(translate_worker, "擅长中英互译，遇到翻译需求时调用它。", tool_name="translate_expert"),
    ]

    # ---------- 主管 ----------

    orchestrator = ReActAgent(
        name="主管",
        llm=llm,
        tools=tools,
        system_prompt=(
            "你是一个团队主管，手下有三个专家：数学专家、语文专家、翻译专家。"
            "请根据用户的任务，判断该派哪个专家去完成，调用对应的工具，"
            "然后汇总专家的结果，给出最终答复。如果任务需要多个专家，就都调用。"
        ),
    )

    # ---------- 几个不同领域的任务，考验主管的「派工」能力 ----------

    tasks = [
        "请帮我算一下 1234 乘以 5678 等于多少？",
        "把「人工智能正在改变世界」翻译成英文。",
        "写一句关于秋天的优美句子。",
    ]

    for t in tasks:
        print("=" * 55)
        print(f"用户：{t}")
        print("-" * 55)
        answer = orchestrator.run(t)
        print(f"\n最终答复：{answer}")
    print("=" * 55)


if __name__ == "__main__":
    main()
