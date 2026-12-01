"""多 Agent 协作演示：写作团队（顺序链）。

三个 Agent 接力完成一篇文章：
1. 研究员（Researcher）：列出主题相关的要点和素材
2. 写手（Writer）：把要点写成一篇完整初稿
3. 校对（Editor）：检查、润色、改进初稿

运行：python -m examples.test_multi_agent
"""
from dotenv import load_dotenv

from hello_agents import SimpleAgent, HelloAgentsLLM, MultiAgentPipeline

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 1. 研究员：负责搜集要点
    researcher = SimpleAgent(
        name="研究员",
        llm=llm,
        system_prompt=(
            "你是一名研究员。给定一个主题，请列出 3-4 个最重要的要点或事实，"
            "作为后续写作的素材。只输出要点，不要写完整文章。"
        ),
    )

    # 2. 写手：负责把要点写成文章
    writer = SimpleAgent(
        name="写手",
        llm=llm,
        system_prompt=(
            "你是一名写手。给定一些要点素材，请把它们扩展成一篇结构清晰、"
            "语言流畅的短文（150 字左右），有开头、正文、结尾。"
        ),
    )

    # 3. 校对：负责检查和润色
    editor = SimpleAgent(
        name="校对",
        llm=llm,
        system_prompt=(
            "你是一名编辑。给定一篇文章，请检查有没有语病、逻辑问题，"
            "并做润色改进，输出修改后的最终版本。"
        ),
    )

    # 把三个 Agent 串成流水线
    pipeline = MultiAgentPipeline([researcher, writer, editor])

    topic = "为什么人工智能需要大量数据？"

    print("=" * 55)
    print(f"任务：写一篇关于「{topic}」的短文")
    print("=" * 55)

    final_result = pipeline.run(topic)

    print("\n" + "=" * 55)
    print("最终成品：")
    print("=" * 55)
    print(final_result)


if __name__ == "__main__":
    main()
