"""RAG Agent 演示：带知识库的 Agent。

把「语义检索」做成工具，挂到 ReActAgent 上。
Agent 遇到知识库里的问题，会主动调用 search_knowledge_base 查资料，
再基于资料回答——这就是「检索增强的 Agent」。

运行前注意：首次加载嵌入模型需联网或走镜像，之后可离线。
运行：python -m examples.test_rag_agent
"""
import os

# 强制离线模式：让嵌入模型读取本地缓存，避免联网访问 HuggingFace 失败。
# 设置后，在 PyCharm 里点运行（绿色三角）即可直接跑通。
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv

from hello_agents import ReActAgent, HelloAgentsLLM, KnowledgeBaseTool

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 模拟一个「公司内部知识库」，内容是大模型原本不知道的
    company_knowledge = [
        "公司年假政策：员工每年享有 10 天带薪年假，工龄满 5 年额外加 5 天。",
        "公司办公地点在深圳市南山区科技园。",
        "公司成立于 2015 年，主要业务是人工智能软件开发。",
        "员工每月最后一个工作日发工资。",
        "公司的创始人叫李明，毕业于清华大学计算机系。",
    ]

    print("正在加载知识库（首次需下载模型，请稍候）...")
    kb_tool = KnowledgeBaseTool(knowledge=company_knowledge, top_k=2)

    # 创建带知识库工具的 Agent
    agent = ReActAgent(
        name="公司客服助手",
        llm=llm,
        tools=[kb_tool],
        system_prompt=(
            "你是公司的客服助手。回答关于公司的问题时，"
            "必须先调用 search_knowledge_base 工具查资料，"
            "再根据查到的资料回答，不要凭空编造。"
            "如果知识库里没有相关信息，就诚实地说「知识库中没有相关信息」。"
        ),
    )

    # 问一些「只有知识库里才有」的问题
    questions = [
        "我们公司年假是怎么规定的？",
        "公司创始人是谁？",
        "公司在哪里办公？",
    ]

    for q in questions:
        print("=" * 50)
        print(f"用户：{q}")
        print("-" * 50)
        answer = agent.run(q)
        print(f"AI：{answer}")
    print("=" * 50)


if __name__ == "__main__":
    main()
