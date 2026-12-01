"""评测升级演示：LLM 裁判（LLM-as-Judge）。

对比两种评分方式的区别：
1. 关键词匹配：只能判断"答案里有没有某个词"，遇到开放题直接抓瞎。
2. LLM 裁判：用另一个 LLM 判断"答案意思对不对"，能评开放题。

演示内容：三道开放题（没有固定标准答案），展示：
- 关键词匹配为什么判不了这类题
- LLM 裁判怎么正确判断

运行：python -m examples.test_llm_judge
"""
from dotenv import load_dotenv

from hello_agents import SimpleAgent, HelloAgentsLLM, EvalCase, Evaluator, LLMJudge

load_dotenv()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # 一个"写作助手" Agent，回答开放题
    writer = SimpleAgent(
        name="写作助手",
        llm=llm,
        system_prompt="你是一个写作助手，回答要完整、贴切，直接给出答案。",
    )

    # 三道开放题：没有唯一标准答案，但"意思"有明确要求
    open_cases = [
        EvalCase(
            "写一句关于秋天的优美句子。",
            [],  # 关键词匹配无法描述"什么是优美的秋天句子"
            "normal",
            reference="句子应描写秋天，且富有文学性、画面感，不能是无关内容。",
        ),
        EvalCase(
            "用一句话解释什么是人工智能。",
            [],
            "normal",
            reference="应把人工智能解释为让机器模拟/实现人类智能的技术或系统，意思正确即可。",
        ),
        EvalCase(
            "给我三个提高学习效率的建议。",
            [],
            "normal",
            reference="应给出三条关于提高学习效率的具体、合理的建议，缺一条或跑题都不算对。",
        ),
    ]

    # ---------- 先让 Agent 回答一遍，看看答案质量 ----------
    print("=" * 60)
    print("【第一步】Agent 对三道开放题的回答")
    print("=" * 60)
    answers = []
    for c in open_cases:
        writer.clear_history()
        ans = writer.run(c.question)
        answers.append(ans)
        print(f"\n问题：{c.question}")
        print(f"回答：{ans}")
        print("-" * 60)

    # ---------- 对比：关键词匹配 vs LLM 裁判 ----------
    print("\n" + "=" * 60)
    print("【第二步】关键词匹配（expected 为空 → 全都判错）")
    print("=" * 60)
    for c, ans in zip(open_cases, answers):
        ok = c.check(ans)  # expected 是空列表，check 一定返回 False
        print(f"{'✅' if ok else '❌'} {c.question}  →  关键词匹配判定：{'对' if ok else '错（因为 expected 为空，无法匹配）'}")

    print("\n" + "=" * 60)
    print("【第三步】LLM 裁判（真正判断答案意思对不对）")
    print("=" * 60)
    judge = LLMJudge(llm)
    for c, ans in zip(open_cases, answers):
        ok = judge.judge(c.question, c.reference, ans)
        print(f"{'✅' if ok else '❌'} {c.question}  →  LLM 裁判判定：{'对' if ok else '错'}")


if __name__ == "__main__":
    main()
