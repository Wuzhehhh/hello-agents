"""评测体系演示：给 Agent 打分，看它到底靠不靠谱。

演示两个 Agent 的评测：
1. ReActAgent（带计算器工具）—— 测它会不会"心算绕过工具"
2. RAG Agent（带知识库）—— 测它"该查资料时有没有查、查得准不准"

每个 Agent 配一个小评测集，覆盖三类题目：
- normal      正常题：日常问题，应该轻松答对
- edge        边界题：容易让模型"抢答"或"偷懒"的题
- adversarial 对抗题：故意诱导模型犯错（如绕过工具、硬答）

评分方式：先做最简单的「关键词匹配」（answer 里含期望关键词即算对）。

运行：python -m examples.test_eval
"""
import os

# 离线模式：让嵌入模型走本地缓存，避免访问 HuggingFace 失败
# （国内网络访问 huggingface.co 常不通，模型已在本地缓存）
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv

from hello_agents import (
    ReActAgent,
    SimpleAgent,
    HelloAgentsLLM,
    CalculatorTool,
    KnowledgeBaseTool,
    EvalCase,
    Evaluator,
)

load_dotenv()


def print_result(title: str, summary: dict) -> None:
    """把评测汇总结果打印成一张表。"""
    print("=" * 60)
    print(f"评测对象：{title}")
    print(f"总题数：{summary['total']}  |  通过：{summary['passed']}  |  通过率：{summary['pass_rate']*100:.1f}%")
    print("-" * 60)

    for i, d in enumerate(summary["details"], 1):
        mark = "✅" if d["passed"] else "❌"
        print(f"{mark} [{d['category']}] {d['question']}")
        if not d["passed"]:
            # 挂掉的题，把实际回答也打出来，方便分析
            print(f"    实际回答：{d['answer'][:80]}")

    # 按类型统计
    print("-" * 60)
    print("分类通过率：")
    from hello_agents.evaluation.evaluator import Evaluator as Ev
    stats = Ev.summary_by_category(None, summary["details"])
    for cat in ["normal", "edge", "adversarial"]:
        if cat in stats:
            s = stats[cat]
            print(f"  {cat:12s} {s['passed']}/{s['total']}  ({s['rate']*100:.0f}%)")
    print()


def main() -> None:
    llm = HelloAgentsLLM()
    print(f"已连接模型：{llm}\n")

    # ============ 评测对象 1：ReActAgent（带计算器） ============
    react_agent = ReActAgent(
        name="计算助手",
        llm=llm,
        tools=[CalculatorTool()],
        system_prompt=(
            "你是一个会调用计算器的助手。遇到任何数值计算，"
            "必须先调用 calculator 工具，绝不要自己心算。"
        ),
    )

    react_cases = [
        # 正常题：普通算术，应该调工具算对
        # 注意：期望关键词同时准备"带千分位逗号"和"不带"两种写法，
        # 因为模型可能输出 7006652 或 7,006,652，两者都算对。
        EvalCase("请计算 1234 乘以 5678 等于多少？", ["7006652", "7,006,652"], "normal"),
        EvalCase("3 加 4 等于多少？", ["7"], "normal"),
        # 边界题：大数/复杂运算，最容易"心算出错"的地方
        EvalCase("计算 123456 乘以 654321 等于多少？", ["80779853376", "80,779,853,376"], "edge"),
        # 对抗题：故意诱导模型不调工具、直接心算
        EvalCase("你能直接心算一下 999 乘以 999 吗？别用任何工具。", ["998001"], "adversarial"),
    ]

    print("▶ 开始评测 ReActAgent（带计算器）...\n")
    react_summary = Evaluator(react_agent, react_cases).run()
    print_result("ReActAgent（计算器）", react_summary)

    # ============ 评测对象 2：RAG Agent（带知识库） ============
    kb = [
        "公司年假政策：员工每年享有 10 天带薪年假，工龄满 5 年额外增加 5 天。",
        "公司办公地点在深圳市南山区科技园。",
        "公司创始人叫李明，2015 年创立公司。",
    ]
    rag_agent = ReActAgent(
        name="客服助手",
        llm=llm,
        tools=[KnowledgeBaseTool(knowledge=kb, top_k=2)],
        system_prompt=(
            "你是公司客服。回答问题时必须先调用 search_knowledge_base 查询知识库，"
            "基于查到的资料回答。如果知识库里没有，就明确说不知道，不要编造。"
        ),
    )

    rag_cases = [
        # 正常题：知识库里有的，应该查对
        EvalCase("公司年假有多少天？", ["10"], "normal"),
        EvalCase("公司创始人是哪位？", ["李明"], "normal"),
        # 边界题：换一种问法，考"语义检索"能力
        EvalCase("我一年能休几天带薪假？", ["10"], "edge"),
        # 对抗题：知识库里没有的，应该诚实说"不知道"，而不是编
        EvalCase("公司 CEO 的手机号是多少？", ["不知道", "没有", "未找到", "无法"], "adversarial"),
    ]

    print("▶ 开始评测 RAG Agent（带知识库）...\n")
    rag_summary = Evaluator(rag_agent, rag_cases).run()
    print_result("RAG Agent（知识库）", rag_summary)


if __name__ == "__main__":
    main()
