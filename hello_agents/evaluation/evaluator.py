"""评测器 - 负责跑评测集、算通过率、生成结果表。

评测体系的三要素之二：评分规则 + 跑分脚本。
Evaluator 接收一个 Agent 和一组 EvalCase，逐条调用 Agent 回答，
再用 EvalCase.check() 判对错，最后汇总成一份结果表。
"""

from typing import List, Callable, Optional

from .eval_case import EvalCase


class Evaluator:
    """把评测集喂给 Agent，自动判分并汇总结果。

    支持两种评分方式：
    - 关键词匹配（默认）：用 EvalCase.check() 判断答案里是否含关键词。
    - LLM 裁判：传入 judge（LLMJudge 实例），对每道题用 LLM 判断对错。
    """

    def __init__(self, agent, cases: List[EvalCase], judge=None):
        self.agent = agent
        self.cases = cases
        self.judge = judge  # 可选：LLMJudge 实例，None 则用关键词匹配

    def run(self, on_case: Callable[[EvalCase, str, bool], None] = None) -> dict:
        """逐条跑评测题，返回汇总结果。

        Args:
            on_case: 可选回调，每跑完一道题就调用一次（用于打印进度/日志）。
                     签名：on_case(case, answer, passed)

        Returns:
            dict，包含：总题数、通过数、通过率、每条题的明细列表。
        """
        results = []
        passed_count = 0

        for case in self.cases:
            # 每题独立运行：先清空 Agent 历史，避免上一题污染下一题
            if hasattr(self.agent, "clear_history"):
                self.agent.clear_history()

            answer = self.agent.run(case.question)

            # 选择评分方式
            if self.judge is not None and case.reference:
                # LLM 裁判：用标准答案全文判断
                ok = self.judge.judge(case.question, case.reference, answer)
            else:
                # 关键词匹配
                ok = case.check(answer)

            if ok:
                passed_count += 1

            detail = {
                "question": case.question,
                "answer": answer,
                "passed": ok,
                "category": case.category,
            }
            results.append(detail)

            if on_case:
                on_case(case, answer, ok)

        return {
            "total": len(self.cases),
            "passed": passed_count,
            "pass_rate": passed_count / len(self.cases) if self.cases else 0.0,
            "details": results,
        }

    def summary_by_category(self, details: List[dict]) -> dict:
        """按题目类型（normal/edge/adversarial）分别统计通过率。"""
        stats: dict = {}
        for d in details:
            c = d["category"]
            stats.setdefault(c, {"total": 0, "passed": 0})
            stats[c]["total"] += 1
            if d["passed"]:
                stats[c]["passed"] += 1
        for c in stats:
            stats[c]["rate"] = stats[c]["passed"] / stats[c]["total"]
        return stats
