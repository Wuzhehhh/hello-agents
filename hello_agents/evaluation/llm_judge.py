"""LLM 裁判（LLM-as-Judge）：用另一个大模型来判断答案对不对。

为什么要它？
关键词匹配只能判断"答案里有没有某个词"，判断不了"答案意思对不对"。
遇到开放题（如"写一句秋天的句子"）根本没有固定关键词可匹配，
这时就需要一个 LLM 来读「问题 + 标准答案 + 模型回答」，判断对错。

设计要点：
1. 裁判模型和被评测的模型可以相同，也可以不同（用更强的模型当裁判更公正）。
2. 裁判提示词要明确"意思对就算对，不抠字眼、不纠结措辞"，
   否则容易把"表达不同但意思正确"的答案误判成错。
3. 裁判只输出两种结果：正确 / 错误（尽量别让它自由发挥）。
"""

from typing import Optional

from ..core.llm import HelloAgentsLLM


class LLMJudge:
    """用 LLM 判断「模型回答」是否达到「标准答案」的要求。"""

    # 裁判的系统提示词：明确角色、规则、输出格式
    JUDGE_PROMPT = (
        "你是一个严格的判分裁判。我会给你一个【问题】、一个【标准答案】、"
        "和一个【模型回答】。请你判断：模型回答是否正确、是否满足标准答案的要求。\n\n"
        "判分规则：\n"
        "1. 只要模型回答的【意思】与标准答案一致，就算正确，不要纠结措辞、"
        "标点、格式差异（例如 7006652 和 7,006,652 算一样）。\n"
        "2. 如果标准答案要求模型给出某个事实/数字，而模型回答缺失或错误，判为错误。\n"
        "3. 如果标准答案是『应表示不知道/无法回答』，而模型编造了答案，判为错误。\n\n"
        "请只输出一个词：『正确』或『错误』，不要输出任何其他内容。"
    )

    def __init__(self, llm: HelloAgentsLLM):
        self.llm = llm

    def judge(self, question: str, expected: str, answer: str) -> bool:
        """判断 answer 是否满足 expected 的要求，返回 True/False。

        Args:
            question: 原问题
            expected: 标准答案（或期望的事实/要求，纯文本）
            answer: 模型给出的回答
        """
        messages = [
            {"role": "system", "content": self.JUDGE_PROMPT},
            {
                "role": "user",
                "content": (
                    f"【问题】{question}\n"
                    f"【标准答案】{expected}\n"
                    f"【模型回答】{answer}\n"
                ),
            },
        ]
        # 裁判也要低温度，保证判分稳定
        verdict = (self.llm.invoke(messages, temperature=0.0) or "").strip()

        # 解析：只要含"正确"就判对，含"错误"就判错
        if "错误" in verdict:
            return False
        if "正确" in verdict:
            return True
        # 模型没按要求只输出"正确/错误"，兜底：无法解析时保守判错
        return False
