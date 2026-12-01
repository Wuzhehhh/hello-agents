"""评测题数据结构 - 定义一道评测题长什么样。

评测体系的三要素之一：评测集（题目）。每道题包含：
    - question      用户提问
    - expected      期望答案里必须出现的"关键词"（用来判对错）
    - category      题目类型（正常 / 边界 / 对抗）
    - match_mode    判定方式（contains=含关键词 / exact=精确相等）

设计思想：先做最简单的「关键词匹配」评分，跑通最小闭环，
后续再扩展「LLM 裁判」等更复杂的评分方式。
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EvalCase:
    """一道评测题。"""

    question: str                      # 用户提问
    expected: List[str]                # 期望答案里应包含的关键词（命中任一即可算对）
    category: str = "normal"           # 题目类型：normal / edge / adversarial
    match_mode: str = "contains"       # 判定方式：contains（含关键词）/ exact（精确相等）
    tags: List[str] = field(default_factory=list)  # 附加标签，便于分组统计
    reference: Optional[str] = None    # 标准答案全文（供 LLM 裁判使用；关键词匹配用不到）

    def check(self, answer: str) -> bool:
        """根据 answer 判断这道题是否通过。

        - contains 模式：answer 里只要出现 expected 中【任意一个】关键词就算对。
        - exact 模式：answer 去除首尾空白后，必须和 expected[0] 完全相等。
        """
        answer = (answer or "").strip()
        if self.match_mode == "exact":
            return answer == (self.expected[0] if self.expected else "")

        # 默认 contains 模式：大小写不敏感，命中任一关键词即通过
        lowered = answer.lower()
        return any(kw.lower() in lowered for kw in self.expected)
