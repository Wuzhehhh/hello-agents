"""多 Agent 协作：顺序链（Chaining）流水线。

这是多 Agent 协作里最基础、最实用的模式：
把多个「各司其职」的 Agent 串成一条流水线，上一个 Agent 的输出
就是下一个 Agent 的输入，像接力赛一样一棒接一棒。

为什么比单个 Agent 好：
每个 Agent 的 system_prompt 高度聚焦，只干一件事、干到极致。
例如「写作团队」：
    研究员（查资料）→ 写手（写初稿）→ 校对（润色改进）
"""

from typing import List, Optional

from ..core.agent import Agent


class MultiAgentPipeline:
    """多 Agent 顺序流水线。

    用法：
        pipeline = MultiAgentPipeline([研究员, 写手, 校对])
        result = pipeline.run("写一篇关于AI的文章")
    """

    def __init__(self, agents: List[Agent]):
        if not agents:
            raise ValueError("流水线至少需要一个 Agent")
        self.agents = agents

    def run(self, input_text: str) -> str:
        """按顺序执行流水线，返回最后一个 Agent 的输出。

        每个 Agent 的输入 = 上一个 Agent 的输出。
        """
        current = input_text
        for agent in self.agents:
            print(f"\n  ── 步骤：{agent.name} 开始工作 ──")
            current = agent.run(current)
            print(f"  ── 步骤：{agent.name} 完成 ──")
        return current
