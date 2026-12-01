"""AgentTool：把任意 Agent 包装成一个 Tool。

这是多 Agent 协作里「一主多从（Orchestrator-Workers）」模式的关键：
主管（Orchestrator）不亲自干活，而是把每个「工人 Agent」包装成
一个工具。当主管判断某个子任务该交给谁时，就「调用」对应的工人
工具，工人干完活，结果返回给主管汇总。

这体现了框架的核心哲学——「除了 Agent 类，一切都是 Tool」的
极致：连「调用另一个 Agent」这件事，也是「调用一个 Tool」。
"""

import re

from ...core.agent import Agent
from ..base import Tool


class AgentTool(Tool):
    """把 Agent 包装成 Tool，供其他 Agent（主管）调用。

    Agent 的 run() 接收一个文本输入、返回一个文本输出，
    天然符合「工具」的接口，所以包装非常自然。
    """

    def __init__(self, agent: Agent, description: str, tool_name: str | None = None):
        self._agent = agent
        # 工具名必须是合法的英文/数字/下划线/连字符（OpenAI 规范），
        # 中文名不能直接用作工具名，所以把中文名放进描述里。
        # 工具名优先用调用方传入的 tool_name，否则用类名兜底。
        self.name = tool_name or self._make_valid_name(agent)
        self.description = f"[{agent.name}] {description}"

        # 参数：包装后的工具只接收一个参数 task（要交给工人的任务）
        self.parameters = {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "要交给这个工人 Agent 完成的任务描述",
                }
            },
            "required": ["task"],
        }

    @staticmethod
    def _make_valid_name(agent: Agent) -> str:
        """生成一个合法的工具名。

        OpenAI 规定工具名只能匹配 ^[a-zA-Z0-9_-]+$，
        所以用工人 Agent 的类名（英文）+ 下划线拼接，
        保证唯一且合法。
        """
        base = agent.__class__.__name__.lower()
        base = re.sub(r"[^a-z0-9_]+", "_", base).strip("_") or "worker"
        return f"worker_{base}"

    def run(self, task: str) -> str:
        """调用被包装的 Agent 去完成任务。"""
        return self._agent.run(task)
