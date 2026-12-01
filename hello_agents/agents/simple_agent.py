"""SimpleAgent - 最基本的对话 Agent 实现。

SimpleAgent 是框架中最简单、最直观的 Agent，只做一件事：
把「系统提示词 + 历史消息 + 当前用户输入」组装好，调用一次
大模型，返回回复。它是理解整个框架运行机制的起点。

本章先实现「纯对话」版本（不涉及工具调用），
工具调用能力将在后续章节（7.5 工具系统）加入。
"""
from typing import Optional

from ..core.message import Message
from ..core.llm import HelloAgentsLLM
from ..core.config import Config
from ..core.agent import Agent


class SimpleAgent(Agent):
    """简单对话 Agent。

    职责单一：组织消息 → 调用 LLM → 记录历史 → 返回回复。
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
    ):
        super().__init__(name, llm, system_prompt, config)

    def run(self, input_text: str, **kwargs) -> str:
        """运行一次对话：组装消息，调用模型，返回回复。

        Args:
            input_text: 用户输入文本

        Returns:
            模型的回复文本
        """
        # 1. 组装消息列表（OpenAI 格式）
        messages = []

        # 2. 若有系统提示词，放到最前面
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # 3. 加入历史消息（让模型知道之前的对话）
        for msg in self._history:
            messages.append(msg.to_dict())

        # 4. 加入当前用户输入
        messages.append({"role": "user", "content": input_text})

        # 5. 调用大模型
        response = self.llm.invoke(messages)

        # 6. 记录本次对话到历史
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response, "assistant"))

        # 7. 返回回复
        return response
