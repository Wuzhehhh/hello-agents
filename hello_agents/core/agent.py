"""Agent base class - 所有 Agent 的抽象基类。

Agent 是整个框架的顶层抽象，定义了所有 Agent 应具备的共同
行为与属性，但不关心具体实现。通过 abc 抽象基类模块，
强制所有具体 Agent（SimpleAgent、ReActAgent 等）遵循统一接口。
"""
from abc import ABC, abstractmethod
from typing import Optional, List

from .message import Message
from .llm import HelloAgentsLLM
from .config import Config


class Agent(ABC):
    """Agent 抽象基类。

    定义了 Agent 的核心依赖（name / llm / system_prompt / config）
    与统一的历史管理方法，并通过 @abstractmethod 强制子类实现 run()。

    不能直接实例化本类，必须继承并实现 run 方法。
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: List[Message] = []

    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """运行 Agent 的统一入口。所有子类必须实现此方法。"""
        raise NotImplementedError

    def add_message(self, message: Message):
        """向历史记录中添加一条消息。"""
        self._history.append(message)

    def clear_history(self):
        """清空历史记录。"""
        self._history.clear()

    def get_history(self) -> List[Message]:
        """返回历史记录的副本（避免外部直接修改内部列表）。"""
        return self._history.copy()

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"
