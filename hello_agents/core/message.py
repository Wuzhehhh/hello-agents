"""Message system - 框架内统一的对话消息格式。

Message 是 Agent 与模型之间传递信息的最小载体。
它把「角色 + 内容」封装成一个对象，并提供了 to_dict() 方法
将内部对象转换为 OpenAI API 兼容的字典格式。
设计原则：内部丰富，外部兼容。
"""
from typing import Optional, Dict, Any, Literal
from datetime import datetime

from pydantic import BaseModel

# 定义消息角色类型，限制其取值只能为这四种
# 这四种角色直接对应 OpenAI API 规范，保证类型安全
MessageRole = Literal["user", "assistant", "system", "tool"]


class Message(BaseModel):
    """消息类：表示 Agent 与模型对话中的一条消息。

    Attributes:
        content: 消息文本内容
        role: 消息角色（user / assistant / system / tool）
        timestamp: 消息产生时间（用于日志与追踪）
        metadata: 额外元数据（预留扩展空间）
    """

    content: str
    role: MessageRole
    timestamp: datetime = None
    metadata: Optional[Dict[str, Any]] = None

    def __init__(self, content: str, role: MessageRole, **kwargs):
        """初始化消息对象。

        若未显式传入 timestamp，则默认为当前时间；
        若未传入 metadata，则默认为空字典。
        """
        super().__init__(
            content=content,
            role=role,
            timestamp=kwargs.get("timestamp", datetime.now()),
            metadata=kwargs.get("metadata", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为 OpenAI API 兼容的字典格式。

        OpenAI API 只需要 role 和 content 两个字段，
        timestamp 与 metadata 是框架内部使用的信息，不外传。
        """
        return {
            "role": self.role,
            "content": self.content,
        }

    def __str__(self) -> str:
        """便于打印调试，格式为 [角色] 内容。"""
        return f"[{self.role}] {self.content}"
