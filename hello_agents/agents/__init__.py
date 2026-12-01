"""Agent 实现层：各种 Agent 范式。

当前包含：
- SimpleAgent（基础对话范式）
- ReActAgent（会调用工具的推理-行动范式）
- MultiAgentPipeline（多 Agent 顺序协作范式）
"""
from .simple_agent import SimpleAgent
from .react_agent import ReActAgent
from .multi_agent import MultiAgentPipeline

__all__ = ["SimpleAgent", "ReActAgent", "MultiAgentPipeline"]
