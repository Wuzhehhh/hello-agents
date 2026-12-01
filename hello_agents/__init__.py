"""HelloAgents - 一个轻量、教学友好的 Agent 框架。

设计哲学：
1. 轻量 + 教学友好：只用必要库，出问题直接看框架自己的代码。
2. 基于标准 API：构建在 OpenAI 兼容接口之上，迁移零成本。
3. 统一「工具」抽象：除了 Agent 类，一切都是 Tool。

核心用法：
    from hello_agents import SimpleAgent, HelloAgentsLLM
    llm = HelloAgentsLLM()
    agent = SimpleAgent(name="AI", llm=llm, system_prompt="...")
    reply = agent.run("你好")
"""
from .core import Message, MessageRole, Config, HelloAgentsLLM, Agent
from .agents import SimpleAgent, ReActAgent, MultiAgentPipeline
from .tools import Tool, CalculatorTool, WeatherTool, KnowledgeBaseTool, AgentTool
from .evaluation import EvalCase, Evaluator, LLMJudge
from .observability import new_trace_id, set_trace_id, get_trace_id, Metrics

__all__ = [
    "Message",
    "MessageRole",
    "Config",
    "HelloAgentsLLM",
    "Agent",
    "SimpleAgent",
    "ReActAgent",
    "MultiAgentPipeline",
    "Tool",
    "CalculatorTool",
    "WeatherTool",
    "KnowledgeBaseTool",
    "AgentTool",
    "EvalCase",
    "Evaluator",
    "LLMJudge",
    "new_trace_id",
    "set_trace_id",
    "get_trace_id",
    "Metrics",
]

__version__ = "0.1.0"
