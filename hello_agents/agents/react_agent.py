"""ReActAgent - 会调用工具的 Agent。

ReAct = Reasoning（推理） + Acting（行动）。
与 SimpleAgent 的「一问一答」不同，ReActAgent 实现了完整的循环：
    Thought（思考）→ Action（调用工具）→ Observation（观察结果）→ 反复 → 最终回答

工作流程：
1. 把用户问题 + 工具说明一起发给大模型
2. 大模型判断：需要工具就返回 tool_calls，不需要就直接回答
3. 若返回 tool_calls：真正执行对应工具，把结果作为 Observation 喂回模型
4. 重复 2-3，直到模型给出最终文本回答
"""

import json
import logging
from typing import List, Dict, Any, Optional

from ..core.message import Message
from ..core.llm import HelloAgentsLLM
from ..core.config import Config
from ..core.agent import Agent
from ..tools.base import Tool
from ..observability.trace import new_trace_id, set_trace_id, get_trace_id

logger = logging.getLogger("hello_agents.react")


class ReActAgent(Agent):
    """具备工具调用能力的 Agent。

    持有若干工具（Tool），能在推理过程中自动选择并调用它们。
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        tools: Optional[List[Tool]] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 5,
    ):
        super().__init__(name, llm, system_prompt, config)
        self.tools: List[Tool] = tools or []
        self.max_steps = max_steps  # 最多循环几次，防止死循环

    # ---------- 工具管理 ----------

    def add_tool(self, tool: Tool):
        """添加一个工具。"""
        self.tools.append(tool)

    def _tool_map(self) -> Dict[str, Tool]:
        """返回 {工具名: 工具对象} 的映射，方便按名字查找。"""
        return {tool.name: tool for tool in self.tools}

    def _tool_schemas(self) -> List[Dict[str, Any]]:
        """把工具列表转成 OpenAI Function Calling 需要的 JSON Schema。

        通过调用每个工具的 to_schema() 拿到说明书，框架本身不写死
        任何工具的参数——新增工具时这里不用改。
        """
        return [tool.to_schema() for tool in self.tools]

    # ---------- 核心：ReAct 循环 ----------

    def run(self, input_text: str, **kwargs) -> str:
        """运行 ReAct 循环，返回最终回答。"""
        # 每次请求生成一个唯一 trace_id，贯穿整条调用链
        set_trace_id(new_trace_id())
        tid = get_trace_id()
        logger.info("[%s] 收到请求：%s", tid, input_text[:50])

        # 组装消息：系统提示词 + 历史 + 当前输入
        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for msg in self._history:
            messages.append(msg.to_dict())
        messages.append({"role": "user", "content": input_text})

        # ReAct 循环：最多 max_steps 次
        for step in range(self.max_steps):
            # 1. 调用大模型，带工具说明
            response_msg = self.llm.invoke_with_tools(
                messages, self._tool_schemas()
            )

            # 2. 模型没有请求工具 → 直接给出最终回答，结束
            if not response_msg.tool_calls:
                final_answer = response_msg.content or ""
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))
                return final_answer

            # 3. 模型请求了工具 → 逐个执行
            messages.append(response_msg)  # 把模型的 tool_calls 消息加进去
            for tool_call in response_msg.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments or "{}")

                # 记录本次「行动」和「观察结果」——用日志替代 print
                logger.info("[%s] 调用工具 %s，参数=%s", tid, tool_name, tool_args)

                # 找到对应工具并执行
                tool = self._tool_map().get(tool_name)
                if tool is None:
                    result = f"错误：未知工具 {tool_name}"
                    logger.warning("[%s] 未知工具被请求：%s", tid, tool_name)
                else:
                    result = tool.run(**tool_args)

                # 记录工具调用（若配置了指标统计）
                if self.llm.metrics is not None:
                    self.llm.metrics.record_tool_call()

                logger.info("[%s] 工具 %s 返回结果：%s", tid, tool_name, str(result)[:100])

                # 把工具执行结果作为 Observation 喂回模型
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result),
                    }
                )

        # 达到最大步数仍未自然结束：不直接甩一句话，而是最后再问
        # 一次模型，让它基于已经拿到的工具结果，给出"尽力而为"的答案。
        # 这样即使循环被截断，也不会把已经算好的结果丢掉。
        try:
            final_msg = self.llm.invoke_with_tools(
                messages
                + [
                    {
                        "role": "system",
                        "content": "已达最大循环次数，请基于已有的工具结果，直接给出你的最终答案。",
                    }
                ],
                self._tool_schemas(),
            )
            final_answer = final_msg.content or "（达到最大循环次数，且未能生成答案）"
        except Exception:  # noqa: BLE001
            final_answer = "（达到最大循环次数，且未能生成答案）"

        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))
        return final_answer
