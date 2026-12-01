"""工具基类：定义所有工具必须遵守的统一接口。

设计思想：Agent 是"大脑"，工具是"手"。为了让任意工具都能被框架
统一管理、任意替换，我们规定每个工具都必须具备这些属性/方法：
    - name        工具的名字（Agent 靠它找到工具）
    - description 工具是干什么的（喂给大模型，让它判断该不该用）
    - parameters  工具的参数说明（JSON Schema，让模型知道该怎么传参）
    - run(...)    真正干活的方法（每个工具自己实现）

关键：parameters 让每个工具「自己描述自己的参数」，框架不再写死
任何工具的参数。这样新增工具时，框架代码一行都不用改。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List


class Tool(ABC):
    """所有工具的抽象基类。

    任何自定义工具，只要继承 Tool 并实现 run()，就能被框架使用。
    """

    # 工具名字，子类可以覆盖
    name: str = "tool"

    # 工具描述，子类必须覆盖
    description: str = ""

    # 工具参数说明（JSON Schema 格式）。子类覆盖后，框架据此
    # 生成 Function Calling 需要的「说明书」，无需写死。
    # 格式示例：
    #   parameters = {
    #       "type": "object",
    #       "properties": {"expression": {"type": "string", "description": "..."}},
    #       "required": ["expression"],
    #   }
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    @abstractmethod
    def run(self, *args, **kwargs):
        """执行工具，返回结果。子类必须实现。"""
        raise NotImplementedError

    def to_schema(self) -> Dict[str, Any]:
        """生成该工具的 Function Calling 说明书（OpenAI 格式）。

        框架通过此方法统一拿到每个工具的「名字 + 描述 + 参数说明」，
        再整体转发给大模型。新增工具只需覆盖 name/description/parameters，
        无需改框架代码。
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __repr__(self):
        return f"<Tool name={self.name!r}>"
