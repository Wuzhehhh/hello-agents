"""计算器工具：安全的数学表达式求值。

这是框架的第一个内置工具，用来演示"如何写一个符合接口的工具"。
"""

from hello_agents.tools.base import Tool


class CalculatorTool(Tool):
    """计算数学表达式，例如 "3 * (4 + 5)"。"""

    name = "calculator"
    description = "计算数学表达式。输入一个数学表达式字符串，返回计算结果。支持 + - * / ** () 等。"

    # 参数说明：这个工具需要 1 个参数 expression（要算的表达式）
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，例如 '3 * (4 + 5)'",
            }
        },
        "required": ["expression"],
    }

    def run(self, expression: str) -> str:
        """对传入的表达式做安全求值。"""
        # 用白名单限制，只允许数字和基本运算符，避免执行任意代码
        allowed = set("0123456789+-*/(). %")
        if any(ch not in allowed for ch in expression):
            return "错误：表达式包含不允许的字符"

        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return f"{expression} = {result}"
        except Exception as e:  # noqa: BLE001
            return f"错误：表达式无法计算（{e}）"
