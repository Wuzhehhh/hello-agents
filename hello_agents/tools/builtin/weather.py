"""天气查询工具：返回某个城市的天气信息。

这是一个「演示工具」，用内置的模拟数据代替真实天气 API，
目的是示范：只要继承 Tool 并填好 name/description/parameters，
任何工具都能被框架自动识别，无需改框架代码。

若想接真实天气，把 run() 里的模拟数据换成 HTTP 请求即可。
"""

from hello_agents.tools.base import Tool


# 模拟天气数据（真实场景应换成天气 API 调用）
_MOCK_WEATHER = {
    "北京": "晴，25°C，微风",
    "上海": "多云，27°C，东南风 3 级",
    "广州": "阵雨，30°C，湿度 85%",
    "深圳": "晴转多云，29°C，湿度 70%",
    "杭州": "小雨，22°C，东北风 2 级",
}


class WeatherTool(Tool):
    """查询城市天气。"""

    name = "get_weather"
    description = "查询指定城市的天气。输入城市名（如「北京」），返回该城市的天气概况。"

    # 参数说明：这个工具需要 1 个参数 city（城市名）
    # 注意：参数名和计算器完全不同，但框架照样能识别
    parameters = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "要查询天气的城市名，例如「北京」「上海」",
            }
        },
        "required": ["city"],
    }

    def run(self, city: str) -> str:
        """查询天气（当前用模拟数据）。"""
        # 直接命中模拟数据
        if city in _MOCK_WEATHER:
            return f"{city}：{_MOCK_WEATHER[city]}"

        # 模糊匹配：去掉「市」「天气」等后缀再查
        for key, value in _MOCK_WEATHER.items():
            if key in city or city in key:
                return f"{key}：{value}"

        return f"抱歉，暂时没有「{city}」的天气数据。"
