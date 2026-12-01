"""HelloAgentsLLM - 统一的大模型调用入口。

基于 OpenAI 兼容接口，通过「自动检测机制」智能识别服务提供商
（DeepSeek / OpenAI / ModelScope / 智谱 / Ollama 等），
让用户用一套代码无缝切换任意模型。
核心方法：
- _auto_detect_provider: 根据环境信息推断服务商
- _resolve_credentials: 根据推断结果解析 key 与 base_url
- invoke: 一次性调用，返回完整回复
"""
import os
import time
import random
import logging
from typing import Optional, List, Dict, Any

from openai import OpenAI

from ..observability.trace import get_trace_id

logger = logging.getLogger("hello_agents.llm")


class HelloAgentsLLM:
    """统一的 LLM 客户端，支持多提供商 + 自动检测。

    使用方式：
        llm = HelloAgentsLLM()               # 自动检测提供商
        reply = llm.invoke([{"role": "user", "content": "你好"}])

    只需在 .env 里配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL_ID，
    无需在代码里写死任何提供商信息。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        metrics=None,
    ):
        """初始化 LLM 客户端。

        Args:
            api_key: API 密钥（不传则从环境变量读取）
            base_url: 接口地址（不传则从环境变量读取或按提供商默认）
            model: 模型名（不传则从环境变量读取或按提供商默认）
            provider: 提供商名（不传则自动检测）
            temperature: 采样温度（不传则使用默认 0.7）
            timeout: 单次请求超时秒数（默认 60 秒）
            max_retries: 失败重试次数（默认 2 次，含首次共 3 次尝试）
            metrics: 可选，Metrics 实例，用于自动记录调用耗时与次数
        """
        # 指标统计（可选）
        self.metrics = metrics

        # 1. 确定提供商：优先用传入的，否则自动检测
        self.provider = provider or self._auto_detect_provider(api_key, base_url)

        # 2. 解析密钥与地址
        resolved_key, resolved_url = self._resolve_credentials(api_key, base_url)
        if resolved_key is None:
            raise ValueError(
                "未找到可用的 API Key。请在 .env 中设置 LLM_API_KEY 或对应提供商的专属环境变量。"
            )

        # 3. 确定模型名
        self.model = model or os.getenv("LLM_MODEL_ID") or "deepseek-chat"

        # 4. 采样温度
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("TEMPERATURE", "0.7"))
        )

        # 5. 超时与重试
        self.timeout = timeout
        self.max_retries = max_retries

        # 6. 创建 OpenAI 兼容客户端
        self.client = OpenAI(api_key=resolved_key, base_url=resolved_url)

    # ---------- 自动检测机制 ----------

    def _auto_detect_provider(
        self, api_key: Optional[str], base_url: Optional[str]
    ) -> str:
        """根据环境信息自动推断服务提供商。

        优先级从高到低：
        1. 专属环境变量（最可靠）
        2. base_url 域名/端口特征
        3. API Key 格式
        4. 兜底返回 "auto"
        """
        # 1. 检查各提供商的专属环境变量
        if os.getenv("DEEPSEEK_API_KEY"):
            return "deepseek"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("MODELSCOPE_API_KEY"):
            return "modelscope"
        if os.getenv("ZHIPU_API_KEY"):
            return "zhipu"

        # 读取通用环境变量
        actual_base_url = base_url or os.getenv("LLM_BASE_URL")

        # 2. 根据 base_url 特征判断
        if actual_base_url:
            url_lower = actual_base_url.lower()
            if "api.deepseek.com" in url_lower:
                return "deepseek"
            if "api.openai.com" in url_lower:
                return "openai"
            if "api-inference.modelscope.cn" in url_lower:
                return "modelscope"
            if "open.bigmodel.cn" in url_lower:
                return "zhipu"
            # 本地部署：根据端口判断
            if "localhost" in url_lower or "127.0.0.1" in url_lower:
                if ":11434" in url_lower:
                    return "ollama"
                if ":8000" in url_lower:
                    return "vllm"
                return "local"

        # 3. 兜底
        return "auto"

    def _resolve_credentials(
        self, api_key: Optional[str], base_url: Optional[str]
    ) -> tuple:
        """根据提供商解析最终的 api_key 与 base_url。

        返回 (resolved_key, resolved_url)。若 key 仍为 None，
        调用方会抛出明确的错误提示。
        """
        p = self.provider

        if p == "deepseek":
            key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY")
            url = base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
            return key, url

        if p == "openai":
            key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
            url = base_url or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
            return key, url

        if p == "modelscope":
            key = api_key or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
            url = (
                base_url
                or os.getenv("LLM_BASE_URL")
                or "https://api-inference.modelscope.cn/v1/"
            )
            return key, url

        if p == "zhipu":
            key = api_key or os.getenv("ZHIPU_API_KEY") or os.getenv("LLM_API_KEY")
            url = base_url or os.getenv("LLM_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"
            return key, url

        # 本地部署（ollama / vllm / local / auto）：只需 base_url，key 可为空
        if p in ("ollama", "vllm", "local", "auto"):
            key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
            url = base_url or os.getenv("LLM_BASE_URL")
            # 兜底：通用 OpenAI 兼容地址
            if url is None:
                url = "https://api.deepseek.com"
            return key, url

        # 未知提供商：退化为通用配置
        key = api_key or os.getenv("LLM_API_KEY")
        url = base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
        return key, url

    # ---------- 调用接口 ----------

    def _create_with_retry(self, **kwargs) -> Any:
        """带超时 + 指数退避重试的底层调用。

        失败分类（简化版）：
        - 可重试：超时、网络错误、5xx、429 限流
        - 不可重试：4xx（参数错误、余额不足等），直接抛出不重试

        重试采用「指数退避 + 随机抖动」，避免瞬时故障下所有请求
        同时重试造成二次雪崩。
        """
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(
                    timeout=self.timeout,
                    **kwargs,
                )
            except Exception as e:  # noqa: BLE001
                last_error = e
                # 判断是否可重试：4xx 通常不可重试（余额不足、参数错等）
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500:
                    raise  # 不可重试，直接抛出
                # 最后一次尝试失败，抛出
                if attempt >= self.max_retries:
                    raise
                # 指数退避 + 抖动：1s, 2s, 4s... 加 0~0.5s 随机
                sleep_seconds = (2**attempt) + random.uniform(0, 0.5)
                time.sleep(sleep_seconds)

        raise last_error  # type: ignore[misc]

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """一次性调用大模型，返回完整回复文本。

        Args:
            messages: OpenAI 格式的消息列表
            temperature: 采样温度（不传则用实例默认值）
            max_tokens: 最大生成 token 数（可选）

        Returns:
            模型回复的文本内容
        """
        start = time.time()
        response = self._create_with_retry(
            model=self.model,
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        elapsed = time.time() - start
        if self.metrics is not None:
            self.metrics.record_llm_call(elapsed)
        logger.info(
            "[%s] invoke 完成，耗时=%.2f秒，模型=%s，消息条数=%d",
            get_trace_id(), elapsed, self.model, len(messages),
        )
        return response.choices[0].message.content

    def invoke_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """调用大模型，并允许模型返回「工具调用请求」（Function Calling）。

        这是 Agent 学会「调用工具」的关键方法：
        把工具的说明（name/description/参数格式）告诉模型，
        模型若判断需要工具，会返回 tool_calls 而不是普通文本。

        Args:
            messages: OpenAI 格式的消息列表
            tools: 工具的 JSON Schema 描述列表
            temperature: 采样温度
            max_tokens: 最大生成 token 数

        Returns:
            完整的响应消息对象（可能含 tool_calls）
        """
        start = time.time()
        response = self._create_with_retry(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        elapsed = time.time() - start
        if self.metrics is not None:
            self.metrics.record_llm_call(elapsed)
        logger.info(
            "[%s] invoke_with_tools 完成，耗时=%.2f秒", get_trace_id(), elapsed
        )
        return response.choices[0].message

    def __str__(self) -> str:
        return f"HelloAgentsLLM(provider={self.provider}, model={self.model})"
