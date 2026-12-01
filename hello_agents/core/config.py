"""Configuration management - 框架的配置集中管理。

Config 类把散落在代码各处的硬编码参数集中到一处，
并为每个配置项提供合理默认值，支持从环境变量覆盖，
实现「约定优于配置」——零配置也能运行。
"""
import os
from typing import Optional, Dict, Any

from pydantic import BaseModel


class Config(BaseModel):
    """HelloAgents 配置类。

    把配置项按逻辑分组（LLM 配置 / 系统配置 / 其他），
    结构一目了然。每个字段都有默认值，保证零配置可运行。
    """

    # ---------- LLM 配置 ----------
    default_model: str = "deepseek-chat"
    default_provider: str = "auto"
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    # ---------- 系统配置 ----------
    debug: bool = False
    log_level: str = "INFO"

    # ---------- 其他配置 ----------
    max_history_length: int = 100

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量创建配置对象。

        用户无需修改代码，只需设置环境变量即可覆盖默认配置，
        这在部署到不同环境时尤其有用。
        """
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=(
                int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式。"""
        return self.dict()
