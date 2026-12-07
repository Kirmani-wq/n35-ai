from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    system_instruction: str = ""

    messages: list[LLMMessage] = Field(
        min_length=1
    )

    temperature: float = Field(
        default=0.2,
        ge=0,
        le=2,
    )

    max_output_tokens: int = Field(
        default=2000,
        gt=0,
    )

    response_format: Literal[
        "text",
        "json",
    ] = "text"

    response_schema: dict[str, Any] | None = None


class LLMResponse(BaseModel):
    text: str

    provider: str
    model: str

    input_tokens: int | None = None
    output_tokens: int | None = None

    latency_ms: float | None = None
    finish_reason: str | None = None


class LLMProviderError(RuntimeError):
    """Standardised provider failure."""


class BaseLLMProvider(ABC):

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @abstractmethod
    def generate(
        self,
        request: LLMRequest,
        model: str,
    ) -> LLMResponse:
        pass
