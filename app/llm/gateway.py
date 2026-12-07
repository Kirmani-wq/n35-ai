import logging

from app.llm.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    LLMProviderError,
)
from app.llm.config import AgentName, get_agent_model

logger = logging.getLogger(__name__)


class ModelGateway:

    def __init__(self):
        self._providers: dict[str, BaseLLMProvider] = {}

    def register_provider(self, provider: BaseLLMProvider):
        self._providers[provider.provider_name] = provider

    def get_provider(self, name: str) -> BaseLLMProvider:

        if name not in self._providers:
            if name == "gemini":
                from app.llm.providers.gemini import GeminiProvider

                self.register_provider(GeminiProvider())
            else:
                raise LLMProviderError(
                    f"Provider not configured: {name}"
                )

        return self._providers[name]

    def generate(
        self,
        agent: AgentName,
        request: LLMRequest,
    ) -> LLMResponse:

        config = get_agent_model(agent)
        provider = self.get_provider(config.provider)

        response = provider.generate(
            request=request,
            model=config.model,
        )

        logger.info(
            "Agent=%s Provider=%s Model=%s Tokens=%s/%s Latency=%s",
            agent,
            response.provider,
            response.model,
            response.input_tokens,
            response.output_tokens,
            response.latency_ms,
        )

        return response


model_gateway = ModelGateway()
