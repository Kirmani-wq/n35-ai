import pytest

from app.llm.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMMessage,
    LLMResponse,
    LLMProviderError,
)

from app.llm.gateway import ModelGateway
from app.llm.config import get_agent_model


class MockProvider(BaseLLMProvider):

    @property
    def provider_name(self):
        return "mock"

    def generate(self, request, model):
        return LLMResponse(
            text="Test response",
            provider="mock",
            model=model,
            input_tokens=10,
            output_tokens=5,
            latency_ms=100,
            finish_reason="STOP",
        )


def make_request():
    return LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Synthetic test message",
            )
        ]
    )


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv("N35_DEFAULT_PROVIDER", "mock")
    monkeypatch.setenv("N35_DEFAULT_MODEL", "mock-model")

    monkeypatch.delenv("N35_COMPANION_PROVIDER", raising=False)
    monkeypatch.delenv("N35_COMPANION_MODEL", raising=False)
    monkeypatch.delenv("N35_EVALUATION_PROVIDER", raising=False)
    monkeypatch.delenv("N35_EVALUATION_MODEL", raising=False)


def test_provider_registration():
    gateway = ModelGateway()
    provider = MockProvider()

    gateway.register_provider(provider)

    assert gateway.get_provider("mock") is provider


def test_default_model_configuration():
    config = get_agent_model("companion")

    assert config.provider == "mock"
    assert config.model == "mock-model"


def test_agent_specific_model(monkeypatch):
    monkeypatch.setenv(
        "N35_COMPANION_MODEL",
        "advanced-model",
    )

    assert get_agent_model("companion").model == "advanced-model"
    assert get_agent_model("evaluation").model == "mock-model"


def test_agent_specific_provider(monkeypatch):
    monkeypatch.setenv(
        "N35_EVALUATION_PROVIDER",
        "alternative-provider",
    )

    assert get_agent_model("evaluation").provider == "alternative-provider"
    assert get_agent_model("companion").provider == "mock"


def test_gateway_generation():
    gateway = ModelGateway()
    gateway.register_provider(MockProvider())

    response = gateway.generate(
        agent="companion",
        request=make_request(),
    )

    assert response.text == "Test response"
    assert response.provider == "mock"
    assert response.model == "mock-model"


def test_usage_metadata():
    gateway = ModelGateway()
    gateway.register_provider(MockProvider())

    response = gateway.generate(
        agent="companion",
        request=make_request(),
    )

    assert response.input_tokens == 10
    assert response.output_tokens == 5
    assert response.latency_ms == 100


def test_unknown_provider_rejected():
    gateway = ModelGateway()

    with pytest.raises(LLMProviderError):
        gateway.get_provider("unknown-provider")


def test_unknown_agent_rejected():
    with pytest.raises(ValueError):
        get_agent_model("unknown-agent")


def test_missing_model_rejected(monkeypatch):
    monkeypatch.setenv("N35_DEFAULT_MODEL", "")

    with pytest.raises(ValueError):
        get_agent_model("companion")


def test_empty_messages_rejected():
    with pytest.raises(ValueError):
        LLMRequest(messages=[])


def test_invalid_token_limit_rejected():
    with pytest.raises(ValueError):
        LLMRequest(
            messages=[
                LLMMessage(role="user", content="Test")
            ],
            max_output_tokens=0,
        )
