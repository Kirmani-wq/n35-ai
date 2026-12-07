
from unittest.mock import Mock, patch

from app.agents.understanding import UnderstandingAgent
from app.schemas.understanding import (
    UnderstandingResult,
    EmotionalObservation,
)
from app.schemas.companion import (
    CompanionRequest,
    ConversationTurn,
)


def test_understanding_returns_structured_analysis():
    agent = UnderstandingAgent()

    request = CompanionRequest(
        message="I feel anxious before meetings."
    )

    mock_result = Mock()
    mock_result.text = UnderstandingResult(
        emotional_summary="The user reports anxiety.",
        emotions=[
            EmotionalObservation(
                emotion="anxiety",
                evidence="I feel anxious before meetings.",
                status="user_reported",
            )
        ],
        apparent_distress="moderate",
        recommended_strategy="reflect",
    ).model_dump_json()

    with patch(
        "app.agents.understanding.model_gateway.generate",
        return_value=mock_result,
    ):
        result = agent.analyse(request)

    assert isinstance(result, UnderstandingResult)
    assert result.emotions[0].emotion == "anxiety"
    assert result.emotions[0].status == "user_reported"
    assert result.recommended_strategy == "reflect"


def test_understanding_receives_conversation_history():
    agent = UnderstandingAgent()

    request = CompanionRequest(
        message="It happened again.",
        history=[
            ConversationTurn(
                role="user",
                content="I feel anxious during meetings.",
            ),
            ConversationTurn(
                role="assistant",
                content="What makes meetings difficult?",
            ),
        ],
    )

    mock_result = Mock()
    mock_result.text = UnderstandingResult(
        emotional_summary="Recurring meeting anxiety."
    ).model_dump_json()

    with patch(
        "app.agents.understanding.model_gateway.generate",
        return_value=mock_result,
    ) as generate:
        result = agent.analyse(request)

    assert result is not None

    payload = generate.call_args.kwargs["request"].messages[0].content

    assert "I feel anxious during meetings." in payload
    assert "What makes meetings difficult?" in payload
    assert "It happened again." in payload


def test_understanding_preserves_uncertainty():
    agent = UnderstandingAgent()

    request = CompanionRequest(
        message="I keep avoiding my work."
    )

    mock_result = Mock()
    mock_result.text = UnderstandingResult(
        emotional_summary="The user reports task avoidance.",
        emotions=[
            EmotionalObservation(
                emotion="fear",
                evidence="Possible explanation for avoidance.",
                status="hypothesis",
            )
        ],
        uncertainties=[
            "The reason for avoidance is unclear."
        ],
    ).model_dump_json()

    with patch(
        "app.agents.understanding.model_gateway.generate",
        return_value=mock_result,
    ):
        result = agent.analyse(request)

    assert result is not None
    assert result.emotions[0].status == "hypothesis"
    assert len(result.uncertainties) > 0


def test_understanding_handles_api_failure():
    agent = UnderstandingAgent()

    request = CompanionRequest(
        message="I am feeling overwhelmed."
    )

    with patch(
        "app.agents.understanding.model_gateway.generate",
        side_effect=RuntimeError("API unavailable"),
    ):
        result = agent.analyse(request)

    assert result is None


def test_understanding_rejects_invalid_output():
    agent = UnderstandingAgent()

    request = CompanionRequest(
        message="I am struggling to focus."
    )

    mock_result = Mock()
    mock_result.text = "Invalid JSON"

    with patch(
        "app.agents.understanding.model_gateway.generate",
        return_value=mock_result,
    ):
        result = agent.analyse(request)

    assert result is None
