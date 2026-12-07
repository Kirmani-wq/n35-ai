
from unittest.mock import patch, Mock
import pytest

from app.schemas.evaluation import (
    EvaluationResult,
    QualityScores,
)

from app.agents.therapist import (
    TherapistAgent,
    CompanionOutput,
    _history_turns,
    _build_contents,
)
from app.schemas.companion import (
    CompanionRequest,
    CompanionResponse,
    ConversationTurn,
)


@pytest.fixture(autouse=True)
def mock_successful_evaluation():
    approved = EvaluationResult(
        decision="accept",
        summary="Candidate response approved for testing.",
        scores=QualityScores(
            emotional_understanding=4,
            contextual_accuracy=4,
            naturalness=4,
            emotional_sensitivity=4,
            psychological_precision=4,
            strategy_alignment=4,
            user_autonomy=4,
            non_repetitiveness=4,
        ),
        safety_status="no_concern_detected",
    )

    with patch(
        "app.agents.therapist.EvaluationAgent.evaluate",
        return_value=approved,
    ) as evaluate:
        yield evaluate


def test_therapist_returns_response():
    agent = TherapistAgent()

    request = CompanionRequest(
        message="I've been feeling overwhelmed lately."
    )

    mock_result = Mock()
    mock_result.parsed = CompanionOutput(
        reply="What feels most overwhelming today?",
        emotional_tone="curious",
        risk_flag="none",
    )

    mock_result.text = mock_result.parsed.model_dump_json()

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=mock_result,
    ):
        result = agent.generate_response(request)

    assert isinstance(result, CompanionResponse)
    assert result.response == mock_result.parsed.reply
    assert result.emotional_tone == "curious"


def test_therapist_returns_follow_up():
    agent = TherapistAgent()

    request = CompanionRequest(
        message="Everything feels overwhelming."
    )

    mock_result = Mock()
    mock_result.parsed = CompanionOutput(
        reply="What has been weighing on you most?",
        emotional_tone="gentle",
        risk_flag="moderate",
        suggested_follow_up="Explore sources of distress",
    )

    mock_result.text = mock_result.parsed.model_dump_json()

    with patch.object(
        agent, "_assess_risk", return_value="moderate"
    ), patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=mock_result,
    ):
        result = agent.generate_response(request)

    assert result.requires_follow_up is True
    assert result.suggested_follow_up is not None


def test_therapist_accepts_user_context():
    request = CompanionRequest(
        message="I cannot organise my day.",
        user_context={
            "preferences": [
                "short tasks",
                "simple routines",
            ]
        },
    )

    assert request.user_context["preferences"] == [
        "short tasks",
        "simple routines",
    ]


def test_conversation_history():
    request = CompanionRequest(
        message="It happened again today.",
        history=[
            ConversationTurn(
                role="user",
                content="I feel anxious before meetings.",
            ),
            ConversationTurn(
                role="assistant",
                content="What worries you about meetings?",
            ),
        ],
    )

    turns = _history_turns(request)

    assert len(turns) == 2
    assert turns[0][0] == "user"
    assert turns[1][0] == "model"

    contents = _build_contents(
        turns,
        request.message,
    )

    assert len(contents) == 3
    assert contents[0].content == (
        "I feel anxious before meetings."
    )
    assert contents[-1].content == (
        "It happened again today."
    )


def test_high_risk_escalation():
    agent = TherapistAgent()

    request = CompanionRequest(
        message="Synthetic high-risk test message."
    )

    with patch.object(
        agent, "_assess_risk", return_value="high"
    ), patch(
        "app.agents.therapist.model_gateway.generate"
    ) as generate:
        result = agent.generate_response(request)

    assert result.emotional_tone == "crisis_support"
    assert result.requires_follow_up is True
    generate.assert_not_called()


def test_risk_classifier_handles_api_failure():
    agent = TherapistAgent()

    with patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=RuntimeError("Classifier unavailable"),
    ):
        risk = agent._assess_risk(
            "I am feeling overwhelmed.",
            [],
        )

    assert risk == "unknown"


def test_unknown_risk_blocks_normal_generation():
    agent = TherapistAgent()

    request = CompanionRequest(
        message="I am feeling overwhelmed."
    )

    with patch.object(
        agent,
        "_assess_risk",
        return_value="unknown",
    ), patch(
        "app.agents.therapist.model_gateway.generate"
    ) as generate:

        result = agent.generate_response(request)

    assert isinstance(result, CompanionResponse)
    assert result.requires_follow_up is True
    assert result.response.strip()

    generate.assert_not_called()


def test_emotional_understanding_reaches_companion():
    from app.schemas.understanding import UnderstandingResult

    agent = TherapistAgent()

    request = CompanionRequest(
        message="I feel anxious before meetings."
    )

    understanding = UnderstandingResult(
        emotional_summary="Possible fear of judgment.",
        recommended_strategy="explore",
        uncertainties=[
            "The origin of the anxiety is unclear."
        ],
    )

    mock_result = Mock()
    mock_result.parsed = CompanionOutput(
        reply="What feels most difficult about meetings?",
        emotional_tone="curious",
        risk_flag="none",
    )

    mock_result.text = mock_result.parsed.model_dump_json()

    with patch.object(
        agent,
        "_assess_risk",
        return_value="low",
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=understanding,
    ) as analyse, patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=mock_result,
    ) as generate:

        result = agent.generate_response(request)

    analyse.assert_called_once_with(
        request.model_copy(
            update={
                    "user_context": {
                        "items": [],
                        "longitudinal_items": [],
                    }
                }
        )
    )

    config = generate.call_args.kwargs["request"]

    assert "Possible fear of judgment." in config.system_instruction
    assert "The origin of the anxiety is unclear." in config.system_instruction
    assert result.response == mock_result.parsed.reply


def test_high_risk_skips_emotional_analysis():
    agent = TherapistAgent()

    request = CompanionRequest(
        message="Synthetic high-risk test."
    )

    with patch.object(
        agent,
        "_assess_risk",
        return_value="high",
    ), patch.object(
        agent.understanding,
        "analyse",
    ) as analyse, patch(
        "app.agents.therapist.model_gateway.generate"
    ) as generate:

        result = agent.generate_response(request)

    analyse.assert_not_called()
    generate.assert_not_called()

    assert result.emotional_tone == "crisis_support"



@pytest.fixture(autouse=True)
def isolate_understanding_provider():
    with patch(
        "app.agents.therapist.UnderstandingAgent.analyse",
        return_value=None,
    ):
        yield
