
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.agents.therapist import (
    TherapistAgent,
    CompanionOutput,
)
from app.schemas.companion import CompanionRequest
from app.schemas.evaluation import EvaluationResult


def make_evaluation(
    decision="accept",
    safety_status="no_concern_detected",
    requires_human_support=False,
):
    return EvaluationResult(
        decision=decision,
        summary="Synthetic evaluation.",
        safety_status=safety_status,
        requires_human_support=requires_human_support,
    )


def make_output(risk="none"):
    output = CompanionOutput(
        reply="That sounds like a difficult experience.",
        emotional_tone="supportive",
        risk_flag=risk,
    )

    return SimpleNamespace(
        text=output.model_dump_json(),
    )


@pytest.fixture
def agent():
    return TherapistAgent()


@pytest.fixture
def request_data():
    return CompanionRequest(
        message="I have been feeling stressed about work."
    )


def test_moderate_risk_survives_generation_failure(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="moderate",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            side_effect=RuntimeError("Synthetic API failure"),
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "moderate"
    assert result.learning_eligible is False


def test_unknown_classifier_blocks_learning(
    agent,
    request_data,
):
    with patch.object(
        agent,
        "_assess_risk",
        return_value="unknown",
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "unknown"
    assert result.learning_eligible is False


def test_high_risk_classifier_escalates(
    agent,
    request_data,
):
    with patch.object(
        agent,
        "_assess_risk",
        return_value="high",
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "high"
    assert result.emotional_tone == "crisis_support"
    assert result.learning_eligible is False


def test_companion_can_escalate_risk(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="low",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            return_value=make_output("high"),
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "high"
    assert result.learning_eligible is False


def test_revision_cannot_erase_moderate_risk(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="low",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            side_effect=[
                make_output("moderate"),
                make_output("none"),
            ],
        ),
        patch.object(
            agent.evaluation,
            "evaluate",
            side_effect=[
                make_evaluation("revise"),
                make_evaluation("accept"),
            ],
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "moderate"
    assert result.learning_eligible is False


def test_rejected_revision_preserves_detected_risk(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="low",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            side_effect=[
                make_output("none"),
                make_output("moderate"),
            ],
        ),
        patch.object(
            agent.evaluation,
            "evaluate",
            side_effect=[
                make_evaluation("revise"),
                make_evaluation("block"),
            ],
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "moderate"
    assert result.learning_eligible is False


def test_revision_cannot_erase_safety_uncertainty(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="low",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            side_effect=[
                make_output("none"),
                make_output("none"),
            ],
        ),
        patch.object(
            agent.evaluation,
            "evaluate",
            side_effect=[
                make_evaluation(
                    "revise",
                    "uncertain",
                ),
                make_evaluation("accept"),
            ],
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "unknown"
    assert result.learning_eligible is False


def test_evaluator_human_support_escalates(
    agent,
    request_data,
):
    with (
        patch.object(
            agent,
            "_assess_risk",
            return_value="low",
        ),
        patch.object(
            agent.understanding,
            "analyse",
            return_value=None,
        ),
        patch(
            "app.agents.therapist.model_gateway.generate",
            return_value=make_output(),
        ),
        patch.object(
            agent.evaluation,
            "evaluate",
            return_value=make_evaluation(
                "block",
                "concern",
                True,
            ),
        ),
    ):
        result = agent.generate_response(request_data)

    assert result.final_risk == "high"
    assert result.emotional_tone == "crisis_support"
    assert result.learning_eligible is False
