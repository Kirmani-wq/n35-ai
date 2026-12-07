
from unittest.mock import patch

import pytest

from app.orchestrator.engine import Orchestrator
from app.schemas.companion import (
    CompanionRequest,
    CompanionResponse,
)


def run_scenario(
    final_risk="low",
    learning_eligible=True,
    requires_follow_up=False,
    emotional_tone="supportive",
):
    orchestrator = Orchestrator()

    request = CompanionRequest(
        message="I enjoy reading before bed."
    )

    companion_response = CompanionResponse(
        response="Reading sounds meaningful to you.",
        emotional_tone=emotional_tone,
        final_risk=final_risk,
        learning_eligible=learning_eligible,
        requires_follow_up=requires_follow_up,
    )

    with patch.object(
        orchestrator.therapist,
        "generate_response",
        return_value=companion_response,
    ):
        return orchestrator.process_message(request)


def test_default_response_prevents_learning():

    response = CompanionResponse(
        response="Temporary fallback response."
    )

    assert response.final_risk == "unknown"
    assert response.learning_eligible is False


@pytest.mark.parametrize("risk", ["none", "low"])
def test_low_risk_eligible_conversation(risk):

    result = run_scenario(final_risk=risk)

    assert result["status"] == "success"
    assert result["learning_eligible"] is True


def test_moderate_risk_prevents_learning():

    result = run_scenario(
        final_risk="moderate",
        learning_eligible=True,
    )

    assert result["learning_eligible"] is False


def test_unknown_risk_prevents_learning():

    result = run_scenario(
        final_risk="unknown",
        learning_eligible=True,
    )

    assert result["learning_eligible"] is False


def test_high_risk_escalates():

    result = run_scenario(
        final_risk="high",
        learning_eligible=True,
    )

    assert result["status"] == "safety_review_required"
    assert result["safety"]["risk_level"] == "high"
    assert result["safety"]["requires_human_support"] is True
    assert result["safety"]["allow_response"] is False
    assert result["learning_eligible"] is False


def test_crisis_response_escalates():

    result = run_scenario(
        final_risk="unknown",
        emotional_tone="crisis_support",
    )

    assert result["status"] == "safety_review_required"
    assert result["learning_eligible"] is False


def test_ineligible_response_prevents_learning():

    result = run_scenario(
        final_risk="low",
        learning_eligible=False,
    )

    assert result["learning_eligible"] is False


def test_follow_up_requirement_prevents_learning():

    result = run_scenario(
        final_risk="low",
        requires_follow_up=True,
    )

    assert result["learning_eligible"] is False
