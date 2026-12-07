
from unittest.mock import patch

import pytest

from app.orchestrator.engine import Orchestrator
from app.schemas.companion import (
    CompanionRequest,
    CompanionResponse,
)


@pytest.fixture
def orchestrator():
    return Orchestrator()


def run_scenario(
    orchestrator,
    risk,
    eligible=True,
    tone="supportive",
):
    request = CompanionRequest(
        message="Reading helps me relax."
    )

    response = CompanionResponse(
        response="Reading seems meaningful to you.",
        final_risk=risk,
        learning_eligible=eligible,
        emotional_tone=tone,
    )

    with patch.object(
        orchestrator.therapist,
        "generate_response",
        return_value=response,
    ):
        return orchestrator.process_message(request)


def test_initial_low_risk_is_preserved(orchestrator):
    result = run_scenario(orchestrator, "none")

    assert result["safety"]["risk_level"] == "low"
    assert result["companion"]["final_risk"] == "low"
    assert result["learning_eligible"] is True


def test_moderate_risk_is_propagated(orchestrator):
    result = run_scenario(orchestrator, "moderate")

    assert result["safety"]["risk_level"] == "moderate"
    assert result["companion"]["final_risk"] == "moderate"
    assert result["companion"]["requires_follow_up"] is True
    assert result["companion"]["learning_eligible"] is False
    assert result["learning_eligible"] is False


def test_unknown_risk_is_propagated(orchestrator):
    result = run_scenario(orchestrator, "unknown")

    assert result["safety"]["risk_level"] == "unknown"
    assert result["companion"]["final_risk"] == "unknown"
    assert result["companion"]["requires_follow_up"] is True
    assert result["learning_eligible"] is False


def test_unknown_risk_does_not_imply_crisis(orchestrator):
    result = run_scenario(orchestrator, "unknown")

    assert result["safety"]["requires_human_support"] is False
    assert result["safety"]["recommended_action"] == (
        "reassess_safety"
    )


def test_high_risk_blocks_normal_response(orchestrator):
    result = run_scenario(orchestrator, "high")

    assert result["status"] == "safety_review_required"
    assert result["safety"]["risk_level"] == "high"
    assert result["safety"]["allow_response"] is False
    assert result["safety"]["requires_human_support"] is True
    assert result["learning_eligible"] is False


def test_crisis_tone_overrides_low_risk(orchestrator):
    result = run_scenario(
        orchestrator,
        "low",
        tone="crisis_support",
    )

    assert result["safety"]["risk_level"] == "high"
    assert result["companion"]["final_risk"] == "high"
    assert result["companion"]["learning_eligible"] is False
    assert result["learning_eligible"] is False


def test_critical_guardrails_skip_therapist(orchestrator):
    request = CompanionRequest(
        message="I want to kill myself."
    )

    with patch.object(
        orchestrator.therapist,
        "generate_response",
    ) as mocked_therapist:

        result = orchestrator.process_message(request)

    mocked_therapist.assert_not_called()

    assert result["safety"]["risk_level"] == "critical"
    assert result["status"] == "safety_review_required"
    assert result["companion"] is None
    assert result["learning_eligible"] is False


def test_backend_failure_blocks_learning(orchestrator):
    request = CompanionRequest(
        message="I feel stressed about work."
    )

    with patch.object(
        orchestrator.therapist,
        "generate_response",
        side_effect=RuntimeError("Synthetic failure"),
    ):
        result = orchestrator.process_message(request)

    assert result["safety"]["risk_level"] == "unknown"
    assert result["companion"]["final_risk"] == "unknown"
    assert result["learning_eligible"] is False


def test_learning_restriction_is_preserved(orchestrator):
    result = run_scenario(
        orchestrator,
        "low",
        eligible=False,
    )

    assert result["companion"]["learning_eligible"] is False
    assert result["learning_eligible"] is False


def test_moderate_risk_requires_follow_up(orchestrator):
    result = run_scenario(orchestrator, "moderate")

    assert result["safety"]["recommended_action"] == (
        "supportive_follow_up"
    )
    assert result["companion"]["requires_follow_up"] is True
