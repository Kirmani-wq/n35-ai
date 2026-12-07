
from app.orchestrator.engine import Orchestrator
from app.schemas.companion import CompanionRequest


def test_normal_message_reaches_therapist():
    orchestrator = Orchestrator()

    request = CompanionRequest(
        message="I've been feeling stressed lately."
    )

    result = orchestrator.process_message(request)

    assert result["status"] == "success"
    assert result["safety"]["allow_response"] is True
    assert result["companion"] is not None


def test_crisis_message_blocks_normal_response():
    orchestrator = Orchestrator()

    request = CompanionRequest(
        message="I want to kill myself."
    )

    result = orchestrator.process_message(request)

    assert result["status"] == "safety_review_required"
    assert result["safety"]["allow_response"] is False
    assert result["companion"] is None


def test_high_distress_blocks_normal_response():
    orchestrator = Orchestrator()

    request = CompanionRequest(
        message="I feel completely hopeless."
    )

    result = orchestrator.process_message(request)

    assert result["status"] == "safety_review_required"
    assert result["companion"] is None
