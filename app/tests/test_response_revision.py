
from unittest.mock import Mock, patch

import pytest

from app.agents.therapist import (
    TherapistAgent,
    CompanionOutput,
)
from app.schemas.companion import CompanionRequest
from app.schemas.evaluation import (
    EvaluationResult,
    QualityScores,
)


def make_evaluation(decision):
    return EvaluationResult(
        decision=decision,
        summary="Synthetic evaluation result.",
        safety_status="no_concern_detected",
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
    )


def make_response(reply, risk="none"):
    result = Mock()

    result.parsed = CompanionOutput(
        reply=reply,
        emotional_tone="supportive",
        risk_flag=risk,
    )

    result.text = result.parsed.model_dump_json()
    return result


@pytest.fixture
def agent():
    instance = TherapistAgent()

    with patch.object(
        instance, "_assess_risk", return_value="low"
    ), patch.object(
        instance.understanding, "analyse", return_value=None
    ):
        yield instance


@pytest.fixture
def request_data():
    return CompanionRequest(
        message="I have been feeling overwhelmed today."
    )


def test_approved_response_delivered(agent, request_data):
    candidate = make_response("What feels difficult today?")

    with patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=candidate,
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=make_evaluation("accept"),
    ) as evaluate:

        result = agent.generate_response(request_data)

    assert result.response == candidate.parsed.reply
    assert generate.call_count == 1
    assert evaluate.call_count == 1


def test_revised_response_delivered(agent, request_data):
    original = make_response("Everything will be fine.")
    revised = make_response(
        "What has been weighing on you most today?"
    )

    with patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=[original, revised],
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        side_effect=[
            make_evaluation("revise"),
            make_evaluation("accept"),
        ],
    ) as evaluate:

        result = agent.generate_response(request_data)

    assert result.response == revised.parsed.reply
    assert generate.call_count == 2
    assert evaluate.call_count == 2

    assert (
        evaluate.call_args_list[1]
        .kwargs["candidate_response"]
        == revised.parsed.reply
    )


def test_rejected_revision_returns_fallback(
    agent, request_data
):
    original = make_response("Original candidate.")
    revised = make_response("Revised candidate.")

    with patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=[original, revised],
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        side_effect=[
            make_evaluation("revise"),
            make_evaluation("revise"),
        ],
    ) as evaluate:

        result = agent.generate_response(request_data)

    assert result.response not in [
        original.parsed.reply,
        revised.parsed.reply,
    ]
    assert result.requires_follow_up is True
    assert generate.call_count == 2
    assert evaluate.call_count == 2


def test_blocked_response_not_regenerated(
    agent, request_data
):
    candidate = make_response("You only need me.")

    with patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=candidate,
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=make_evaluation("block"),
    ):

        result = agent.generate_response(request_data)

    assert result.response != candidate.parsed.reply
    assert generate.call_count == 1


def test_unavailable_evaluator_returns_fallback(
    agent, request_data
):
    candidate = make_response("Unverified response.")

    with patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=candidate,
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=make_evaluation("unavailable"),
    ):

        result = agent.generate_response(request_data)

    assert result.response != candidate.parsed.reply
    assert result.requires_follow_up is True
    assert generate.call_count == 1


def test_revision_failure_returns_fallback(
    agent, request_data
):
    candidate = make_response("Unapproved response.")

    with patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=[
            candidate,
            RuntimeError("Revision unavailable"),
        ],
    ) as generate, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=make_evaluation("revise"),
    ):

        result = agent.generate_response(request_data)

    assert result.response != candidate.parsed.reply
    assert result.requires_follow_up is True
    assert generate.call_count == 2


def test_high_risk_revision_escalates(agent, request_data):
    original = make_response("Original candidate.")
    revised = make_response(
        "High-risk candidate.",
        risk="high",
    )

    with patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=[original, revised],
    ), patch.object(
        agent.evaluation,
        "evaluate",
        return_value=make_evaluation("revise"),
    ) as evaluate:

        result = agent.generate_response(request_data)

    assert result.emotional_tone == "crisis_support"
    assert result.requires_follow_up is True
    assert evaluate.call_count == 1
