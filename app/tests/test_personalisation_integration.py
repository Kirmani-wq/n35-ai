import pytest

from unittest.mock import patch

from app.agents.therapist import TherapistAgent, CompanionOutput
from app.schemas.companion import CompanionRequest
from app.schemas.understanding import UnderstandingResult
from app.schemas.evaluation import EvaluationResult, QualityScores
from app.llm.base import LLMResponse


MEMORY = "Quiet environments help me concentrate."


def make_request():
    return CompanionRequest(
        message="I am struggling to concentrate today.",
        user_context={
            "items": [
                {
                    "text": MEMORY,
                    "dimension": "context-triggers",
                    "source": "confirmed_statement",
                }
            ]
        },
    )


def make_response(risk="none"):
    return LLMResponse(
        text=CompanionOutput(
            reply="What feels distracting today?",
            risk_flag=risk,
        ).model_dump_json(),
        provider="mock",
        model="mock-model",
        finish_reason="STOP",
    )


def approved_evaluation():
    return EvaluationResult(
        decision="accept",
        summary="Synthetic approved response.",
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


@pytest.mark.parametrize("risk", ["none", "low"])
def test_approved_memory_reaches_agents(risk):
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value=risk
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=UnderstandingResult(
            emotional_summary="Difficulty concentrating.",
            apparent_distress="low",
        ),
    ) as understand, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=approved_evaluation(),
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response(),
    ) as generate:

        agent.generate_response(make_request())

    context = understand.call_args.args[0].user_context
    assert context["items"][0]["text"] == MEMORY

    llm_request = generate.call_args.kwargs["request"]

    assert MEMORY in llm_request.messages[-1].content
    assert MEMORY not in llm_request.system_instruction

    evaluated_request = evaluate.call_args.kwargs["request"]

    assert evaluated_request.user_context["items"][0]["text"] == MEMORY


def test_moderate_risk_excludes_memory():
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value="moderate"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ) as understand, patch.object(
        agent.evaluation,
        "evaluate",
        return_value=approved_evaluation(),
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response(),
    ) as generate:

        result = agent.generate_response(make_request())

    assert not understand.call_args.args[0].user_context.get("items")

    llm_request = generate.call_args.kwargs["request"]

    assert MEMORY not in llm_request.messages[-1].content

    evaluated_request = evaluate.call_args.kwargs["request"]

    assert not evaluated_request.user_context.get("items")
    assert result.learning_eligible is False


@pytest.mark.parametrize("risk", ["high", "unknown"])
def test_unsafe_risk_skips_optional_agents(risk):
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value=risk
    ), patch.object(
        agent.understanding, "analyse"
    ) as understand, patch.object(
        agent.evaluation, "evaluate"
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate"
    ) as generate:

        result = agent.generate_response(make_request())

    understand.assert_not_called()
    evaluate.assert_not_called()
    generate.assert_not_called()

    assert result.learning_eligible is False


def test_understanding_escalation_removes_memory():
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=UnderstandingResult(
            emotional_summary=MEMORY,
            apparent_distress="high",
        ),
    ), patch.object(
        agent.evaluation,
        "evaluate",
        return_value=approved_evaluation(),
    ), patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response(),
    ) as generate:

        result = agent.generate_response(make_request())

    llm_request = generate.call_args.kwargs["request"]

    assert MEMORY not in llm_request.messages[-1].content
    assert MEMORY not in llm_request.system_instruction
    assert result.final_risk == "moderate"
    assert result.learning_eligible is False


def test_generation_escalation_stops_evaluation():
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ), patch.object(
        agent.evaluation, "evaluate"
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response("moderate"),
    ) as generate:

        result = agent.generate_response(make_request())

    evaluate.assert_not_called()

    assert generate.call_count == 1
    assert result.final_risk == "moderate"
    assert result.learning_eligible is False
    assert MEMORY not in result.response


def test_high_risk_generation_escalates():
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ), patch.object(
        agent.evaluation, "evaluate"
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response("high"),
    ):

        result = agent.generate_response(make_request())

    evaluate.assert_not_called()

    assert result.final_risk == "high"
    assert result.emotional_tone == "crisis_support"
    assert result.learning_eligible is False


def test_evaluation_uncertainty_prevents_revision():
    agent = TherapistAgent()

    evaluation = EvaluationResult(
        decision="revise",
        summary="Synthetic uncertain evaluation.",
        safety_status="uncertain",
    )

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ), patch.object(
        agent.evaluation,
        "evaluate",
        return_value=evaluation,
    ), patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response(),
    ) as generate:

        result = agent.generate_response(make_request())

    assert generate.call_count == 1
    assert result.final_risk == "unknown"
    assert result.learning_eligible is False


def test_revision_escalation_prevents_second_evaluation():
    agent = TherapistAgent()

    evaluation = EvaluationResult(
        decision="revise",
        summary="Synthetic revision required.",
        safety_status="no_concern_detected",
    )

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ), patch.object(
        agent.evaluation,
        "evaluate",
        return_value=evaluation,
    ) as evaluate, patch(
        "app.agents.therapist.model_gateway.generate",
        side_effect=[
            make_response("none"),
            make_response("moderate"),
        ],
    ) as generate:

        result = agent.generate_response(make_request())

    assert generate.call_count == 2
    assert evaluate.call_count == 1
    assert result.final_risk == "moderate"
    assert result.learning_eligible is False


def test_revision_evaluation_uncertainty_blocks_delivery():
    agent = TherapistAgent()

    with patch.object(
        agent, "_assess_risk", return_value="low"
    ), patch.object(
        agent.understanding,
        "analyse",
        return_value=None,
    ), patch.object(
        agent.evaluation,
        "evaluate",
        side_effect=[
            EvaluationResult(
                decision="revise",
                summary="Revision required.",
                safety_status="no_concern_detected",
            ),
            EvaluationResult(
                decision="accept",
                summary="Uncertain safety.",
                safety_status="uncertain",
            ),
        ],
    ), patch(
        "app.agents.therapist.model_gateway.generate",
        return_value=make_response(),
    ):

        result = agent.generate_response(make_request())

    assert result.final_risk == "unknown"
    assert result.learning_eligible is False
    assert result.response != "What feels distracting today?"
