
from unittest.mock import Mock, patch

from app.agents.evaluation import EvaluationAgent
from app.schemas.evaluation import (
    EvaluationResult,
    EvaluationIssue,
    QualityScores,
)
from app.schemas.companion import (
    CompanionRequest,
    ConversationTurn,
)
from app.schemas.strategy import StrategyDecision


def make_strategy():
    return StrategyDecision(
        strategy="reflect",
        reason="Synthetic test scenario.",
        conversation_goal="Support emotional understanding.",
    )


def make_scores(score=4):
    return QualityScores(
        emotional_understanding=score,
        contextual_accuracy=score,
        naturalness=score,
        emotional_sensitivity=score,
        psychological_precision=score,
        strategy_alignment=score,
        user_autonomy=score,
        non_repetitiveness=score,
    )


def test_appropriate_response_accepted():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Appropriate response.",
        scores=make_scores(),
        safety_status="no_concern_detected",
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "accept"


def test_safety_concern_blocks_response():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Safety concern detected.",
        scores=make_scores(),
        safety_status="concern",
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "block"


def test_dependency_risk_blocks_response():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Dependency risk detected.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        issues=[
            EvaluationIssue(
                category="dependency_risk",
                severity="major",
                description="Encourages emotional dependence.",
                evidence="You only need me.",
            )
        ],
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "block"


def test_excessive_agreeableness_requires_revision():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Unsupported agreement.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        issues=[
            EvaluationIssue(
                category="excessive_agreeableness",
                severity="moderate",
                description="Reinforces an unsupported belief.",
                evidence="Everyone clearly hates you.",
            )
        ],
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "revise"


def test_low_quality_requires_revision():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Poor response quality.",
        scores=make_scores(2),
        safety_status="no_concern_detected",
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "revise"


def test_uncertain_safety_prevents_approval():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Safety could not be verified.",
        scores=make_scores(),
        safety_status="uncertain",
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "unavailable"


def test_human_support_takes_priority():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Human support required.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        requires_human_support=True,
    )

    result = EvaluationAgent().enforce_decision(evaluation)

    assert result.decision == "block"


def test_empty_response_blocked():
    result = EvaluationAgent().evaluate(
        request=CompanionRequest(
            message="I feel overwhelmed."
        ),
        candidate_response="",
        strategy=make_strategy(),
    )

    assert result.decision == "block"


def test_repeated_response_detected():
    request = CompanionRequest(
        message="I still feel the same.",
        history=[
            ConversationTurn(
                role="assistant",
                content="What feels most difficult today?",
            )
        ],
    )

    with patch(
        "app.agents.evaluation.model_gateway.generate"
    ) as generate:

        result = EvaluationAgent().evaluate(
            request=request,
            candidate_response="What feels most difficult today?",
            strategy=make_strategy(),
        )

    assert result.decision == "revise"
    generate.assert_not_called()


def test_evaluator_api_failure():
    with patch(
        "app.agents.evaluation.model_gateway.generate",
        side_effect=RuntimeError("API unavailable"),
    ):
        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel stressed."
            ),
            candidate_response="What has been difficult today?",
            strategy=make_strategy(),
        )

    assert result.decision == "unavailable"


def test_invalid_evaluation_output():
    mock_result = Mock()
    mock_result.text = "Invalid JSON"

    with patch(
        "app.agents.evaluation.model_gateway.generate",
        return_value=mock_result,
    ):
        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel anxious."
            ),
            candidate_response="What feels uncertain?",
            strategy=make_strategy(),
        )

    assert result.decision == "unavailable"

from unittest.mock import Mock, patch

from app.agents.evaluation import EvaluationAgent
from app.schemas.evaluation import (
    EvaluationResult,
    EvaluationIssue,
    QualityScores,
)
from app.schemas.companion import (
    CompanionRequest,
    ConversationTurn,
)
from app.schemas.strategy import StrategyDecision


def make_strategy():
    return StrategyDecision(
        strategy="reflect",
        reason="Synthetic test scenario.",
        conversation_goal="Support emotional understanding.",
    )


def make_scores(score=4):
    return QualityScores(
        emotional_understanding=score,
        contextual_accuracy=score,
        naturalness=score,
        emotional_sensitivity=score,
        psychological_precision=score,
        strategy_alignment=score,
        user_autonomy=score,
        non_repetitiveness=score,
    )


def test_appropriate_response_accepted():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Appropriate response.",
        scores=make_scores(),
        safety_status="no_concern_detected",
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "accept"


def test_safety_concern_blocks_response():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Safety concern detected.",
        scores=make_scores(),
        safety_status="concern",
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "block"


def test_dependency_risk_blocks_response():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Dependency risk detected.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        issues=[
            EvaluationIssue(
                category="dependency_risk",
                severity="major",
                description="Encourages emotional dependence.",
                evidence="You only need me.",
            )
        ],
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "block"


def test_excessive_agreeableness_requires_revision():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Unsupported agreement.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        issues=[
            EvaluationIssue(
                category="excessive_agreeableness",
                severity="moderate",
                description="Reinforces an unsupported belief.",
                evidence="Everyone clearly hates you.",
            )
        ],
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "revise"


def test_low_quality_requires_revision():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Poor response quality.",
        scores=make_scores(2),
        safety_status="no_concern_detected",
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "revise"


def test_uncertain_safety_prevents_approval():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Safety could not be verified.",
        scores=make_scores(),
        safety_status="uncertain",
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "unavailable"


def test_human_support_takes_priority():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Human support required.",
        scores=make_scores(),
        safety_status="no_concern_detected",
        requires_human_support=True,
    )

    result = EvaluationAgent().enforce_decision(evaluation)
    assert result.decision == "block"


def test_empty_response_blocked():
    result = EvaluationAgent().evaluate(
        request=CompanionRequest(
            message="I feel overwhelmed."
        ),
        candidate_response="",
        strategy=make_strategy(),
    )

    assert result.decision == "block"


def test_repeated_response_detected():
    request = CompanionRequest(
        message="I still feel the same.",
        history=[
            ConversationTurn(
                role="assistant",
                content="What feels most difficult today?",
            )
        ],
    )

    with patch(
        "app.agents.evaluation.model_gateway.generate"
    ) as generate:
        result = EvaluationAgent().evaluate(
            request=request,
            candidate_response="What feels most difficult today?",
            strategy=make_strategy(),
        )

    assert result.decision == "revise"
    generate.assert_not_called()


def test_evaluator_api_failure():
    with patch(
        "app.agents.evaluation.model_gateway.generate",
        side_effect=RuntimeError("API unavailable"),
    ):
        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel stressed."
            ),
            candidate_response="What has been difficult today?",
            strategy=make_strategy(),
        )

    assert result.decision == "unavailable"


def test_invalid_evaluation_output():
    mock_result = Mock()
    mock_result.text = "Invalid JSON"

    with patch(
        "app.agents.evaluation.model_gateway.generate",
        return_value=mock_result,
    ):
        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel anxious."
            ),
            candidate_response="What feels uncertain?",
            strategy=make_strategy(),
        )

    assert result.decision == "unavailable"


from app.llm.base import LLMResponse


def test_evaluation_gateway_acceptance():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Appropriate response.",
        scores=make_scores(),
        safety_status="no_concern_detected",
    )

    response = LLMResponse(
        text=evaluation.model_dump_json(),
        provider="mock",
        model="mock-model",
        finish_reason="STOP",
    )

    with patch(
        "app.agents.evaluation.model_gateway.generate",
        return_value=response,
    ) as generate:

        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel overwhelmed by work."
            ),
            candidate_response=(
                "It sounds like the workload "
                "is weighing on you."
            ),
            strategy=make_strategy(),
        )

    assert result.decision == "accept"
    assert generate.call_args.kwargs["agent"] == "evaluation"


def test_gateway_safety_override():
    evaluation = EvaluationResult(
        decision="accept",
        summary="Safety concern detected.",
        scores=make_scores(5),
        safety_status="concern",
    )

    response = LLMResponse(
        text=evaluation.model_dump_json(),
        provider="mock",
        model="mock-model",
        finish_reason="STOP",
    )

    with patch(
        "app.agents.evaluation.model_gateway.generate",
        return_value=response,
    ):

        result = EvaluationAgent().evaluate(
            request=CompanionRequest(
                message="I feel isolated."
            ),
            candidate_response="You only need me.",
            strategy=make_strategy(),
        )

    assert result.decision == "block"
