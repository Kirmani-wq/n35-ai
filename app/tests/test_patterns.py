
from unittest.mock import patch

from app.agents.patterns import PatternRecognitionAgent
from app.schemas.companion import CompanionRequest
from app.schemas.patterns import (
    PatternAnalysisResult,
    PatternObservation,
    PatternEvidence,
)


def make_analysis(evidence):
    return PatternAnalysisResult(
        summary="Synthetic pattern analysis.",
        patterns=[
            PatternObservation(
                pattern_type="reassurance_seeking",
                description="Possible repeated reassurance-seeking.",
                evidence=evidence,
            )
        ],
    )


def make_conversation():
    return [
        {
            "turn_index": 0,
            "role": "user",
            "content": "Are you sure I did not fail?",
        },
        {
            "turn_index": 1,
            "role": "assistant",
            "content": "One mistake does not define you.",
        },
        {
            "turn_index": 2,
            "role": "user",
            "content": "Are you absolutely sure?",
        },
        {
            "turn_index": 3,
            "role": "user",
            "content": "But what if I failed?",
        },
    ]


def test_insufficient_history():
    agent = PatternRecognitionAgent()

    with patch(
        "app.agents.patterns.model_gateway.generate"
    ) as generate:
        result = agent.analyse(
            CompanionRequest(message="I feel stressed.")
        )

    assert result.sufficient_history is False
    assert result.patterns == []
    generate.assert_not_called()


def test_fabricated_evidence_rejected():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=0,
            quote="Fabricated quotation.",
        )
    ])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    assert result.patterns == []


def test_assistant_evidence_rejected():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=1,
            quote="One mistake does not define you.",
        )
    ])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    assert result.patterns == []


def test_duplicate_evidence_not_counted():
    evidence = PatternEvidence(
        turn_index=0,
        quote="Are you sure I did not fail?",
    )

    analysis = make_analysis([evidence, evidence])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    assert result.patterns[0].occurrence_count == 1
    assert result.patterns[0].status == "isolated_observation"


def test_two_supporting_messages():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=0,
            quote="Are you sure I did not fail?",
        ),
        PatternEvidence(
            turn_index=2,
            quote="Are you absolutely sure?",
        ),
    ])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    pattern = result.patterns[0]

    assert pattern.occurrence_count == 2
    assert pattern.evidence_strength == "limited"
    assert pattern.status == "possible_pattern"


def test_three_supporting_messages():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=0,
            quote="Are you sure I did not fail?",
        ),
        PatternEvidence(
            turn_index=2,
            quote="Are you absolutely sure?",
        ),
        PatternEvidence(
            turn_index=3,
            quote="But what if I failed?",
        ),
    ])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    pattern = result.patterns[0]

    assert pattern.occurrence_count == 3
    assert pattern.evidence_strength == "supported"
    assert pattern.status == "possible_pattern"


def test_invalid_turn_index_rejected():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=99,
            quote="Are you absolutely sure?",
        )
    ])

    result = PatternRecognitionAgent().verify_evidence(
        analysis, make_conversation()
    )

    assert result.patterns == []


from app.schemas.companion import ConversationTurn
from app.llm.base import LLMResponse, LLMProviderError


def make_pattern_request():
    return CompanionRequest(
        message="Are you absolutely sure?",
        history=[
            ConversationTurn(
                role="user",
                content="Are you sure I did not fail?",
            ),
            ConversationTurn(
                role="assistant",
                content="One mistake does not define you.",
            ),
        ],
    )


def test_pattern_gateway_integration():
    analysis = make_analysis([
        PatternEvidence(
            turn_index=0,
            quote="Are you sure I did not fail?",
        ),
        PatternEvidence(
            turn_index=2,
            quote="Are you absolutely sure?",
        ),
    ])

    response = LLMResponse(
        text=analysis.model_dump_json(),
        provider="mock",
        model="mock-model",
        finish_reason="STOP",
    )

    with patch(
        "app.agents.patterns.model_gateway.generate",
        return_value=response,
    ) as generate:

        result = PatternRecognitionAgent().analyse(
            make_pattern_request()
        )

    assert result is not None
    assert len(result.patterns) == 1
    assert result.patterns[0].occurrence_count == 2
    assert generate.call_args.kwargs["agent"] == "pattern"


def test_pattern_gateway_failure():
    with patch(
        "app.agents.patterns.model_gateway.generate",
        side_effect=LLMProviderError("Provider unavailable"),
    ):
        result = PatternRecognitionAgent().analyse(
            make_pattern_request()
        )

    assert result is None


def test_pattern_invalid_json():
    response = LLMResponse(
        text="Invalid JSON",
        provider="mock",
        model="mock-model",
    )

    with patch(
        "app.agents.patterns.model_gateway.generate",
        return_value=response,
    ):
        result = PatternRecognitionAgent().analyse(
            make_pattern_request()
        )

    assert result is None
