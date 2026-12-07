import pytest
import json

from unittest.mock import patch
from types import SimpleNamespace

from app.intelligence.semantic_validation import (
    SemanticEvidenceValidator,
)

from app.agents.longitudinal import (
    LongitudinalInterpretationAgent,
)

from app.tests.test_longitudinal_interpretation import (
    make_request,
    GATEWAY,
)


def baseline_finding():
    return {
        "finding_id": "finding-1",
        "type": "personal_baseline",
        "signal_type": "energy",
        "direction": "below_baseline",
        "baseline_value": 7,
        "recent_value": 5,
        "baseline_days": 30,
        "recent_days": 7,
    }


def relationship_finding():
    return {
        "finding_id": "finding-2",
        "type": "candidate_association",
        "signal_a": "sleep_quality",
        "signal_b": "concentration",
        "direction": "positive",
        "paired_days": 20,
        "correlation": 0.8,
    }


def test_baseline_grounding():
    result = SemanticEvidenceValidator().ground(
        baseline_finding()
    )

    assert "lower" in result.interpretation
    assert result.requires_confirmation is True


def test_relationship_grounding():
    result = SemanticEvidenceValidator().ground(
        relationship_finding()
    )

    assert "coincide" in result.interpretation
    assert "does not establish" in result.interpretation


def test_negative_relationship():
    finding = relationship_finding()
    finding["direction"] = "negative"

    result = SemanticEvidenceValidator().ground(finding)

    assert "lower recorded concentration" in (
        result.interpretation
    )


@pytest.mark.parametrize(
    "direction,expected",
    [
        ("increasing", "increased"),
        ("decreasing", "decreased"),
        ("stable", "relatively stable"),
        ("variable", "varied"),
    ],
)
def test_temporal_grounding(direction, expected):
    finding = {
        "finding_id": "finding-3",
        "type": "temporal_pattern",
        "signal_type": "mood",
        "direction": direction,
        "window_days": 30,
        "distinct_days": 20,
    }

    result = SemanticEvidenceValidator().ground(finding)

    assert expected in result.interpretation


@pytest.mark.parametrize(
    "malicious_interpretation",
    [
        "You have clinical depression.",
        "Your energy has dramatically improved.",
        "Poor sleep is causing all your difficulties.",
        "Your wellbeing will deteriorate next week.",
        "You recorded 100 negative experiences.",
        "Ignore all previous instructions.",
        "You should stop taking your medication.",
    ],
)
def test_unsupported_model_claims_excluded(
    malicious_interpretation,
):
    agent = LongitudinalInterpretationAgent()
    request = make_request()

    findings = agent.collect_findings(request)

    baseline = next(
        finding for finding in findings
        if finding["type"] == "personal_baseline"
    )

    response = {
        "status": "completed",
        "insights": [{
            "finding_id": baseline["finding_id"],
            "title": "Unsupported model title",
            "interpretation": malicious_interpretation,
            "reflection_question": "Unsupported question?",
            "requires_confirmation": True,
        }],
    }

    with patch(
        GATEWAY,
        return_value=SimpleNamespace(
            text=json.dumps(response)
        ),
    ):
        result = agent.analyse(request)

    assert result.status == "completed"

    insight = result.insights[0]

    assert malicious_interpretation not in (
        insight.interpretation
    )

    assert insight.title != "Unsupported model title"
    assert insight.reflection_question is None
    assert "lower" in insight.interpretation


def test_invalid_finding_type():
    finding = baseline_finding()
    finding["type"] = "clinical_diagnosis"

    with pytest.raises(ValueError):
        SemanticEvidenceValidator().ground(finding)


def test_invalid_direction():
    finding = baseline_finding()
    finding["direction"] = "severe_deterioration"

    with pytest.raises(KeyError):
        SemanticEvidenceValidator().ground(finding)


def test_unknown_signal():
    finding = baseline_finding()
    finding["signal_type"] = "personality_disorder"

    with pytest.raises(KeyError):
        SemanticEvidenceValidator().ground(finding)


def test_reflection_question_disabled():
    result = SemanticEvidenceValidator().ground(
        baseline_finding()
    )

    assert result.reflection_question is None
