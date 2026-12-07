import json

from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from types import SimpleNamespace

from app.agents.longitudinal import (
    LongitudinalInterpretationAgent,
)
from app.schemas.longitudinal import (
    LongitudinalRequest,
    WellbeingSignal,
    SignalType,
)


REFERENCE = datetime(
    2026, 12, 6, 18, 0, tzinfo=timezone.utc
)


def make_request():
    return LongitudinalRequest(
        signals=[
            WellbeingSignal(
                signal_id=f"energy-{day}",
                signal_type=SignalType.ENERGY,
                recorded_at=REFERENCE - timedelta(days=day),
                value=5 if day <= 7 else 7,
                source="user_check_in",
                context="PRIVATE_TEST_CONTEXT",
            )
            for day in range(1, 38)
        ],
        window_days=90,
        reference_time=REFERENCE,
        timezone="UTC",
    )


def model_response(findings):
    return SimpleNamespace(
        text=json.dumps({
            "status": "completed",
            "insights": findings,
        })
    )


def make_insight(finding_id="finding-1"):
    return {
        "finding_id": finding_id,
        "title": "Recent energy changes",
        "interpretation": (
            "Your recorded energy has recently been "
            "lower than your historical baseline."
        ),
        "reflection_question": None,
        "requires_confirmation": True,
    }


GATEWAY = "app.agents.longitudinal.model_gateway.generate"


def test_valid_interpretation():
    with patch(
        GATEWAY,
        return_value=model_response([make_insight()]),
    ):
        result = LongitudinalInterpretationAgent().analyse(
            make_request()
        )

    assert result.status == "completed"
    assert len(result.insights) == 1


def test_insufficient_data_skips_model():
    request = LongitudinalRequest(
        signals=[],
        reference_time=REFERENCE,
    )

    with patch(GATEWAY) as gateway:
        result = LongitudinalInterpretationAgent().analyse(
            request
        )

    gateway.assert_not_called()
    assert result.status == "insufficient_data"


def test_selected_findings_are_evidence_grounded():
    agent = LongitudinalInterpretationAgent()
    request = make_request()

    findings = agent.collect_findings(request)
    valid_ids = {f["finding_id"] for f in findings}

    result = agent.analyse(request)

    assert result.status == "completed"
    assert result.insights
    assert all(
        insight.finding_id in valid_ids
        for insight in result.insights
    )


def test_selected_findings_are_unique():
    result = LongitudinalInterpretationAgent().analyse(
        make_request()
    )

    ids = [item.finding_id for item in result.insights]

    assert ids
    assert len(ids) == len(set(ids))


def test_selection_is_deterministic():
    agent = LongitudinalInterpretationAgent()
    request = make_request()

    first = agent.analyse(request)
    second = agent.analyse(request)

    assert first.status == "completed"
    assert first.model_dump() == second.model_dump()


def test_provider_failure_does_not_affect_analysis():
    with patch(
        GATEWAY,
        side_effect=RuntimeError("Provider unavailable"),
    ) as gateway:
        result = LongitudinalInterpretationAgent().analyse(
            make_request()
        )

    gateway.assert_not_called()
    assert result.status == "completed"
    assert result.insights


def test_confirmation_remains_required():
    result = LongitudinalInterpretationAgent().analyse(
        make_request()
    )

    assert result.insights
    assert all(
        item.requires_confirmation is True
        for item in result.insights
    )


def test_raw_context_not_sent_to_model():
    with patch(GATEWAY) as gateway:
        result = LongitudinalInterpretationAgent().analyse(
            make_request()
        )

    gateway.assert_not_called()
    assert result.status == "completed"
    assert "PRIVATE_TEST_CONTEXT" not in result.model_dump_json()


def test_internal_engine_failure_fails_closed():
    agent = LongitudinalInterpretationAgent()

    with patch.object(
        agent,
        "collect_findings",
        side_effect=RuntimeError("Synthetic engine failure"),
    ):
        result = agent.analyse(make_request())

    assert result.status == "unavailable"
    assert result.insights == []


def test_association_does_not_claim_causation():
    from app.intelligence.semantic_validation import (
        SemanticEvidenceValidator,
    )

    result = SemanticEvidenceValidator().ground({
        "type": "candidate_association",
        "direction": "positive",
        "finding_id": "finding-1",
        "signal_a": "sleep_quality",
        "signal_b": "energy",
        "paired_days": 20,
    })

    assert "tentative association" in result.interpretation
    assert "does not establish cause and effect" in result.interpretation
    assert result.requires_confirmation is True


def test_baseline_is_nonclinical():
    result = LongitudinalInterpretationAgent().analyse(
        make_request()
    )

    assert result.status == "completed"

    baseline = next(
        item for item in result.insights
        if item.evidence.finding_type == "personal_baseline"
    )

    assert "not a clinical assessment" in baseline.interpretation
    assert "lower" in baseline.interpretation


def test_verified_findings_include_baseline():
    findings = (
        LongitudinalInterpretationAgent().collect_findings(
            make_request()
        )
    )

    baseline = next(
        finding for finding in findings
        if finding["type"] == "personal_baseline"
    )

    assert baseline["baseline_value"] == 7
    assert baseline["recent_value"] == 5
    assert baseline["direction"] == "below_baseline"
