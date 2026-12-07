import json

from unittest.mock import patch
from types import SimpleNamespace

from app.agents.longitudinal import (
    LongitudinalInterpretationAgent,
)

from app.tests.test_longitudinal_interpretation import (
    make_request,
    GATEWAY,
)


def generate_insight(request, supplied_evidence=None):

    agent = LongitudinalInterpretationAgent()

    findings = agent.collect_findings(request)

    baseline = next(
        finding for finding in findings
        if finding["type"] == "personal_baseline"
    )

    insight = {
        "finding_id": baseline["finding_id"],
        "title": "Energy pattern",
        "interpretation": "Recent energy changes.",
        "reflection_question": None,
        "requires_confirmation": True,
    }

    if supplied_evidence is not None:
        insight["evidence"] = supplied_evidence

    response = {
        "status": "completed",
        "insights": [insight],
    }

    with patch(
        GATEWAY,
        return_value=SimpleNamespace(
            text=json.dumps(response)
        ),
    ) as gateway:

        result = agent.analyse(request)

    return result, baseline, gateway


def test_evidence_attached():

    result, _, _ = generate_insight(make_request())

    assert result.status == "completed"
    assert result.insights[0].evidence is not None


def test_evidence_matches_original_findings():

    result, baseline, _ = generate_insight(
        make_request()
    )

    evidence = result.insights[0].evidence

    assert set(evidence.supporting_signal_ids) == set(
        baseline["supporting_signal_ids"]
    )


def test_evidence_references_existing_signals():

    request = make_request()

    result, _, _ = generate_insight(request)

    valid_ids = {
        signal.signal_id
        for signal in request.signals
    }

    evidence = result.insights[0].evidence

    assert set(
        evidence.supporting_signal_ids
    ).issubset(valid_ids)


def test_baseline_evidence_count():

    result, _, _ = generate_insight(make_request())

    evidence = result.insights[0].evidence

    assert len(evidence.supporting_signal_ids) == 37


def test_evidence_ids_unique():

    result, _, _ = generate_insight(make_request())

    ids = result.insights[0].evidence.supporting_signal_ids

    assert len(ids) == len(set(ids))


def test_finding_type_preserved():

    result, _, _ = generate_insight(make_request())

    assert (
        result.insights[0].evidence.finding_type
        == "personal_baseline"
    )


def test_engine_version():

    result, _, _ = generate_insight(make_request())

    assert (
        result.insights[0].evidence.engine_version
        == "longitudinal-v1"
    )


def test_reference_metadata():

    request = make_request()

    result, _, _ = generate_insight(request)

    evidence = result.insights[0].evidence

    assert evidence.reference_time == (
        request.reference_time.isoformat()
    )

    assert evidence.timezone == request.timezone
    assert evidence.window_days == request.window_days


def test_observation_ids_not_sent_to_llm():

    result, _, gateway = generate_insight(make_request())

    gateway.assert_not_called()

    assert result.status == "completed"
    assert result.insights
    assert result.insights[0].evidence is not None


def test_model_cannot_replace_trusted_evidence():

    request = make_request()

    fabricated = {
        "finding_type": "candidate_association",
        "supporting_signal_ids": ["fabricated-id"],
        "window_days": 7,
        "reference_time": "2020-01-01T00:00:00Z",
        "timezone": "UTC",
        "engine_version": "longitudinal-v1",
    }

    result, baseline, _ = generate_insight(
        request,
        supplied_evidence=fabricated,
    )

    assert result.status == "completed"

    evidence = result.insights[0].evidence

    assert "fabricated-id" not in (
        evidence.supporting_signal_ids
    )

    assert evidence.finding_type == "personal_baseline"

    assert set(evidence.supporting_signal_ids) == set(
        baseline["supporting_signal_ids"]
    )

    assert evidence.window_days == request.window_days
