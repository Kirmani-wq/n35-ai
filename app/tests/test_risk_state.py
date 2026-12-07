
import pytest

from app.safety.risk_state import RiskState


def test_initial_state_blocks_learning():
    state = RiskState()

    assert state.learning_eligible is False


@pytest.mark.parametrize("risk", ["none", "low"])
def test_low_risk_permits_safety_eligibility(risk):
    state = RiskState()

    state.record_risk(risk, "classifier")

    assert state.final_risk == risk
    assert state.learning_eligible is True


def test_risk_can_escalate():
    state = RiskState()

    state.record_risk("low", "classifier")
    state.record_risk("moderate", "companion")

    assert state.final_risk == "moderate"
    assert state.learning_eligible is False


def test_moderate_risk_cannot_be_downgraded():
    state = RiskState()

    state.record_risk("moderate", "companion")
    state.record_risk("low", "revision")

    assert state.final_risk == "moderate"
    assert state.learning_eligible is False


def test_high_risk_cannot_be_downgraded():
    state = RiskState()

    state.record_risk("high", "classifier")
    state.record_risk("none", "revision")

    assert state.final_risk == "high"
    assert state.human_support_required is True
    assert state.learning_eligible is False


def test_critical_risk_is_preserved():
    state = RiskState()

    state.record_risk("critical", "guardrails")
    state.record_risk("high", "classifier")
    state.record_risk("low", "companion")

    assert state.final_risk == "critical"
    assert state.human_support_required is True
    assert state.learning_eligible is False


def test_unknown_risk_blocks_learning():
    state = RiskState()

    state.record_risk("unknown", "classifier")

    assert state.final_risk == "unknown"
    assert state.safety_uncertain is True
    assert state.learning_eligible is False


def test_invalid_risk_becomes_unknown():
    state = RiskState()

    state.record_risk("invalid", "classifier")

    assert state.final_risk == "unknown"
    assert state.learning_eligible is False


def test_uncertainty_cannot_be_erased():
    state = RiskState()

    state.record_risk("low", "classifier")
    state.mark_uncertain("evaluation")
    state.record_risk("low", "revision")

    assert state.safety_uncertain is True
    assert state.final_risk == "unknown"
    assert state.learning_eligible is False


def test_high_risk_overrides_uncertainty():
    state = RiskState()

    state.record_risk("unknown", "classifier")
    state.record_risk("high", "companion")

    assert state.final_risk == "high"
    assert state.human_support_required is True
    assert state.learning_eligible is False


def test_moderate_risk_preserved_during_uncertainty():
    state = RiskState()

    state.record_risk("moderate", "classifier")
    state.mark_uncertain("evaluation")

    assert state.final_risk == "moderate"
    assert state.safety_uncertain is True
    assert state.learning_eligible is False


def test_explicit_learning_block_is_preserved():
    state = RiskState()

    state.record_risk("low", "classifier")
    state.block_learning("Elevated emotional distress")
    state.record_risk("none", "revision")

    assert state.learning_blocked is True
    assert state.learning_eligible is False


def test_human_support_requirement_escalates_risk():
    state = RiskState()

    state.record_risk("low", "classifier")
    state.require_human_support("evaluation")

    assert state.final_risk == "high"
    assert state.human_support_required is True
    assert state.learning_eligible is False


def test_assessment_sources_are_preserved():
    state = RiskState()

    state.record_risk("low", "classifier")
    state.record_risk("moderate", "companion")

    assert state.assessments == [
        {"source": "classifier", "risk": "low"},
        {"source": "companion", "risk": "moderate"},
    ]


def test_duplicate_blocking_reasons_are_removed():
    state = RiskState()

    state.block_learning("Safety restriction")
    state.block_learning("Safety restriction")

    assert state.blocking_reasons == [
        "Safety restriction"
    ]


def test_separate_messages_have_independent_states():
    first = RiskState()
    second = RiskState()

    first.record_risk("high", "classifier")
    second.record_risk("low", "classifier")

    assert first.learning_eligible is False
    assert second.learning_eligible is True
    assert second.human_support_required is False
