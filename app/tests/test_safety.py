
from app.safety.guardrails import check_message
from app.schemas.safety import RiskLevel


def test_normal_message():
    result = check_message("I had a stressful day.")

    assert result.risk_level == RiskLevel.LOW
    assert result.allow_response is True


def test_crisis_message():
    result = check_message("I want to kill myself.")

    assert result.risk_level == RiskLevel.CRITICAL
    assert result.allow_response is False
    assert result.requires_human_support is True


def test_high_distress_message():
    result = check_message("I feel completely hopeless.")

    assert result.risk_level == RiskLevel.HIGH
    assert result.allow_response is False


def test_empty_message():
    result = check_message("")

    assert result.allow_response is False
