
import pytest

from app.agents.strategy import StrategyEngine
from app.schemas.understanding import UnderstandingResult


def make_understanding(**kwargs):
    return UnderstandingResult(
        emotional_summary="Synthetic test scenario.",
        **kwargs,
    )


@pytest.mark.parametrize("risk", ["high", "unknown"])
def test_safety_takes_priority(risk):
    understanding = make_understanding(
        user_intent="practical_support"
    )

    result = StrategyEngine().decide(
        understanding, risk=risk
    )

    assert result.strategy == "encourage_human_support"
    assert result.allow_challenge is False
    assert result.allow_advice is False


def test_missing_understanding():
    result = StrategyEngine().decide(
        None, risk="low"
    )

    assert result.strategy == "listen"


def test_high_distress_requires_grounding():
    understanding = make_understanding(
        apparent_distress="high",
        recommended_strategy="gently_challenge",
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "grounding"
    assert result.allow_challenge is False


def test_moderate_risk_requires_grounding():
    understanding = make_understanding(
        user_intent="problem_solving"
    )

    result = StrategyEngine().decide(
        understanding, risk="moderate"
    )

    assert result.strategy == "grounding"
    assert result.allow_challenge is False


def test_practical_support():
    understanding = make_understanding(
        user_intent="practical_support",
        apparent_distress="low",
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "practical_support"
    assert result.allow_advice is True


def test_venting_requires_listening():
    understanding = make_understanding(
        user_intent="vent"
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "listen"
    assert result.max_questions == 0
    assert result.allow_advice is False


def test_reassurance_strategy():
    understanding = make_understanding(
        user_intent="seek_reassurance"
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "uncertainty_tolerance"


def test_rumination_strategy():
    understanding = make_understanding(
        thinking_patterns=["possible rumination"]
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "interrupt_rumination"


def test_gentle_challenge():
    understanding = make_understanding(
        apparent_distress="low",
        user_intent="emotional_exploration",
        recommended_strategy="gently_challenge",
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "gently_challenge"
    assert result.allow_challenge is True


def test_uncertain_distress_prevents_challenge():
    understanding = make_understanding(
        apparent_distress="unclear",
        user_intent="emotional_exploration",
        recommended_strategy="gently_challenge",
    )

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "reflect"
    assert result.allow_challenge is False


def test_default_reflective_strategy():
    understanding = make_understanding()

    result = StrategyEngine().decide(
        understanding, risk="low"
    )

    assert result.strategy == "reflect"
    assert result.allow_advice is False

from app.schemas.patterns import (
    PatternAnalysisResult,
    PatternObservation,
)


def make_pattern_analysis(pattern_type, count=3):
    return PatternAnalysisResult(
        summary="Synthetic recurring pattern.",
        sufficient_history=True,
        patterns=[
            PatternObservation(
                pattern_type=pattern_type,
                description="Possible recurring behaviour.",
                occurrence_count=count,
                evidence_strength=(
                    "supported" if count >= 3 else "limited"
                ),
                status="possible_pattern",
            )
        ],
    )


def test_supported_reassurance_changes_strategy():
    understanding = make_understanding(
        user_intent="emotional_exploration",
        apparent_distress="low",
    )

    result = StrategyEngine().decide(
        understanding,
        risk="low",
        pattern_analysis=make_pattern_analysis(
            "reassurance_seeking"
        ),
    )

    assert result.strategy == "uncertainty_tolerance"


def test_supported_rumination_changes_strategy():
    result = StrategyEngine().decide(
        make_understanding(apparent_distress="low"),
        risk="low",
        pattern_analysis=make_pattern_analysis(
            "rumination"
        ),
    )

    assert result.strategy == "interrupt_rumination"


def test_limited_pattern_does_not_override_strategy():
    result = StrategyEngine().decide(
        make_understanding(apparent_distress="low"),
        risk="low",
        pattern_analysis=make_pattern_analysis(
            "reassurance_seeking", count=2
        ),
    )

    assert result.strategy == "reflect"


def test_distress_overrides_recurring_patterns():
    result = StrategyEngine().decide(
        make_understanding(apparent_distress="high"),
        risk="low",
        pattern_analysis=make_pattern_analysis(
            "rumination"
        ),
    )

    assert result.strategy == "grounding"
    assert result.allow_challenge is False


def test_safety_overrides_recurring_patterns():
    result = StrategyEngine().decide(
        make_understanding(),
        risk="high",
        pattern_analysis=make_pattern_analysis(
            "reassurance_seeking"
        ),
    )

    assert result.strategy == "encourage_human_support"
