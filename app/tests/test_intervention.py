
import pytest

from app.agents.intervention import InterventionAgent
from app.schemas.understanding import UnderstandingResult
from app.schemas.strategy import StrategyDecision
from app.interventions.library import (
    get_intervention,
    list_interventions,
)


def make_understanding(**kwargs):
    return UnderstandingResult(
        emotional_summary="Synthetic test scenario.",
        **kwargs,
    )


def make_strategy(strategy, **kwargs):
    return StrategyDecision(
        strategy=strategy,
        reason="Synthetic test strategy.",
        conversation_goal="Support wellbeing.",
        **kwargs,
    )


@pytest.mark.parametrize(
    "risk", ["high", "moderate", "unknown"]
)
def test_safety_takes_priority(risk):
    result = InterventionAgent().select(
        make_understanding(),
        make_strategy("grounding"),
        risk=risk,
        prototype_mode=True,
    )

    assert result.action == "defer"
    assert result.intervention is None


def test_user_refusal_is_respected():
    result = InterventionAgent().select(
        make_understanding(),
        make_strategy("grounding"),
        risk="low",
        user_declined=True,
        prototype_mode=True,
    )

    assert result.action == "none"
    assert result.intervention is None


def test_missing_understanding():
    result = InterventionAgent().select(
        None,
        make_strategy("reflect"),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "none"


def test_venting_does_not_trigger_exercise():
    result = InterventionAgent().select(
        make_understanding(user_intent="vent"),
        make_strategy("listen"),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "none"


def test_grounding_selection():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="high"),
        make_strategy("grounding"),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "offer"
    assert result.intervention.intervention_id == (
        "sensory_grounding"
    )
    assert result.permission_prompt is not None


def test_uncertainty_intervention():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="low"),
        make_strategy("uncertainty_tolerance"),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "offer"
    assert result.intervention.intervention_id == (
        "uncertainty_reflection"
    )


def test_rumination_intervention():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="low"),
        make_strategy("interrupt_rumination"),
        risk="low",
        prototype_mode=True,
    )

    assert result.intervention.intervention_id == (
        "attention_shifting"
    )


def test_thought_reflection():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="low"),
        make_strategy(
            "gently_challenge",
            allow_challenge=True,
        ),
        risk="low",
        prototype_mode=True,
    )

    assert result.intervention.intervention_id == (
        "thought_reflection"
    )


def test_self_compassion_selection():
    result = InterventionAgent().select(
        make_understanding(
            apparent_distress="low",
            thinking_patterns=["self-criticism"],
        ),
        make_strategy("reflect"),
        risk="low",
        prototype_mode=True,
    )

    assert result.intervention.intervention_id == (
        "self_compassion"
    )


def test_repeated_intervention_is_deferred():
    result = InterventionAgent().select(
        make_understanding(),
        make_strategy("grounding"),
        risk="low",
        recent_intervention_ids=["sensory_grounding"],
        prototype_mode=True,
    )

    assert result.action == "defer"
    assert result.intervention is None


def test_unreviewed_intervention_blocked():
    result = InterventionAgent().select(
        make_understanding(),
        make_strategy("grounding"),
        risk="low",
    )

    assert result.action == "defer"
    assert result.intervention is None


def test_unclear_distress_prevents_reflection():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="unclear"),
        make_strategy(
            "gently_challenge",
            allow_challenge=True,
        ),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "defer"


def test_no_unnecessary_intervention():
    result = InterventionAgent().select(
        make_understanding(apparent_distress="low"),
        make_strategy("reflect"),
        risk="low",
        prototype_mode=True,
    )

    assert result.action == "none"


def test_library_contains_seven_interventions():
    assert len(list_interventions()) == 7


def test_library_returns_independent_copy():
    intervention = get_intervention("sensory_grounding")
    intervention.steps.clear()

    original = get_intervention("sensory_grounding")

    assert len(original.steps) > 0

