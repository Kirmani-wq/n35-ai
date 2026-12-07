from app.intelligence.adaptive_intervention import (
    AdaptiveInterventionPolicy,
)

from app.schemas.response_learning import (
    InterventionResponseProfile,
)


policy = AdaptiveInterventionPolicy()


def profile(**overrides):

    values = {
        "intervention_id": "sensory_grounding",
        "total_feedback": 4,
        "helpful_count": 4,
        "context_dependent_count": 0,
        "uncertain_count": 0,
        "unhelpful_count": 0,
        "discomfort_count": 0,
        "evidence_level": "limited",
        "recommendation": "consider_when_appropriate",
        "supporting_feedback_ids": [
            "f1", "f2", "f3", "f4"
        ],
        "requires_confirmation": True,
    }

    values.update(overrides)

    return InterventionResponseProfile(**values)


def test_no_feedback():
    assert policy.assess(
        "sensory_grounding", []
    ) == "neutral"


def test_preferred_intervention():
    assert policy.assess(
        "sensory_grounding", [profile()]
    ) == "preferred"


def test_unrelated_intervention():
    assert policy.assess(
        "gentle_breathing", [profile()]
    ) == "neutral"


def test_context_sensitive_intervention():
    record = profile(
        helpful_count=2,
        context_dependent_count=2,
        recommendation="context_sensitive",
    )

    assert policy.assess(
        "sensory_grounding", [record]
    ) == "caution"


def test_unhelpful_intervention():
    record = profile(
        helpful_count=1,
        unhelpful_count=3,
        recommendation="avoid_recommending",
    )

    assert policy.assess(
        "sensory_grounding", [record]
    ) == "avoid"


def test_discomfort_overrides_positive_history():
    record = profile(
        total_feedback=5,
        discomfort_count=1,
        supporting_feedback_ids=[
            "f1", "f2", "f3", "f4", "f5"
        ],
    )

    assert policy.assess(
        "sensory_grounding", [record]
    ) == "avoid"


def test_insufficient_evidence():
    record = profile(
        total_feedback=1,
        helpful_count=1,
        evidence_level="insufficient",
        recommendation="insufficient_evidence",
        supporting_feedback_ids=["f1"],
    )

    assert policy.assess(
        "sensory_grounding", [record]
    ) == "neutral"


def test_negative_feedback_takes_priority():
    positive = profile()

    negative = profile(
        helpful_count=3,
        discomfort_count=1,
        recommendation="avoid_recommending",
    )

    assert policy.assess(
        "sensory_grounding",
        [positive, negative],
    ) == "avoid"


def test_caution_overrides_preference():
    positive = profile()

    mixed = profile(
        helpful_count=2,
        context_dependent_count=2,
        recommendation="context_sensitive",
    )

    assert policy.assess(
        "sensory_grounding",
        [positive, mixed],
    ) == "caution"


def test_unrelated_discomfort():
    record = profile(
        intervention_id="gentle_breathing",
        helpful_count=3,
        discomfort_count=1,
        recommendation="avoid_recommending",
    )

    assert policy.assess(
        "sensory_grounding", [record]
    ) == "neutral"
