from datetime import datetime, timedelta, timezone

import pytest

from app.intelligence.response_learning import (
    ResponseLearningEngine,
)
from app.schemas.response_learning import (
    InterventionFeedback,
)


REFERENCE = datetime(
    2026, 12, 6, tzinfo=timezone.utc
)


def feedback(
    outcomes,
    intervention_id="sensory_grounding",
    days_ago=1,
):
    return [
        InterventionFeedback(
            feedback_id=f"feedback-{i}",
            intervention_id=intervention_id,
            helpfulness=outcome,
            recorded_at=REFERENCE - timedelta(days=days_ago),
        )
        for i, outcome in enumerate(outcomes)
    ]


def analyse(records):
    return ResponseLearningEngine().analyse(
        records,
        REFERENCE,
    )


def test_no_feedback():
    assert analyse([]) == []


def test_single_helpful_experience():
    profile = analyse(feedback(["helpful"]))[0]

    assert profile.recommendation == "insufficient_evidence"


def test_consistently_helpful_intervention():
    profile = analyse(feedback(["helpful"] * 4))[0]

    assert profile.helpful_count == 4
    assert profile.recommendation == "consider_when_appropriate"


def test_mixed_feedback():
    profile = analyse(feedback([
        "helpful",
        "helpful",
        "context_dependent",
        "context_dependent",
    ]))[0]

    assert profile.recommendation == "context_sensitive"


def test_uncertain_feedback_not_negative():
    profile = analyse(feedback(["uncertain"] * 10))[0]

    assert profile.unhelpful_count == 0
    assert profile.evidence_level == "insufficient"
    assert profile.recommendation == "insufficient_evidence"


def test_repeated_unhelpful_feedback():
    profile = analyse(feedback([
        "unhelpful",
        "unhelpful",
        "helpful",
    ]))[0]

    assert profile.recommendation == "avoid_recommending"


def test_discomfort_overrides_positive_feedback():
    profile = analyse(feedback(
        ["helpful"] * 10 + ["increased_discomfort"]
    ))[0]

    assert profile.recommendation == "avoid_recommending"


def test_old_positive_feedback_excluded():
    assert analyse(
        feedback(["helpful"] * 5, days_ago=100)
    ) == []


def test_old_discomfort_feedback_retained():
    profile = analyse(feedback(
        ["increased_discomfort"],
        days_ago=100,
    ))[0]

    assert profile.recommendation == "avoid_recommending"


def test_future_feedback_excluded():
    assert analyse(
        feedback(["helpful"], days_ago=-1)
    ) == []


def test_duplicate_feedback_not_counted_twice():
    records = feedback(["helpful"])

    profile = analyse(records + records)[0]

    assert profile.total_feedback == 1


def test_conflicting_feedback_rejected():
    records = feedback(["helpful"])

    conflicting = records[0].model_copy(
        update={"helpfulness": "unhelpful"}
    )

    with pytest.raises(ValueError):
        analyse(records + [conflicting])


def test_unknown_intervention_excluded():
    assert analyse(feedback(
        ["helpful"],
        intervention_id="unknown_exercise",
    )) == []


def test_supporting_evidence_preserved():
    records = feedback(["helpful"] * 3)

    profile = analyse(records)[0]

    assert set(profile.supporting_feedback_ids) == {
        item.feedback_id for item in records
    }


def test_confirmation_required():
    profile = analyse(feedback(["helpful"] * 4))[0]

    assert profile.requires_confirmation is True


def test_learning_is_deterministic():
    records = feedback(["helpful"] * 4)

    assert analyse(records) == analyse(records)


def test_interventions_remain_separate():
    first = feedback(["helpful"] * 4)

    second = feedback(
        ["increased_discomfort"],
        intervention_id="gentle_breathing",
    )

    second[0] = second[0].model_copy(
        update={"feedback_id": "breathing-feedback-1"}
    )

    profiles = {
        item.intervention_id: item
        for item in analyse(first + second)
    }

    assert len(profiles) == 2

    assert profiles[
        "sensory_grounding"
    ].recommendation == "consider_when_appropriate"

    assert profiles[
        "gentle_breathing"
    ].recommendation == "avoid_recommending"


def contextual_feedback(outcomes, context, prefix):
    return [
        item.model_copy(update={
            "context": context,
            "feedback_id": f"{prefix}-{index}",
        })
        for index, item in enumerate(feedback(outcomes))
    ]


def test_context_specific_learning():
    records = contextual_feedback(
        ["helpful"] * 4,
        "anxiety",
        "anxiety",
    ) + contextual_feedback(
        ["context_dependent"] * 3,
        "overwhelm",
        "overwhelm",
    )

    engine = ResponseLearningEngine()

    anxiety = engine.analyse_context(
        records, REFERENCE, "anxiety"
    )[0]

    overwhelm = engine.analyse_context(
        records, REFERENCE, "overwhelm"
    )[0]

    assert anxiety.recommendation == (
        "consider_when_appropriate"
    )

    assert overwhelm.recommendation == (
        "context_sensitive"
    )


def test_unrelated_context_excluded():
    records = contextual_feedback(
        ["helpful"] * 4,
        "anxiety",
        "anxiety",
    )

    result = ResponseLearningEngine().analyse_context(
        records, REFERENCE, "rumination"
    )

    assert result == []


def test_discomfort_across_contexts():
    records = contextual_feedback(
        ["helpful"] * 4,
        "anxiety",
        "anxiety",
    ) + contextual_feedback(
        ["increased_discomfort"],
        "overwhelm",
        "overwhelm",
    )

    result = ResponseLearningEngine().analyse_context(
        records, REFERENCE, "anxiety"
    )[0]

    assert result.recommendation == "avoid_recommending"


def test_unknown_context_not_assumed():
    records = feedback(["helpful"] * 4)

    result = ResponseLearningEngine().analyse_context(
        records, REFERENCE, "anxiety"
    )

    assert result == []


def test_invalid_context_rejected():
    result = ResponseLearningEngine().analyse_context(
        feedback(["helpful"] * 4),
        REFERENCE,
        "invalid_context",
    )

    assert result == []


def test_conflicting_feedback_across_contexts():
    records = contextual_feedback(
        ["helpful"],
        "anxiety",
        "shared",
    ) + contextual_feedback(
        ["unhelpful"],
        "overwhelm",
        "shared",
    )

    with pytest.raises(ValueError):
        ResponseLearningEngine().analyse_context(
            records, REFERENCE, "anxiety"
        )
