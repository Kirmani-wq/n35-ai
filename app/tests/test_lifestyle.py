from datetime import datetime, timedelta, timezone

import pytest

from app.schemas.lifestyle import LifestyleObservation
from app.intelligence.lifestyle import LifestyleEngine
from app.intelligence.lifestyle_validation import (
    LifestyleValidationEngine,
)


REFERENCE = datetime(
    2026, 12, 6, 12, tzinfo=timezone.utc
)

engine = LifestyleEngine()


def observations(
    dimension="sleep_duration",
    historical=480,
    recent=360,
    source="self_reported",
    days=37,
):
    return [
        LifestyleObservation(
            observation_id=f"{dimension}-{day}",
            dimension=dimension,
            value=historical if day > 7 else recent,
            recorded_at=REFERENCE - timedelta(days=day),
            source=source,
        )
        for day in range(1, days + 1)
    ]


def test_sleep_duration_decline():
    result = engine.analyse(
        observations(), REFERENCE
    )

    assert len(result) == 1
    assert result[0].dimension == "sleep_duration"
    assert "lower" in result[0].observation


def test_screen_time_increase():
    result = engine.analyse(
        observations(
            "screen_time", 180, 300
        ),
        REFERENCE,
    )

    assert result[0].dimension == "screen_time"
    assert "higher" in result[0].observation


def test_energy_decline():
    result = engine.analyse(
        observations("energy", 4, 2),
        REFERENCE,
    )

    assert result[0].dimension == "energy"
    assert "lower" in result[0].observation


def test_sleep_quality_decline():
    result = engine.analyse(
        observations("sleep_quality", 4, 2),
        REFERENCE,
    )

    assert result[0].dimension == "sleep_quality"


def test_physical_activity_change():
    result = engine.analyse(
        observations("physical_activity", 30, 10),
        REFERENCE,
    )

    assert result[0].dimension == "physical_activity"


def test_meal_regularity_change():
    result = engine.analyse(
        observations("meal_regularity", 4, 2),
        REFERENCE,
    )

    assert result[0].dimension == "meal_regularity"


def test_routine_consistency_change():
    result = engine.analyse(
        observations("routine_consistency", 4, 2),
        REFERENCE,
    )

    assert result[0].dimension == "routine_consistency"


def test_stable_baseline():
    assert engine.analyse(
        observations(historical=480, recent=480),
        REFERENCE,
    ) == []


def test_small_change():
    assert engine.analyse(
        observations(historical=480, recent=460),
        REFERENCE,
    ) == []


def test_insufficient_history():
    assert engine.analyse(
        observations(days=10),
        REFERENCE,
    ) == []


def test_no_observations():
    assert engine.analyse([], REFERENCE) == []


def test_device_data_excluded():
    assert engine.analyse(
        observations(source="device_integration"),
        REFERENCE,
    ) == []


def test_duplicate_observations():
    records = observations()

    validated = LifestyleValidationEngine().validate(
        records + records,
        REFERENCE,
    )

    assert len(validated) == 37


def test_conflicting_observations():
    records = observations()

    conflict = records[0].model_copy(
        update={"value": 100}
    )

    with pytest.raises(ValueError):
        engine.analyse(
            records + [conflict],
            REFERENCE,
        )


def test_invalid_rating():
    with pytest.raises(ValueError):
        engine.analyse(
            observations("energy", 6, 2),
            REFERENCE,
        )


def test_invalid_daily_duration():
    with pytest.raises(ValueError):
        engine.analyse(
            observations("sleep_duration", 1500, 360),
            REFERENCE,
        )


def test_future_observation_excluded():
    records = observations()

    future = records[0].model_copy(
        update={
            "observation_id": "future",
            "recorded_at": REFERENCE + timedelta(days=1),
        }
    )

    validated = LifestyleValidationEngine().validate(
        records + [future],
        REFERENCE,
    )

    assert len(validated) == 37


def test_supporting_evidence():
    result = engine.analyse(
        observations(), REFERENCE
    )

    assert len(
        result[0].supporting_observation_ids
    ) == 37


def test_confirmation_required():
    result = engine.analyse(
        observations(), REFERENCE
    )

    assert result[0].requires_confirmation is True


def test_deterministic_analysis():
    records = observations()

    assert engine.analyse(
        records, REFERENCE
    ) == engine.analyse(
        records, REFERENCE
    )
