from datetime import datetime, timedelta, timezone

from app.intelligence.daily_intelligence import (
    DailyIntelligenceEngine,
)
from app.schemas.daily_intelligence import (
    DailyIntelligenceRequest,
)
from app.schemas.capacity import CapacityInput
from app.schemas.habit import HabitInput
from app.schemas.lifestyle import LifestyleObservation


engine = DailyIntelligenceEngine()


def request(energy=2, minutes=15, **overrides):
    values = {
        "capacity": CapacityInput(
            energy_level=energy,
            available_minutes=minutes,
        ),
        "habits": [
            HabitInput(
                habit_id="reading",
                name="Read a book",
                duration_minutes=20,
            )
        ],
        "interests": ["languages"],
        "goals": ["learning"],
    }

    values.update(overrides)

    return DailyIntelligenceRequest(**values)


def test_combined_daily_plan():
    result = engine.generate(request())

    assert len(result.adapted_habits) == 1
    assert len(result.suggested_habits) == 1
    assert result.total_suggested_minutes == 15


def test_existing_habit_adaptation():
    result = engine.generate(request())

    assert result.adapted_habits[0].suggested_duration_minutes == 10


def test_remaining_time_for_new_habits():
    result = engine.generate(request())

    assert result.suggested_habits[0].suggested_duration_minutes == 5


def test_no_remaining_time():
    result = engine.generate(request(minutes=10))

    assert result.suggested_habits == []
    assert result.total_suggested_minutes == 10


def test_rest_preference():
    result = engine.generate(
        request(
            capacity=CapacityInput(
                energy_level=5,
                prefers_rest=True,
            )
        )
    )

    assert result.total_suggested_minutes == 0
    assert result.suggested_habits == []


def test_unknown_capacity():
    result = engine.generate(request(energy=None))

    assert result.capacity.capacity == "unknown"
    assert result.suggested_habits == []


def test_existing_habits_not_recommended_again():
    result = engine.generate(
        request(
            energy=5,
            minutes=60,
            interests=["reading"],
            goals=[],
        )
    )

    assert result.suggested_habits == []


def test_excluded_recommendations():
    result = engine.generate(
        request(
            excluded_habit_ids=["language_learning"]
        )
    )

    assert result.suggested_habits == []


def test_no_available_time():
    result = engine.generate(request(minutes=0))

    assert result.total_suggested_minutes == 0


def test_no_habits_or_preferences():
    result = engine.generate(
        request(
            habits=[],
            interests=[],
            goals=[],
        )
    )

    assert result.total_suggested_minutes == 0


def test_shared_time_budget():
    for energy in range(1, 6):
        for minutes in [0, 5, 10, 30, 60]:
            result = engine.generate(
                request(
                    energy=energy,
                    minutes=minutes,
                )
            )

            assert result.total_suggested_minutes <= minutes


def test_confirmation_required():
    result = engine.generate(request())

    assert result.requires_confirmation is True


def test_original_habit_unchanged():
    data = request()

    engine.generate(data)

    assert data.habits[0].duration_minutes == 20


def test_lifestyle_insights_included():
    now = datetime(
        2026, 12, 6, 12,
        tzinfo=timezone.utc,
    )

    observations = [
        LifestyleObservation(
            observation_id=f"sleep-{day}",
            dimension="sleep_duration",
            value=480 if day > 7 else 360,
            recorded_at=now - timedelta(days=day),
            source="self_reported",
        )
        for day in range(1, 38)
    ]

    result = engine.generate(
        request(
            lifestyle_observations=observations,
            reference_time=now,
        )
    )

    assert len(result.lifestyle_insights) == 1

    # Historical observations do not override
    # current capacity or available time.
    assert result.capacity.capacity == "low"
    assert result.total_suggested_minutes == 15


def test_deterministic_daily_plan():
    data = request()

    assert engine.generate(data) == engine.generate(data)
