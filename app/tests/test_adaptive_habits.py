import pytest

from app.schemas.habit import HabitInput
from app.schemas.capacity import CapacityInput
from app.intelligence.adaptive_habits import AdaptiveHabitEngine


engine = AdaptiveHabitEngine()


def habit(**overrides):
    values = {
        "habit_id": "reading",
        "name": "Read a book",
        "duration_minutes": 20,
    }

    values.update(overrides)

    return HabitInput(**values)


@pytest.mark.parametrize(
    "energy,duration,action",
    [
        (1, 0, "rest"),
        (2, 10, "simplify"),
        (3, 15, "simplify"),
        (4, 20, "maintain"),
        (5, 20, "maintain"),
    ],
)
def test_capacity_adaptation(energy, duration, action):
    result = engine.adapt(
        [habit()],
        CapacityInput(energy_level=energy),
    )[0]

    assert result.suggested_duration_minutes == duration
    assert result.action == action


def test_available_time_limit():
    result = engine.adapt(
        [habit()],
        CapacityInput(
            energy_level=5,
            available_minutes=8,
        ),
    )[0]

    assert result.suggested_duration_minutes == 8


def test_multiple_habits_respect_total_time():
    habits = [
        habit(),
        habit(
            habit_id="walking",
            name="Go for a walk",
            duration_minutes=30,
        ),
    ]

    results = engine.adapt(
        habits,
        CapacityInput(
            energy_level=2,
            available_minutes=15,
        ),
    )

    assert sum(
        item.suggested_duration_minutes or 0
        for item in results
    ) <= 15


def test_minimum_duration_respected():
    result = engine.adapt(
        [habit(minimum_minutes=15)],
        CapacityInput(energy_level=2),
    )[0]

    assert result.action == "skip"
    assert result.suggested_duration_minutes == 0


def test_unknown_capacity():
    result = engine.adapt(
        [habit()],
        CapacityInput(),
    )[0]

    assert result.action == "clarify"
    assert result.suggested_duration_minutes is None


def test_rest_preference():
    result = engine.adapt(
        [habit()],
        CapacityInput(
            energy_level=5,
            prefers_rest=True,
        ),
    )[0]

    assert result.action == "rest"


def test_inactive_habits_excluded():
    results = engine.adapt(
        [habit(active=False)],
        CapacityInput(energy_level=5),
    )

    assert results == []


def test_nonflexible_habit_requires_clarification():
    result = engine.adapt(
        [habit(flexible=False)],
        CapacityInput(energy_level=2),
    )[0]

    assert result.action == "clarify"


def test_duplicate_habits_rejected():
    with pytest.raises(ValueError):
        engine.adapt(
            [habit(), habit()],
            CapacityInput(energy_level=3),
        )


def test_invalid_minimum_duration():
    with pytest.raises(ValueError):
        engine.adapt(
            [habit(minimum_minutes=30)],
            CapacityInput(energy_level=3),
        )


def test_original_habit_unchanged():
    original = habit()

    engine.adapt(
        [original],
        CapacityInput(energy_level=2),
    )

    assert original.duration_minutes == 20


def test_user_confirmation_required():
    result = engine.adapt(
        [habit()],
        CapacityInput(energy_level=2),
    )[0]

    assert result.requires_confirmation is True


def test_no_habits():
    assert engine.adapt(
        [],
        CapacityInput(energy_level=3),
    ) == []


def test_no_automatic_duration_increase():
    for energy in range(1, 6):
        result = engine.adapt(
            [habit()],
            CapacityInput(energy_level=energy),
        )[0]

        assert result.suggested_duration_minutes <= 20
