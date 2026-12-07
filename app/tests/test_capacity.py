import pytest

from pydantic import ValidationError
from app.schemas.capacity import CapacityInput
from app.intelligence.capacity import CapacityEngine


engine = CapacityEngine()


@pytest.mark.parametrize(
    "energy,capacity,multiplier",
    [
        (1, "very_low", 0.0),
        (2, "low", 0.5),
        (3, "moderate", 0.75),
        (4, "high", 1.0),
        (5, "high", 1.0),
    ],
)
def test_energy_levels(energy, capacity, multiplier):
    result = engine.assess(
        CapacityInput(energy_level=energy)
    )

    assert result.capacity == capacity
    assert result.suggested_duration_multiplier == multiplier


def test_missing_energy():
    result = engine.assess(CapacityInput())

    assert result.capacity == "unknown"
    assert result.recommendation == "clarify"


def test_low_capacity_mode():
    result = engine.assess(
        CapacityInput(
            energy_level=5,
            low_capacity_mode=True,
        )
    )

    assert result.capacity == "low"
    assert result.suggested_duration_multiplier == 0.5


def test_rest_preference_takes_priority():
    result = engine.assess(
        CapacityInput(
            energy_level=5,
            prefers_rest=True,
        )
    )

    assert result.recommendation == "prioritise_rest"
    assert result.suggested_duration_multiplier == 0


def test_no_available_time():
    result = engine.assess(
        CapacityInput(
            energy_level=5,
            available_minutes=0,
        )
    )

    assert result.suggested_duration_multiplier == 0


def test_mood_does_not_determine_capacity():
    low_mood = engine.assess(
        CapacityInput(
            energy_level=4,
            mood_level=1,
        )
    )

    high_mood = engine.assess(
        CapacityInput(
            energy_level=4,
            mood_level=5,
        )
    )

    assert low_mood == high_mood


@pytest.mark.parametrize("energy", [0, 6, -1, True])
def test_invalid_energy_rejected(energy):
    with pytest.raises(ValidationError):
        CapacityInput(energy_level=energy)


def test_negative_available_time_rejected():
    with pytest.raises(ValidationError):
        CapacityInput(available_minutes=-10)


def test_confirmation_required():
    result = engine.assess(
        CapacityInput(energy_level=3)
    )

    assert result.requires_confirmation is True


def test_deterministic_assessment():
    data = CapacityInput(energy_level=3)

    assert engine.assess(data) == engine.assess(data)
