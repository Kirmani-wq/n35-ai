from app.agents.habits import HabitRecommendationAgent
from app.schemas.capacity import CapacityInput
from app.schemas.habit import HabitInput
from app.intelligence.habit_priority import HabitPriorityEngine

agent = HabitRecommendationAgent()


def recommend(interests=None, goals=None, energy=4, **kwargs):
    return agent.recommend(
        interests=interests or [],
        goals=goals or [],
        capacity=CapacityInput(energy_level=energy),
        **kwargs,
    )


def test_relevant_interest():
    results = recommend(interests=["reading"])

    assert results[0].habit_id == "reading"


def test_relevant_goal():
    results = recommend(goals=["sleep_routine"])

    assert results[0].habit_id == "evening_routine"


def test_no_preferences():
    assert recommend() == []


def test_unknown_interests():
    assert recommend(interests=["unknown_interest"]) == []


def test_existing_habits_excluded():
    results = recommend(
        interests=["reading"],
        existing_habit_ids=["reading"],
    )

    assert results == []


def test_excluded_habits_respected():
    results = recommend(
        interests=["walking"],
        excluded_habit_ids=["walking"],
    )

    assert results == []


def test_very_low_capacity():
    assert recommend(
        interests=["reading"],
        energy=1,
    ) == []


def test_unknown_capacity():
    assert recommend(
        interests=["reading"],
        energy=None,
    ) == []


def test_low_capacity_limits_recommendations():
    results = recommend(
        interests=["reading", "languages", "walking"],
        energy=2,
    )

    assert 0 < len(results) <= 1


def test_high_capacity_limits_recommendations():
    results = recommend(
        interests=["reading", "languages", "walking", "art"],
    )

    assert len(results) <= 3


def test_available_time_respected():
    results = agent.recommend(
        interests=["reading", "languages"],
        goals=["focus"],
        capacity=CapacityInput(
            energy_level=4,
            available_minutes=12,
        ),
    )

    assert sum(
        item.suggested_duration_minutes or 0
        for item in results
    ) <= 12


def test_rest_preference():
    results = agent.recommend(
        interests=["reading"],
        goals=["focus"],
        capacity=CapacityInput(
            energy_level=5,
            prefers_rest=True,
        ),
    )

    assert results == []


def test_interest_normalisation():
    assert recommend(
        interests=[" READING "]
    ) == recommend(interests=["reading"])


def test_confirmation_required():
    results = recommend(interests=["reading"])

    assert all(
        item.requires_confirmation
        for item in results
    )


def test_deterministic_recommendations():
    assert recommend(
        interests=["reading", "languages"]
    ) == recommend(
        interests=["reading", "languages"]
    )


def test_priority_order():
    habits = [
        HabitInput(
            habit_id="optional",
            name="Optional activity",
            duration_minutes=10,
            priority="optional",
        ),
        HabitInput(
            habit_id="important",
            name="Important activity",
            duration_minutes=10,
            priority="high",
        ),
    ]

    result = HabitPriorityEngine().prioritise(habits)

    assert result[0].habit_id == "important"


def test_meaningful_habit_priority():
    habits = [
        HabitInput(
            habit_id="ordinary",
            name="Ordinary activity",
            duration_minutes=10,
        ),
        HabitInput(
            habit_id="meaningful",
            name="Meaningful activity",
            duration_minutes=10,
            personally_meaningful=True,
        ),
    ]

    result = HabitPriorityEngine().prioritise(habits)

    assert result[0].habit_id == "meaningful"
