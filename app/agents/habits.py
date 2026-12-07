from app.schemas.habit_learning import HabitResponseProfile
from app.habits.library import HABIT_LIBRARY
from app.schemas.habit import HabitInput
from app.schemas.capacity import CapacityInput
from app.intelligence.capacity import CapacityEngine
from app.intelligence.adaptive_habits import AdaptiveHabitEngine


class HabitRecommendationAgent:

    def recommend(
        self,
        interests: list[str],
        goals: list[str],
        capacity: CapacityInput,
        existing_habit_ids: list[str] | None = None,
        excluded_habit_ids: list[str] | None = None,
        response_profiles: list[HabitResponseProfile] | None = None,
    ):

        assessment = CapacityEngine().assess(capacity)

        if assessment.recommendation in (
            "prioritise_rest",
            "clarify",
        ):
            return []

        interests_set = {
            item.strip().lower()
            for item in interests
            if item.strip()
        }

        goals_set = {
            item.strip().lower()
            for item in goals
            if item.strip()
        }

        excluded = (
            set(existing_habit_ids or [])
            | set(excluded_habit_ids or [])
        )

        preferences = {
            profile.habit_id: profile.preference
            for profile in response_profiles or []
        }

        candidates = []

        for habit in HABIT_LIBRARY:

            if habit["id"] in excluded:
                continue

            preference = preferences.get(
                habit["id"], "neutral"
            )

            if preference == "avoid":
                continue

            interest_matches = interests_set.intersection(
                habit["interests"]
            )

            goal_matches = goals_set.intersection(
                habit["goals"]
            )

            score = (
                len(interest_matches) * 3
                + len(goal_matches) * 2
            )

            if score == 0:
                continue

            if preference == "preferred":
                score += 3

            elif preference == "context_sensitive":
                score = max(1, score - 3)

            candidates.append((score, habit))

        candidates.sort(
            key=lambda item: (-item[0], item[1]["id"])
        )

        limit = (
            1 if assessment.capacity == "low" else 3
        )

        selected = [
            HabitInput(
                habit_id=habit["id"],
                name=habit["name"],
                duration_minutes=habit["duration_minutes"],
                minimum_minutes=habit["minimum_minutes"],
            )
            for _, habit in candidates[:limit]
        ]

        adapted = AdaptiveHabitEngine().adapt(
            selected,
            capacity,
        )

        return [
            item for item in adapted
            if item.action in ("maintain", "simplify")
        ]
