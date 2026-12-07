from datetime import datetime, timezone
from app.intelligence.habit_learning import HabitResponseLearningEngine

from app.schemas.daily_intelligence import (
    DailyIntelligenceRequest,
    DailyIntelligenceResult,
)
from app.intelligence.capacity import CapacityEngine
from app.intelligence.adaptive_habits import AdaptiveHabitEngine
from app.intelligence.lifestyle import LifestyleEngine
from app.agents.habits import HabitRecommendationAgent


class DailyIntelligenceEngine:

    def generate(
        self,
        request: DailyIntelligenceRequest,
    ) -> DailyIntelligenceResult:

        assessment = CapacityEngine().assess(
            request.capacity
        )

        adapted = AdaptiveHabitEngine().adapt(
            request.habits,
            request.capacity,
        )

        used_minutes = sum(
            item.suggested_duration_minutes or 0
            for item in adapted
        )

        remaining = request.capacity.available_minutes

        if remaining is not None:
            remaining = max(0, remaining - used_minutes)

        response_profiles = []

        if request.habit_feedback:
            reference = request.reference_time

            if reference is None:
                raise ValueError(
                    "Habit feedback requires a reference time."
                )

            if reference > datetime.now(timezone.utc):
                raise ValueError("Future reference time.")

            response_profiles = HabitResponseLearningEngine().analyse(
                request.habit_feedback,
                reference,
                current_capacity=assessment.capacity,
            )

        suggested = []

        if (
            assessment.recommendation not in (
                "prioritise_rest", "clarify"
            )
            and remaining != 0
        ):
            remaining_capacity = request.capacity.model_copy(
                update={"available_minutes": remaining}
            )

            suggested = HabitRecommendationAgent().recommend(
                interests=request.interests,
                goals=request.goals,
                capacity=remaining_capacity,
                existing_habit_ids=[
                    habit.habit_id
                    for habit in request.habits
                ],
                excluded_habit_ids=request.excluded_habit_ids,
                response_profiles=response_profiles,
            )

        lifestyle_insights = []

        if (
            request.lifestyle_observations
            and request.reference_time is not None
        ):
            lifestyle_insights = LifestyleEngine().analyse(
                request.lifestyle_observations,
                request.reference_time,
                request.timezone,
            )

        total = used_minutes + sum(
            item.suggested_duration_minutes or 0
            for item in suggested
        )

        return DailyIntelligenceResult(
            capacity=assessment,
            adapted_habits=adapted,
            suggested_habits=suggested,
            lifestyle_insights=lifestyle_insights,
            total_suggested_minutes=total,
        )
