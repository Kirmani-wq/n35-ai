from app.intelligence.habit_priority import HabitPriorityEngine
from app.schemas.capacity import CapacityInput
from app.schemas.habit import HabitInput, HabitAdaptation
from app.intelligence.capacity import CapacityEngine


class AdaptiveHabitEngine:

    def adapt(
        self,
        habits: list[HabitInput],
        capacity: CapacityInput,
    ) -> list[HabitAdaptation]:

        assessment = CapacityEngine().assess(capacity)

        remaining = capacity.available_minutes

        results = []
        seen = set()

        prioritised = HabitPriorityEngine().prioritise(habits)

        for habit in prioritised:

            if habit.habit_id in seen:
                raise ValueError("Duplicate habit identifier.")

            seen.add(habit.habit_id)

            if not habit.active:
                continue

            if habit.minimum_minutes > habit.duration_minutes:
                raise ValueError("Invalid minimum habit duration.")

            duration = None

            if assessment.recommendation == "prioritise_rest":
                action = "rest"
                duration = 0
                reason = "Rest is a valid choice today."

            elif assessment.recommendation == "clarify":
                action = "clarify"
                reason = "Ask about current capacity before adapting."

            elif not habit.flexible:
                action = "clarify"
                reason = "This routine should not be changed automatically."

            else:
                proposed = int(
                    habit.duration_minutes
                    * assessment.suggested_duration_multiplier
                )

                if remaining is not None:
                    proposed = min(proposed, remaining)

                if proposed < habit.minimum_minutes:
                    action = "skip"
                    duration = 0
                    reason = "The routine may not fit today's capacity."

                elif proposed < habit.duration_minutes:
                    action = "simplify"
                    duration = proposed
                    reason = "A shorter routine may be more manageable."

                else:
                    action = "maintain"
                    duration = habit.duration_minutes
                    reason = "Maintain the usual routine if desired."

            if remaining is not None and duration is not None:
                remaining = max(0, remaining - duration)

            results.append(
                HabitAdaptation(
                    habit_id=habit.habit_id,
                    name=habit.name,
                    original_duration_minutes=habit.duration_minutes,
                    suggested_duration_minutes=duration,
                    action=action,
                    reason=reason,
                )
            )

        return results
