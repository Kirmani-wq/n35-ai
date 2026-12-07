from app.schemas.habit import HabitInput


class HabitPriorityEngine:

    PRIORITY_ORDER = {
        "high": 0,
        "normal": 1,
        "optional": 2,
    }

    def prioritise(
        self,
        habits: list[HabitInput],
    ) -> list[HabitInput]:

        identifiers = [habit.habit_id for habit in habits]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate habit identifier.")

        active_habits = [
            habit for habit in habits
            if habit.active
        ]

        return sorted(
            active_habits,
            key=lambda habit: (
                self.PRIORITY_ORDER[habit.priority],
                not habit.personally_meaningful,
            ),
        )
