from app.schemas.capacity import CapacityInput
from app.intelligence.capacity import CapacityEngine


class TaskCapacityPolicy:

    def limits(self, capacity: CapacityInput) -> dict:

        assessment = CapacityEngine().assess(capacity)

        if assessment.recommendation == "prioritise_rest":
            return {
                "status": "rest",
                "max_steps": 0,
                "max_minutes": 0,
            }

        if assessment.recommendation == "clarify":
            return {
                "status": "clarify",
                "max_steps": 0,
                "max_minutes": 0,
            }

        limits = {
            "low": (2, 5),
            "moderate": (4, 20),
            "high": (6, 45),
        }

        steps, minutes = limits[assessment.capacity]

        if capacity.available_minutes is not None:
            minutes = min(
                minutes,
                capacity.available_minutes,
            )

        return {
            "status": "ready",
            "max_steps": min(steps, minutes),
            "max_minutes": minutes,
        }
