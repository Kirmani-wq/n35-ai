from datetime import datetime

from app.schemas.lifestyle import LifestyleObservation


class LifestyleValidationEngine:

    RATING_DIMENSIONS = {
        "sleep_quality",
        "energy",
        "meal_regularity",
        "routine_consistency",
    }

    MINUTE_DIMENSIONS = {
        "sleep_duration",
        "screen_time",
        "physical_activity",
    }

    def validate(
        self,
        observations: list[LifestyleObservation],
        reference_time: datetime,
    ) -> list[LifestyleObservation]:

        if reference_time.utcoffset() is None:
            raise ValueError(
                "Reference time must be timezone-aware."
            )

        validated = []
        seen = {}

        for item in observations:

            if item.observation_id in seen:
                if seen[item.observation_id] != item:
                    raise ValueError(
                        "Conflicting lifestyle observations."
                    )
                continue

            seen[item.observation_id] = item

            if item.recorded_at > reference_time:
                continue

            if item.dimension in self.RATING_DIMENSIONS:
                if not (
                    1 <= item.value <= 5
                    and item.value.is_integer()
                ):
                    raise ValueError(
                        "Invalid lifestyle rating."
                    )

            elif item.dimension in self.MINUTE_DIMENSIONS:
                if not 0 <= item.value <= 1440:
                    raise ValueError(
                        "Invalid daily duration."
                    )

            else:
                raise ValueError(
                    "Unknown lifestyle dimension."
                )

            validated.append(item)

        return sorted(
            validated,
            key=lambda item: (
                item.recorded_at,
                item.observation_id,
            ),
        )
