from app.schemas.capacity import (
    CapacityInput,
    CapacityAssessment,
)


class CapacityEngine:

    def assess(
        self,
        data: CapacityInput,
    ) -> CapacityAssessment:

        if data.prefers_rest or data.available_minutes == 0:
            return CapacityAssessment(
                capacity="unknown",
                suggested_duration_multiplier=0.0,
                recommendation="prioritise_rest",
                reasons=["Respect the user's current availability or preference."],
            )

        if data.energy_level == 1:
            return CapacityAssessment(
                capacity="very_low",
                suggested_duration_multiplier=0.0,
                recommendation="prioritise_rest",
                reasons=["Very low self-reported energy."],
            )

        if data.low_capacity_mode or data.energy_level == 2:
            return CapacityAssessment(
                capacity="low",
                suggested_duration_multiplier=0.5,
                recommendation="simplify",
                reasons=["A more manageable routine may be preferable."],
            )

        if data.energy_level is None:
            return CapacityAssessment(
                capacity="unknown",
                suggested_duration_multiplier=0.0,
                recommendation="clarify",
                reasons=["Current energy information is unavailable."],
            )

        if data.energy_level == 3:
            return CapacityAssessment(
                capacity="moderate",
                suggested_duration_multiplier=0.75,
                recommendation="simplify",
                reasons=["Consider a manageable version of the routine."],
            )

        return CapacityAssessment(
            capacity="high",
            suggested_duration_multiplier=1.0,
            recommendation="maintain",
            reasons=["Maintain the usual routine if desired."],
        )
