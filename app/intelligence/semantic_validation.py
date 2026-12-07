from app.schemas.longitudinal_interpretation import (
    InterpretedInsight,
)


SIGNAL_LABELS = {
    "mood": "mood",
    "energy": "energy",
    "stress": "stress",
    "sleep_quality": "sleep quality",
    "concentration": "concentration",
    "anxiety": "anxiety",
}


class SemanticEvidenceValidator:

    def ground(
        self,
        finding: dict,
    ) -> InterpretedInsight:

        finding_type = finding["type"]
        direction = finding["direction"]
        finding_id = finding["finding_id"]

        if finding_type == "temporal_pattern":

            signal = SIGNAL_LABELS[finding["signal_type"]]
            days = finding["window_days"]
            count = finding["distinct_days"]

            descriptions = {
                "increasing": "increased",
                "decreasing": "decreased",
                "stable": "remained relatively stable",
                "variable": "varied",
            }

            change = descriptions[direction]

            title = f"Recent {signal} pattern"

            interpretation = (
                f"Your recorded {signal} values have "
                f"{change} across the past {days} days, "
                f"based on observations from {count} days."
            )

        elif finding_type == "personal_baseline":

            signal = SIGNAL_LABELS[finding["signal_type"]]

            directions = {
                "above_baseline": "higher",
                "below_baseline": "lower",
            }

            comparison = directions[direction]

            title = f"Change in your usual {signal}"

            interpretation = (
                f"Your recorded {signal} over the last "
                f"seven completed days was {comparison} "
                f"than your preceding 30-day baseline. "
                "This comparison reflects available "
                "check-ins, not a clinical assessment."
            )

        elif finding_type == "candidate_association":

            signal_a = SIGNAL_LABELS[finding["signal_a"]]
            signal_b = SIGNAL_LABELS[finding["signal_b"]]
            count = finding["paired_days"]

            directions = {
                "positive": "higher",
                "negative": "lower",
            }

            comparison = directions[direction]

            title = f"{signal_a.capitalize()} and {signal_b}"

            interpretation = (
                f"Across {count} paired observation days, "
                f"higher recorded {signal_a} tended to "
                f"coincide with {comparison} recorded "
                f"{signal_b}. This is a tentative "
                "association and does not establish "
                "cause and effect."
            )

        else:
            raise ValueError("Unsupported finding type")

        return InterpretedInsight(
            finding_id=finding_id,
            title=title,
            interpretation=interpretation,
            reflection_question=None,
            requires_confirmation=True,
        )
