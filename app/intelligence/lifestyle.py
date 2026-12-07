from collections import defaultdict
from datetime import datetime, timedelta
from statistics import mean, median
from zoneinfo import ZoneInfo

from app.schemas.lifestyle import (
    LifestyleObservation,
    LifestyleInsight,
)
from app.intelligence.lifestyle_validation import (
    LifestyleValidationEngine,
)
from app.intelligence.baseline import PersonalBaselineEngine
from app.schemas.longitudinal import (
    LongitudinalRequest,
    WellbeingSignal,
    SignalType,
)


class LifestyleEngine:

    THRESHOLDS = {
        "sleep_duration": 60,
        "screen_time": 60,
        "physical_activity": 15,
        "meal_regularity": 1,
        "routine_consistency": 1,
    }

    SUGGESTIONS = {
        "sleep_quality":
            "Consider reviewing your recent sleep routine.",
        "sleep_duration":
            "Consider whether your current sleep schedule suits you.",
        "energy":
            "Consider adapting activities to your current energy.",
        "screen_time":
            "Consider reviewing your preferred screen-time limits.",
        "physical_activity":
            "Consider whether your current activity routine suits you.",
        "meal_regularity":
            "Consider reviewing your usual meal routine.",
        "routine_consistency":
            "Consider whether a simpler daily routine would help.",
    }

    def analyse(
        self,
        observations: list[LifestyleObservation],
        reference_time: datetime,
        timezone: str = "UTC",
    ) -> list[LifestyleInsight]:

        records = LifestyleValidationEngine().validate(
            observations,
            reference_time,
        )

        tz = ZoneInfo(timezone)
        today = reference_time.astimezone(tz).date()

        recent_start = today - timedelta(days=7)
        baseline_start = recent_start - timedelta(days=30)

        insights = []

        # Reuse the existing personal baseline engine
        # for compatible self-reported ratings.

        signals = [
            WellbeingSignal(
                signal_id=item.observation_id,
                signal_type=SignalType(item.dimension),
                recorded_at=item.recorded_at,
                value=(item.value - 1) * 2.5,
                source="user_check_in",
            )
            for item in records
            if item.dimension in ("energy", "sleep_quality")
            and item.source == "self_reported"
        ]

        if signals:
            baselines = PersonalBaselineEngine().analyse(
                LongitudinalRequest(
                    signals=signals,
                    reference_time=reference_time,
                    timezone=timezone,
                )
            )

            for result in baselines:
                if result["direction"] not in (
                    "above_baseline", "below_baseline"
                ):
                    continue

                dimension = result["signal_type"]

                direction = (
                    "higher"
                    if result["direction"] == "above_baseline"
                    else "lower"
                )

                insights.append(
                    LifestyleInsight(
                        dimension=dimension,
                        title=f"Change in recorded {dimension.replace('_', ' ')}",
                        observation=(
                            f"Recent recorded ratings were {direction} "
                            "than the preceding personal baseline."
                        ),
                        suggested_action=self.SUGGESTIONS[dimension],
                        supporting_observation_ids=sorted(
                            result["baseline_signal_ids"]
                            + result["recent_signal_ids"]
                        ),
                    )
                )

        # Analyse other dimensions in their original units.

        for dimension, threshold in self.THRESHOLDS.items():

            historical = defaultdict(list)
            recent = defaultdict(list)
            evidence = []

            for item in records:

                if item.dimension != dimension:
                    continue

                # MVP: analyse self-reported observations only.
                if item.source != "self_reported":
                    continue

                day = item.recorded_at.astimezone(tz).date()

                if baseline_start <= day < recent_start:
                    historical[day].append(item.value)
                    evidence.append(item.observation_id)

                elif recent_start <= day < today:
                    recent[day].append(item.value)
                    evidence.append(item.observation_id)

            if len(historical) < 14 or len(recent) < 4:
                continue

            baseline_value = median(
                mean(values)
                for values in historical.values()
            )

            recent_value = median(
                mean(values)
                for values in recent.values()
            )

            change = recent_value - baseline_value

            if abs(change) < threshold:
                continue

            direction = "higher" if change > 0 else "lower"
            label = dimension.replace("_", " ")

            insights.append(
                LifestyleInsight(
                    dimension=dimension,
                    title=f"Change in recorded {label}",
                    observation=(
                        f"Recent recorded {label} was {direction} "
                        "than the preceding personal baseline. "
                        "This does not establish a cause."
                    ),
                    suggested_action=self.SUGGESTIONS[dimension],
                    supporting_observation_ids=sorted(evidence),
                )
            )

        return insights
