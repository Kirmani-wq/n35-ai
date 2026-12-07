from collections import defaultdict
from datetime import timedelta
from statistics import mean, median
from zoneinfo import ZoneInfo

from app.schemas.longitudinal import (
    LongitudinalRequest,
    SignalType,
)


class PersonalBaselineEngine:

    SUPPORTED_SIGNALS = (
        SignalType.MOOD,
        SignalType.ENERGY,
        SignalType.STRESS,
        SignalType.SLEEP_QUALITY,
        SignalType.CONCENTRATION,
        SignalType.ANXIETY,
    )

    MIN_BASELINE_DAYS = 14
    MIN_RECENT_DAYS = 4
    DEVIATION_THRESHOLD = 1.0

    def analyse(
        self,
        request: LongitudinalRequest,
    ) -> list[dict]:

        tz = ZoneInfo(request.timezone)

        reference = request.reference_time
        today = reference.astimezone(tz).date()

        recent_start = today - timedelta(days=7)

        baseline_start = recent_start - timedelta(days=30)

        unique = {}

        for signal in request.signals:
            if (
                signal.signal_id in unique
                and unique[signal.signal_id] != signal
            ):
                raise ValueError("Conflicting signal IDs")

            unique[signal.signal_id] = signal

        results = []

        for signal_type in self.SUPPORTED_SIGNALS:

            baseline = defaultdict(list)
            recent = defaultdict(list)

            baseline_ids = []
            recent_ids = []

            for signal in unique.values():

                if signal.signal_type != signal_type:
                    continue

                if signal.source != "user_check_in":
                    continue

                if signal.recorded_at > reference:
                    continue

                day = signal.recorded_at.astimezone(tz).date()

                if baseline_start <= day < recent_start:
                    baseline[day].append(signal.value)
                    baseline_ids.append(signal.signal_id)

                elif recent_start <= day < today:
                    recent[day].append(signal.value)
                    recent_ids.append(signal.signal_id)

            result = {
                "signal_type": signal_type.value,
                "baseline_days": len(baseline),
                "recent_days": len(recent),
                "baseline_value": None,
                "recent_value": None,
                "deviation": None,
                "direction": "insufficient_data",
                "requires_confirmation": True,
                "baseline_signal_ids": baseline_ids,
                "recent_signal_ids": recent_ids,
                "limitations": [
                    "Based on self-reported observations.",
                    "Not a clinical assessment.",
                    "Does not establish causation.",
                ],
            }

            if (
                len(baseline) < self.MIN_BASELINE_DAYS
                or len(recent) < self.MIN_RECENT_DAYS
            ):
                results.append(result)
                continue

            baseline_value = median(
                mean(values)
                for values in baseline.values()
            )

            recent_value = median(
                mean(values)
                for values in recent.values()
            )

            deviation = recent_value - baseline_value

            if deviation >= self.DEVIATION_THRESHOLD:
                direction = "above_baseline"

            elif deviation <= -self.DEVIATION_THRESHOLD:
                direction = "below_baseline"

            else:
                direction = "within_baseline"

            result.update({
                "baseline_value": round(baseline_value, 2),
                "recent_value": round(recent_value, 2),
                "deviation": round(deviation, 2),
                "direction": direction,
            })

            results.append(result)

        return results
