from collections import defaultdict
from datetime import timedelta, timezone
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from app.intelligence.evidence import EvidenceEngine

from app.schemas.longitudinal import (
    LongitudinalRequest,
    LongitudinalResult,
    LongitudinalPattern,
    SignalType,
)


class LongitudinalEngine:

    SUPPORTED_SIGNALS = (
        SignalType.MOOD,
        SignalType.ENERGY,
        SignalType.STRESS,
        SignalType.SLEEP_QUALITY,
        SignalType.CONCENTRATION,
        SignalType.ANXIETY,
    )

    def __init__(self):
        self.evidence_engine = EvidenceEngine()

    def analyse(
        self,
        request: LongitudinalRequest,
    ) -> LongitudinalResult:

        tz = ZoneInfo(request.timezone)

        reference = request.reference_time.astimezone(
            timezone.utc
        )

        last_day = reference.astimezone(tz).date()

        first_day = last_day - timedelta(
            days=request.window_days - 1
        )

        unique = {}

        for signal in request.signals:
            if (
                signal.signal_id in unique
                and unique[signal.signal_id] != signal
            ):
                raise ValueError("Conflicting signal IDs")

            unique[signal.signal_id] = signal

        valid_signals = [
            signal for signal in unique.values()
            if first_day <=
            signal.recorded_at.astimezone(tz).date()
            <= last_day
            and signal.recorded_at <= reference
            and signal.source == "user_check_in"
        ]

        patterns = []

        for signal_type in self.SUPPORTED_SIGNALS:

            matching = [
                signal for signal in valid_signals
                if signal.signal_type == signal_type
            ]

            if not matching:
                continue

            evidence = self.evidence_engine.evaluate(
                matching,
                signal_type,
                request.timezone,
            )

            daily = defaultdict(list)

            for signal in matching:
                day = signal.recorded_at.astimezone(
                    tz
                ).date()

                daily[day].append(signal.value)

            days = sorted(daily)

            values = [
                mean(daily[day]) for day in days
            ]

            coverage = len(days) / request.window_days

            limitations = [
                "Based on self-reported observations.",
                "Does not establish clinical conclusions.",
            ]

            if len(days) < 3 or coverage < 0.30:

                direction = "insufficient_data"

                description = (
                    "Not enough observations across "
                    "the selected time window."
                )

            else:
                midpoint = first_day + timedelta(
                    days=request.window_days // 2
                )

                earlier = [
                    mean(daily[day]) for day in days
                    if day < midpoint
                ]

                recent = [
                    mean(daily[day]) for day in days
                    if day >= midpoint
                ]

                if len(earlier) < 2 or len(recent) < 2:
                    direction = "insufficient_data"

                    description = (
                        "Observations are not sufficiently "
                        "distributed across the time window."
                    )

                else:
                    change = mean(recent) - mean(earlier)
                    variability = pstdev(values)

                    if variability >= 2.0:
                        direction = "variable"

                    elif change >= 1.0:
                        direction = "increasing"

                    elif change <= -1.0:
                        direction = "decreasing"

                    elif variability <= 0.75:
                        direction = "stable"

                    else:
                        direction = "variable"

                    description = (
                        f"Recorded {signal_type.value} "
                        f"values appear {direction} across "
                        f"the selected time window."
                    )

            patterns.append(
                LongitudinalPattern(
                    signal_type=signal_type,
                    direction=direction,
                    description=description,
                    evidence=evidence,
                    limitations=limitations,
                )
            )

        has_patterns = any(
            pattern.direction != "insufficient_data"
            for pattern in patterns
        )

        return LongitudinalResult(
            status=(
                "completed"
                if has_patterns
                else "insufficient_data"
            ),
            window_days=request.window_days,
            patterns=patterns,
            limitations=[
                "Missing observations are not estimated.",
                "Detected patterns are tentative.",
                "Direction does not establish causation.",
            ],
        )
