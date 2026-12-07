from collections import defaultdict
from datetime import timedelta
from statistics import mean, correlation
from zoneinfo import ZoneInfo

from app.schemas.longitudinal import (
    LongitudinalRequest,
    SignalType,
)


class RelationshipEngine:

    MIN_PAIRED_DAYS = 14
    MIN_COVERAGE = 0.30
    MIN_CORRELATION = 0.50

    SIGNAL_PAIRS = (
        (SignalType.SLEEP_QUALITY, SignalType.CONCENTRATION),
        (SignalType.STRESS, SignalType.ENERGY),
        (SignalType.ANXIETY, SignalType.MOOD),
        (SignalType.SLEEP_QUALITY, SignalType.ENERGY),
        (SignalType.STRESS, SignalType.CONCENTRATION),
    )

    @staticmethod
    def rank(values):
        ordered = sorted(
            enumerate(values),
            key=lambda item: item[1],
        )

        ranks = [0.0] * len(values)

        i = 0

        while i < len(ordered):
            j = i + 1

            while (
                j < len(ordered)
                and ordered[j][1] == ordered[i][1]
            ):
                j += 1

            average_rank = (i + 1 + j) / 2

            for index in range(i, j):
                ranks[ordered[index][0]] = average_rank

            i = j

        return ranks

    def analyse(
        self,
        request: LongitudinalRequest,
    ) -> list[dict]:

        tz = ZoneInfo(request.timezone)

        reference = request.reference_time

        today = reference.astimezone(tz).date()

        first_day = today - timedelta(
            days=request.window_days
        )

        unique = {}

        for signal in request.signals:

            if (
                signal.signal_id in unique
                and unique[signal.signal_id] != signal
            ):
                raise ValueError("Conflicting signal IDs")

            unique[signal.signal_id] = signal

        daily = defaultdict(
            lambda: defaultdict(list)
        )

        for signal in unique.values():

            if signal.source != "user_check_in":
                continue

            if signal.recorded_at > reference:
                continue

            day = signal.recorded_at.astimezone(tz).date()

            if first_day <= day < today:

                daily[signal.signal_type][day].append(
                    signal
                )

        results = []

        for signal_a, signal_b in self.SIGNAL_PAIRS:

            paired_days = sorted(
                set(daily[signal_a])
                & set(daily[signal_b])
            )

            count = len(paired_days)

            coverage = count / request.window_days

            if (
                count < self.MIN_PAIRED_DAYS
                or coverage < self.MIN_COVERAGE
            ):
                continue

            values_a = [
                mean(
                    signal.value
                    for signal in daily[signal_a][day]
                )
                for day in paired_days
            ]

            values_b = [
                mean(
                    signal.value
                    for signal in daily[signal_b][day]
                )
                for day in paired_days
            ]

            if (
                len(set(values_a)) < 2
                or len(set(values_b)) < 2
            ):
                continue

            coefficient = correlation(
                self.rank(values_a),
                self.rank(values_b),
            )

            if abs(coefficient) < self.MIN_CORRELATION:
                continue

            evidence_ids = []

            for day in paired_days:

                for signal_type in (signal_a, signal_b):

                    evidence_ids.extend(
                        signal.signal_id
                        for signal in daily[signal_type][day]
                    )

            results.append({
                "signal_a": signal_a.value,
                "signal_b": signal_b.value,
                "correlation": round(coefficient, 3),
                "direction": (
                    "positive"
                    if coefficient > 0
                    else "negative"
                ),
                "paired_days": count,
                "coverage": round(coverage, 3),
                "window_days": request.window_days,
                "supporting_signal_ids": evidence_ids,
                "requires_confirmation": True,
                "limitations": [
                    "Association does not establish causation.",
                    "Based on self-reported observations.",
                    "Other contributing factors may exist.",
                    "Statistical significance has not been established.",
                    "Shared time trends may explain the association.",
                ],
            })

        return results
