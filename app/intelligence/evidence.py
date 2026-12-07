from zoneinfo import ZoneInfo

from app.schemas.longitudinal import (
    WellbeingSignal,
    PatternEvidence,
    SignalType,
)


class EvidenceEngine:

    @staticmethod
    def classify_evidence(distinct_days: int) -> str:
        if distinct_days >= 14:
            return "strong"

        if distinct_days >= 7:
            return "moderate"

        if distinct_days >= 3:
            return "limited"

        return "insufficient"

    def evaluate(
        self,
        signals: list[WellbeingSignal],
        signal_type: SignalType,
        timezone: str = "UTC",
    ) -> PatternEvidence:

        tz = ZoneInfo(timezone)

        matching = [
            signal for signal in signals
            if signal.signal_type == signal_type
        ]

        unique = {}

        for signal in matching:
            if (
                signal.signal_id in unique
                and unique[signal.signal_id] != signal
            ):
                raise ValueError("Conflicting signal IDs")

            unique[signal.signal_id] = signal

        relevant = sorted(
            unique.values(),
            key=lambda signal: signal.recorded_at,
        )

        distinct_days = {
            signal.recorded_at.astimezone(tz).date()
            for signal in relevant
        }

        return PatternEvidence(
            signal_type=signal_type,
            observation_count=len(relevant),
            distinct_days=len(distinct_days),
            first_observation=(
                relevant[0].recorded_at if relevant else None
            ),
            last_observation=(
                relevant[-1].recorded_at if relevant else None
            ),
            supporting_signal_ids=[
                signal.signal_id for signal in relevant
            ],
            evidence_level=self.classify_evidence(
                len(distinct_days)
            ),
        )
