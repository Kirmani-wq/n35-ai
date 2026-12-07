import hashlib
import json

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from app.schemas.longitudinal import WellbeingSignal
from app.schemas.longitudinal_interpretation import (
    InsightEvidence,
)


class EvidenceFingerprintEngine:

    def build_payload(
        self,
        evidence: InsightEvidence,
        signals: list[WellbeingSignal],
    ) -> dict:

        tz = ZoneInfo(evidence.timezone)

        reference = datetime.fromisoformat(
            evidence.reference_time
        )

        if reference.tzinfo is None:
            raise ValueError("Timezone-aware reference required")

        today = reference.astimezone(tz).date()

        if evidence.finding_type == "personal_baseline":
            period_start = today - timedelta(days=37)
            period_end = today - timedelta(days=1)

        elif evidence.finding_type == "candidate_association":
            period_start = today - timedelta(
                days=evidence.window_days
            )
            period_end = today - timedelta(days=1)

        else:
            period_start = today - timedelta(
                days=evidence.window_days - 1
            )
            period_end = today


        indexed = {}

        for signal in signals:

            if (
                signal.signal_id in indexed
                and indexed[signal.signal_id] != signal
            ):
                raise ValueError("Conflicting signal IDs")

            indexed[signal.signal_id] = signal

        evidence_ids = evidence.supporting_signal_ids

        if not evidence_ids:
            raise ValueError("Missing supporting evidence")

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Duplicate evidence IDs")

        supporting_signals = []

        for signal_id in sorted(evidence_ids):

            if signal_id not in indexed:
                raise ValueError("Supporting signal missing")

            signal = indexed[signal_id]

            if signal.source != "user_check_in":
                raise ValueError("Unsupported evidence source")

            supporting_signals.append({
                "signal_id": signal.signal_id,
                "signal_type": signal.signal_type.value,
                "recorded_at": signal.recorded_at.astimezone(
                    timezone.utc
                ).isoformat(),
                "value": (
                    0.0 if signal.value == 0
                    else float(signal.value)
                ),
                "source": signal.source,
            })

        return {
            "fingerprint_version": "v2",
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
            "engine_version": evidence.engine_version,
            "finding_type": evidence.finding_type,
            "window_days": evidence.window_days,
            "timezone": evidence.timezone,
            "supporting_signals": supporting_signals,
        }

    def generate(
        self,
        evidence: InsightEvidence,
        signals: list[WellbeingSignal],
    ) -> str:

        payload = self.build_payload(
            evidence,
            signals,
        )

        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

        return hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()
