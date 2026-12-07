from datetime import timedelta

import pytest

from app.intelligence.fingerprint import (
    EvidenceFingerprintEngine,
)

from app.schemas.longitudinal import SignalType

from app.schemas.longitudinal_interpretation import (
    InsightEvidence,
)

from app.tests.test_longitudinal_interpretation import (
    make_request,
)


def make_evidence():
    request = make_request()

    evidence = InsightEvidence(
        finding_type="personal_baseline",
        supporting_signal_ids=[
            signal.signal_id
            for signal in request.signals
        ],
        window_days=90,
        reference_time=request.reference_time.isoformat(),
        timezone="UTC",
    )

    return evidence, request.signals


def test_valid_sha256_fingerprint():
    evidence, signals = make_evidence()

    fingerprint = EvidenceFingerprintEngine().generate(
        evidence, signals
    )

    assert len(fingerprint) == 64
    assert all(
        character in "0123456789abcdef"
        for character in fingerprint
    )


def test_identical_evidence_same_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        evidence, signals
    )


def test_reordered_signals_same_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        evidence, list(reversed(signals))
    )


def test_reordered_evidence_ids():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    reordered = evidence.model_copy(
        update={
            "supporting_signal_ids": list(reversed(
                evidence.supporting_signal_ids
            ))
        }
    )

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        reordered, signals
    )


def test_modified_measurement_changes_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    modified = signals.copy()

    modified[0] = modified[0].model_copy(
        update={"value": 2}
    )

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        evidence, modified
    )


def test_modified_timestamp_changes_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    modified = signals.copy()

    modified[0] = modified[0].model_copy(
        update={
            "recorded_at":
                modified[0].recorded_at
                - timedelta(hours=1)
        }
    )

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        evidence, modified
    )


def test_modified_signal_type_changes_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    modified = signals.copy()

    modified[0] = modified[0].model_copy(
        update={"signal_type": SignalType.MOOD}
    )

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        evidence, modified
    )


def test_deleted_supporting_signal_rejected():
    evidence, signals = make_evidence()

    with pytest.raises(ValueError):
        EvidenceFingerprintEngine().generate(
            evidence, signals[1:]
        )


def test_duplicate_records_do_not_change_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        evidence, signals + signals
    )


def test_conflicting_records_rejected():
    evidence, signals = make_evidence()

    conflict = signals[0].model_copy(
        update={"value": 1}
    )

    with pytest.raises(ValueError):
        EvidenceFingerprintEngine().generate(
            evidence, signals + [conflict]
        )


def test_duplicate_evidence_ids_rejected():
    evidence, signals = make_evidence()

    duplicate = evidence.model_copy(
        update={
            "supporting_signal_ids":
                evidence.supporting_signal_ids
                + [evidence.supporting_signal_ids[0]]
        }
    )

    with pytest.raises(ValueError):
        EvidenceFingerprintEngine().generate(
            duplicate, signals
        )


def test_window_changes_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    modified = evidence.model_copy(
        update={"window_days": 30}
    )

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        modified, signals
    )


def test_finding_type_changes_fingerprint():
    evidence, signals = make_evidence()
    engine = EvidenceFingerprintEngine()

    modified = evidence.model_copy(
        update={"finding_type": "temporal_pattern"}
    )

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        modified, signals
    )


def test_private_context_excluded():
    evidence, signals = make_evidence()

    engine = EvidenceFingerprintEngine()

    modified = [
        signal.model_copy(
            update={"context": "PRIVATE_TEST_NOTE"}
        )
        for signal in signals
    ]

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        evidence, modified
    )

    payload = engine.build_payload(
        evidence, modified
    )

    assert "PRIVATE_TEST_NOTE" not in str(payload)


def test_unsupported_source_rejected():
    evidence, signals = make_evidence()

    modified = signals.copy()

    modified[0] = modified[0].model_copy(
        update={"source": "user_confirmed"}
    )

    with pytest.raises(ValueError):
        EvidenceFingerprintEngine().generate(
            evidence, modified
        )


def test_invalid_timezone_rejected():
    evidence, signals = make_evidence()

    modified = evidence.model_copy(
        update={"timezone": "Invalid/Timezone"}
    )

    with pytest.raises(KeyError):
        EvidenceFingerprintEngine().generate(
            modified, signals
        )


def test_changed_analysis_date_changes_fingerprint():
    evidence, signals = make_evidence()

    modified = evidence.model_copy(
        update={
            "reference_time": "2026-12-07T18:00:00+00:00"
        }
    )

    engine = EvidenceFingerprintEngine()

    assert engine.generate(
        evidence, signals
    ) != engine.generate(
        modified, signals
    )


def test_baseline_period_boundaries():
    evidence, signals = make_evidence()

    payload = EvidenceFingerprintEngine().build_payload(
        evidence, signals
    )

    assert payload["period_start"] == "2026-10-30"
    assert payload["period_end"] == "2026-12-05"


def test_same_day_reference_preserves_fingerprint():
    evidence, signals = make_evidence()

    modified = evidence.model_copy(
        update={
            "reference_time": "2026-12-06T23:00:00+00:00"
        }
    )

    engine = EvidenceFingerprintEngine()

    assert engine.generate(
        evidence, signals
    ) == engine.generate(
        modified, signals
    )


def test_fingerprint_version():
    evidence, signals = make_evidence()

    payload = EvidenceFingerprintEngine().build_payload(
        evidence, signals
    )

    assert payload["fingerprint_version"] == "v2"
