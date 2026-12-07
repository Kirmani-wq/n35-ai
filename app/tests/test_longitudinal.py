from datetime import datetime, timedelta, timezone

import pytest

from app.intelligence.evidence import EvidenceEngine
from app.schemas.longitudinal import (
    WellbeingSignal,
    SignalType,
)


def make_signals(days):
    start = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    return [
        WellbeingSignal(
            signal_id=str(i),
            signal_type=SignalType.MOOD,
            recorded_at=start + timedelta(days=i),
            value=6,
            source="user_check_in",
        )
        for i in range(days)
    ]


@pytest.mark.parametrize(
    "days,expected",
    [
        (0, "insufficient"),
        (1, "insufficient"),
        (2, "insufficient"),
        (3, "limited"),
        (6, "limited"),
        (7, "moderate"),
        (13, "moderate"),
        (14, "strong"),
        (30, "strong"),
    ],
)
def test_evidence_levels(days, expected):
    result = EvidenceEngine().evaluate(
        make_signals(days),
        SignalType.MOOD,
    )

    assert result.evidence_level == expected
    assert result.distinct_days == days


def test_duplicate_signals():
    signals = make_signals(3)

    result = EvidenceEngine().evaluate(
        signals + signals,
        SignalType.MOOD,
    )

    assert result.observation_count == 3


def test_multiple_observations_same_day():
    signal = make_signals(1)[0]

    signals = [
        signal.model_copy(
            update={"signal_id": str(i)}
        )
        for i in range(20)
    ]

    result = EvidenceEngine().evaluate(
        signals,
        SignalType.MOOD,
    )

    assert result.observation_count == 20
    assert result.distinct_days == 1
    assert result.evidence_level == "insufficient"


def test_unrelated_signals_excluded():
    result = EvidenceEngine().evaluate(
        make_signals(10),
        SignalType.ENERGY,
    )

    assert result.observation_count == 0
    assert result.evidence_level == "insufficient"


def test_conflicting_duplicate_rejected():
    signal = make_signals(1)[0]
    conflicting = signal.model_copy(
        update={"value": 2}
    )

    with pytest.raises(ValueError):
        EvidenceEngine().evaluate(
            [signal, conflicting],
            SignalType.MOOD,
        )
