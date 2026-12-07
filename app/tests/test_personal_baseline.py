from datetime import datetime, timedelta, timezone

import pytest

from app.intelligence.baseline import PersonalBaselineEngine
from app.schemas.longitudinal import (
    LongitudinalRequest,
    WellbeingSignal,
    SignalType,
)


REFERENCE = datetime(
    2026, 12, 6, 18, 0, tzinfo=timezone.utc
)


def make_signals(baseline=7, recent=5):
    signals = []

    for day in range(1, 38):
        signals.append(
            WellbeingSignal(
                signal_id=f"energy-{day}",
                signal_type=SignalType.ENERGY,
                recorded_at=REFERENCE - timedelta(days=day),
                value=recent if day <= 7 else baseline,
                source="user_check_in",
            )
        )

    return signals


def analyse(signals):
    results = PersonalBaselineEngine().analyse(
        LongitudinalRequest(
            signals=signals,
            window_days=90,
            reference_time=REFERENCE,
            timezone="UTC",
        )
    )

    return next(
        result for result in results
        if result["signal_type"] == "energy"
    )


@pytest.mark.parametrize(
    "baseline,recent,expected",
    [
        (7, 5, "below_baseline"),
        (5, 7, "above_baseline"),
        (6, 6, "within_baseline"),
        (6, 6.5, "within_baseline"),
        (6, 7, "above_baseline"),
        (6, 5, "below_baseline"),
    ],
)
def test_baseline_direction(baseline, recent, expected):
    result = analyse(make_signals(baseline, recent))
    assert result["direction"] == expected


def test_baseline_values():
    result = analyse(make_signals(7, 5))

    assert result["baseline_value"] == 7
    assert result["recent_value"] == 5
    assert result["deviation"] == -2


def test_insufficient_historical_data():
    result = analyse(make_signals()[:15])
    assert result["direction"] == "insufficient_data"


def test_insufficient_recent_data():
    result = analyse(make_signals()[5:])
    assert result["direction"] == "insufficient_data"


def test_empty_data():
    result = analyse([])
    assert result["direction"] == "insufficient_data"
    assert result["baseline_value"] is None


def test_duplicate_records():
    signals = make_signals()
    result = analyse(signals + signals)

    assert result["baseline_days"] == 30
    assert result["recent_days"] == 7


def test_current_day_excluded():
    signals = make_signals()

    current = signals[0].model_copy(
        update={
            "signal_id": "current",
            "recorded_at": REFERENCE,
            "value": 0,
        }
    )

    result = analyse(signals + [current])

    assert result["recent_value"] == 5
    assert "current" not in result["recent_signal_ids"]


def test_future_observation_excluded():
    signals = make_signals()

    future = signals[0].model_copy(
        update={
            "signal_id": "future",
            "recorded_at": REFERENCE + timedelta(days=1),
            "value": 0,
        }
    )

    result = analyse(signals + [future])
    assert result["recent_value"] == 5
    assert "future" not in result["recent_signal_ids"]


def test_unsupported_sources():
    signals = [
        signal.model_copy(
            update={"source": "user_confirmed"}
        )
        for signal in make_signals()
    ]

    result = analyse(signals)
    assert result["direction"] == "insufficient_data"


def test_missing_days_not_estimated():
    signals = make_signals(6, 6)
    signals = signals[2:]

    result = analyse(signals)

    assert result["recent_days"] == 5
    assert result["recent_value"] == 6
    assert result["direction"] == "within_baseline"


def test_conflicting_duplicate():
    signals = make_signals()

    conflicting = signals[0].model_copy(
        update={"value": 1}
    )

    with pytest.raises(ValueError):
        analyse(signals + [conflicting])


def test_evidence_traceability():
    result = analyse(make_signals())

    assert len(result["baseline_signal_ids"]) == 30
    assert len(result["recent_signal_ids"]) == 7

    assert not (
        set(result["baseline_signal_ids"])
        & set(result["recent_signal_ids"])
    )


def test_confirmation_required():
    result = analyse(make_signals())
    assert result["requires_confirmation"] is True
