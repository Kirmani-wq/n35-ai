from datetime import datetime, timedelta, timezone

import pytest

from app.intelligence.longitudinal import LongitudinalEngine
from app.schemas.longitudinal import (
    LongitudinalRequest,
    SignalType,
    WellbeingSignal,
)


REFERENCE = datetime(
    2026, 12, 6, 18, 0, tzinfo=timezone.utc
)


def make_signals(values, signal_type=SignalType.MOOD):
    start = REFERENCE - timedelta(days=len(values) - 1)

    return [
        WellbeingSignal(
            signal_id=f"signal-{i}",
            signal_type=signal_type,
            recorded_at=start + timedelta(days=i),
            value=value,
            source="user_check_in",
        )
        for i, value in enumerate(values)
    ]


def analyse(signals, window=7):
    return LongitudinalEngine().analyse(
        LongitudinalRequest(
            signals=signals,
            window_days=window,
            reference_time=REFERENCE,
            timezone="UTC",
        )
    )


@pytest.mark.parametrize(
    "values,expected",
    [
        ([3, 3, 4, 5, 5, 6, 6], "increasing"),
        ([7, 7, 6, 5, 5, 4, 4], "decreasing"),
        ([6, 6, 6, 6, 6, 6, 6], "stable"),
        ([2, 8, 2, 8, 2, 8, 2], "variable"),
    ],
)
def test_pattern_directions(values, expected):
    result = analyse(make_signals(values))

    assert result.status == "completed"
    assert result.patterns[0].direction == expected
    assert result.patterns[0].requires_confirmation


def test_decreasing_energy():
    signals = make_signals(
        [7, 7, 6, 5, 5, 4, 4],
        SignalType.ENERGY,
    )

    result = analyse(signals)

    assert result.patterns[0].direction == "decreasing"
    assert result.patterns[0].signal_type == SignalType.ENERGY


def test_sparse_data():
    result = analyse(make_signals([5, 6]))

    assert result.status == "insufficient_data"
    assert result.patterns[0].direction == "insufficient_data"


def test_empty_data():
    result = analyse([])

    assert result.status == "insufficient_data"
    assert result.patterns == []


def test_future_observations_excluded():
    signals = make_signals([6] * 7)

    future = signals[0].model_copy(
        update={
            "signal_id": "future",
            "recorded_at": REFERENCE + timedelta(hours=1),
            "value": 0,
        }
    )

    result = analyse(signals + [future])

    assert result.patterns[0].evidence.observation_count == 7
    assert result.patterns[0].direction == "stable"


def test_expired_observations_excluded():
    signals = make_signals([6] * 7)

    expired = signals[0].model_copy(
        update={
            "signal_id": "expired",
            "recorded_at": REFERENCE - timedelta(days=8),
            "value": 0,
        }
    )

    result = analyse(signals + [expired])

    assert result.patterns[0].evidence.observation_count == 7


def test_duplicate_observations():
    signals = make_signals([6] * 7)
    result = analyse(signals + signals)

    assert result.patterns[0].evidence.observation_count == 7


def test_unsupported_sources_excluded():
    signals = make_signals([6] * 7)

    signals = [
        signal.model_copy(
            update={"source": "user_confirmed"}
        )
        for signal in signals
    ]

    result = analyse(signals)

    assert result.patterns == []
    assert result.status == "insufficient_data"


def test_missing_days_not_zero():
    signals = make_signals([6] * 7)

    signals = [
        signals[0],
        signals[2],
        signals[4],
        signals[6],
    ]

    result = analyse(signals)

    assert result.patterns[0].direction == "stable"
    assert result.patterns[0].evidence.distinct_days == 4


def test_poor_temporal_distribution():
    result = analyse(make_signals([6] * 10), window=30)

    assert result.status == "insufficient_data"


@pytest.mark.parametrize("window", [7, 30, 90])
def test_supported_windows(window):
    result = analyse(
        make_signals([6] * window),
        window=window,
    )

    assert result.status == "completed"
    assert result.patterns[0].direction == "stable"
    assert result.window_days == window


def test_conflicting_signal_ids():
    signals = make_signals([6] * 7)

    conflicting = signals[0].model_copy(
        update={"value": 2}
    )

    with pytest.raises(ValueError):
        analyse(signals + [conflicting])
