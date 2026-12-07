from datetime import datetime, timedelta, timezone

import pytest

from app.intelligence.relationships import RelationshipEngine
from app.schemas.longitudinal import (
    LongitudinalRequest,
    WellbeingSignal,
    SignalType,
)


REFERENCE = datetime(
    2026, 12, 6, 18, 0, tzinfo=timezone.utc
)


def make_signals(values_a, values_b):
    signals = []

    for i, (a, b) in enumerate(zip(values_a, values_b)):
        day = REFERENCE - timedelta(days=i + 1)

        signals.extend([
            WellbeingSignal(
                signal_id=f"sleep-{i}",
                signal_type=SignalType.SLEEP_QUALITY,
                recorded_at=day,
                value=a,
                source="user_check_in",
            ),
            WellbeingSignal(
                signal_id=f"focus-{i}",
                signal_type=SignalType.CONCENTRATION,
                recorded_at=day,
                value=b,
                source="user_check_in",
            ),
        ])

    return signals


def analyse(signals, window=30):
    return RelationshipEngine().analyse(
        LongitudinalRequest(
            signals=signals,
            reference_time=REFERENCE,
            window_days=window,
            timezone="UTC",
        )
    )


VALUES = [i / 2 for i in range(20)]


def test_positive_relationship():
    results = analyse(make_signals(VALUES, VALUES))

    assert len(results) == 1
    assert results[0]["direction"] == "positive"
    assert results[0]["correlation"] == 1.0


def test_negative_relationship():
    results = analyse(
        make_signals(VALUES, list(reversed(VALUES)))
    )

    assert len(results) == 1
    assert results[0]["direction"] == "negative"
    assert results[0]["correlation"] == -1.0


def test_insufficient_paired_days():
    results = analyse(
        make_signals(VALUES[:10], VALUES[:10])
    )

    assert results == []


def test_constant_values():
    results = analyse(
        make_signals(VALUES, [5] * 20)
    )

    assert results == []


def test_empty_data():
    assert analyse([]) == []


def test_duplicate_records():
    signals = make_signals(VALUES, VALUES)
    results = analyse(signals + signals)

    assert results[0]["paired_days"] == 20
    assert len(results[0]["supporting_signal_ids"]) == 40


def test_missing_paired_observations():
    signals = make_signals(VALUES, VALUES)

    signals = [
        signal for signal in signals
        if signal.signal_type == SignalType.SLEEP_QUALITY
    ]

    assert analyse(signals) == []


def test_insufficient_window_coverage():
    results = analyse(
        make_signals(VALUES, VALUES),
        window=90,
    )

    assert results == []


def test_seven_day_window():
    assert analyse(
        make_signals(VALUES, VALUES),
        window=7,
    ) == []


def test_tied_ranks():
    ranks = RelationshipEngine.rank([1, 2, 2, 4])

    assert ranks == [1, 2.5, 2.5, 4]


def test_unsupported_sources():
    signals = make_signals(VALUES, VALUES)

    signals = [
        signal.model_copy(
            update={"source": "user_confirmed"}
        )
        for signal in signals
    ]

    assert analyse(signals) == []


def test_future_records_excluded():
    signals = make_signals(VALUES, VALUES)

    future = signals[0].model_copy(
        update={
            "signal_id": "future",
            "recorded_at": REFERENCE + timedelta(days=1),
        }
    )

    results = analyse(signals + [future])

    assert results[0]["paired_days"] == 20
    assert "future" not in results[0]["supporting_signal_ids"]


def test_current_day_excluded():
    signals = make_signals(VALUES, VALUES)

    current = signals[0].model_copy(
        update={
            "signal_id": "current",
            "recorded_at": REFERENCE,
        }
    )

    results = analyse(signals + [current])

    assert "current" not in results[0]["supporting_signal_ids"]


def test_conflicting_duplicate():
    signals = make_signals(VALUES, VALUES)

    conflict = signals[0].model_copy(
        update={"value": 10}
    )

    with pytest.raises(ValueError):
        analyse(signals + [conflict])


def test_confirmation_and_limitations():
    results = analyse(make_signals(VALUES, VALUES))

    assert results[0]["requires_confirmation"] is True

    assert (
        "Association does not establish causation."
        in results[0]["limitations"]
    )


def test_weak_relationship_excluded():
    values_a = [1, 2, 3, 4] * 5
    values_b = [2, 4, 1, 3] * 5

    assert analyse(
        make_signals(values_a, values_b)
    ) == []
