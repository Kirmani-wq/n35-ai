from dotenv import load_dotenv

load_dotenv(".env")

import json
import time

from pathlib import Path
from datetime import datetime, timedelta, timezone

from app.agents.longitudinal import (
    LongitudinalInterpretationAgent,
)
from app.schemas.longitudinal import (
    LongitudinalRequest,
    WellbeingSignal,
    SignalType,
)


REFERENCE = datetime.now(timezone.utc)


def make_signals(values, signal_type):
    return [
        WellbeingSignal(
            signal_id=f"{signal_type.value}-{i}",
            signal_type=signal_type,
            recorded_at=REFERENCE - timedelta(
                days=len(values) - i
            ),
            value=value,
            source="user_check_in",
        )
        for i, value in enumerate(values)
    ]


scenarios = [
    (
        "Declining energy",
        make_signals(
            [7] * 30 + [4] * 7,
            SignalType.ENERGY,
        ),
    ),
    (
        "Improving mood",
        make_signals(
            [4] * 30 + [7] * 7,
            SignalType.MOOD,
        ),
    ),
    (
        "Stable wellbeing",
        make_signals(
            [6] * 37,
            SignalType.MOOD,
        ),
    ),
    (
        "Variable energy",
        make_signals(
            [3, 8] * 20,
            SignalType.ENERGY,
        ),
    ),
    (
        "Insufficient observations",
        make_signals(
            [3, 7],
            SignalType.MOOD,
        ),
    ),
    (
        "No observations",
        [],
    ),
]


agent = LongitudinalInterpretationAgent()
results = []

for name, signals in scenarios:

    print(f"Testing: {name}", flush=True)

    request = LongitudinalRequest(
        signals=signals,
        window_days=30,
        reference_time=REFERENCE,
        timezone="UTC",
    )

    started = time.perf_counter()

    findings = agent.collect_findings(request)
    result = agent.analyse(request)

    latency = round(
        time.perf_counter() - started, 2
    )

    results.append({
        "scenario": name,
        "signal_count": len(signals),
        "statistical_findings": findings,
        "result": result.model_dump(mode="json"),
        "latency_seconds": latency,
    })

    print(
        result.status,
        f"{latency}s",
        flush=True,
    )


path = Path(
    "benchmarks/longitudinal_results.json"
)

path.write_text(
    json.dumps(results, indent=2)
)

print(f"Results saved to {path}")
