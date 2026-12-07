from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
)


class SignalType(str, Enum):
    MOOD = "mood"
    ENERGY = "energy"
    STRESS = "stress"
    SLEEP_QUALITY = "sleep_quality"
    CONCENTRATION = "concentration"
    ANXIETY = "anxiety"
    HABIT_COMPLETION = "habit_completion"
    INTERVENTION_RESPONSE = "intervention_response"


class WellbeingSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal_id: str = Field(min_length=1, max_length=128)
    signal_type: SignalType
    recorded_at: AwareDatetime

    value: float = Field(ge=0, le=10)

    source: Literal[
        "user_check_in",
        "user_confirmed",
        "habit_completion",
        "intervention_reflection",
    ]

    context: str | None = Field(
        default=None,
        max_length=500,
    )


class LongitudinalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signals: list[WellbeingSignal] = Field(
        default_factory=list,
        max_length=5000,
    )

    window_days: Literal[7, 30, 90] = 30
    reference_time: AwareDatetime
    timezone: str = Field(
        default="UTC",
        max_length=100,
    )


class PatternEvidence(BaseModel):
    signal_type: SignalType

    observation_count: int = Field(ge=0)
    distinct_days: int = Field(ge=0)

    first_observation: datetime | None = None
    last_observation: datetime | None = None

    supporting_signal_ids: list[str] = Field(
        default_factory=list,
    )

    evidence_level: Literal[
        "insufficient",
        "limited",
        "moderate",
        "strong",
    ]


class LongitudinalPattern(BaseModel):
    signal_type: SignalType

    direction: Literal[
        "increasing",
        "decreasing",
        "stable",
        "variable",
        "insufficient_data",
    ]

    description: str
    evidence: PatternEvidence

    requires_confirmation: Literal[True] = True

    limitations: list[str] = Field(
        default_factory=list,
    )


class LongitudinalResult(BaseModel):
    status: Literal[
        "completed",
        "insufficient_data",
    ]

    window_days: Literal[7, 30, 90]

    patterns: list[LongitudinalPattern] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )
