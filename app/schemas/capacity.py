from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CapacityInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    energy_level: int | None = Field(
        default=None, ge=1, le=5, strict=True
    )

    mood_level: int | None = Field(
        default=None, ge=1, le=5, strict=True
    )

    low_capacity_mode: bool = False

    prefers_rest: bool = False

    available_minutes: int | None = Field(
        default=None, ge=0, le=1440, strict=True
    )


class CapacityAssessment(BaseModel):

    model_config = ConfigDict(extra="forbid")

    capacity: Literal[
        "very_low",
        "low",
        "moderate",
        "high",
        "unknown",
    ]

    suggested_duration_multiplier: float = Field(
        ge=0, le=1
    )

    recommendation: Literal[
        "prioritise_rest",
        "simplify",
        "maintain",
        "clarify",
    ]

    reasons: list[str]

    requires_confirmation: Literal[True] = True
