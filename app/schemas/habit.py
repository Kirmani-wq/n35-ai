from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HabitInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    habit_id: str = Field(min_length=1, max_length=128)

    name: str = Field(min_length=1, max_length=200)

    duration_minutes: int = Field(
        ge=1, le=1440, strict=True
    )

    minimum_minutes: int = Field(
        default=1, ge=1, le=1440, strict=True
    )

    active: bool = True

    flexible: bool = True

    priority: Literal[
        "high",
        "normal",
        "optional",
    ] = "normal"

    personally_meaningful: bool = False



class HabitAdaptation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    habit_id: str

    name: str

    original_duration_minutes: int

    suggested_duration_minutes: int | None = Field(
        default=None, ge=0
    )

    action: Literal[
        "maintain",
        "simplify",
        "rest",
        "skip",
        "clarify",
    ]

    reason: str

    requires_confirmation: Literal[True] = True
