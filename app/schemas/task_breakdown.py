from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.capacity import CapacityInput


class TaskBreakdownRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    task: str = Field(min_length=1, max_length=500)

    capacity: CapacityInput

    difficulty: Literal[
        "getting_started",
        "overwhelm",
        "maintaining_focus",
        "planning",
        "unknown",
    ] = "unknown"


class TaskStep(BaseModel):

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=1)

    description: str = Field(
        min_length=1, max_length=300
    )

    estimated_minutes: int = Field(ge=1, le=60)


class TaskBreakdownResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    task: str

    status: Literal[
        "ready",
        "rest",
        "clarify",
        "unavailable",
        "human_support",
    ]

    steps: list[TaskStep] = Field(
        default_factory=list,
        max_length=8,
    )

    total_minutes: int = Field(default=0, ge=0)

    requires_confirmation: Literal[True] = True
