from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
)


class HabitFeedback(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    feedback_id: str = Field(
        min_length=1,
        max_length=128,
    )

    habit_id: str = Field(
        min_length=1,
        max_length=128,
    )

    experience: Literal[
        "helpful",
        "manageable",
        "too_demanding",
        "unhelpful",
        "increased_discomfort",
        "uncertain",
    ]

    capacity: Literal[
        "very_low",
        "low",
        "moderate",
        "high",
        "unknown",
    ] = "unknown"

    recorded_at: AwareDatetime


class HabitResponseProfile(BaseModel):

    model_config = ConfigDict(extra="forbid")

    habit_id: str

    total_feedback: int = Field(ge=0)

    helpful_count: int = Field(ge=0)

    manageable_count: int = Field(ge=0)

    demanding_count: int = Field(ge=0)

    unhelpful_count: int = Field(ge=0)

    discomfort_count: int = Field(ge=0)

    evidence_level: Literal[
        "insufficient",
        "limited",
        "moderate",
        "strong",
    ]

    preference: Literal[
        "preferred",
        "neutral",
        "context_sensitive",
        "avoid",
    ]

    supporting_feedback_ids: list[str]

    requires_confirmation: Literal[True] = True
