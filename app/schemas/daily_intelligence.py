from app.schemas.habit_learning import HabitFeedback
from pydantic import AwareDatetime
from app.schemas.lifestyle import LifestyleObservation
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from app.schemas.capacity import (
    CapacityInput,
    CapacityAssessment,
)

from app.schemas.habit import (
    HabitInput,
    HabitAdaptation,
)

from app.schemas.lifestyle import LifestyleInsight


class DailyIntelligenceRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    capacity: CapacityInput

    habit_feedback: list[HabitFeedback] = Field(
        default_factory=list,
        max_length=1000,
    )

    lifestyle_observations: list[LifestyleObservation] = Field(
        default_factory=list,
        max_length=5000,
    )

    reference_time: AwareDatetime | None = None

    timezone: str = Field(default="UTC", max_length=100)


    habits: list[HabitInput] = Field(
        default_factory=list,
        max_length=100,
    )

    interests: list[str] = Field(
        default_factory=list,
        max_length=30,
    )

    goals: list[str] = Field(
        default_factory=list,
        max_length=30,
    )

    excluded_habit_ids: list[str] = Field(
        default_factory=list,
        max_length=100,
    )


class DailyIntelligenceResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    capacity: CapacityAssessment

    adapted_habits: list[HabitAdaptation] = Field(
        default_factory=list
    )

    suggested_habits: list[HabitAdaptation] = Field(
        default_factory=list
    )

    lifestyle_insights: list[LifestyleInsight] = Field(
        default_factory=list
    )

    total_suggested_minutes: int = Field(
        default=0, ge=0
    )

    requires_confirmation: Literal[True] = True
