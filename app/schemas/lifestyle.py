from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
)


class LifestyleObservation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    observation_id: str = Field(
        min_length=1, max_length=128
    )

    dimension: Literal[
        "sleep_quality",
        "sleep_duration",
        "energy",
        "screen_time",
        "physical_activity",
        "meal_regularity",
        "routine_consistency",
    ]

    value: float = Field(ge=0, allow_inf_nan=False)

    recorded_at: AwareDatetime

    source: Literal[
        "self_reported",
        "user_confirmed",
        "device_integration",
    ]


class LifestyleInsight(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dimension: str

    title: str

    observation: str

    suggested_action: str

    supporting_observation_ids: list[str]

    requires_confirmation: Literal[True] = True
