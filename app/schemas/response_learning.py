from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    AwareDatetime,
)


class InterventionFeedback(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    feedback_id: str = Field(
        min_length=1,
        max_length=128,
    )

    intervention_id: str = Field(
        min_length=1,
        max_length=128,
    )

    helpfulness: Literal[
        "helpful",
        "context_dependent",
        "uncertain",
        "unhelpful",
        "increased_discomfort",
    ]

    recorded_at: AwareDatetime

    context: Literal[
        "overwhelm",
        "anxiety",
        "rumination",
        "reassurance_seeking",
        "self_criticism",
        "low_energy",
        "other",
        "unknown",
    ] = "unknown"


class InterventionResponseProfile(BaseModel):

    model_config = ConfigDict(extra="forbid")

    intervention_id: str

    total_feedback: int = Field(ge=0)

    helpful_count: int = Field(ge=0)

    context_dependent_count: int = Field(ge=0)

    uncertain_count: int = Field(ge=0)

    unhelpful_count: int = Field(ge=0)

    discomfort_count: int = Field(ge=0)

    evidence_level: Literal[
        "insufficient",
        "limited",
        "moderate",
        "strong",
    ]

    recommendation: Literal[
        "insufficient_evidence",
        "consider_when_appropriate",
        "context_sensitive",
        "avoid_recommending",
    ]

    supporting_feedback_ids: list[str]

    requires_confirmation: Literal[True] = True
