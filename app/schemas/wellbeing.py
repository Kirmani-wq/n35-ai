
from typing import Literal
from pydantic import BaseModel, Field, StrictBool, field_validator


DimensionId = Literal[
    "experiences",
    "functional-impact",
    "context-triggers",
    "behavioural-patterns",
    "emotional-patterns",
    "personal-strengths",
    "intervention-response",
    "goals-preferences",
]


class ObservationEvidence(BaseModel):
    source_type: Literal[
        "conversation",
        "check_in",
        "reflection",
        "habit_feedback",
        "user_statement",
    ]

    source_id: str | None = None

    quote: str = Field(
        min_length=1,
        max_length=1000,
    )


class WellbeingObservation(BaseModel):
    dimension_id: DimensionId

    text: str = Field(
        min_length=1,
        max_length=500,
    )

    observation_type: Literal[
        "user_reported",
        "ai_hypothesis",
    ]

    evidence: list[ObservationEvidence] = Field(
        min_length=1,
        max_length=5,
    )

    relevance: Literal[
        "temporary",
        "potentially_long_term",
        "unclear",
    ] = "unclear"

    uncertainties: list[str] = Field(
        default_factory=list
    )

    requires_user_confirmation: StrictBool = True

    @field_validator("requires_user_confirmation")
    @classmethod
    def enforce_user_confirmation(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("User confirmation is mandatory.")
        return value


class WellbeingAnalysisResult(BaseModel):
    observations: list[WellbeingObservation] = Field(
        default_factory=list,
        max_length=8,
    )

    summary: str = ""

    uncertainties: list[str] = Field(
        default_factory=list
    )

    status: Literal[
        "completed",
        "insufficient_evidence",
        "consent_denied",
        "unavailable",
    ] = "insufficient_evidence"
