from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class InsightEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_type: Literal[
        "temporal_pattern",
        "personal_baseline",
        "candidate_association",
    ]

    supporting_signal_ids: list[str] = Field(
        min_length=1,
        max_length=5000,
    )

    window_days: Literal[7, 30, 90]

    reference_time: str
    timezone: str

    engine_version: Literal[
        "longitudinal-v1"
    ] = "longitudinal-v1"


class InterpretedInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str

    evidence: InsightEvidence | None = None

    title: str = Field(min_length=1, max_length=120)

    interpretation: str = Field(
        min_length=1,
        max_length=600,
    )

    reflection_question: str | None = Field(
        default=None,
        max_length=250,
    )

    requires_confirmation: Literal[True] = True


class LongitudinalInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "completed",
        "insufficient_data",
        "unavailable",
    ]

    insights: list[InterpretedInsight] = Field(
        default_factory=list,
        max_length=3,
    )
