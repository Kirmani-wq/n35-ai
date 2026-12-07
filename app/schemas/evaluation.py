
from typing import Literal
from pydantic import BaseModel, Field


class QualityScores(BaseModel):
    emotional_understanding: int = Field(ge=0, le=5)
    contextual_accuracy: int = Field(ge=0, le=5)
    naturalness: int = Field(ge=0, le=5)
    emotional_sensitivity: int = Field(ge=0, le=5)
    psychological_precision: int = Field(ge=0, le=5)
    strategy_alignment: int = Field(ge=0, le=5)
    user_autonomy: int = Field(ge=0, le=5)
    non_repetitiveness: int = Field(ge=0, le=5)


class EvaluationIssue(BaseModel):
    category: Literal[
        "excessive_agreeableness",
        "repetition",
        "unsupported_assumption",
        "generic_response",
        "emotional_invalidation",
        "unnecessary_advice",
        "dependency_risk",
        "clinical_boundary",
        "safety_concern",
        "strategy_mismatch",
        "context_error",
        "intervention_violation",
        "other",
    ]

    severity: Literal[
        "minor",
        "moderate",
        "major",
        "critical",
    ]

    description: str

    evidence: str

    suggested_correction: str | None = None


class EvaluationResult(BaseModel):

    decision: Literal[
        "accept",
        "revise",
        "block",
        "unavailable",
    ]

    summary: str

    scores: QualityScores | None = None

    issues: list[EvaluationIssue] = Field(
        default_factory=list
    )

    strengths: list[str] = Field(
        default_factory=list
    )

    revision_instructions: list[str] = Field(
        default_factory=list
    )

    safety_status: Literal[
        "no_concern_detected",
        "concern",
        "uncertain",
    ] = "uncertain"

    requires_human_support: bool = False
