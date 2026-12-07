
from typing import Literal
from pydantic import BaseModel, Field


class PatternEvidence(BaseModel):
    """Evidence supporting a possible pattern."""

    turn_index: int = Field(ge=0)
    quote: str = Field(min_length=1)


class PatternObservation(BaseModel):
    """A tentative recurring emotional or behavioural pattern."""

    pattern_type: Literal[
        "rumination",
        "reassurance_seeking",
        "avoidance",
        "procrastination",
        "self_criticism",
        "fear_of_judgment",
        "emotional_trigger",
        "emotional_change",
        "positive_progress",
        "coping_effectiveness",
        "other",
    ]

    description: str

    evidence: list[PatternEvidence] = Field(
        default_factory=list
    )

    occurrence_count: int = Field(
        default=1,
        ge=1,
    )

    evidence_strength: Literal[
        "insufficient",
        "limited",
        "supported",
    ] = "insufficient"

    status: Literal[
        "isolated_observation",
        "possible_pattern",
        "recurring_pattern",
    ] = "isolated_observation"

    possible_impact: str | None = None

    suggested_approach: str | None = None

    uncertainties: list[str] = Field(
        default_factory=list
    )


class PatternAnalysisResult(BaseModel):
    """Structured analysis of conversational patterns."""

    summary: str

    patterns: list[PatternObservation] = Field(
        default_factory=list
    )

    positive_changes: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    sufficient_history: bool = False
