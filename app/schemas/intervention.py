
from typing import Literal
from pydantic import BaseModel, Field


class InterventionDefinition(BaseModel):
    """A controlled wellbeing exercise."""

    intervention_id: str

    name: str

    category: Literal[
        "grounding",
        "emotional_regulation",
        "thought_reflection",
        "uncertainty_tolerance",
        "attention_shifting",
        "self_compassion",
        "activity_pacing",
        "practical_support",
    ]

    description: str

    intended_goal: str

    duration_minutes: int = Field(ge=1)

    steps: list[str]

    precautions: list[str] = Field(
        default_factory=list
    )

    stop_conditions: list[str] = Field(
        default_factory=list
    )

    requires_user_permission: bool = True

    evidence_reviewed: bool = False

    professional_reviewed: bool = False


class InterventionDecision(BaseModel):
    """Determines whether an intervention should be offered."""

    action: Literal[
        "none",
        "offer",
        "defer",
        "encourage_human_support",
    ] = "none"

    reason: str

    intervention: InterventionDefinition | None = None

    permission_prompt: str | None = None
