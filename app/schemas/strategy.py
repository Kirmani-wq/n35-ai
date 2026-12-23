
from typing import Literal
from pydantic import BaseModel, Field
from app.schemas.support import ReflectiveFocus, SupportPreference


class StrategyDecision(BaseModel):
    """Determines the next conversational approach."""

    strategy: Literal[
        "listen",
        "reflect",
        "explore",
        "clarify",
        "gently_challenge",
        "grounding",
        "practical_support",
        "uncertainty_tolerance",
        "interrupt_rumination",
        "encourage_human_support",
    ] = "listen"

    reason: str

    conversation_goal: str

    instructions: list[str] = Field(
        default_factory=list
    )

    avoid: list[str] = Field(
        default_factory=list
    )

    allow_challenge: bool = False

    allow_advice: bool = False

    # Internal decision fields; never a therapy assignment or user-facing label.
    allow_activity: bool = True
    support_preferences: list[SupportPreference] = Field(default_factory=list)
    reflective_focus: ReflectiveFocus | None = None

    max_questions: int = Field(
        default=1,
        ge=0,
        le=1,
    )
