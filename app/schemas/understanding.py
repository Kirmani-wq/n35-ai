
from typing import Literal
from pydantic import BaseModel, Field
from app.schemas.support import PreferenceObservation, FocusObservation


class EmotionalObservation(BaseModel):
    emotion: str
    evidence: str

    status: Literal[
        "user_reported",
        "hypothesis"
    ] = "hypothesis"


class UnderstandingResult(BaseModel):
    """Structured understanding of the user's current experience."""

    emotional_summary: str

    wellbeing_relevance: Literal[
        "relevant",
        "unrelated",
        "unclear",
    ] = "unclear"

    knowledge_signals: list[Literal[
        "negative_self_evaluation",
        "unsupported_interpretation",
        "emotional_expression",
        "emotional_understanding",
        "ai_dependency",
    ]] = Field(default_factory=list)


    emotions: list[EmotionalObservation] = Field(
        default_factory=list
    )

    possible_triggers: list[str] = Field(
        default_factory=list
    )

    possible_underlying_needs: list[str] = Field(
        default_factory=list
    )

    thinking_patterns: list[str] = Field(
        default_factory=list
    )

    behavioural_patterns: list[str] = Field(
        default_factory=list
    )

    strengths: list[str] = Field(
        default_factory=list
    )

    apparent_distress: Literal[
        "unclear",
        "low",
        "moderate",
        "high"
    ] = "unclear"

    user_intent: Literal[
        "vent",
        "emotional_exploration",
        "seek_reassurance",
        "problem_solving",
        "practical_support",
        "unclear"
    ] = "unclear"

    recommended_strategy: Literal[
        "listen",
        "reflect",
        "explore",
        "clarify",
        "gently_challenge",
        "grounding",
        "practical_support",
        "encourage_human_support"
    ] = "listen"

    support_preferences: list[PreferenceObservation] = Field(
        default_factory=list, max_length=5
    )
    reflective_focus: FocusObservation | None = None

    uncertainties: list[str] = Field(
        default_factory=list
    )
