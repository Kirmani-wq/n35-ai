"""Internal, turn-local wellbeing support signals (not clinical assessments)."""

from typing import Literal

from pydantic import BaseModel, Field

SupportPreference = Literal[
    "listen_only",
    "no_advice",
    "no_exercises",
    "no_questions",
    "pause_topic",
]

ReflectiveFocus = Literal[
    "emotional_awareness",
    "values_reflection",
    "relationship_reflection",
    "thought_reflection",
]


class PreferenceObservation(BaseModel):
    preference: SupportPreference
    evidence: str = Field(min_length=1, max_length=500)


class FocusObservation(BaseModel):
    focus: ReflectiveFocus
    evidence: str = Field(min_length=1, max_length=500)
