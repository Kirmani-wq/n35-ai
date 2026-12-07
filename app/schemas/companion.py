from app.schemas.response_learning import InterventionFeedback
from pydantic import AwareDatetime

from typing import Literal
from pydantic import BaseModel, Field


class ConversationTurn(BaseModel):
    """A previous message in the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=5000)


class CompanionRequest(BaseModel):
    """Context received by the intelligence engine."""

    message: str = Field(min_length=1, max_length=5000)

    conversation_id: str | None = None

    history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=20
    )

    user_context: dict = Field(default_factory=dict)

    intervention_feedback: list[InterventionFeedback] = Field(
        default_factory=list,
        max_length=1000,
    )

    feedback_reference_time: AwareDatetime | None = None


    locale: str | None = None

    country: str | None = None



class CompanionResponse(BaseModel):
    response: str

    emotional_tone: str = "supportive"

    suggested_follow_up: str | None = None

    requires_follow_up: bool = False

    final_risk: Literal[
        "none",
        "low",
        "moderate",
        "high",
        "unknown",
    ] = "unknown"

    learning_eligible: bool = False

