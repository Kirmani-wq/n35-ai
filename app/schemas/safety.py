
from enum import Enum
from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class SafetyDecision(BaseModel):
    """
    Structured result returned by the N3:5 Safety Layer.
    """

    risk_level: RiskLevel

    allow_response: bool

    requires_human_support: bool = False

    reason: str

    detected_signals: list[str] = Field(
        default_factory=list
    )

    recommended_action: str
