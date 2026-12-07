import os

from typing import Literal
from pydantic import BaseModel


AgentName = Literal[
    "companion",
    "understanding",
    "pattern",
    "evaluation",
    "wellbeing",
    "safety",
    "habits",
]


class AgentModelConfig(BaseModel):
    provider: str
    model: str


SUPPORTED_AGENTS = (
    "companion",
    "understanding",
    "pattern",
    "evaluation",
    "wellbeing",
    "safety",
    "habits",
)


def get_agent_model(
    agent: AgentName,
) -> AgentModelConfig:

    if agent not in SUPPORTED_AGENTS:
        raise ValueError("Unknown intelligence agent.")

    prefix = f"N35_{agent.upper()}"

    provider = os.getenv(
        f"{prefix}_PROVIDER",
        os.getenv("N35_DEFAULT_PROVIDER", "gemini"),
    ).strip().lower()

    model = os.getenv(
        f"{prefix}_MODEL",
        os.getenv("N35_DEFAULT_MODEL", ""),
    ).strip()

    if not provider or not model:
        raise ValueError(
            f"Model configuration missing for {agent}."
        )

    return AgentModelConfig(
        provider=provider,
        model=model,
    )
