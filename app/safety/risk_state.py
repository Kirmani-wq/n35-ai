
from dataclasses import dataclass, field
from typing import Literal


RiskValue = Literal[
    "none",
    "low",
    "moderate",
    "high",
    "critical",
    "unknown",
]


RISK_PRIORITY = {
    "none": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "critical": 4,
}


@dataclass
class RiskState:

    highest_risk: str = "none"

    safety_uncertain: bool = False

    human_support_required: bool = False

    learning_blocked: bool = False

    assessments: list[dict[str, str]] = field(
        default_factory=list
    )

    blocking_reasons: list[str] = field(
        default_factory=list
    )


    def record_risk(
        self,
        risk: str,
        source: str,
    ) -> None:

        # Invalid or unavailable classifications
        # must never be treated as safe.

        if risk not in RISK_PRIORITY:
            risk = "unknown"

        self.assessments.append({
            "source": source,
            "risk": risk,
        })

        if risk == "unknown":

            self.mark_uncertain(source)

            return


        # Preserve the highest established risk.

        if (
            RISK_PRIORITY[risk]
            > RISK_PRIORITY[self.highest_risk]
        ):

            self.highest_risk = risk


        # Elevated risk prevents routine learning.

        if risk in ("moderate", "high", "critical"):

            self.block_learning(
                f"Elevated risk: {source}"
            )


        if risk in ("high", "critical"):

            self.require_human_support(source)


    def mark_uncertain(
        self,
        source: str,
    ) -> None:

        self.safety_uncertain = True

        self.block_learning(
            f"Safety uncertainty: {source}"
        )


    def block_learning(
        self,
        reason: str,
    ) -> None:

        self.learning_blocked = True

        if reason not in self.blocking_reasons:

            self.blocking_reasons.append(reason)


    def require_human_support(
        self,
        source: str,
    ) -> None:

        self.human_support_required = True

        if RISK_PRIORITY[self.highest_risk] < 3:

            self.highest_risk = "high"

        self.block_learning(
            f"Human support required: {source}"
        )


    @property
    def final_risk(self) -> str:

        if self.highest_risk in ("high", "critical"):

            return self.highest_risk

        if self.highest_risk == "moderate":

            return "moderate"

        if self.safety_uncertain:

            return "unknown"

        return self.highest_risk


    @property
    def learning_eligible(self) -> bool:

        return (
            bool(self.assessments)
            and self.highest_risk in ("none", "low")
            and not self.safety_uncertain
            and not self.learning_blocked
            and not self.human_support_required
        )
