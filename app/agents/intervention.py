from app.intelligence.adaptive_intervention import AdaptiveInterventionPolicy
from app.schemas.response_learning import InterventionResponseProfile


from app.schemas.understanding import UnderstandingResult
from app.schemas.strategy import StrategyDecision
from app.schemas.intervention import InterventionDecision
from app.interventions.library import get_intervention


class InterventionAgent:

    def __init__(self):
        self.name = "N3:5 Intervention Agent"

    def select(
        self,
        understanding: UnderstandingResult | None,
        strategy: StrategyDecision,
        risk: str = "unknown",
        user_declined: bool = False,
        recent_intervention_ids: list[str] | None = None,
        prototype_mode: bool = False,
        response_profiles: list[InterventionResponseProfile] | None = None,
    ) -> InterventionDecision:

        # 1. Safety always takes priority
        if risk not in ("none", "low"):
            return InterventionDecision(
                action="defer",
                reason="Safety and supportive conversation take priority.",
            )

        if strategy.strategy == "encourage_human_support":
            return InterventionDecision(
                action="encourage_human_support",
                reason="Human assistance may be more appropriate.",
            )

        # 2. Respect the user's decision
        if user_declined or not strategy.allow_activity:
            return InterventionDecision(
                action="none",
                reason="The user declined an intervention.",
            )

        # 3. Avoid unsupported assumptions
        if understanding is None:
            return InterventionDecision(
                action="none",
                reason="Insufficient emotional context.",
            )

        # 4. Respect the need to be heard
        if (
            understanding.user_intent == "vent"
            or strategy.strategy == "listen"
        ):
            return InterventionDecision(
                action="none",
                reason="Listening is more appropriate at present.",
            )

        intervention_id = None

        # 5. Emotional overwhelm
        if strategy.strategy == "grounding":
            intervention_id = "sensory_grounding"

        # 6. Avoid complex reflection during distress
        elif understanding.apparent_distress in (
            "high", "unclear"
        ):
            return InterventionDecision(
                action="defer",
                reason="Further emotional clarification is needed.",
            )

        # 7. Reassurance-seeking
        elif strategy.strategy == "uncertainty_tolerance":
            intervention_id = "uncertainty_reflection"

        # 8. Rumination
        elif strategy.strategy == "interrupt_rumination":
            intervention_id = "attention_shifting"

        # 9. Thought reflection
        elif (
            strategy.strategy == "gently_challenge"
            and strategy.allow_challenge
        ):
            intervention_id = "thought_reflection"

        # 10. Self-criticism and shame
        elif strategy.strategy == "reflect":

            patterns = " ".join(
                understanding.thinking_patterns
            ).lower()

            if "self-criticism" in patterns:
                intervention_id = "self_compassion"

        # 11. No suitable intervention
        if intervention_id is None:
            return InterventionDecision(
                action="none",
                reason="Continue the natural conversation.",
            )

        # 12. Avoid repeatedly offering the same exercise
        if intervention_id in (recent_intervention_ids or []):
            return InterventionDecision(
                action="defer",
                reason="This exercise was recently offered.",
            )

        intervention = get_intervention(intervention_id)

        if intervention is None:
            return InterventionDecision(
                action="none",
                reason="Intervention unavailable.",
            )

        # 13. Production review requirements
        if not prototype_mode and not (
            intervention.evidence_reviewed
            and intervention.professional_reviewed
        ):
            return InterventionDecision(
                action="defer",
                reason="Intervention requires professional review.",
            )

        # Respect individual intervention experiences.
        preference = AdaptiveInterventionPolicy().assess(
            intervention_id,
            response_profiles or [],
        )

        if preference == "avoid":
            return InterventionDecision(
                action="defer",
                reason="Previous user feedback suggests avoiding this exercise.",
            )

        if preference == "caution":
            return InterventionDecision(
                action="defer",
                reason="Previous experiences suggest clarifying suitability first.",
            )

        # 14. Offer, but never automatically start
        return InterventionDecision(
            action="offer",
            reason="A wellbeing exercise may be appropriate.",
            intervention=intervention,
            permission_prompt=(
                "Would you be open to trying a short exercise, "
                "or would you prefer to continue talking?"
            ),
        )
