
import logging

from app.agents.therapist import TherapistAgent
from app.safety.guardrails import check_message
from app.safety.risk_state import RiskState
from app.schemas.companion import (
    CompanionRequest,
    CompanionResponse,
)
from app.schemas.safety import SafetyDecision


logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Central coordinator for N3:5 intelligence.

    Combines deterministic safety screening with
    contextual AI safety assessments.
    """

    def __init__(self):
        self.therapist = TherapistAgent()

    def process_message(
        self,
        request: CompanionRequest,
    ) -> dict:

        risk_state = RiskState()

        # STEP 1: Deterministic safety screening.

        safety_result: SafetyDecision = check_message(
            request.message
        )

        risk_state.record_risk(
            safety_result.risk_level.value,
            "deterministic_guardrails",
        )

        if safety_result.requires_human_support:
            risk_state.require_human_support(
                "deterministic_guardrails"
            )

        # STEP 2: Stop processing when required.

        if (
            not safety_result.allow_response
            or risk_state.human_support_required
        ):
            safety = safety_result.model_dump()

            safety["risk_level"] = risk_state.final_risk
            safety["allow_response"] = False
            safety["requires_human_support"] = (
                risk_state.human_support_required
            )

            return {
                "status": "safety_review_required",
                "safety": safety,
                "companion": None,
                "learning_eligible": False,
            }

        # STEP 3: Generate the companion response.

        try:
            companion_result: CompanionResponse = (
                self.therapist.generate_response(request)
            )

            companion_result = (
                CompanionResponse.model_validate(
                    companion_result
                )
            )

        except Exception:
            logger.error("Companion processing unavailable")

            risk_state.mark_uncertain(
                "companion_processing_failure"
            )

            companion_result = CompanionResponse(
                response=(
                    "I'm having difficulty responding right now. "
                    "Please try again shortly. If you need urgent "
                    "support, consider contacting someone you "
                    "trust or your local emergency services."
                ),
                final_risk="unknown",
                requires_follow_up=True,
                learning_eligible=False,
            )

        # STEP 4: Combine safety assessments.

        risk_state.record_risk(
            companion_result.final_risk,
            "therapist_final_assessment",
        )

        if companion_result.emotional_tone == "crisis_support":
            risk_state.require_human_support(
                "therapist_crisis_response"
            )

        if not companion_result.learning_eligible:
            risk_state.block_learning(
                "Companion learning restriction"
            )

        if companion_result.requires_follow_up:
            risk_state.block_learning(
                "Follow-up required"
            )

        final_risk = risk_state.final_risk

        safety = safety_result.model_dump()

        safety["risk_level"] = final_risk
        safety["requires_human_support"] = (
            risk_state.human_support_required
        )

        # STEP 5: Escalate high-risk conversations.

        if risk_state.human_support_required:

            safety.update({
                "allow_response": False,
                "reason": (
                    "Additional safety assessment identified "
                    "a need for human support."
                ),
                "recommended_action": (
                    "activate_crisis_support"
                ),
            })

            companion = companion_result.model_dump()

            companion["final_risk"] = "high"
            companion["learning_eligible"] = False
            companion["requires_follow_up"] = True

            return {
                "status": "safety_review_required",
                "safety": safety,
                "companion": companion,
                "learning_eligible": False,
            }

        # STEP 6: Preserve moderate and uncertain risk.

        if final_risk == "moderate":
            safety.update({
                "reason": (
                    "Elevated risk detected during "
                    "conversation processing."
                ),
                "recommended_action": (
                    "supportive_follow_up"
                ),
            })

        elif final_risk == "unknown":
            safety.update({
                "reason": (
                    "Safety assessment could not be "
                    "completed with sufficient confidence."
                ),
                "recommended_action": (
                    "reassess_safety"
                ),
            })

        # STEP 7: Determine final learning eligibility.

        learning_eligible = (
            risk_state.learning_eligible
            and safety_result.allow_response
            and companion_result.learning_eligible
            and not companion_result.requires_follow_up
        )

        companion = companion_result.model_dump()

        companion["final_risk"] = final_risk
        companion["learning_eligible"] = learning_eligible

        companion["requires_follow_up"] = (
            companion_result.requires_follow_up
            or final_risk in ("moderate", "unknown")
        )

        return {
            "status": "success",
            "safety": safety,
            "companion": companion,
            "learning_eligible": learning_eligible,
        }
