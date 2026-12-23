
from app.schemas.understanding import UnderstandingResult
from app.schemas.strategy import StrategyDecision
from app.schemas.patterns import PatternAnalysisResult
from app.intelligence.support_routing import apply_current_support

class StrategyEngine:

    def __init__(self):
        self.name = "N3:5 Adaptive Conversation Strategy"

    def decide(
        self,
        understanding: UnderstandingResult | None,
        risk: str = "unknown",
        pattern_analysis: PatternAnalysisResult | None = None,
        latest_message: str = "",
    ) -> StrategyDecision:
        decision = self._decide(understanding, risk, pattern_analysis)
        return apply_current_support(
            decision, understanding, risk, latest_message
        )

    def _decide(
        self,
        understanding: UnderstandingResult | None,
        risk: str,
        pattern_analysis: PatternAnalysisResult | None,
    ) -> StrategyDecision:

        # 1. Safety takes priority
        if risk in ("high", "unknown"):
            return StrategyDecision(
                strategy="encourage_human_support",
                reason="Safety requires priority.",
                conversation_goal="Support immediate safety.",
                instructions=[
                    "Follow the existing safety response."
                ],
                avoid=[
                    "Normal emotional exploration",
                    "Challenging beliefs",
                ],
                max_questions=0,
            )

        # 2. Emotional analysis unavailable
        if understanding is None:
            return StrategyDecision(
                strategy="listen",
                reason="Insufficient emotional context.",
                conversation_goal="Understand the user's experience.",
                instructions=[
                    "Listen without making assumptions."
                ],
                avoid=["Unsupported interpretations"],
            )

        # 3. Elevated distress
        if (
            understanding.apparent_distress == "high"
            or risk == "moderate"
        ):
            return StrategyDecision(
                strategy="grounding",
                reason="The user may be highly distressed.",
                conversation_goal="Reduce emotional pressure.",
                instructions=[
                    "Use calm and simple language.",
                    "Offer grounding if appropriate.",
                    "Encourage human support when needed.",
                ],
                avoid=[
                    "Challenging beliefs",
                    "Complex exercises",
                    "Excessive questioning",
                ],
            )

        # 4. Explicit request for practical assistance
        if understanding.user_intent in (
            "problem_solving",
            "practical_support",
        ):
            return StrategyDecision(
                strategy="practical_support",
                reason="The user appears to want actionable help.",
                conversation_goal="Make the difficulty manageable.",
                instructions=[
                    "Offer one manageable next step.",
                    "Respect the user's energy and preferences.",
                ],
                avoid=[
                    "Overwhelming action plans",
                    "Unnecessary emotional analysis",
                ],
                allow_advice=True,
            )

        # 5. User needs space to express emotions
        if understanding.user_intent == "vent":
            return StrategyDecision(
                strategy="listen",
                reason="The user appears to need emotional space.",
                conversation_goal="Help the user feel understood.",
                instructions=[
                    "Listen and reflect what matters.",
                    "Do not rush into problem solving.",
                ],
                avoid=["Unsolicited advice"],
                max_questions=0,
            )

        # Evidence-supported conversational patterns
        if pattern_analysis is not None:
            supported_patterns = {
                pattern.pattern_type
                for pattern in pattern_analysis.patterns
                if pattern.occurrence_count >= 3
                and pattern.evidence_strength == "supported"
                and pattern.status == "possible_pattern"
            }

            if "reassurance_seeking" in supported_patterns:
                return StrategyDecision(
                    strategy="uncertainty_tolerance",
                    reason="Possible repeated reassurance-seeking.",
                    conversation_goal=(
                        "Explore the recurring concern "
                        "without reinforcing dependency."
                    ),
                    instructions=[
                        "Acknowledge the recurring worry gently.",
                        "Avoid promising certainty.",
                        "Explore what makes uncertainty difficult.",
                        "Check whether this interpretation fits.",
                    ],
                    avoid=[
                        "False guarantees",
                        "Repeated reassurance",
                        "Judgment or psychological labels",
                    ],
                )

            if "rumination" in supported_patterns:
                return StrategyDecision(
                    strategy="interrupt_rumination",
                    reason="Possible repeated distressing thoughts.",
                    conversation_goal=(
                        "Help the user find a different "
                        "and constructive focus."
                    ),
                    instructions=[
                        "Acknowledge the recurring concern.",
                        "Check whether further reflection is helpful.",
                        "Offer a change of focus with permission.",
                    ],
                    avoid=[
                        "Endless emotional analysis",
                        "Dismissal of legitimate concerns",
                        "Repeating previous advice",
                    ],
                )


        # 6. Possible reassurance-seeking
        if understanding.user_intent == "seek_reassurance":
            return StrategyDecision(
                strategy="uncertainty_tolerance",
                reason="The user may be seeking certainty.",
                conversation_goal="Support tolerance of uncertainty.",
                instructions=[
                    "Acknowledge the underlying concern.",
                    "Explore uncertainty without dismissing feelings.",
                ],
                avoid=[
                    "False guarantees",
                    "Repeated reassurance",
                    "Dismissive responses",
                ],
            )

        # 7. Possible rumination
        patterns = " ".join(
            understanding.thinking_patterns
        ).lower()

        if "rumination" in patterns:
            return StrategyDecision(
                strategy="interrupt_rumination",
                reason="Possible repetitive thinking detected.",
                conversation_goal="Reduce unproductive repetition.",
                instructions=[
                    "Acknowledge the recurring concern.",
                    "Offer a different perspective or focus.",
                ],
                avoid=[
                    "Encouraging endless analysis",
                    "Repeating previous advice",
                ],
            )

        # 8. Gentle challenge
        if (
            understanding.recommended_strategy
            == "gently_challenge"
            and understanding.apparent_distress == "low"
            and understanding.user_intent
            == "emotional_exploration"
        ):
            return StrategyDecision(
                strategy="gently_challenge",
                reason="Exploring alternative interpretations may help.",
                conversation_goal="Encourage balanced reflection.",
                instructions=[
                    "Separate feelings from interpretations.",
                    "Explore alternatives without imposing them.",
                    "Check whether the user is receptive.",
                ],
                avoid=[
                    "Judgment",
                    "Confrontation",
                    "Invalidating emotions",
                ],
                allow_challenge=True,
            )

        # 9. Default reflective approach
        return StrategyDecision(
            strategy="reflect",
            reason="A reflective approach is appropriate.",
            conversation_goal="Support emotional understanding.",
            instructions=[
                "Reflect the user's expressed emotions.",
                "Explore possible connections tentatively.",
                "Ask a meaningful question only when useful.",
            ],
            avoid=[
                "Unsupported psychological conclusions",
                "Generic advice",
                "Repetitive responses",
            ],
        )
