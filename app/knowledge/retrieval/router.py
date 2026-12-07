from app.schemas.understanding import UnderstandingResult
from app.schemas.strategy import StrategyDecision


class KnowledgeRouter:

    def route(
        self,
        understanding: UnderstandingResult | None,
        strategy: StrategyDecision | None,
        risk: str = "unknown",
    ) -> set[str]:

        if understanding is None or strategy is None:
            return set()

        if risk not in ("none", "low"):
            return set()

        if understanding.apparent_distress != "low":
            return set()

        if understanding.wellbeing_relevance != "relevant":
            return set()

        if strategy.strategy in (
            "grounding",
            "encourage_human_support",
        ):
            return set()

        signals = set(understanding.knowledge_signals)
        allowed = set()

        if strategy.allow_challenge and signals.intersection({
            "negative_self_evaluation",
            "unsupported_interpretation",
        }):
            allowed.add("conversation_001")

        if signals.intersection({
            "emotional_expression",
            "emotional_understanding",
        }):
            allowed.add("conversation_002")

        if "ai_dependency" in signals:
            allowed.add("conversation_003")

        return allowed
