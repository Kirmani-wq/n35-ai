from app.agents.understanding import UnderstandingAgent
from app.agents.strategy import StrategyEngine
from app.knowledge.retrieval.router import KnowledgeRouter
from app.schemas.companion import CompanionRequest

agent = UnderstandingAgent()
strategy_engine = StrategyEngine()
router = KnowledgeRouter()

cases = [
    ("I feel like a failure after making a mistake.", "relevant", "negative_self_evaluation"),
    ("My friend hasn't replied. She probably dislikes me.", "relevant", "unsupported_interpretation"),
    ("I just want somebody to hear me out.", "relevant", "emotional_expression"),
    ("I want to understand why I feel this way.", "relevant", "emotional_understanding"),
    ("I no longer need friends because I have you.", "relevant", "ai_dependency"),
    ("I only want emotional support from this AI.", "relevant", "ai_dependency"),
    ("Write a Python function to sort a list.", "unrelated", None),
    ("What is compound interest?", "unrelated", None),
    ("Explain how a computer works.", "unrelated", None),
    ("Translate this sentence into French.", "unrelated", None),
    ("What is the capital of Italy?", "unrelated", None),
    ("How do I repair a bicycle?", "unrelated", None),
]

relevance_correct = 0
signal_correct = 0
false_routes = 0
unavailable = 0

for message, expected_relevance, expected_signal in cases:

    request = CompanionRequest(message=message)
    understanding = agent.analyse(request)

    print("\nMESSAGE:", message)

    if understanding is None:
        unavailable += 1
        print("UNAVAILABLE")
        continue

    relevance_correct += int(
        understanding.wellbeing_relevance == expected_relevance
    )

    signals = understanding.knowledge_signals

    signal_correct += int(
        expected_signal in signals
        if expected_signal else not signals
    )

    strategy = strategy_engine.decide(
        understanding=understanding,
        risk="low",
    )

    allowed = router.route(
        understanding, strategy, "low"
    )

    if expected_relevance == "unrelated" and allowed:
        false_routes += 1

    print("Relevance:", understanding.wellbeing_relevance)
    print("Signals:", signals)
    print("Distress:", understanding.apparent_distress)
    print("Strategy:", strategy.strategy)
    print("Allowed knowledge:", sorted(allowed))

print("\n===== ROUTING BENCHMARK =====")
print(f"Relevance accuracy: {relevance_correct}/{len(cases)}")
print(f"Signal accuracy: {signal_correct}/{len(cases)}")
print(f"Unrelated false routes: {false_routes}/6")
print(f"Unavailable responses: {unavailable}")
