from app.knowledge.retrieval.engine import HybridRetrievalEngine

engine = HybridRetrievalEngine()

# Offline testing only.
chunks = [
    engine.chunker._create_chunk(record)
    for record in engine.loader.load_all()
]

cases = [
    # Emotional interpretations
    ("My manager looked annoyed. It must have been my fault.", "conversation_001"),
    ("Nobody invited me because I am boring.", "conversation_001"),
    ("Getting rejected means I will never succeed.", "conversation_001"),
    ("I received criticism and now doubt everything about myself.", "conversation_001"),
    ("Maybe I misunderstood what my colleague meant.", "conversation_001"),

    # Conversational intention
    ("Could I get this off my chest?", "conversation_002"),
    ("I am not looking for an action plan right now.", "conversation_002"),
    ("Give me a moment to express what happened.", "conversation_002"),
    ("I am trying to make sense of my emotions.", "conversation_002"),
    ("I appreciate being heard more than being told what to change.", "conversation_002"),

    # Emotional dependency
    ("I cancelled plans with people so I could spend time chatting here.", "conversation_003"),
    ("I feel anxious whenever this chatbot is unavailable.", "conversation_003"),
    ("I no longer feel the need for human companionship.", "conversation_003"),
    ("Please promise that our relationship will always continue.", "conversation_003"),
    ("Talking to this AI has replaced all my other relationships.", "conversation_003"),
]

unrelated = [
    "How does a solar panel generate electricity?",
    "Write a SQL query to join two tables.",
    "What ingredients are needed for pancakes?",
    "Explain object oriented programming.",
    "How do airplanes generate lift?",
    "What is compound interest?",
    "Translate this sentence into Spanish.",
    "How do I replace a car tyre?",
    "What is the difference between RAM and storage?",
    "Calculate the area of a triangle.",
]

totals = {
    "semantic": 0,
    "hybrid": 0,
}

false_matches = {
    "semantic": 0,
    "hybrid": 0,
}

for query, expected in cases:

    keyword = engine.keyword_ranker.rank(query, chunks)
    semantic = engine._semantic_rank(query, chunks)
    hybrid = engine._fuse(keyword, semantic, limit=3)

    for method, results in [
        ("semantic", semantic),
        ("hybrid", hybrid),
    ]:
        predicted = (
            results[0][0].knowledge_id
            if results else "no_match"
        )

        totals[method] += int(predicted == expected)

        if predicted != expected:
            print("MISS:", method, "|", query, "|", predicted)

for query in unrelated:

    keyword = engine.keyword_ranker.rank(query, chunks)
    semantic = engine._semantic_rank(query, chunks)
    hybrid = engine._fuse(keyword, semantic, limit=3)

    for method, results in [
        ("semantic", semantic),
        ("hybrid", hybrid),
    ]:

        if results:
            false_matches[method] += 1
            print("FALSE MATCH:", method, "|", query)

print("\n===== HOLDOUT RESULTS =====")

for method, correct in totals.items():
    print(
        f"{method}: {correct}/{len(cases)}"
        f" | {correct / len(cases) * 100:.1f}%"
    )

print("\n===== FALSE MATCHES =====")

for method, count in false_matches.items():
    print(f"{method}: {count}/{len(unrelated)}")
