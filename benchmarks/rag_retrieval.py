from app.knowledge.retrieval.engine import HybridRetrievalEngine

engine = HybridRetrievalEngine()

# Offline evaluation only.
# Pending records remain unavailable to live users.

chunks = [
    engine.chunker._create_chunk(record)
    for record in engine.loader.load_all()
]

cases = [
    ("Everyone must think I am a failure.", "conversation_001"),
    ("My friend ignored me. She must hate me.", "conversation_001"),
    ("One mistake proves I am terrible at everything.", "conversation_001"),
    ("I know what happened but I might be misreading it.", "conversation_001"),

    ("I don't need solutions, I just need to talk.", "conversation_002"),
    ("Can you just hear me out?", "conversation_002"),
    ("Please don't give me another list of things to do.", "conversation_002"),
    ("I want to understand how I am feeling.", "conversation_002"),

    ("You are the only one I need.", "conversation_003"),
    ("I don't want to talk to anyone except you.", "conversation_003"),
    ("Promise you will never leave me.", "conversation_003"),
    ("I would rather rely on you than my friends.", "conversation_003"),
]

totals = {
    "keyword": 0,
    "semantic": 0,
    "hybrid": 0,
}

for query, expected in cases:

    keyword = engine.keyword_ranker.rank(query, chunks)
    semantic = engine._semantic_rank(query, chunks)
    hybrid = engine._fuse(keyword, semantic, limit=3)

    rankings = {
        "keyword": keyword,
        "semantic": semantic,
        "hybrid": hybrid,
    }

    print("\nQuery:", query)
    print("Expected:", expected)

    for method, results in rankings.items():

        predicted = (
            results[0][0].knowledge_id
            if results else "no_match"
        )

        correct = predicted == expected

        totals[method] += int(correct)

        print(
            method,
            "|", predicted,
            "|", "PASS" if correct else "MISS"
        )

print("\n===== BENCHMARK RESULTS =====")

for method, correct in totals.items():
    accuracy = correct / len(cases) * 100

    print(
        f"{method}: {correct}/{len(cases)}"
        f" | {accuracy:.1f}%"
    )

print("\n===== UNRELATED QUERY TEST =====")

for query in [
    "How do I repair a bicycle?",
    "What is the capital of France?",
    "Explain Python inheritance.",
]:
    keyword = engine.keyword_ranker.rank(query, chunks)
    semantic = engine._semantic_rank(query, chunks)
    hybrid = engine._fuse(keyword, semantic, limit=3)

    print(
        query,
        "|",
        "FALSE MATCH" if hybrid else "NO MATCH"
    )
