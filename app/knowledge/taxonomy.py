# Explicit, version-specific routing permissions.
# Inclusion here does not constitute professional approval.

KNOWLEDGE_ROUTES = {
    "negative_self_evaluation": {
        ("conversation_001", 1),
        ("conversation_005", 1),
        ("conversation_016", 1),
    },
    "unsupported_interpretation": {
        ("conversation_001", 1),
        ("conversation_005", 1),
        ("conversation_015", 1),
    },
    "emotional_expression": {
        ("conversation_002", 1),
        ("conversation_004", 1),
        ("conversation_011", 1),
    },
    "emotional_understanding": {
        ("conversation_002", 1),
        ("conversation_006", 1),
        ("conversation_007", 1),
        ("conversation_015", 1),
    },
    "ai_dependency": {
        ("conversation_003", 1),
    },
}

CHALLENGE_REQUIRED = {
    ("conversation_001", 1),
}
