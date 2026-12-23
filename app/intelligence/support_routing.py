"""Conservative, turn-local refinement of the existing support strategy."""

from app.schemas.strategy import StrategyDecision
from app.schemas.understanding import UnderstandingResult


# These are ordinary reflective conversation skills, not treatment protocols.
REFLECTIVE_INSTRUCTIONS = {
    "emotional_awareness": (
        "Help the user name and distinguish feelings in their own words. "
        "Do not assume a hidden cause."
    ),
    "values_reflection": (
        "Explore what matters to the user and how it relates to their "
        "current situation, without assigning tasks or imposing values."
    ),
    "relationship_reflection": (
        "Discuss the user's stated relationship needs, communication and "
        "boundaries without inferring others' motives or pressuring reconciliation."
    ),
    "thought_reflection": (
        "Distinguish reported events from interpretations. Do not challenge "
        "beliefs unless the selected strategy explicitly permits it."
    ),
}


def _current_quote(evidence: str, message: str) -> bool:
    """Check provenance, not the correctness of an inferred meaning."""
    quote = " ".join(evidence.split()).casefold()
    current = " ".join(message.split()).casefold()
    return bool(quote and quote in current)


def apply_current_support(
    decision: StrategyDecision,
    understanding: UnderstandingResult | None,
    risk: str,
    latest_message: str,
) -> StrategyDecision:
    """Apply explicit boundaries; never relax existing safety/permission gates."""
    if (
        risk not in ("none", "low")
        or understanding is None
        or decision.strategy == "encourage_human_support"
    ):
        return decision

    preferences = sorted({
        observation.preference
        for observation in understanding.support_preferences
        if _current_quote(observation.evidence, latest_message)
    })
    boundary_set = set(preferences)
    listen = bool(boundary_set.intersection({"listen_only", "pause_topic"}))
    no_advice = listen or "no_advice" in boundary_set
    no_questions = listen or "no_questions" in boundary_set
    # Offering an exercise requires a permission question.
    no_activity = no_advice or no_questions or "no_exercises" in boundary_set

    # Do not replace a safety-oriented strategy with emotional exploration.
    if decision.strategy == "grounding":
        if no_activity:
            return decision.model_copy(update={
                "allow_activity": False,
                "support_preferences": preferences,
                "instructions": [
                    "Use calm and simple language without a structured exercise.",
                    "Encourage human support when needed.",
                    "Necessary safety questions take priority over ordinary preferences.",
                ],
            })
        return decision

    if listen or (
        no_advice and decision.strategy in (
            "practical_support", "gently_challenge",
            "uncertainty_tolerance", "interrupt_rumination",
        )
    ):
        decision = StrategyDecision(
            strategy="listen",
            reason="Current user boundary takes priority over inferred needs.",
            conversation_goal="Acknowledge the user without pushing.",
            instructions=[
                "Respect the stated boundary and respond without advice.",
                "If the user wants to pause the topic, acknowledge and stop probing.",
            ],
            avoid=["Unsolicited advice", "Challenging beliefs", "Structured exercises"],
            max_questions=0,
            allow_activity=False,
        )

    updates = {
        "support_preferences": preferences,
        "allow_activity": decision.allow_activity and not no_activity,
        "allow_advice": decision.allow_advice and not no_advice,
        "allow_challenge": decision.allow_challenge and not no_advice,
        "max_questions": 0 if no_questions else decision.max_questions,
    }

    if no_questions:
        updates["instructions"] = [
            *decision.instructions,
            "Do not ask optional questions or solicit activity permission.",
        ]

    # Only refine ordinary, opted-for emotional exploration when distress
    # is low. This never authorises exercises, advice, or challenge.
    focus = understanding.reflective_focus
    if (
        not no_advice
        and decision.strategy == "reflect"
        and understanding.user_intent == "emotional_exploration"
        and understanding.apparent_distress == "low"
        and focus is not None
        and _current_quote(focus.evidence, latest_message)
    ):
        updates["reflective_focus"] = focus.focus
        updates["instructions"] = [
            *updates.get("instructions", decision.instructions),
            REFLECTIVE_INSTRUCTIONS[focus.focus],
        ]

    return decision.model_copy(update=updates)
