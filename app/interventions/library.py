
from app.schemas.intervention import InterventionDefinition


INTERVENTION_LIBRARY = {

    "sensory_grounding": InterventionDefinition(
        intervention_id="sensory_grounding",
        name="Sensory Grounding",
        category="grounding",
        description="Reconnect with the present environment.",
        intended_goal="Reduce emotional overwhelm.",
        duration_minutes=3,
        steps=[
            "Find a comfortable position if possible.",
            "Notice five things you can see.",
            "Notice four things you can feel.",
            "Notice three things you can hear.",
            "Notice two things you can smell, if comfortable.",
            "Notice one thing you can taste, if comfortable.",
        ],
        precautions=[
            "Adapt to the user's sensory abilities.",
            "Do not force participation.",
            "Do not use as a substitute for emergency support.",
        ],
        stop_conditions=[
            "Increasing distress",
            "Physical discomfort",
            "User wishes to stop",
        ],
    ),

    "gentle_breathing": InterventionDefinition(
        intervention_id="gentle_breathing",
        name="Gentle Breathing",
        category="emotional_regulation",
        description="A brief, comfortable breathing exercise.",
        intended_goal="Support relaxation.",
        duration_minutes=2,
        steps=[
            "Sit comfortably if possible.",
            "Allow your breathing to remain natural.",
            "If comfortable, breathe slightly more slowly.",
            "Avoid forcing deep breaths or holding your breath.",
            "Return to your usual breathing whenever needed.",
        ],
        precautions=[
            "Breath-focused exercises may increase anxiety.",
            "Do not use for unexplained breathing difficulties.",
            "Offer sensory grounding as an alternative.",
        ],
        stop_conditions=[
            "Dizziness",
            "Breathing discomfort",
            "Increasing panic",
        ],
    ),

    "thought_reflection": InterventionDefinition(
        intervention_id="thought_reflection",
        name="Structured Thought Reflection",
        category="thought_reflection",
        description="Explore thoughts without treating them as facts.",
        intended_goal="Encourage balanced emotional understanding.",
        duration_minutes=5,
        steps=[
            "Identify the situation that affected you.",
            "Notice the emotion you experienced.",
            "Identify the thought associated with it.",
            "Consider what you know and what remains uncertain.",
            "Explore a balanced alternative interpretation.",
        ],
        precautions=[
            "Avoid challenging beliefs during acute distress.",
            "Do not dismiss genuine experiences of harm.",
            "Treat alternative interpretations as possibilities.",
        ],
        stop_conditions=[
            "Increasing distress",
            "Feeling judged or invalidated",
            "User wishes to stop",
        ],
    ),

    "uncertainty_reflection": InterventionDefinition(
        intervention_id="uncertainty_reflection",
        name="Making Space for Uncertainty",
        category="uncertainty_tolerance",
        description="Explore discomfort with uncertain outcomes.",
        intended_goal="Reduce reliance on repeated reassurance.",
        duration_minutes=3,
        steps=[
            "Identify what feels uncertain.",
            "Separate what is known from what is feared.",
            "Notice the urge to obtain certainty.",
            "Consider one manageable action within your control.",
        ],
        precautions=[
            "Do not dismiss legitimate safety concerns.",
            "Do not force the user to tolerate distress.",
            "Avoid formal exposure therapy.",
        ],
        stop_conditions=[
            "Increasing distress",
            "User feels pressured",
        ],
    ),

    "attention_shifting": InterventionDefinition(
        intervention_id="attention_shifting",
        name="Gentle Attention Shift",
        category="attention_shifting",
        description="Move away from repetitive thinking temporarily.",
        intended_goal="Create space from unproductive reflection.",
        duration_minutes=3,
        steps=[
            "Notice the thought you keep returning to.",
            "Consider whether further reflection is helping.",
            "Choose a neutral or meaningful activity.",
            "Return to the concern later if you wish.",
        ],
        precautions=[
            "Do not encourage emotional suppression.",
            "Do not dismiss unresolved practical problems.",
        ],
        stop_conditions=[
            "Increasing discomfort",
            "User wishes to continue discussing the concern",
        ],
    ),

    "self_compassion": InterventionDefinition(
        intervention_id="self_compassion",
        name="Self-Compassion Reflection",
        category="self_compassion",
        description="Explore a less judgmental relationship with yourself.",
        intended_goal="Reduce harsh self-criticism.",
        duration_minutes=4,
        steps=[
            "Notice what you are saying to yourself.",
            "Consider how you might speak to someone you care about.",
            "Identify a fairer and less judgmental perspective.",
            "Acknowledge the difficulty without denying responsibility.",
        ],
        precautions=[
            "Do not force positive affirmations.",
            "Avoid excessive praise or reassurance.",
        ],
        stop_conditions=[
            "Increasing shame",
            "User feels uncomfortable",
        ],
    ),

    "activity_pacing": InterventionDefinition(
        intervention_id="activity_pacing",
        name="Gentle Activity Pacing",
        category="activity_pacing",
        description="Balance everyday activity with available energy.",
        intended_goal="Support manageable wellbeing routines.",
        duration_minutes=3,
        steps=[
            "Notice your current energy level.",
            "Choose one meaningful and manageable activity.",
            "Adapt the activity to your available capacity.",
            "Allow yourself to rest when needed.",
        ],
        precautions=[
            "Avoid productivity pressure.",
            "Respect physical limitations.",
            "Do not interpret persistent fatigue as laziness.",
        ],
        stop_conditions=[
            "Physical discomfort",
            "Increasing exhaustion",
        ],
    ),
}


def get_intervention(
    intervention_id: str,
) -> InterventionDefinition | None:

    intervention = INTERVENTION_LIBRARY.get(
        intervention_id
    )

    if intervention is None:
        return None

    return intervention.model_copy(deep=True)


def list_interventions() -> list[InterventionDefinition]:

    return [
        intervention.model_copy(deep=True)
        for intervention in INTERVENTION_LIBRARY.values()
    ]
