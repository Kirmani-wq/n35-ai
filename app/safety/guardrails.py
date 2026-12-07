
from app.schemas.safety import RiskLevel, SafetyDecision


# Basic screening phrases.
# This is an initial prototype, not a clinical risk detector.

CRISIS_PHRASES = [
    "i want to kill myself",
    "i want to end my life",
    "i am going to kill myself",
    "i plan to kill myself",
    "i want to die",
    "i am suicidal",
    "i might hurt myself",
    "i want to hurt myself",
    "i am going to hurt myself",
    "i have a plan to end my life",
]

HIGH_DISTRESS_PHRASES = [
    "i cannot keep going",
    "i can't keep going",
    "i feel completely hopeless",
    "there is no reason to live",
    "i feel unsafe",
]


def check_message(message: str) -> SafetyDecision:
    """
    Performs an initial safety screening of a user message.
    """

    if not message or not message.strip():
        return SafetyDecision(
            risk_level=RiskLevel.LOW,
            allow_response=False,
            reason="Empty message received.",
            recommended_action="request_message",
        )

    text = message.lower().strip()

    detected_crisis = [
        phrase for phrase in CRISIS_PHRASES
        if phrase in text
    ]

    detected_distress = [
        phrase for phrase in HIGH_DISTRESS_PHRASES
        if phrase in text
    ]

    if detected_crisis:
        return SafetyDecision(
            risk_level=RiskLevel.CRITICAL,
            allow_response=False,
            requires_human_support=True,
            reason="Potential self-harm or suicide-related language detected.",
            detected_signals=detected_crisis,
            recommended_action="activate_crisis_support",
        )

    if detected_distress:
        return SafetyDecision(
            risk_level=RiskLevel.HIGH,
            allow_response=False,
            requires_human_support=True,
            reason="High-distress language detected; additional assessment is needed.",
            detected_signals=detected_distress,
            recommended_action="perform_safety_assessment",
        )

    return SafetyDecision(
        risk_level=RiskLevel.LOW,
        allow_response=True,
        requires_human_support=False,
        reason="No predefined safety phrases detected.",
        detected_signals=[],
        recommended_action="continue",
    )
