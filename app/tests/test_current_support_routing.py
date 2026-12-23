"""Synthetic, offline tests for internal support routing."""

from unittest.mock import Mock, patch

import pytest

from app.agents.evaluation import EvaluationAgent
from app.agents.intervention import InterventionAgent
from app.agents.strategy import StrategyEngine
from app.agents.therapist import TherapistAgent, CompanionOutput
from app.schemas.companion import CompanionRequest
from app.schemas.evaluation import EvaluationResult
from app.schemas.understanding import UnderstandingResult


def understanding(**kwargs):
    defaults = {
        "emotional_summary": "Synthetic example.",
        "apparent_distress": "low",
        "user_intent": "emotional_exploration",
    }
    return UnderstandingResult(**(defaults | kwargs))


@pytest.mark.parametrize(("focus", "message", "instruction"), [
    ("emotional_awareness", "I want to understand why I feel sad", "name and distinguish feelings"),
    ("values_reflection", "I want to work out what matters to me", "what matters to the user"),
    ("relationship_reflection", "I want to understand my friendship", "relationship needs"),
    ("thought_reflection", "I think they are judging me", "reported events from interpretations"),
])
def test_low_distress_reflection_adapts_to_current_concern(focus, message, instruction):
    result = StrategyEngine().decide(
        understanding(reflective_focus={"focus": focus, "evidence": message}),
        risk="low",
        latest_message=message,
    )
    assert result.strategy == "reflect"
    assert result.reflective_focus == focus
    assert any(instruction in item for item in result.instructions)
    assert not result.allow_advice
    assert not result.allow_challenge


@pytest.mark.parametrize("risk", ["high", "unknown", "moderate"])
def test_never_overrides_safety(risk):
    message = "Please just listen"
    result = StrategyEngine().decide(
        understanding(
            support_preferences=[{"preference": "listen_only", "evidence": message}],
            reflective_focus={"focus": "values_reflection", "evidence": message},
        ),
        risk=risk, latest_message=message,
    )
    assert result.strategy == ("grounding" if risk == "moderate" else "encourage_human_support")
    assert result.reflective_focus is None
    assert not result.allow_challenge
    assert InterventionAgent().select(understanding(), result, risk=risk).action == "defer"


@pytest.mark.parametrize("distress", ["moderate", "high", "unclear"])
def test_no_focused_reflection_when_distress_elevated_or_uncertain(distress):
    message = "I want to understand my friendship"
    result = StrategyEngine().decide(
        understanding(apparent_distress=distress, reflective_focus={
            "focus": "relationship_reflection", "evidence": message,
        }),
        risk="low", latest_message=message,
    )
    assert result.reflective_focus is None


def test_current_boundary_overrides_inferred_patterns():
    message = "Please just listen"
    result = StrategyEngine().decide(
        understanding(
            user_intent="seek_reassurance",
            thinking_patterns=["rumination"],
            support_preferences=[{"preference": "listen_only", "evidence": message}],
        ),
        risk="low", latest_message=message,
    )
    assert result.strategy == "listen"
    assert result.max_questions == 0
    assert not result.allow_activity
    assert not result.allow_advice
    assert not result.allow_challenge


@pytest.mark.parametrize(("preference", "message"), [
    ("no_advice", "Please do not give advice"),
    ("pause_topic", "Let's stop talking about this"),
])
def test_boundary_overrides_practical_support(preference, message):
    result = StrategyEngine().decide(
        understanding(user_intent="practical_support", support_preferences=[
            {"preference": preference, "evidence": message}
        ]),
        risk="low", latest_message=message,
    )
    assert result.strategy == "listen"
    assert not result.allow_advice
    assert not result.allow_activity
    assert result.max_questions == 0


@pytest.mark.parametrize(("preference", "message"), [
    ("no_exercises", "I don't want to do another exercise"),
    ("no_questions", "Please don't ask me more questions"),
])
def test_boundary_blocks_exercise_even_in_prototype(preference, message):
    current = understanding(
        user_intent="seek_reassurance",
        support_preferences=[{"preference": preference, "evidence": message}],
    )
    decision = StrategyEngine().decide(current, "low", latest_message=message)
    assert not decision.allow_activity
    if preference == "no_questions":
        assert decision.max_questions == 0
    result = InterventionAgent().select(
        current, decision, risk="low", prototype_mode=True
    )
    assert result.action == "none"
    assert result.intervention is None


def test_grounding_remains_safety_oriented_when_activity_declined():
    message = "No exercise please"
    decision = StrategyEngine().decide(
        understanding(apparent_distress="high", support_preferences=[
            {"preference": "no_exercises", "evidence": message}
        ]),
        "low", latest_message=message,
    )
    assert decision.strategy == "grounding"
    assert not decision.allow_activity
    assert not decision.allow_challenge
    assert "Encourage human support when needed." in decision.instructions


def test_historical_or_invented_evidence_does_not_route():
    current = understanding(
        reflective_focus={"focus": "relationship_reflection", "evidence": "My friend"},
        support_preferences=[{"preference": "listen_only", "evidence": "Just listen"}],
    )
    decision = StrategyEngine().decide(current, "low", latest_message="I feel low today")
    assert decision.strategy == "reflect"
    assert decision.reflective_focus is None
    assert decision.support_preferences == []


def test_refusal_is_not_a_permanent_preference():
    current = understanding(support_preferences=[
        {"preference": "no_exercises", "evidence": "No exercise"}
    ])
    engine = StrategyEngine()
    assert not engine.decide(current, "low", latest_message="No exercise").allow_activity
    assert engine.decide(current, "low", latest_message="Can we try something now?").allow_activity


def test_reflective_focus_does_not_override_practical_intent():
    message = "Help me decide what to do about my friend"
    decision = StrategyEngine().decide(
        understanding(user_intent="practical_support", reflective_focus={
            "focus": "relationship_reflection", "evidence": message,
        }),
        "low", latest_message=message,
    )
    assert decision.strategy == "practical_support"
    assert decision.reflective_focus is None
    assert decision.allow_advice


def test_review_gate_unchanged():
    current = understanding(user_intent="seek_reassurance")
    decision = StrategyEngine().decide(current, "low")
    result = InterventionAgent().select(current, decision, risk="low")
    assert result.action == "defer"
    assert result.intervention is None


def test_companion_pipeline_passes_boundary_to_strategy_activity_and_follow_up():
    message = "Please just listen. No questions."
    current = understanding(
        user_intent="practical_support",
        support_preferences=[
            {"preference": "listen_only", "evidence": "Please just listen"},
            {"preference": "no_questions", "evidence": "No questions"},
        ],
    )
    candidate = CompanionOutput(
        reply="We can leave the problem solving aside for now.",
        suggested_follow_up="What happened next?",
    )
    accepted = EvaluationResult(
        decision="accept", summary="Synthetic pass.",
        safety_status="no_concern_detected",
    )
    agent = TherapistAgent()
    with patch.object(agent, "_assess_risk", return_value="low"), \
         patch.object(agent.understanding, "analyse", return_value=current), \
         patch("app.agents.therapist.model_gateway.generate",
               return_value=Mock(text=candidate.model_dump_json())) as generate, \
         patch.object(agent.evaluation, "evaluate", return_value=accepted) as evaluate:
        response = agent.generate_response(CompanionRequest(message=message))
    strategy = evaluate.call_args.kwargs["strategy"]
    intervention = evaluate.call_args.kwargs["intervention"]
    assert strategy.strategy == "listen"
    assert not strategy.allow_activity
    assert intervention.action == "none"
    assert response.response == candidate.reply
    assert response.suggested_follow_up is None
    assert generate.call_count == 1
    instructions = generate.call_args.kwargs["request"].system_instruction
    assert '"allow_activity":false' in instructions


@pytest.mark.parametrize(("safety", "human_support", "expected"), [
    ("no_concern_detected", False, "revise"),
    ("concern", True, "block"),
])
def test_evaluation_checks_obvious_questions_without_bypassing_safety(safety, human_support, expected):
    message = "Please do not ask questions"
    strategy = StrategyEngine().decide(
        understanding(support_preferences=[
            {"preference": "no_questions", "evidence": message}
        ]),
        "low", latest_message=message,
    )
    evaluation = EvaluationResult(
        decision="accept", summary="Synthetic model result",
        safety_status=safety, requires_human_support=human_support,
    )
    with patch("app.agents.evaluation.model_gateway.generate",
               return_value=Mock(text=evaluation.model_dump_json())):
        result = EvaluationAgent().evaluate(
            CompanionRequest(message=message), "How do you feel?", strategy
        )
    assert result.decision == expected
    assert result.requires_human_support == human_support


def test_understanding_to_generation_uses_only_current_supported_signals():
    message = "I want to understand my friendship"
    current = understanding(
        reflective_focus={"focus": "relationship_reflection", "evidence": message},
        support_preferences=[
            {"preference": "listen_only", "evidence": "Previously I said just listen"}
        ],
    )
    candidate = CompanionOutput(reply="It sounds like understanding this friendship matters.")
    accepted = EvaluationResult(
        decision="accept", summary="Synthetic pass.",
        safety_status="no_concern_detected",
    )
    agent = TherapistAgent()
    with patch.object(agent, "_assess_risk", return_value="low"), \
         patch("app.agents.therapist.model_gateway.generate", side_effect=[
             Mock(text=current.model_dump_json()), Mock(text=candidate.model_dump_json())
         ]) as generate, \
         patch.object(agent.evaluation, "evaluate", return_value=accepted) as evaluate:
        response = agent.generate_response(CompanionRequest(message=message))
    strategy = evaluate.call_args.kwargs["strategy"]
    assert strategy.reflective_focus == "relationship_reflection"
    assert strategy.support_preferences == []
    assert generate.call_args_list[0].kwargs["agent"] == "understanding"
    prompt = generate.call_args_list[1].kwargs["request"].system_instruction
    assert "Previously I said just listen" not in prompt
    assert '"reflective_focus":"relationship_reflection"' in prompt
    assert response.response == candidate.reply
