
from unittest.mock import Mock, patch

import pytest

from app.agents.wellbeing import WellbeingObservationAgent
from app.schemas.companion import CompanionRequest
from app.schemas.wellbeing import (
    WellbeingAnalysisResult,
    WellbeingObservation,
    ObservationEvidence,
)


def make_observation(
    quote="Walking helps me relax.",
    text="Reports that walking helps with relaxation.",
    dimension="intervention-response",
    observation_type="user_reported",
    source_type="conversation",
    source_id=None,
):
    return WellbeingObservation(
        dimension_id=dimension,
        text=text,
        observation_type=observation_type,
        evidence=[
            ObservationEvidence(
                source_type=source_type,
                source_id=source_id,
                quote=quote,
            )
        ],
        relevance="potentially_long_term",
    )


def make_analysis(*observations):
    return WellbeingAnalysisResult(
        observations=list(observations),
        status="completed",
    )


@pytest.fixture
def agent():
    return WellbeingObservationAgent()


@pytest.mark.parametrize(
    "ai_allowed,memory_allowed,paused",
    [
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_consent_required(
    agent, ai_allowed, memory_allowed, paused
):
    with patch(
        "app.agents.wellbeing.model_gateway.generate"
    ) as generate:

        result = agent.analyse(
            CompanionRequest(message="Walking helps me relax."),
            ai_processing_allowed=ai_allowed,
            memory_allowed=memory_allowed,
            learning_paused=paused,
            risk="low",
        )

    assert result.status == "consent_denied"
    assert not result.observations
    generate.assert_not_called()


@pytest.mark.parametrize(
    "risk", ["moderate", "high", "unknown"]
)
def test_elevated_risk_prevents_learning(agent, risk):

    with patch(
        "app.agents.wellbeing.model_gateway.generate"
    ) as generate:

        result = agent.analyse(
            CompanionRequest(message="Synthetic test message."),
            ai_processing_allowed=True,
            memory_allowed=True,
            learning_paused=False,
            risk=risk,
        )

    assert result.status == "insufficient_evidence"
    assert not result.observations
    generate.assert_not_called()


def test_valid_evidence_accepted(agent):

    result = agent.verify_evidence(
        make_analysis(make_observation()),
        "Walking helps me relax.",
    )

    assert result.status == "completed"
    assert len(result.observations) == 1


def test_fabricated_evidence_rejected(agent):

    result = agent.verify_evidence(
        make_analysis(
            make_observation(
                quote="I exercise every morning."
            )
        ),
        "Walking helps me relax.",
    )

    assert result.status == "insufficient_evidence"
    assert not result.observations


def test_invalid_evidence_source_rejected(agent):

    result = agent.verify_evidence(
        make_analysis(
            make_observation(source_type="check_in")
        ),
        "Walking helps me relax.",
    )

    assert not result.observations


def test_duplicate_observations_removed(agent):

    observation = make_observation()

    result = agent.verify_evidence(
        make_analysis(observation, observation),
        "Walking helps me relax.",
    )

    assert len(result.observations) == 1


def test_user_confirmation_required(agent):

    result = agent.verify_evidence(
        make_analysis(make_observation()),
        "Walking helps me relax.",
    )

    assert result.observations[0].requires_user_confirmation


def test_untrusted_source_id_removed(agent):

    observation = make_observation(
        source_id="unverified-source-id"
    )

    result = agent.verify_evidence(
        make_analysis(observation),
        "Walking helps me relax.",
    )

    assert result.observations[0].evidence[0].source_id is None


def test_hypothesis_remains_hypothesis(agent):

    observation = make_observation(
        text="Walking may support emotional recovery.",
        observation_type="ai_hypothesis",
    )

    result = agent.verify_evidence(
        make_analysis(observation),
        "Walking helps me relax.",
    )

    assert (
        result.observations[0].observation_type
        == "ai_hypothesis"
    )

    assert result.observations[0].requires_user_confirmation


def test_structured_observation_extraction(agent):

    mock_result = Mock()
    mock_result.text = make_analysis(
        make_observation()
    ).model_dump_json()

    with patch(
        "app.agents.wellbeing.model_gateway.generate",
        return_value=mock_result,
    ) as generate:

        result = agent.analyse(
            CompanionRequest(message="Walking helps me relax."),
            ai_processing_allowed=True,
            memory_allowed=True,
            learning_paused=False,
            risk="low",
        )

    assert result.status == "completed"
    assert len(result.observations) == 1
    generate.assert_called_once()


def test_api_failure_handled(agent):

    with patch(
        "app.agents.wellbeing.model_gateway.generate",
        side_effect=RuntimeError("API unavailable"),
    ):

        result = agent.analyse(
            CompanionRequest(message="Walking helps me relax."),
            ai_processing_allowed=True,
            memory_allowed=True,
            learning_paused=False,
            risk="low",
        )

    assert result.status == "unavailable"
    assert not result.observations


def test_invalid_model_output_rejected(agent):

    mock_result = Mock()
    mock_result.text = "Invalid JSON"

    with patch(
        "app.agents.wellbeing.model_gateway.generate",
        return_value=mock_result,
    ):

        result = agent.analyse(
            CompanionRequest(message="Walking helps me relax."),
            ai_processing_allowed=True,
            memory_allowed=True,
            learning_paused=False,
            risk="low",
        )

    assert result.status == "unavailable"
    assert not result.observations
