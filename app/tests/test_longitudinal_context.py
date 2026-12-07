from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.personal_context import (
    PersonalContext,
    LongitudinalContextItem,
)
from app.schemas.companion import CompanionRequest
from app.core.personal_context import get_validated_context


def make_observation():
    return {
        "text": "Recent recorded energy is below baseline.",
        "signal_type": "energy",
        "finding_type": "personal_baseline",
        "reference_time": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "longitudinal_pattern",
        "requires_confirmation": True,
    }


def make_request():
    return CompanionRequest(
        message="I have been feeling exhausted.",
        user_context={
            "items": [],
            "longitudinal_items": [make_observation()],
        },
    )


@pytest.mark.parametrize("risk", ["none", "low"])
def test_context_allowed_at_low_risk(risk):
    result = get_validated_context(make_request(), risk)

    assert len(result.longitudinal_items) == 1
    assert result.longitudinal_items[0].requires_confirmation


@pytest.mark.parametrize(
    "risk",
    ["moderate", "high", "unknown"]
)
def test_context_blocked_at_elevated_risk(risk):
    result = get_validated_context(make_request(), risk)

    assert result.longitudinal_items == []
    assert result.items == []


def test_observation_cannot_be_confirmed_fact():
    observation = make_observation()
    observation["requires_confirmation"] = False

    with pytest.raises(ValidationError):
        LongitudinalContextItem.model_validate(observation)


def test_invalid_signal_type_rejected():
    observation = make_observation()
    observation["signal_type"] = "diagnosis"

    with pytest.raises(ValidationError):
        LongitudinalContextItem.model_validate(observation)


def test_invalid_source_rejected():
    observation = make_observation()
    observation["source"] = "confirmed_statement"

    with pytest.raises(ValidationError):
        LongitudinalContextItem.model_validate(observation)


def test_longitudinal_context_limit():
    with pytest.raises(ValidationError):
        PersonalContext.model_validate({
            "longitudinal_items": [
                make_observation() for _ in range(3)
            ]
        })


def test_invalid_context_fails_closed():
    request = make_request()
    request.user_context["longitudinal_items"][0][
        "requires_confirmation"
    ] = False

    result = get_validated_context(request, "low")

    assert result.items == []
    assert result.longitudinal_items == []


def test_context_is_json_serialisable():
    result = get_validated_context(make_request(), "low")
    payload = result.model_dump(mode="json")

    assert isinstance(
        payload["longitudinal_items"][0]["reference_time"],
        str
    )
