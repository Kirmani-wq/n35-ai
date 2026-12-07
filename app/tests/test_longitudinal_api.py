import pytest

from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.longitudinal_interpretation import (
    LongitudinalInterpretation,
)


client = TestClient(app)

ENDPOINT = "/api/longitudinal/analyse"

SECRET = "synthetic-test-secret"
USER_ID = "11111111-1111-4111-8111-111111111111"

HEADERS = {
    "X-Internal-API-Secret": SECRET,
}

AGENT = "app.api.longitudinal.agent.analyse"


def make_payload():
    return {
        "user_id": USER_ID,
        "analysis": {
            "signals": [],
            "window_days": 30,
            "reference_time": "2026-12-06T18:00:00Z",
            "timezone": "UTC",
        },
        "ai_processing_allowed": True,
        "memory_allowed": True,
        "insights_allowed": True,
        "learning_paused": False,
    }


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(
        "N35_LEARNING_TEST_USER_ID", USER_ID
    )

    monkeypatch.setenv(
        "N35_INTERNAL_API_SECRET", SECRET
    )

    monkeypatch.setenv(
        "N35_LONGITUDINAL_ANALYSIS_ENABLED", "true"
    )


def test_endpoint_registered():
    assert ENDPOINT in app.openapi()["paths"]


def test_authorised_request():
    with patch(
        AGENT,
        return_value=LongitudinalInterpretation(
            status="insufficient_data"
        ),
    ) as agent:

        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_data"
    agent.assert_called_once()


def test_missing_secret():
    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
        )

    assert response.status_code == 401
    agent.assert_not_called()


def test_incorrect_secret():
    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers={
                "X-Internal-API-Secret": "incorrect"
            },
        )

    assert response.status_code == 401
    agent.assert_not_called()


def test_missing_server_secret(monkeypatch):
    monkeypatch.delenv(
        "N35_INTERNAL_API_SECRET",
        raising=False,
    )

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 401
    agent.assert_not_called()


def test_feature_disabled(monkeypatch):
    monkeypatch.setenv(
        "N35_LONGITUDINAL_ANALYSIS_ENABLED",
        "false",
    )

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


@pytest.mark.parametrize(
    "permission",
    [
        "ai_processing_allowed",
        "memory_allowed",
        "insights_allowed",
    ],
)
def test_missing_consent(permission):
    payload = make_payload()
    payload[permission] = False

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


def test_learning_paused():
    payload = make_payload()
    payload["learning_paused"] = True

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


def test_default_deny_permissions():
    payload = {
        "user_id": USER_ID,
        "analysis": make_payload()["analysis"],
    }

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


def test_invalid_permission_type():
    payload = make_payload()
    payload["memory_allowed"] = "true"

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_invalid_window():
    payload = make_payload()
    payload["analysis"]["window_days"] = 365

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_invalid_measurement():
    payload = make_payload()

    payload["analysis"]["signals"] = [{
        "signal_id": "synthetic-1",
        "signal_type": "mood",
        "recorded_at": "2026-12-05T18:00:00Z",
        "value": 50,
        "source": "user_check_in",
    }]

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_unexpected_fields_rejected():
    payload = make_payload()
    payload["bypass_security"] = True

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_analysis_unavailable():
    with patch(
        AGENT,
        return_value=LongitudinalInterpretation(
            status="unavailable"
        ),
    ):
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["insights"] == []


def test_unauthorised_account():
    payload = make_payload()
    payload["user_id"] = "22222222-2222-4222-8222-222222222222"

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


def test_missing_account_identity():
    payload = make_payload()
    del payload["user_id"]

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_invalid_account_uuid():
    payload = make_payload()
    payload["user_id"] = "invalid-uuid"

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=payload,
            headers=HEADERS,
        )

    assert response.status_code == 422
    agent.assert_not_called()


def test_missing_configured_account(monkeypatch):
    monkeypatch.delenv(
        "N35_LEARNING_TEST_USER_ID",
        raising=False,
    )

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()


def test_invalid_configured_account(monkeypatch):
    monkeypatch.setenv(
        "N35_LEARNING_TEST_USER_ID",
        "invalid-uuid",
    )

    with patch(AGENT) as agent:
        response = client.post(
            ENDPOINT,
            json=make_payload(),
            headers=HEADERS,
        )

    assert response.status_code == 403
    agent.assert_not_called()
