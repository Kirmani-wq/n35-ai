import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

TEST_USER = "08e61e9e-e1b2-48b3-86ff-ff6313e65af9"
TEST_SECRET = "synthetic-test-secret"

HEADERS = {
    "X-Internal-API-Secret": TEST_SECRET
}

DAILY_URL = "/api/daily-intelligence/generate"
TASK_URL = "/api/tasks/breakdown"


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(
        "N35_INTERNAL_API_SECRET", TEST_SECRET
    )
    monkeypatch.setenv(
        "N35_DAILY_INTELLIGENCE_ENABLED", "true"
    )
    monkeypatch.setenv(
        "N35_LEARNING_TEST_USER_ID", TEST_USER
    )


def daily_payload():
    return {
        "user_id": TEST_USER,
        "ai_processing_allowed": True,
        "memory_allowed": False,
        "insights_allowed": False,
        "learning_paused": True,
        "daily": {
            "capacity": {
                "energy_level": 2,
                "available_minutes": 15,
            },
            "interests": ["reading"],
        },
    }


def task_payload():
    return {
        "user_id": TEST_USER,
        "ai_processing_allowed": True,
        "task": {
            "task": "Prepare a presentation",
            "capacity": {
                "energy_level": 1,
                "available_minutes": 5,
            },
        },
    }


def test_daily_intelligence_success():
    response = client.post(
        DAILY_URL,
        json=daily_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["capacity"]["capacity"] == "low"


def test_missing_authentication():
    response = client.post(
        DAILY_URL,
        json=daily_payload(),
    )

    assert response.status_code in (401, 403)


def test_invalid_secret():
    response = client.post(
        DAILY_URL,
        json=daily_payload(),
        headers={
            "X-Internal-API-Secret": "incorrect"
        },
    )

    assert response.status_code in (401, 403)


def test_disabled_feature(monkeypatch):
    monkeypatch.setenv(
        "N35_DAILY_INTELLIGENCE_ENABLED", "false"
    )

    response = client.post(
        DAILY_URL,
        json=daily_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 403


def test_unauthorised_account():
    payload = daily_payload()

    payload["user_id"] = (
        "11111111-1111-4111-8111-111111111111"
    )

    response = client.post(
        DAILY_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 403


def test_ai_consent_denied():
    payload = daily_payload()
    payload["ai_processing_allowed"] = False

    response = client.post(
        DAILY_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 403


def test_historical_processing_denied():
    payload = daily_payload()

    payload["daily"]["lifestyle_observations"] = [
        {
            "observation_id": "synthetic-1",
            "dimension": "energy",
            "value": 2,
            "recorded_at": "2026-12-01T12:00:00Z",
            "source": "self_reported",
        }
    ]

    response = client.post(
        DAILY_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 403


def test_invalid_capacity():
    payload = daily_payload()
    payload["daily"]["capacity"]["energy_level"] = 10

    response = client.post(
        DAILY_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_invalid_permission_type():
    payload = daily_payload()
    payload["ai_processing_allowed"] = "true"

    response = client.post(
        DAILY_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_task_rest_response(monkeypatch):
    monkeypatch.setenv("N35_TASK_BREAKDOWN_ENABLED", "true")
    response = client.post(
        TASK_URL,
        json=task_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "rest"
    assert response.json()["steps"] == []


def test_task_consent_denied():
    payload = task_payload()
    payload["ai_processing_allowed"] = False

    response = client.post(
        TASK_URL,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 403


def test_task_missing_authentication():
    response = client.post(
        TASK_URL,
        json=task_payload(),
    )

    assert response.status_code in (401, 403)


def test_task_breakdown_feature_disabled(monkeypatch):
    monkeypatch.setenv("N35_TASK_BREAKDOWN_ENABLED", "false")

    response = client.post(
        TASK_URL,
        json=task_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Task breakdown is disabled."
