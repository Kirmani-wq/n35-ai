import pytest

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

USER_ID = "08e61e9e-e1b2-48b3-86ff-ff6313e65af9"

SECRET = "synthetic-test-secret"

URL = "/api/response-learning/analyse"

HEADERS = {"X-Internal-API-Secret": SECRET}


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(
        "N35_INTERNAL_API_SECRET", SECRET
    )
    monkeypatch.setenv(
        "N35_RESPONSE_LEARNING_ENABLED", "true"
    )
    monkeypatch.setenv(
        "N35_LEARNING_TEST_USER_ID", USER_ID
    )


def payload():
    return {
        "user_id": USER_ID,
        "feedback": [],
        "reference_time": "2026-12-06T12:00:00Z",
        "context": "anxiety",
        "ai_processing_allowed": True,
        "memory_allowed": True,
        "insights_allowed": True,
        "learning_paused": False,
    }


def test_missing_secret():
    response = client.post(URL, json=payload())
    assert response.status_code == 403


def test_invalid_secret():
    response = client.post(
        URL,
        json=payload(),
        headers={"X-Internal-API-Secret": "wrong"},
    )
    assert response.status_code == 403


def test_disabled_feature(monkeypatch):
    monkeypatch.setenv(
        "N35_RESPONSE_LEARNING_ENABLED", "false"
    )

    response = client.post(
        URL, json=payload(), headers=HEADERS
    )

    assert response.status_code == 403


def test_unauthorised_account():
    data = payload()
    data["user_id"] = "11111111-1111-4111-8111-111111111111"

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 403


@pytest.mark.parametrize("permission", [
    "ai_processing_allowed",
    "memory_allowed",
    "insights_allowed",
])
def test_missing_permission(permission):
    data = payload()
    data[permission] = False

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 403


def test_learning_paused():
    data = payload()
    data["learning_paused"] = True

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 403


def test_empty_feedback():
    response = client.post(
        URL, json=payload(), headers=HEADERS
    )

    assert response.status_code == 200

    assert response.json() == {
        "status": "insufficient_data",
        "profiles": [],
    }


def test_helpful_intervention():
    data = payload()

    data["feedback"] = [
        {
            "feedback_id": f"test-{i}",
            "intervention_id": "sensory_grounding",
            "helpfulness": "helpful",
            "recorded_at": "2026-12-05T12:00:00Z",
            "context": "anxiety",
        }
        for i in range(3)
    ]

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"

    assert result["profiles"][0]["recommendation"] == (
        "consider_when_appropriate"
    )


def test_discomfort_blocks_recommendation():
    data = payload()

    data["feedback"] = [{
        "feedback_id": "discomfort-1",
        "intervention_id": "gentle_breathing",
        "helpfulness": "increased_discomfort",
        "recorded_at": "2026-12-05T12:00:00Z",
        "context": "overwhelm",
    }]

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 200

    assert response.json()["profiles"][0][
        "recommendation"
    ] == "avoid_recommending"


def test_invalid_feedback():
    data = payload()

    data["feedback"] = [{
        "feedback_id": "invalid-1",
        "intervention_id": "sensory_grounding",
        "helpfulness": "invalid_outcome",
        "recorded_at": "2026-12-05T12:00:00Z",
    }]

    response = client.post(
        URL, json=data, headers=HEADERS
    )

    assert response.status_code == 422
