from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

URL = "/api/companion"
HEADERS = {
    "X-Internal-API-Secret": "synthetic-test-secret"
}


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(
        "N35_INTERNAL_API_SECRET",
        "synthetic-test-secret",
    )


@pytest.mark.parametrize("consent", [{}, {
    "ai_processing_allowed": False
}])
def test_ai_consent_required(consent):
    with patch(
        "app.main.orchestrator.process_message"
    ) as process:

        response = client.post(
            URL,
            json={
                "message": "I feel overwhelmed.",
                **consent,
            },
            headers=HEADERS,
        )

        assert response.status_code == 403
        process.assert_not_called()


def test_explicit_ai_consent():
    with patch(
        "app.main.orchestrator.process_message",
        return_value={"status": "success"},
    ) as process:

        response = client.post(
            URL,
            json={
                "message": "I feel overwhelmed.",
                "ai_processing_allowed": True,
            },
            headers=HEADERS,
        )

        assert response.status_code == 200
        process.assert_called_once()


@pytest.mark.parametrize(
    "memory_allowed, learning_paused",
    [(False, False), (True, True)],
)
def test_personal_context_restricted(
    memory_allowed, learning_paused
):
    with patch(
        "app.main.orchestrator.process_message",
        return_value={"status": "success"},
    ) as process:

        response = client.post(
            URL,
            headers=HEADERS,
            json={
                "message": "I feel overwhelmed.",
                "ai_processing_allowed": True,
                "memory_allowed": memory_allowed,
                "learning_paused": learning_paused,
                "personal_context": {
                    "items": [{
                        "text": "Synthetic test memory",
                        "source": "approved_memory",
                    }]
                },
            },
        )

        assert response.status_code == 200

        request = process.call_args.args[0]
        assert request.user_context["items"] == []