import pytest

from app.core.personal_context import get_validated_context
from app.schemas.companion import CompanionRequest


def make_item(**changes):
    item = {
        "text": "Quiet environments help me concentrate.",
        "dimension": "context-triggers",
        "source": "confirmed_statement",
    }

    item.update(changes)
    return item


def make_request(items):
    return CompanionRequest(
        message="I am struggling to concentrate.",
        user_context={"items": items},
    )


@pytest.mark.parametrize("risk", ["none", "low"])
def test_valid_context_allowed(risk):
    context = get_validated_context(
        make_request([make_item()]),
        risk,
    )

    assert len(context.items) == 1


@pytest.mark.parametrize(
    "risk",
    ["moderate", "high", "critical", "unknown"],
)
def test_elevated_risk_blocks_context(risk):
    context = get_validated_context(
        make_request([make_item()]),
        risk,
    )

    assert context.items == []


def test_unconfirmed_hypothesis_rejected():
    context = get_validated_context(
        make_request([
            make_item(source="ai_hypothesis")
        ]),
        "low",
    )

    assert context.items == []


def test_invalid_dimension_rejected():
    context = get_validated_context(
        make_request([
            make_item(dimension="diagnosis")
        ]),
        "low",
    )

    assert context.items == []


def test_excessive_context_length_rejected():
    context = get_validated_context(
        make_request([
            make_item(text="a" * 501)
        ]),
        "low",
    )

    assert context.items == []


def test_excessive_item_count_rejected():
    context = get_validated_context(
        make_request([
            make_item() for _ in range(7)
        ]),
        "low",
    )

    assert context.items == []


def test_empty_context_supported():
    context = get_validated_context(
        CompanionRequest(message="Hello."),
        "low",
    )

    assert context.items == []


def test_unexpected_fields_rejected():
    context = get_validated_context(
        make_request([
            make_item(user_id="untrusted-id")
        ]),
        "low",
    )

    assert context.items == []


def test_blank_memory_rejected():
    context = get_validated_context(
        make_request([
            make_item(text="   ")
        ]),
        "low",
    )

    assert context.items == []


def test_malformed_context_rejected():
    context = get_validated_context(
        make_request("invalid context"),
        "low",
    )

    assert context.items == []
