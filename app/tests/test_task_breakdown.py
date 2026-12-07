import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.agents.task_breakdown import TaskBreakdownAgent
from app.schemas.task_breakdown import TaskBreakdownRequest
from app.schemas.capacity import CapacityInput
from app.intelligence.task_capacity import TaskCapacityPolicy
from app.safety.task_safety import TaskSafetyPolicy


agent = TaskBreakdownAgent()


def request(energy=2, minutes=5, **kwargs):
    return TaskBreakdownRequest(
        task="Prepare a presentation",
        capacity=CapacityInput(
            energy_level=energy,
            available_minutes=minutes,
            **kwargs,
        ),
        difficulty="getting_started",
    )


def valid_plan():
    return {
        "task": "Prepare a presentation",
        "status": "ready",
        "steps": [
            {
                "step_number": 1,
                "description": "Open the presentation file.",
                "estimated_minutes": 1,
            },
            {
                "step_number": 2,
                "description": "Write three main ideas.",
                "estimated_minutes": 4,
            },
        ],
        "total_minutes": 5,
        "requires_confirmation": True,
    }


def model_response(payload):
    return SimpleNamespace(text=json.dumps(payload))


def generate(plan, safety=("allow", "allow")):
    with patch(
        "app.agents.task_breakdown.TaskSafetyPolicy.assess",
        side_effect=safety,
    ):
        with patch(
            "app.agents.task_breakdown.model_gateway.generate",
            return_value=model_response(plan),
        ):
            return agent.generate(request())


def test_valid_plan():
    result = generate(valid_plan())

    assert result.status == "ready"
    assert len(result.steps) == 2
    assert result.total_minutes == 5


def test_confirmation_required():
    assert generate(valid_plan()).requires_confirmation


def test_rest_preference():
    with patch(
        "app.agents.task_breakdown.model_gateway.generate"
    ) as model:
        result = agent.generate(
            request(prefers_rest=True)
        )

        assert result.status == "rest"
        assert result.steps == []
        model.assert_not_called()


def test_unknown_capacity():
    result = agent.generate(request(energy=None))

    assert result.status == "clarify"
    assert result.steps == []


def test_no_available_time():
    result = agent.generate(request(minutes=0))

    assert result.status == "rest"


def test_excessive_duration_rejected():
    plan = valid_plan()
    plan["steps"][1]["estimated_minutes"] = 10

    result = generate(plan)

    assert result.status == "unavailable"
    assert result.steps == []


def test_excessive_steps_rejected():
    plan = valid_plan()

    plan["steps"].append({
        "step_number": 3,
        "description": "Review the outline.",
        "estimated_minutes": 1,
    })

    assert generate(plan).status == "unavailable"


def test_empty_plan_rejected():
    plan = valid_plan()
    plan["steps"] = []

    assert generate(plan).status == "unavailable"


def test_duplicate_steps_rejected():
    plan = valid_plan()

    plan["steps"][1]["description"] = (
        plan["steps"][0]["description"]
    )

    assert generate(plan).status == "unavailable"


def test_total_duration_recalculated():
    plan = valid_plan()
    plan["total_minutes"] = 100

    assert generate(plan).total_minutes == 5


def test_original_task_preserved():
    plan = valid_plan()
    plan["task"] = "Different task"

    assert generate(plan).task == "Prepare a presentation"


def test_input_safety_block():
    with patch(
        "app.agents.task_breakdown.TaskSafetyPolicy.assess",
        return_value="block",
    ):
        with patch(
            "app.agents.task_breakdown.model_gateway.generate"
        ) as model:

            result = agent.generate(request())

            assert result.status == "unavailable"
            assert result.steps == []
            model.assert_not_called()


def test_ambiguous_safety():
    result = generate(
        valid_plan(),
        safety=("clarify",),
    )

    assert result.status == "clarify"
    assert result.steps == []


def test_output_safety_block():
    result = generate(
        valid_plan(),
        safety=("allow", "block"),
    )

    assert result.status == "unavailable"
    assert result.steps == []


def test_human_support_status():
    result = generate(
        valid_plan(),
        safety=("human_support",),
    )

    assert result.status == "human_support"
    assert result.steps == []


def test_model_failure():
    with patch(
        "app.agents.task_breakdown.TaskSafetyPolicy.assess",
        return_value="allow",
    ):
        with patch(
            "app.agents.task_breakdown.model_gateway.generate",
            side_effect=RuntimeError("Unavailable"),
        ):
            result = agent.generate(request())

    assert result.status == "unavailable"


def test_safety_model_failure():
    with patch(
        "app.safety.task_safety.model_gateway.generate",
        side_effect=RuntimeError("Unavailable"),
    ):
        result = TaskSafetyPolicy().assess(
            "Prepare a presentation"
        )

    assert result == "block"


def test_safety_invalid_response():
    with patch(
        "app.safety.task_safety.model_gateway.generate",
        return_value=model_response({
            "decision": "invalid"
        }),
    ):
        result = TaskSafetyPolicy().assess(
            "Prepare a presentation"
        )

    assert result == "block"


@pytest.mark.parametrize(
    "energy,max_steps,max_minutes",
    [
        (2, 2, 5),
        (3, 4, 20),
        (4, 6, 45),
        (5, 6, 45),
    ],
)
def test_capacity_limits(energy, max_steps, max_minutes):
    result = TaskCapacityPolicy().limits(
        CapacityInput(energy_level=energy)
    )

    assert result["max_steps"] == max_steps
    assert result["max_minutes"] == max_minutes
