import os
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from app.core.auth import require_internal_auth
from app.schemas.daily_intelligence import (
    DailyIntelligenceRequest,
    DailyIntelligenceResult,
)
from app.schemas.task_breakdown import (
    TaskBreakdownRequest,
    TaskBreakdownResult,
)
from app.intelligence.daily_intelligence import (
    DailyIntelligenceEngine,
)
from app.agents.task_breakdown import TaskBreakdownAgent


router = APIRouter(
    dependencies=[Depends(require_internal_auth)]
)


class IntelligencePermissions(BaseModel):

    model_config = ConfigDict(extra="forbid")

    user_id: UUID

    ai_processing_allowed: StrictBool = False
    memory_allowed: StrictBool = False
    insights_allowed: StrictBool = False
    learning_paused: StrictBool = True


class DailyAPIRequest(IntelligencePermissions):

    daily: DailyIntelligenceRequest


class TaskAPIRequest(IntelligencePermissions):

    task: TaskBreakdownRequest


def verify_access(request: IntelligencePermissions):

    if os.getenv("N35_DAILY_INTELLIGENCE_ENABLED") != "true":
        raise HTTPException(
            status_code=403,
            detail="Daily intelligence is disabled.",
        )

    if str(request.user_id) != os.getenv(
        "N35_LEARNING_TEST_USER_ID"
    ):
        raise HTTPException(
            status_code=403,
            detail="Account not authorised.",
        )

    if not request.ai_processing_allowed:
        raise HTTPException(
            status_code=403,
            detail="AI processing permission required.",
        )


@router.post(
    "/api/daily-intelligence/generate",
    response_model=DailyIntelligenceResult,
)
def generate_daily_intelligence(request: DailyAPIRequest):

    verify_access(request)

    if request.daily.habit_feedback and (
        os.getenv("N35_HABIT_LEARNING_ENABLED") != "true"
    ):
        raise HTTPException(
            status_code=403,
            detail="Habit learning is disabled.",
        )

    if (
        request.daily.lifestyle_observations
        or request.daily.habit_feedback
    ) and not (
        request.memory_allowed
        and request.insights_allowed
        and not request.learning_paused
    ):
        raise HTTPException(
            status_code=403,
            detail="Historical learning permission required.",
        )

    try:
        return DailyIntelligenceEngine().generate(
            request.daily
        )
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Daily intelligence unavailable.",
        )


@router.post(
    "/api/tasks/breakdown",
    response_model=TaskBreakdownResult,
)
def generate_task_breakdown(request: TaskAPIRequest):

    if os.getenv("N35_TASK_BREAKDOWN_ENABLED") != "true":
        raise HTTPException(
            status_code=403,
            detail="Task breakdown is disabled.",
        )

    verify_access(request)

    return TaskBreakdownAgent().generate(
        request.task
    )
