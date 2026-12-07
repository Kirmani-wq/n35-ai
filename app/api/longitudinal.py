import os
import secrets
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from app.schemas.longitudinal import LongitudinalRequest

from app.schemas.longitudinal_interpretation import (
    LongitudinalInterpretation,
)

from app.agents.longitudinal import (
    LongitudinalInterpretationAgent,
)


router = APIRouter()

agent = LongitudinalInterpretationAgent()


class LongitudinalAPIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UUID

    analysis: LongitudinalRequest

    ai_processing_allowed: StrictBool = False
    memory_allowed: StrictBool = False
    insights_allowed: StrictBool = False
    learning_paused: StrictBool = True


@router.post(
    "/api/longitudinal/analyse",
    response_model=LongitudinalInterpretation,
)
def analyse_longitudinal(
    request: LongitudinalAPIRequest,
    internal_secret: str | None = Header(
        default=None,
        alias="X-Internal-API-Secret",
    ),
):

    expected_secret = os.getenv(
        "N35_INTERNAL_API_SECRET"
    )

    if (
        not expected_secret
        or not internal_secret
        or not secrets.compare_digest(
            expected_secret.encode(),
            internal_secret.encode(),
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorised internal request",
        )

    if os.getenv(
        "N35_LONGITUDINAL_ANALYSIS_ENABLED"
    ) != "true":

        raise HTTPException(
            status_code=403,
            detail="Longitudinal analysis disabled",
        )

    if (
        not request.ai_processing_allowed
        or not request.memory_allowed
        or not request.insights_allowed
        or request.learning_paused
    ):
        raise HTTPException(
            status_code=403,
            detail="Analysis permissions unavailable",
        )

    configured_user = os.getenv(
        "N35_LEARNING_TEST_USER_ID"
    )

    try:
        allowed_user = UUID(configured_user or "")
    except ValueError:
        raise HTTPException(
            status_code=403,
            detail="Test account unavailable",
        )

    if request.user_id != allowed_user:
        raise HTTPException(
            status_code=403,
            detail="Account not authorised for testing",
        )

    return agent.analyse(request.analysis)

