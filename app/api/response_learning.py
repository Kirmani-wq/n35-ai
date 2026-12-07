import os
import secrets

from uuid import UUID
from typing import Literal

from fastapi import APIRouter, Header, HTTPException

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    AwareDatetime,
)

from app.schemas.response_learning import (
    InterventionFeedback,
    InterventionResponseProfile,
)

from app.intelligence.response_learning import (
    ResponseLearningEngine,
)


router = APIRouter()

engine = ResponseLearningEngine()


class ResponseLearningRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    user_id: UUID

    feedback: list[InterventionFeedback] = Field(
        max_length=1000
    )

    reference_time: AwareDatetime

    context: Literal[
        "overwhelm",
        "anxiety",
        "rumination",
        "reassurance_seeking",
        "self_criticism",
        "low_energy",
        "other",
        "unknown",
    ] = "unknown"

    ai_processing_allowed: StrictBool = False
    memory_allowed: StrictBool = False
    insights_allowed: StrictBool = False
    learning_paused: StrictBool = True


class ResponseLearningResult(BaseModel):

    status: Literal[
        "completed",
        "insufficient_data",
        "unavailable",
    ]

    profiles: list[InterventionResponseProfile] = Field(
        default_factory=list
    )


@router.post(
    "/api/response-learning/analyse",
    response_model=ResponseLearningResult,
)
def analyse_response_learning(
    request: ResponseLearningRequest,
    x_internal_api_secret: str | None = Header(
        default=None
    ),
):

    expected_secret = os.getenv(
        "N35_INTERNAL_API_SECRET", ""
    )

    if (
        not expected_secret
        or not x_internal_api_secret
        or not secrets.compare_digest(
            expected_secret.encode("utf-8"),
            x_internal_api_secret.encode("utf-8"),
        )
    ):
        raise HTTPException(
            status_code=403,
            detail="Access denied.",
        )

    if os.getenv(
        "N35_RESPONSE_LEARNING_ENABLED"
    ) != "true":
        raise HTTPException(
            status_code=403,
            detail="Response learning disabled.",
        )

    if os.getenv(
        "N35_LEARNING_TEST_USER_ID"
    ) != str(request.user_id):
        raise HTTPException(
            status_code=403,
            detail="Account not authorised.",
        )

    if not (
        request.ai_processing_allowed
        and request.memory_allowed
        and request.insights_allowed
        and not request.learning_paused
    ):
        raise HTTPException(
            status_code=403,
            detail="Learning permission denied.",
        )

    try:

        if request.context == "unknown":
            profiles = engine.analyse(
                request.feedback,
                request.reference_time,
            )
        else:
            profiles = engine.analyse_context(
                request.feedback,
                request.reference_time,
                request.context,
            )

        return ResponseLearningResult(
            status=(
                "completed"
                if profiles
                else "insufficient_data"
            ),
            profiles=profiles,
        )

    except Exception:
        return ResponseLearningResult(
            status="unavailable",
            profiles=[],
        )
