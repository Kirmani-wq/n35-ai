from uuid import UUID
from datetime import datetime, timezone
from fastapi import HTTPException
from pydantic import StrictBool, AwareDatetime
from app.schemas.response_learning import InterventionFeedback

from app.schemas.personal_context import PersonalContext
import os

from fastapi import FastAPI, Depends
from app.core.auth import require_internal_auth
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.agents.wellbeing import WellbeingObservationAgent
from app.schemas.wellbeing import WellbeingAnalysisResult
from app.orchestrator.engine import Orchestrator
from app.api.response_learning import (
    router as response_learning_router,
)
from app.schemas.companion import (
    CompanionRequest,
    ConversationTurn,
)

import logging
logging.getLogger("app.llm.gateway").setLevel(logging.INFO)
app = FastAPI(
    title="N3:5 AI",
    description="Personal Wellbeing Intelligence API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:8082",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(response_learning_router)

orchestrator = Orchestrator()
wellbeing_agent = WellbeingObservationAgent()


class CompanionAPIRequest(BaseModel):

    user_id: UUID | None = None

    intervention_feedback: list[InterventionFeedback] = Field(
        default_factory=list,
        max_length=1000,
    )

    feedback_reference_time: AwareDatetime | None = None

    ai_processing_allowed: StrictBool = False
    memory_allowed: StrictBool = False
    insights_allowed: StrictBool = False
    learning_paused: StrictBool = True


    personal_context: PersonalContext = Field(
        default_factory=PersonalContext
    )

    message: str = Field(min_length=1, max_length=5000)

    conversation_id: str | None = None

    history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=20
    )


class WellbeingAPIRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000,
    )

    ai_processing_allowed: bool = False
    memory_allowed: bool = False
    insights_allowed: bool = False
    learning_paused: bool = True

    risk: str = "unknown"



@app.get("/")
def home():
    return {
        "application": "N3:5 AI",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post(
    "/api/companion",
    dependencies=[Depends(require_internal_auth)],
)
def companion(request: CompanionAPIRequest):

    # Require explicit AI-processing consent.
    if not request.ai_processing_allowed:
        raise HTTPException(
            status_code=403,
            detail="AI processing consent is required.",
        )

    # Prevent unauthorised use of stored personal context.
    if not request.memory_allowed or request.learning_paused:
        request.personal_context = PersonalContext()

    elif not request.insights_allowed:
        request.personal_context.longitudinal_items = []

    if request.intervention_feedback:
        if not (
            os.getenv("N35_RESPONSE_LEARNING_ENABLED") == "true"
            and request.user_id is not None
            and str(request.user_id) == os.getenv(
                "N35_LEARNING_TEST_USER_ID"
            )
            and request.ai_processing_allowed
            and request.memory_allowed
            and request.insights_allowed
            and not request.learning_paused
            and request.feedback_reference_time is not None
            and request.feedback_reference_time <= datetime.now(
                timezone.utc
            )
        ):
            raise HTTPException(
                status_code=403,
                detail="Response learning not authorised.",
            )


    internal_request = CompanionRequest(
        message=request.message,
        conversation_id=request.conversation_id,
        history=request.history,
        user_context=request.personal_context.model_dump(),
        intervention_feedback=request.intervention_feedback,
        feedback_reference_time=request.feedback_reference_time,

    )

    return orchestrator.process_message(internal_request)



@app.post(
    "/api/wellbeing/analyse",
    dependencies=[Depends(require_internal_auth)],
    response_model=WellbeingAnalysisResult,
)
def analyse_wellbeing(request: WellbeingAPIRequest):

    # Require all relevant learning permissions.
    if (
        not request.ai_processing_allowed
        or not request.memory_allowed
        or not request.insights_allowed
        or request.learning_paused
    ):
        return WellbeingAnalysisResult(
            status="consent_denied"
        )

    # Disabled by default.
    if os.getenv("N35_WELLBEING_ANALYSIS_ENABLED") != "true":
        return WellbeingAnalysisResult(
            status="unavailable",
            summary="Wellbeing analysis is disabled.",
        )

    # Reject elevated or uncertain risk.
    if request.risk not in ("none", "low"):
        return WellbeingAnalysisResult(
            status="insufficient_evidence",
            summary="Message is not eligible for learning.",
        )

    try:
        internal_request = CompanionRequest(
            message=request.message,
        )

        return wellbeing_agent.analyse(
            internal_request,
            ai_processing_allowed=request.ai_processing_allowed,
            memory_allowed=request.memory_allowed,
            learning_paused=request.learning_paused,
            risk=request.risk,
        )

    except Exception:
        return WellbeingAnalysisResult(
            status="unavailable",
            summary="Wellbeing analysis could not be completed.",
        )

from app.api.longitudinal import router as longitudinal_router

app.include_router(longitudinal_router)


from app.api.daily_intelligence import router as daily_intelligence_router

app.include_router(daily_intelligence_router)
