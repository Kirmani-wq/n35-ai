from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class KnowledgeReview(BaseModel):

    model_config = ConfigDict(extra="forbid")

    knowledge_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    version: int = Field(ge=1)

    record_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    source_verified: bool = False
    commercial_rights_verified: bool = False
    rights_evidence: str | None = None

    evidence_accuracy_reviewed: bool = False
    applicability_reviewed: bool = False
    precautions_reviewed: bool = False
    contraindications_reviewed: bool = False

    clinical_boundary_reviewed: bool = False

    reviewer_id: str | None = None
    reviewer_qualification: str | None = None
    reviewed_at: datetime | None = None

    decision: Literal[
        "pending",
        "approved",
        "rejected",
        "revision_required",
    ] = "pending"

    review_notes: list[str] = Field(
        default_factory=list
    )
