from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class KnowledgeSource(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    source_id: str
    publisher: str
    title: str
    year: int | None = None
    url: str

    categories: list[str]

    rights_status: Literal[
        "permission_required",
        "licence_review_required",
        "public_domain_with_exceptions",
        "commercial_use_verified",
    ]

    review_status: Literal[
        "pending",
        "approved",
        "rejected",
    ]

    retrieval_enabled: bool = False


class KnowledgeRecord(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    knowledge_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)

    title: str = Field(min_length=1)
    category: str = Field(min_length=1)

    concept: str = Field(
        min_length=1,
        max_length=3000,
    )

    source_locator: str = Field(min_length=1)

    evidence_type: Literal[
        "systematic_review",
        "randomised_controlled_trial",
        "clinical_guideline",
        "observational_research",
        "expert_consensus",
        "educational_resource",
        "internal_conversation_policy",
    ]

    applicability: list[str] = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)
    precautions: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)

    keywords: list[str] = Field(min_length=1)

    review_status: Literal[
        "pending",
        "approved",
        "rejected",
    ] = "pending"

    retrieval_enabled: bool = False

    version: int = Field(default=1, ge=1)
