import hashlib
import json

from app.schemas.knowledge import KnowledgeRecord
from app.schemas.knowledge_review import KnowledgeReview


def record_fingerprint(record: KnowledgeRecord) -> str:

    payload = record.model_dump(
        mode="json",
        exclude={"review_status", "retrieval_enabled"},
    )

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def review_is_complete(
    record: KnowledgeRecord,
    review: KnowledgeReview,
) -> bool:

    return all([
        review.knowledge_id == record.knowledge_id,
        review.source_id == record.source_id,
        review.version == record.version,
        review.record_sha256 == record_fingerprint(record),
        review.source_verified,
        review.commercial_rights_verified,
        bool((review.rights_evidence or "").strip()),
        review.evidence_accuracy_reviewed,
        review.applicability_reviewed,
        review.precautions_reviewed,
        review.contraindications_reviewed,
        review.clinical_boundary_reviewed,
        bool((review.reviewer_id or "").strip()),
        bool((review.reviewer_qualification or "").strip()),
        review.reviewed_at is not None,
        review.decision == "approved",
    ])
