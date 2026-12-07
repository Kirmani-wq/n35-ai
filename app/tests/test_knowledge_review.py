from datetime import datetime, timezone

from app.knowledge.loader import KnowledgeLoader
from app.knowledge.review import record_fingerprint
from app.knowledge.review_registry import KnowledgeReviewRegistry
from app.schemas.knowledge_review import KnowledgeReview


def test_missing_review_rejected(tmp_path):
    record = KnowledgeLoader().load_all()[0]

    assert not KnowledgeReviewRegistry(
        tmp_path
    ).is_approved(record)


def test_pending_review_rejected(tmp_path):
    record = KnowledgeLoader().load_all()[0]

    review = KnowledgeReview(
        knowledge_id=record.knowledge_id,
        source_id=record.source_id,
        version=record.version,
        record_sha256=record_fingerprint(record),
    )

    path = tmp_path / (
        f"{record.knowledge_id}_v{record.version}.json"
    )

    path.write_text(review.model_dump_json())

    assert not KnowledgeReviewRegistry(
        tmp_path
    ).is_approved(record)


def test_version_bound_review(tmp_path):

    record = KnowledgeLoader().load_all()[0]

    # Synthetic approval metadata for testing only.
    review = KnowledgeReview(
        knowledge_id=record.knowledge_id,
        source_id=record.source_id,
        version=record.version,
        record_sha256=record_fingerprint(record),
        source_verified=True,
        commercial_rights_verified=True,
        rights_evidence="Synthetic test evidence",
        evidence_accuracy_reviewed=True,
        applicability_reviewed=True,
        precautions_reviewed=True,
        contraindications_reviewed=True,
        clinical_boundary_reviewed=True,
        reviewer_id="synthetic_test",
        reviewer_qualification="Synthetic test only",
        reviewed_at=datetime.now(timezone.utc),
        decision="approved",
    )

    path = tmp_path / (
        f"{record.knowledge_id}_v{record.version}.json"
    )

    path.write_text(review.model_dump_json())

    registry = KnowledgeReviewRegistry(tmp_path)

    assert registry.is_approved(record)

    changed = record.model_copy(
        update={"concept": "Modified test content"}
    )

    assert not registry.is_approved(changed)

    new_version = record.model_copy(
        update={"version": record.version + 1}
    )

    assert not registry.is_approved(new_version)
