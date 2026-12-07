from app.knowledge.review_registry import KnowledgeReviewRegistry
import json
from pathlib import Path

from app.schemas.knowledge import KnowledgeRecord
from app.knowledge.registry import KnowledgeRegistry


DOCUMENTS_PATH = (
    Path(__file__).resolve().parent / "documents"
)


class KnowledgeLoader:

    def __init__(
        self,
        documents_path: Path = DOCUMENTS_PATH,
        registry: KnowledgeRegistry | None = None,
    ):
        self.documents_path = documents_path
        self.registry = registry or KnowledgeRegistry()

    def load_all(self) -> list[KnowledgeRecord]:

        records = []
        seen = set()

        for path in sorted(
            self.documents_path.glob("*.json")
        ):

            raw = json.loads(
                path.read_text(encoding="utf-8")
            )

            if not isinstance(raw, list):
                raise ValueError(
                    f"Invalid knowledge document: {path.name}"
                )

            for item in raw:

                record = KnowledgeRecord.model_validate(item)

                if record.knowledge_id in seen:
                    raise ValueError(
                        "Duplicate knowledge identifier."
                    )

                if not self.registry.get_source(
                    record.source_id
                ):
                    raise ValueError(
                        "Unregistered knowledge source."
                    )

                seen.add(record.knowledge_id)
                records.append(record)

        return records

    def load_eligible(self):

        reviews = KnowledgeReviewRegistry()

        return [
            record
            for record in self.load_all()
            if self.registry.record_is_eligible(record)
            and reviews.is_approved(record)
        ]
