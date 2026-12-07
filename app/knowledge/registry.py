import json
from pathlib import Path

from app.schemas.knowledge import (
    KnowledgeSource,
    KnowledgeRecord,
)


REGISTRY_PATH = (
    Path(__file__).resolve().parent
    / "sources"
    / "registry.json"
)


class KnowledgeRegistry:

    def __init__(self, path: Path = REGISTRY_PATH):

        raw = json.loads(
            path.read_text(encoding="utf-8")
        )

        self.sources = {}

        for item in raw:

            source = KnowledgeSource.model_validate(item)

            if source.source_id in self.sources:
                raise ValueError(
                    "Duplicate knowledge source."
                )

            self.sources[source.source_id] = source

    def get_source(self, source_id: str):

        source = self.sources.get(source_id)

        return (
            source.model_copy(deep=True)
            if source else None
        )

    def source_is_eligible(self, source_id: str) -> bool:

        source = self.get_source(source_id)

        return bool(
            source
            and source.rights_status == "commercial_use_verified"
            and source.review_status == "approved"
            and source.retrieval_enabled
        )

    def record_is_eligible(
        self,
        record: KnowledgeRecord,
    ) -> bool:

        return (
            self.source_is_eligible(record.source_id)
            and record.review_status == "approved"
            and record.retrieval_enabled
        )

    def list_eligible_sources(self):

        return [
            source.model_copy(deep=True)
            for source in self.sources.values()
            if self.source_is_eligible(source.source_id)
        ]
