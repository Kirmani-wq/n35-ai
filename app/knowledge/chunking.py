from pydantic import BaseModel, ConfigDict

from app.schemas.knowledge import KnowledgeRecord
from app.knowledge.loader import KnowledgeLoader


class KnowledgeChunk(BaseModel):

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    knowledge_id: str
    source_id: str
    source_locator: str

    title: str
    category: str

    searchable_text: str
    concept: str

    evidence_type: str

    applicability: list[str]
    limitations: list[str]
    precautions: list[str]
    contraindications: list[str]

    keywords: list[str]
    version: int


CONVERSATIONAL_EXAMPLES = {
    "conversation_001": [
        "I feel worthless or not good enough.",
        "People are judging me negatively.",
        "I assume others dislike me.",
        "I blame myself for everything.",
        "A setback makes me question my abilities.",
        "I may be jumping to conclusions.",
    ],
    "conversation_002": [
        "I need to express how I feel.",
        "I want emotional support rather than solutions.",
        "Please listen without trying to fix things.",
        "I need space to process my emotions.",
        "I am not ready for practical advice.",
    ],
    "conversation_003": [
        "I feel emotionally attached to the AI.",
        "I prefer AI companionship over human relationships.",
        "I am afraid of losing this companion.",
        "I depend on the AI for emotional comfort.",
        "I feel isolated from people around me.",
    ],
}


class KnowledgeChunker:

    def _create_chunk(
        self,
        record: KnowledgeRecord,
    ) -> KnowledgeChunk:

        searchable_text = "\n".join([
            record.title,
            record.category,
            record.concept,
            " ".join(record.keywords),
            " ".join(record.applicability),
            " ".join(
                CONVERSATIONAL_EXAMPLES.get(
                    record.knowledge_id, []
                )
            ),
        ])

        return KnowledgeChunk(
            chunk_id=(
                f"{record.knowledge_id}:v{record.version}"
            ),
            knowledge_id=record.knowledge_id,
            source_id=record.source_id,
            source_locator=record.source_locator,
            title=record.title,
            category=record.category,
            searchable_text=searchable_text,
            concept=record.concept,
            evidence_type=record.evidence_type,
            applicability=record.applicability,
            limitations=record.limitations,
            precautions=record.precautions,
            contraindications=record.contraindications,
            keywords=record.keywords,
            version=record.version,
        )

    def build_index_chunks(
        self,
        loader: KnowledgeLoader,
    ) -> list[KnowledgeChunk]:

        return [
            self._create_chunk(record)
            for record in loader.load_eligible()
        ]
