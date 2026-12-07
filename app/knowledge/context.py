import json
import os
import logging
from functools import lru_cache


from app.knowledge.retrieval.safety import (
    RetrievalContext,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_retrieval_engine():
    from app.knowledge.retrieval.engine import HybridRetrievalEngine
    return HybridRetrievalEngine()


def build_knowledge_context(
    message: str,
    risk: str,
    distress: str,
    allow_advice: bool = False,
    allow_challenge: bool = False,
    allow_intervention: bool = False,
    allowed_knowledge_ids: set[str] | None = None,
) -> str:

    if os.getenv("N35_RAG_ENABLED") != "true":
        return ""

    if not allowed_knowledge_ids:
        return ""


    try:
        context = RetrievalContext(
            risk=risk,
            distress=distress,
            allow_advice=allow_advice,
            allow_challenge=allow_challenge,
            allow_intervention=allow_intervention,
        )

        results = get_retrieval_engine().retrieve(
            query=message,
            limit=3,
            context=context,
            allowed_knowledge_ids=allowed_knowledge_ids,
        )

        if not results:
            return ""

        records = []

        for chunk, score in results:

            records.append({
                "knowledge_id": chunk.knowledge_id,
                "source_id": chunk.source_id,
                "source_locator": chunk.source_locator,
                "title": chunk.title,
                "concept": chunk.concept,
                "evidence_type": chunk.evidence_type,
                "applicability": chunk.applicability,
                "limitations": chunk.limitations,
                "precautions": chunk.precautions,
                "contraindications": chunk.contraindications,
                "version": chunk.version,
            })

        return json.dumps(
            records,
            ensure_ascii=False,
        )

    except Exception:
        logger.warning("Knowledge retrieval unavailable")
        return ""
