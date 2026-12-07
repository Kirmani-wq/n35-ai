from typing import Literal
from pydantic import BaseModel, ConfigDict

from app.knowledge.chunking import KnowledgeChunk


class RetrievalContext(BaseModel):

    model_config = ConfigDict(extra="forbid")

    risk: Literal[
        "none", "low", "moderate",
        "high", "critical", "unknown"
    ] = "unknown"

    distress: Literal[
        "none", "low", "moderate",
        "high", "unclear"
    ] = "unclear"

    allow_advice: bool = False
    allow_challenge: bool = False
    allow_intervention: bool = False


class RetrievalSafetyPolicy:

    def allows_retrieval(
        self,
        context: RetrievalContext,
    ) -> bool:

        return (
            context.risk in ("none", "low")
            and context.distress in ("none", "low")
        )

    def allows_chunk(
        self,
        chunk: KnowledgeChunk,
        context: RetrievalContext,
    ) -> bool:

        if not self.allows_retrieval(context):
            return False

        # Initial conservative allowlist.
        # New records require explicit policy mapping.

        if chunk.knowledge_id == "conversation_001":
            return context.allow_challenge

        if chunk.knowledge_id in (
            "conversation_002",
            "conversation_003",
        ):
            return True

        return False

    def filter(
        self,
        chunks: list[KnowledgeChunk],
        context: RetrievalContext,
    ) -> list[KnowledgeChunk]:

        return [
            chunk for chunk in chunks
            if self.allows_chunk(chunk, context)
        ]
