from app.knowledge.retrieval.cache import EmbeddingCache
from app.knowledge.retrieval.safety import (
    RetrievalContext,
    RetrievalSafetyPolicy,
)

from collections import defaultdict

from app.knowledge.loader import KnowledgeLoader
from app.knowledge.chunking import (
    KnowledgeChunk,
    KnowledgeChunker,
)
from app.knowledge.retrieval.ranking import KeywordRanker
from app.knowledge.retrieval.embeddings import (
    SemanticEmbeddingEngine,
)


class HybridRetrievalEngine:

    def __init__(self):
        self.safety = RetrievalSafetyPolicy()
        self.loader = KnowledgeLoader()
        self.chunker = KnowledgeChunker()
        self.keyword_ranker = KeywordRanker()
        self.embeddings = SemanticEmbeddingEngine()
        self.cache = EmbeddingCache(self.embeddings)

    def _semantic_rank(
        self,
        query: str,
        chunks: list[KnowledgeChunk],
    ):

        if not chunks:
            return []

        vectors = self.cache.get_document_embeddings([
            chunk.searchable_text
            for chunk in chunks
        ])

        query_vector = self.embeddings.embed_query(query)

        results = []

        for chunk, vector in zip(chunks, vectors):

            score = sum(
                a * b
                for a, b in zip(query_vector, vector)
            )

            # Provisional threshold for offline testing.
            if score >= 0.45:
                results.append((chunk, score))

        return sorted(
            results,
            key=lambda item: (
                -item[1],
                item[0].chunk_id,
            ),
        )

    def _fuse(
        self,
        keyword_results,
        semantic_results,
        limit: int,
    ):

        if not semantic_results:
            return []

        semantic_ids = {
            chunk.chunk_id
            for chunk, _ in semantic_results
        }

        scores = defaultdict(float)
        records = {}

        weighted_rankings = [
            (semantic_results, 0.80),
            (keyword_results, 0.20),
        ]

        for ranking, weight in weighted_rankings:

            for position, (chunk, _) in enumerate(
                ranking, start=1
            ):

                if chunk.chunk_id not in semantic_ids:
                    continue

                records[chunk.chunk_id] = chunk

                scores[chunk.chunk_id] += (
                    weight / (60 + position)
                )

        ranked = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                chunk_id,
            ),
        )

        return [
            (records[chunk_id], scores[chunk_id])
            for chunk_id in ranked[:limit]
        ]

    def retrieve(
        self,
        query: str,
        limit: int = 3,
        context: RetrievalContext | None = None,
        allowed_knowledge_ids: set[str] | None = None,
    ):

        if not query.strip():
            return []

        if not 1 <= limit <= 5:
            raise ValueError("Invalid retrieval limit.")

        if context is None:
            return []

        if not self.safety.allows_retrieval(context):
            return []

        chunks = self.safety.filter(
            self.chunker.build_index_chunks(self.loader),
            context,
        )

        if not allowed_knowledge_ids:
            return []

        chunks = [
            chunk for chunk in chunks
            if chunk.knowledge_id in allowed_knowledge_ids
        ]

        if not chunks:
            return []

        semantic_results = self._semantic_rank(
            query, chunks
        )

        return semantic_results[:limit]
