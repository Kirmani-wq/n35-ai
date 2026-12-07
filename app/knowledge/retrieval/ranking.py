import re
import math
from collections import Counter

from app.knowledge.chunking import KnowledgeChunk


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "to", "of", "and", "or", "in",
    "on", "for", "it", "this", "that",
}


STOP_WORDS.update({
    "i", "me", "my", "you", "your",
    "we", "our", "they", "their",
    "he", "she", "him", "her",
    "do", "does", "did", "how",
    "what", "when", "where", "why",
    "can", "could", "would", "should",
    "be", "been", "being",
    "have", "has", "had",
    "with", "from", "about",
    "someone", "something", "one",
    "just", "really", "very",
})


def tokenize(text: str) -> list[str]:

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower(),
    )

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


class KeywordRanker:

    def rank(
        self,
        query: str,
        chunks: list[KnowledgeChunk],
    ) -> list[tuple[KnowledgeChunk, float]]:

        query_tokens = set(tokenize(query))

        if not query_tokens or not chunks:
            return []

        documents = [
            Counter(tokenize(chunk.searchable_text))
            for chunk in chunks
        ]

        document_count = len(documents)

        frequencies = {
            term: sum(
                term in document
                for document in documents
            )
            for term in query_tokens
        }

        results = []

        for chunk, document in zip(
            chunks, documents
        ):

            score = 0.0

            for term in query_tokens:

                if term not in document:
                    continue

                idf = math.log(
                    (document_count + 1)
                    / (frequencies[term] + 1)
                ) + 1

                score += (
                    1 + math.log(document[term])
                ) * idf

            if score > 0:
                results.append((chunk, score))

        return sorted(
            results,
            key=lambda item: (
                -item[1],
                item[0].chunk_id,
            ),
        )
