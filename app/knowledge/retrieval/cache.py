import hashlib
import json
from collections import OrderedDict
from threading import RLock

from app.knowledge.retrieval.embeddings import (
    SemanticEmbeddingEngine,
    MODEL_NAME,
)


class EmbeddingCache:

    def __init__(
        self,
        engine: SemanticEmbeddingEngine,
        max_entries: int = 2000,
    ):

        if max_entries < 1:
            raise ValueError("Invalid cache capacity.")

        self.engine = engine
        self.max_entries = max_entries
        self._cache = OrderedDict()
        self._lock = RLock()

    def _key(self, text: str) -> str:

        payload = json.dumps(
            [MODEL_NAME, text],
            ensure_ascii=False,
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

    def get_document_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        with self._lock:

            keys = [self._key(text) for text in texts]

            missing = {}

            for key, text in zip(keys, texts):
                if key not in self._cache:
                    missing[key] = text

            resolved = {
                key: self._cache[key]
                for key in keys
                if key in self._cache
            }

            if missing:

                vectors = self.engine.embed_documents(
                    list(missing.values())
                )

                if len(vectors) != len(missing):
                    raise ValueError("Invalid embedding count.")

                resolved.update(zip(missing, vectors))

            for key in keys:

                self._cache[key] = resolved[key]
                self._cache.move_to_end(key)

                while len(self._cache) > self.max_entries:
                    self._cache.popitem(last=False)

            return [list(resolved[key]) for key in keys]

    def clear(self):
        with self._lock:
            self._cache.clear()

    def size(self):
        with self._lock:
            return len(self._cache)
