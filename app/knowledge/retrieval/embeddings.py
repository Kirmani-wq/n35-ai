import math

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


class SemanticEmbeddingEngine:

    def __init__(self):
        self._model = None

    def _load_model(self):

        if self._model is None:

            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                MODEL_NAME,
                device="cpu",
                trust_remote_code=False,
            )

        return self._model

    def _validate(self, vectors):

        for vector in vectors:

            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    "Unexpected embedding dimensions."
                )

            if not all(math.isfinite(x) for x in vector):
                raise ValueError("Invalid embedding values.")

        return vectors

    def embed_documents(self, texts):

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Empty knowledge document.")

        model = self._load_model()

        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        return self._validate(vectors)

    def embed_query(self, query):

        if not query.strip():
            raise ValueError("Empty retrieval query.")

        instruction = (
            "Represent this sentence for searching "
            "relevant passages: "
        )

        return self.embed_documents(
            [instruction + query]
        )[0]
