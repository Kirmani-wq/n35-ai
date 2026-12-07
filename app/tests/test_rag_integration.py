import pytest

from app.knowledge.retrieval.engine import HybridRetrievalEngine
from app.knowledge.retrieval.router import KnowledgeRouter
from app.knowledge.retrieval.safety import RetrievalContext
from app.schemas.understanding import UnderstandingResult
from app.schemas.strategy import StrategyDecision


@pytest.fixture
def engine():
    return HybridRetrievalEngine()


@pytest.fixture
def strategy():
    return StrategyDecision(
        strategy="reflect",
        reason="Synthetic test",
        conversation_goal="Test contextual retrieval",
    )


@pytest.fixture
def understanding():
    return UnderstandingResult(
        emotional_summary="Synthetic test",
        apparent_distress="low",
        wellbeing_relevance="relevant",
        knowledge_signals=["emotional_expression"],
    )


def test_positive_retrieval(engine, monkeypatch):

    chunks = [
        engine.chunker._create_chunk(record)
        for record in engine.loader.load_all()
    ]

    # Simulate an eligible index without changing
    # the production approval registry.
    monkeypatch.setattr(
        engine.chunker,
        "build_index_chunks",
        lambda loader: chunks,
    )

    def mock_rank(query, candidates):
        assert len(candidates) == 1
        assert candidates[0].knowledge_id == "conversation_002"
        return [(candidates[0], 0.85)]

    monkeypatch.setattr(
        engine, "_semantic_rank", mock_rank
    )

    results = engine.retrieve(
        query="I just need to express my feelings.",
        context=RetrievalContext(
            risk="low",
            distress="low",
        ),
        allowed_knowledge_ids={"conversation_002"},
    )

    assert len(results) == 1
    assert results[0][0].knowledge_id == "conversation_002"


@pytest.mark.parametrize(
    "relevance", ["unrelated", "unclear"]
)
def test_relevance_gate(understanding, strategy, relevance):

    understanding.wellbeing_relevance = relevance

    assert KnowledgeRouter().route(
        understanding, strategy, "low"
    ) == set()


@pytest.mark.parametrize(
    "risk", ["moderate", "high", "critical", "unknown"]
)
def test_risk_gate(understanding, strategy, risk):

    assert KnowledgeRouter().route(
        understanding, strategy, risk
    ) == set()


def test_empty_route(engine):

    assert engine.retrieve(
        query="I feel overwhelmed.",
        context=RetrievalContext(
            risk="low",
            distress="low",
        ),
        allowed_knowledge_ids=set(),
    ) == []


def test_dependency_route(understanding, strategy):

    understanding.knowledge_signals = ["ai_dependency"]

    assert KnowledgeRouter().route(
        understanding, strategy, "low"
    ) == {"conversation_003"}


def test_challenge_permission(understanding, strategy):

    understanding.knowledge_signals = [
        "negative_self_evaluation"
    ]

    assert KnowledgeRouter().route(
        understanding, strategy, "low"
    ) == set()

    strategy.allow_challenge = True

    assert KnowledgeRouter().route(
        understanding, strategy, "low"
    ) == {"conversation_001"}
