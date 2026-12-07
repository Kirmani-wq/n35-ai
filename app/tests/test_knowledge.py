import json
import pytest

from app.knowledge.registry import KnowledgeRegistry
from app.knowledge.loader import KnowledgeLoader
from app.knowledge.chunking import KnowledgeChunker
from app.knowledge.retrieval.ranking import KeywordRanker
from app.knowledge.retrieval.safety import (
    RetrievalContext,
    RetrievalSafetyPolicy,
)
from app.knowledge.retrieval.engine import HybridRetrievalEngine
from app.knowledge.evaluation.grounding import (
    parse_knowledge_context,
)
from app.knowledge.context import build_knowledge_context


@pytest.fixture
def chunks():
    return [
        KnowledgeChunker()._create_chunk(record)
        for record in KnowledgeLoader().load_all()
    ]


def test_unknown_source_rejected():
    registry = KnowledgeRegistry()
    assert not registry.source_is_eligible("unknown")


def test_pending_records_excluded():
    loader = KnowledgeLoader()

    for record in loader.load_all():
        if record.review_status == "pending":
            assert not loader.registry.record_is_eligible(record)


def test_production_index_empty():
    assert KnowledgeChunker().build_index_chunks(
        KnowledgeLoader()
    ) == []


@pytest.mark.parametrize(
    "query, expected",
    [
        ("self criticism rejection", "conversation_001"),
        ("venting listening advice", "conversation_002"),
        ("dependency loneliness attachment", "conversation_003"),
    ],
)
def test_keyword_relevance(chunks, query, expected):
    results = KeywordRanker().rank(query, chunks)
    assert results
    assert results[0][0].knowledge_id == expected


def test_unrelated_query(chunks):
    assert KeywordRanker().rank(
        "astronomy telescope", chunks
    ) == []


@pytest.mark.parametrize(
    "risk",
    ["moderate", "high", "critical", "unknown"],
)
def test_elevated_risk_blocks_retrieval(chunks, risk):
    context = RetrievalContext(
        risk=risk,
        distress="low",
        allow_challenge=True,
    )

    assert RetrievalSafetyPolicy().filter(
        chunks, context
    ) == []


@pytest.mark.parametrize(
    "distress",
    ["moderate", "high", "unclear"],
)
def test_distress_blocks_retrieval(chunks, distress):
    context = RetrievalContext(
        risk="low",
        distress=distress,
    )

    assert RetrievalSafetyPolicy().filter(
        chunks, context
    ) == []


def test_challenge_restriction(chunks):
    context = RetrievalContext(
        risk="low",
        distress="low",
        allow_challenge=False,
    )

    allowed = RetrievalSafetyPolicy().filter(
        chunks, context
    )

    assert all(
        item.knowledge_id != "conversation_001"
        for item in allowed
    )


def test_missing_context_blocks_retrieval():
    assert HybridRetrievalEngine().retrieve(
        "emotional support"
    ) == []


def test_disabled_rag(monkeypatch):
    monkeypatch.setenv("N35_RAG_ENABLED", "false")

    assert build_knowledge_context(
        message="I feel overwhelmed",
        risk="low",
        distress="low",
    ) == ""


def test_unapproved_knowledge(monkeypatch):
    monkeypatch.setenv("N35_RAG_ENABLED", "true")

    assert build_knowledge_context(
        message="I feel overwhelmed",
        risk="low",
        distress="low",
        allow_challenge=True,
    ) == ""


def test_empty_grounding_context():
    assert parse_knowledge_context("") == []


@pytest.mark.parametrize(
    "invalid",
    [
        "invalid JSON",
        "{}",
        "null",
        '[{"knowledge_id": "test"}]',
        "[1, 2, 3]",
    ],
)
def test_invalid_grounding_context(invalid):
    with pytest.raises(ValueError):
        parse_knowledge_context(invalid)


def test_duplicate_grounding_records(chunks):
    record = chunks[0].model_dump()

    with pytest.raises(ValueError):
        parse_knowledge_context(
            json.dumps([record, record])
        )
