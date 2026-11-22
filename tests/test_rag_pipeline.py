
import pytest

from rag.rag_pipeline import ScientificRAG


class FakeRetriever:
    def retrieve(self, query, top_k=5, source=None):
        papers = [
            {
                "chunk_id": "arxiv:demo:chunk:0",
                "document_id": "arxiv:demo",
                "title": "AI in Healthcare",
                "text": (
                    "Machine learning can support "
                    "medical diagnosis."
                ),
                "source": "arxiv",
                "paper_id": "demo",
                "authors": ["Researcher A"],
                "published": "2026",
                "doi": "",
                "paper_url": "https://arxiv.org/",
                "publication_status": "preprint",
                "similarity_score": 0.91,
            }
        ]

        if source == "pubmed":
            return []

        return papers[:top_k]

    def format_context(self, papers):
        return "\n".join(
            f"[Source {i}]\n"
            f"Title: {paper['title']}\n"
            f"Passage: {paper['text']}"
            for i, paper in enumerate(papers, 1)
        )


def fake_llm(prompt):
    assert "AI in Healthcare" in prompt
    return (
        "Machine learning can support medical "
        "diagnosis [Source 1]. "
        "Further validation is needed."
    )


def test_rag_response():
    rag = ScientificRAG(
        retriever=FakeRetriever(),
        generate=fake_llm,
    )

    result = rag.answer(
        "How does AI support healthcare?"
    )

    assert result["status"] == "generated"
    assert "[Source 1]" in result["answer"]
    assert len(result["sources"]) == 1
    assert len(result["cited_sources"]) == 1


def test_no_evidence():
    rag = ScientificRAG(
        retriever=FakeRetriever(),
        generate=fake_llm,
    )

    result = rag.answer(
        "Medical research",
        source="pubmed",
    )

    assert result["status"] == "no_evidence"
    assert result["sources"] == []


def test_empty_query():
    rag = ScientificRAG(
        retriever=FakeRetriever(),
        generate=fake_llm,
    )

    with pytest.raises(ValueError):
        rag.answer("")


def test_invalid_citation():
    rag = ScientificRAG(
        retriever=FakeRetriever(),
        generate=lambda prompt: (
            "Unsupported reference [Source 99]"
        ),
    )

    with pytest.raises(ValueError):
        rag.answer("Medical research")
