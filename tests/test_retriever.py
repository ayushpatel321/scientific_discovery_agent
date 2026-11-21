
from rag.retriever import ScientificRetriever


class FakeVectorStore:
    """Mock vector store without external APIs."""

    def search(self, query, top_k=5, source=None):
        results = [
            {
                "chunk_id": "arxiv:123:chunk:0",
                "score": 0.92,
                "metadata": {
                    "document_id": "arxiv:123",
                    "title": "Deep Learning for Healthcare",
                    "text": (
                        "Neural networks can support "
                        "medical image classification."
                    ),
                    "source": "arxiv",
                    "paper_id": "123",
                    "authors": ["Researcher A"],
                    "published": "2026-01-15",
                    "doi": "",
                    "paper_url": "https://arxiv.org/abs/123",
                    "publication_status": "preprint",
                },
            }
        ]

        if source:
            results = [
                r for r in results
                if r["metadata"]["source"] == source
            ]

        return results[:top_k]


def test_retrieval():
    retriever = ScientificRetriever(FakeVectorStore())

    papers = retriever.retrieve(
        query="Deep learning in healthcare",
        top_k=3,
    )

    assert len(papers) == 1
    assert papers[0]["source"] == "arxiv"
    assert papers[0]["paper_id"] == "123"
    assert papers[0]["similarity_score"] == 0.92


def test_source_filter():
    retriever = ScientificRetriever(FakeVectorStore())

    papers = retriever.retrieve(
        "medical imaging",
        source="pubmed",
    )

    assert papers == []


def test_context_formatting():
    retriever = ScientificRetriever(FakeVectorStore())

    papers = retriever.retrieve("deep learning")
    context = retriever.format_context(papers)

    assert "Deep Learning for Healthcare" in context
    assert "https://arxiv.org/abs/123" in context
    assert "Research Passage:" in context


def test_empty_query():
    retriever = ScientificRetriever(FakeVectorStore())

    try:
        retriever.retrieve("")
        assert False, "Expected ValueError"
    except ValueError:
        pass
