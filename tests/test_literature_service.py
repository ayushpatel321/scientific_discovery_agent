
from rag.literature_service import LiteratureService


class FakeRAG:
    def answer(self, query, top_k=5, source=None):
        return {
            "status": "generated",
            "query": query,
            "answer": (
                "Machine learning supports "
                "medical diagnosis [Source 1]."
            ),
            "sources": [
                {
                    "paper_id": "123",
                    "title": "Medical AI Research",
                    "source": "pubmed",
                    "paper_url": (
                        "https://pubmed.ncbi.nlm.nih.gov/123/"
                    ),
                }
            ],
            "cited_sources": [
                {
                    "paper_id": "123",
                    "title": "Medical AI Research"
                }
            ],
            "citation_validation": {
                "is_valid": True,
                "invalid_citations": [],
                "claim_support_verified": False,
            }
        }


def test_literature_service():
    service = LiteratureService(rag=FakeRAG())

    result = service.research_literature(
        query="AI in healthcare",
        top_k=5
    )

    assert result["status"] == "completed"
    assert result["citations_valid"] is True
    assert result["ready_for_hypothesis"] is True
    assert result["claim_support_verified"] is False
    assert len(result["sources"]) == 1


def test_invalid_query():
    service = LiteratureService(rag=FakeRAG())

    try:
        service.research_literature("")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_invalid_source():
    service = LiteratureService(rag=FakeRAG())

    try:
        service.research_literature(
            "AI in healthcare",
            source="google"
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass
