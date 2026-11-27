
from typing import Dict, Optional

from vector_db.milvus_store import MilvusStore
from rag.retriever import ScientificRetriever
from rag.rag_pipeline import ScientificRAG
from rag.groq_client import GroqLLM


class LiteratureService:
    """
    Integration interface for the Literature Reviewer Agent.

    Connects:
    Milvus -> Retriever -> ScientificRAG -> Groq

    Produces structured results for other agents.
    """

    def __init__(self, rag=None):
        self.store = None

        if rag is not None:
            # Allows testing without a real DB or LLM
            self.rag = rag
        else:
            self.store = MilvusStore()
            retriever = ScientificRetriever(self.store)
            llm = GroqLLM()

            self.rag = ScientificRAG(
                retriever=retriever,
                generate=llm.generate
            )

    def research_literature(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None
    ) -> Dict:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Research query cannot be empty")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        if source not in (None, "arxiv", "pubmed"):
            raise ValueError("Invalid literature source")

        result = self.rag.answer(
            query=query,
            top_k=top_k,
            source=source
        )

        if result["status"] == "no_evidence":
            return {
                "status": "no_evidence",
                "query": query,
                "literature_summary": result["answer"],
                "sources": [],
                "citations_valid": False,
                "ready_for_hypothesis": False
            }

        validation = result.get("citation_validation")

        citations_valid = bool(
            validation and validation.get("is_valid")
        )

        # Numbered citations are only a basic validity check.
        # They do NOT verify claim-level scientific support.
        return {
            "status": (
                "completed" if citations_valid
                else "citation_review_required"
            ),
            "query": query,
            "literature_summary": result["answer"],
            "sources": result["sources"],
            "cited_sources": result.get(
                "cited_sources", []
            ),
            "citation_validation": validation,
            "citations_valid": citations_valid,
            "claim_support_verified": False,
            "ready_for_hypothesis": citations_valid
        }

    def close(self):
        if self.store is not None:
            self.store.close()


def research_literature(
    query: str,
    top_k: int = 5,
    source: Optional[str] = None
) -> Dict:
    """
    Convenient one-call interface for Ayush.

    For repeated requests, instantiate LiteratureService
    once instead of calling this wrapper repeatedly.
    """

    service = LiteratureService()

    try:
        return service.research_literature(
            query=query,
            top_k=top_k,
            source=source
        )
    finally:
        service.close()
