
from typing import Dict, List, Optional

from vector_db.milvus_store import MilvusStore


class ScientificRetriever:
    """
    Retrieve scientific literature from Milvus.

    Features:
    - Semantic similarity search
    - Source filtering
    - Citation preservation
    - Structured retrieval results
    """

    def __init__(self, vector_store: MilvusStore):
        self.vector_store = vector_store

    # 1. RETRIEVE RELEVANT SCIENTIFIC PASSAGES
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
    ) -> List[Dict]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Research query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if source not in (None, "arxiv", "pubmed"):
            raise ValueError("Unsupported literature source.")

        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            source=source,
        )

        retrieved_papers = []

        for result in results:
            metadata = result["metadata"]

            retrieved_papers.append({
                "chunk_id": result["chunk_id"],
                "document_id": metadata.get("document_id", ""),
                "title": metadata.get("title", ""),
                "text": metadata.get("text", ""),
                "source": metadata.get("source", ""),
                "paper_id": metadata.get("paper_id", ""),
                "authors": metadata.get("authors", []),
                "published": metadata.get("published", ""),
                "doi": metadata.get("doi", ""),
                "paper_url": metadata.get("paper_url", ""),
                "publication_status": metadata.get(
                    "publication_status", "unknown"
                ),
                "similarity_score": float(
                    result["score"]
                ),
            })

        return retrieved_papers

    # 2. FORMAT RETRIEVED EVIDENCE FOR AN LLM
    def format_context(self, papers: List[Dict]) -> str:

        if not papers:
            return "No relevant scientific literature was found."

        context_parts = []

        for index, paper in enumerate(papers, 1):
            context_parts.append(
                f"[Source {index}]\n"
                f"Title: {paper['title']}\n"
                f"Source: {paper['source']}\n"
                f"Paper ID: {paper['paper_id']}\n"
                f"Publication Status: "
                f"{paper['publication_status']}\n"
                f"DOI: {paper['doi'] or 'Not available'}\n"
                f"URL: {paper['paper_url']}\n"
                f"Research Passage: {paper['text']}"
            )

        return "\n\n".join(context_parts)
