
import pytest

from vector_db.milvus_store import MilvusStore


class FakeEmbedder:
    """Simple test embeddings with 384 dimensions."""

    def embed_text(self, text):
        vector = [0.0] * 384
        index = 0 if "alzheimer" in text.lower() else 1
        vector[index] = 1.0
        return vector

    def embed_texts(self, texts):
        return [self.embed_text(text) for text in texts]


def test_milvus_storage(tmp_path):
    db_path = str(tmp_path / "test_milvus.db")

    store = MilvusStore(
        db_path=db_path,
        collection_name="test_papers",
        embedder=FakeEmbedder(),
    )

    chunks = [
        {
            "chunk_id": "arxiv:demo1:chunk:0",
            "document_id": "arxiv:demo1",
            "text": "Alzheimer disease prediction using AI",
            "title": "Alzheimer AI Research",
            "paper_id": "demo1",
            "source": "arxiv",
            "paper_url": "https://arxiv.org/abs/demo1",
        },
        {
            "chunk_id": "pubmed:demo2:chunk:0",
            "document_id": "pubmed:demo2",
            "text": "Machine learning for heart disease",
            "title": "Heart Disease Research",
            "paper_id": "demo2",
            "source": "pubmed",
            "paper_url": "https://pubmed.ncbi.nlm.nih.gov/",
        },
    ]

    try:
        # Insert documents
        assert store.add_chunks(chunks) == 2
        assert store.count() == 2

        # Search similar research
        results = store.search(
            "Alzheimer prediction",
            top_k=2,
        )

        assert len(results) == 2
        assert results[0]["chunk_id"] == "arxiv:demo1:chunk:0"

        # Test source filtering
        filtered = store.search(
            "Alzheimer prediction",
            source="pubmed",
        )

        assert len(filtered) == 1
        assert filtered[0]["metadata"]["source"] == "pubmed"

        # Re-ingesting should not duplicate IDs
        store.add_chunks(chunks)
        assert store.count() == 2

    finally:
        store.close()

    # Verify data survives database reopening
    reopened = MilvusStore(
        db_path=db_path,
        collection_name="test_papers",
        embedder=FakeEmbedder(),
    )

    try:
        assert reopened.count() == 2
    finally:
        reopened.close()
