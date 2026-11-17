
import numpy as np
import pytest

from vector_db.embeddings import EmbeddingGenerator


@pytest.fixture(scope="module")
def generator():
    return EmbeddingGenerator()


def test_single_embedding(generator):
    vector = generator.embed_text(
        "Machine learning for scientific discovery."
    )

    assert len(vector) == 384


def test_batch_embeddings(generator):
    texts = [
        "Machine learning in healthcare",
        "Deep learning for medical imaging"
    ]

    vectors = generator.embed_texts(texts)

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)


def test_normalized_embedding(generator):
    vector = generator.embed_text(
        "Research paper semantic search"
    )

    assert np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5)


def test_empty_input(generator):
    with pytest.raises(ValueError):
        generator.embed_text("")


def test_processed_chunks(generator):
    chunks = [
        {
            "chunk_id": "arxiv:test:chunk:0",
            "document_id": "arxiv:test",
            "text": "Neural networks for medical diagnosis",
            "title": "Medical AI",
            "source": "arxiv"
        }
    ]

    results = generator.embed_chunks(chunks)

    assert len(results) == 1
    assert len(results[0]["embedding"]) == 384
    assert results[0]["chunk_id"] == chunks[0]["chunk_id"]
