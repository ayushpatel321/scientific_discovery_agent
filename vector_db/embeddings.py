
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generate semantic embeddings for scientific research papers.

    Model: all-MiniLM-L6-v2
    Output dimensions: 384
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        print("Loading embedding model...")

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully.")

    # 1. GENERATE EMBEDDING FOR ONE TEXT
    def embed_text(self, text: str) -> List[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding.tolist()

    # 2. GENERATE EMBEDDINGS FOR MULTIPLE TEXTS
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=len(texts) > 32,
            normalize_embeddings=True
        )

        return embeddings.tolist()

    # 3. GENERATE EMBEDDINGS FOR PROCESSED PAPER CHUNKS
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]

        vectors = self.embed_texts(texts)

        embedded_chunks = []

        for chunk, vector in zip(chunks, vectors):
            embedded_chunks.append({
                **chunk,
                "embedding": vector
            })

        return embedded_chunks

    # 4. CALCULATE SEMANTIC SIMILARITY
    def similarity(self, text1: str, text2: str) -> float:
        vector1 = np.array(self.embed_text(text1))
        vector2 = np.array(self.embed_text(text2))

        return float(np.dot(vector1, vector2))


if __name__ == "__main__":
    generator = EmbeddingGenerator()

    sample_text = (
        "Deep learning improves medical image classification."
    )

    # Test single embedding
    vector = generator.embed_text(sample_text)

    print("\nSingle Embedding Test")
    print("Vector dimensions:", len(vector))
    print("First 5 values:", vector[:5])

    # Test batch embeddings
    sample_texts = [
        "Machine learning helps detect diseases.",
        "Deep learning is used in medical diagnosis.",
        "Agricultural drones monitor crop health."
    ]

    vectors = generator.embed_texts(sample_texts)

    print("\nBatch Embedding Test")
    print("Number of vectors:", len(vectors))
    print("Dimensions per vector:", len(vectors[0]))

    # Test semantic similarity
    similarity_score = generator.similarity(
        sample_texts[0],
        sample_texts[1]
    )

    print("\nSemantic Similarity Test")
    print("Similarity score:", round(similarity_score, 4))
