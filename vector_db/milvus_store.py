
from pathlib import Path
from typing import Dict, List, Optional

from pymilvus import MilvusClient

from vector_db.embeddings import EmbeddingGenerator


class MilvusStore:
    """
    Persistent vector database for scientific research.

    Features:
    - Store paper chunks and embeddings
    - Preserve citation metadata
    - Update existing chunks
    - Semantic similarity search
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        collection_name: str = "scientific_papers",
        embedder=None,
        dimension: int = 384,
    ):
        root = Path(__file__).resolve().parent.parent

        path = (
            Path(db_path)
            if db_path
            else root / "data" / "milvus_scientific.db"
        )

        path.parent.mkdir(parents=True, exist_ok=True)

        self.client = MilvusClient(uri=str(path))
        self.collection_name = collection_name
        self.dimension = dimension
        self.embedder = embedder

        if not self.client.has_collection(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                dimension=dimension,
                primary_field_name="id",
                id_type="string",
                max_length=512,
                vector_field_name="vector",
                metric_type="COSINE",
                auto_id=False,
            )

    def get_embedder(self):
        if self.embedder is None:
            self.embedder = EmbeddingGenerator()
        return self.embedder

    # 1. STORE PAPER CHUNKS
    def add_chunks(self, chunks: List[Dict]) -> int:
        if not chunks:
            return 0

        ids = [chunk["chunk_id"] for chunk in chunks]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs in batch")

        missing = [
            chunk["text"]
            for chunk in chunks
            if chunk.get("embedding") is None
        ]

        new_vectors = iter(
            self.get_embedder().embed_texts(missing)
            if missing else []
        )

        records = []

        for chunk in chunks:
            vector = chunk.get("embedding")

            if vector is None:
                vector = next(new_vectors)

            if len(vector) != self.dimension:
                raise ValueError("Incorrect embedding dimension")

            records.append({
                "id": chunk["chunk_id"],
                "vector": vector,
                "text": chunk["text"],
                "document_id": chunk["document_id"],
                "title": chunk.get("title") or "",
                "source": chunk.get("source") or "",
                "paper_id": chunk.get("paper_id") or "",
                "authors": chunk.get("authors") or [],
                "published": chunk.get("published") or "",
                "doi": chunk.get("doi") or "",
                "paper_url": chunk.get("paper_url") or "",
                "publication_status": chunk.get(
                    "publication_status"
                ) or "unknown",
                "chunk_index": chunk.get("chunk_index", 0),
            })

        self.client.upsert(
            collection_name=self.collection_name,
            data=records,
        )

        return len(records)

    # 2. SEARCH USING SEMANTIC SIMILARITY
    def search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
    ) -> List[Dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if self.count() == 0:
            return []

        vector = self.get_embedder().embed_text(query)

        if len(vector) != self.dimension:
            raise ValueError("Query vector dimension mismatch")

        expression = None

        if source is not None:
            if source not in ("arxiv", "pubmed"):
                raise ValueError("Unsupported source")
            expression = f'source == "{source}"'
        self.client.load_collection(self.collection_name)

        results = self.client.search(
            collection_name=self.collection_name,
            data=[vector],
            limit=top_k,
            filter=expression,
            output_fields=[
                "text", "document_id", "title",
                "source", "paper_id", "authors",
                "published", "doi", "paper_url",
                "publication_status", "chunk_index"
            ],
        )

        matches = []

        for hit in results[0]:
            matches.append({
                "chunk_id": hit["id"],
                "score": hit["distance"],
                "metadata": hit["entity"],
            })

        return matches

    # 3. COUNT STORED DOCUMENT CHUNKS
    def count(self) -> int:
        stats = self.client.get_collection_stats(
            collection_name=self.collection_name
        )
        return int(stats["row_count"])

    # 4. CLOSE DATABASE CONNECTION
    def close(self):
        self.client.close()
