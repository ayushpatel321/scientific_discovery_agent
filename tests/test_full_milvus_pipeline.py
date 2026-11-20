
from ingestion.arxiv_loader import ArxivLoader
from ingestion.pubmed_loader import PubMedLoader
from ingestion.paper_processor import PaperProcessor
from vector_db.embeddings import EmbeddingGenerator
from vector_db.milvus_store import MilvusStore


def main():
    # 1. Fetch real scientific papers
    arxiv = ArxivLoader()
    pubmed = PubMedLoader()

    print("Fetching ArXiv papers...")
    arxiv_papers = arxiv.search_papers(
        query="machine learning",
        max_results=5,
    )

    print("Fetching PubMed papers...")
    pubmed_papers = pubmed.search_papers(
        query="machine learning",
        max_results=5,
    )

    # 2. Process research papers
    processor = PaperProcessor()

    chunks = processor.process_papers(
        arxiv_papers + pubmed_papers
    )

    print("Processed chunks:", len(chunks))

    if not chunks:
        print("No usable abstracts found.")
        return

    # 3. Generate embeddings
    embedder = EmbeddingGenerator()
    embedded_chunks = embedder.embed_chunks(chunks)

    # 4. Store in Milvus
    store = MilvusStore(embedder=embedder)

    try:
        store.add_chunks(embedded_chunks)
        print("Stored chunks:", store.count())

        # 5. Semantic search
        query = "Applications of AI in healthcare"

        results = store.search(query, top_k=3)

        for i, result in enumerate(results, 1):
            paper = result["metadata"]

            print(f"\nResult {i}")
            print("Title:", paper["title"])
            print("Source:", paper["source"])
            print("Paper URL:", paper["paper_url"])
            print("Similarity:", result["score"])
            print("Text:", paper["text"][:250])

    finally:
        store.close()


if __name__ == "__main__":
    main()
