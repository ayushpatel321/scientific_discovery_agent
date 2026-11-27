
from ingestion.arxiv_loader import ArxivLoader
from ingestion.pubmed_loader import PubMedLoader
from ingestion.paper_processor import PaperProcessor


def test_ingestion():
    print("\nStarting Ingestion Integration Test...\n")

    # Step 1: Initialize all three modules
    arxiv = ArxivLoader()
    pubmed = PubMedLoader()
    processor = PaperProcessor()

    # Step 2: Fetch 5 research papers from ArXiv
    print("Fetching ArXiv papers...")
    arxiv_papers = arxiv.search_papers(
        query="machine learning",
        max_results=5
    )
    print(f"ArXiv papers fetched: {len(arxiv_papers)}")

    # Step 3: Fetch 5 research papers from PubMed
    print("\nFetching PubMed papers...")
    pubmed_papers = pubmed.search_papers(
        query="machine learning",
        max_results=5
    )
    print(f"PubMed papers fetched: {len(pubmed_papers)}")

    # Step 4: Combine both sources
    all_papers = arxiv_papers + pubmed_papers

    # Step 5: Process the fetched research papers
    print("\nProcessing papers...")
    processed_chunks = processor.process_papers(all_papers)

    print(f"Total papers fetched: {len(all_papers)}")
    print(f"Total chunks generated: {len(processed_chunks)}")

    # Step 6: Display a processed document chunk
    if processed_chunks:
        print("\nSample Processed Chunk:")
        print("Title:", processed_chunks[0]["title"])
        print("Source:", processed_chunks[0]["source"])
        print("Document ID:", processed_chunks[0]["document_id"])
        print("Chunk ID:", processed_chunks[0]["chunk_id"])
        print("Text:", processed_chunks[0]["text"][:300])
    else:
        print("No chunks generated. Check the fetched abstracts.")


if __name__ == "__main__":
    test_ingestion()
