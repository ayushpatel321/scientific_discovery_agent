
from vector_db.milvus_store import MilvusStore
from rag.retriever import ScientificRetriever


def main():
    # Open your existing Milvus database
    store = MilvusStore()

    try:
        print("Stored chunks:", store.count())

        if store.count() == 0:
            print("Milvus is empty. Run ingestion first.")
            return

        retriever = ScientificRetriever(store)

        query = "Machine learning in healthcare"

        print("\nResearch Query:", query)

        papers = retriever.retrieve(
            query=query,
            top_k=3,
        )

        for index, paper in enumerate(papers, 1):
            print(f"\n--- Paper {index} ---")
            print("Title:", paper["title"])
            print("Source:", paper["source"])
            print("Paper ID:", paper["paper_id"])
            print("Similarity:", paper["similarity_score"])
            print("URL:", paper["paper_url"])
            print("Passage:", paper["text"][:300])

        print("\n--- Context for LLM ---")
        print(retriever.format_context(papers))

    finally:
        store.close()


if __name__ == "__main__":
    main()
