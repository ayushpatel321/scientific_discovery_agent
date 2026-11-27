
from vector_db.milvus_store import MilvusStore
from rag.retriever import ScientificRetriever
from rag.rag_pipeline import ScientificRAG
from rag.groq_client import GroqLLM

def main():
    store = MilvusStore()

    try:
        if store.count() == 0:
            print("No papers in Milvus. Run ingestion first.")
            return

        retriever = ScientificRetriever(store)
        llm = GroqLLM()

        rag = ScientificRAG(
            retriever=retriever,
            generate=llm.generate,
        )

        query = (
            "What are the applications and limitations "
            "of machine learning in healthcare?"
        )

        result = rag.answer(query, top_k=5)

        print("\nRESEARCH QUESTION:")
        print(result["query"])

        print("\nLITERATURE ANALYSIS:")
        print(result["answer"])

        print("\nCITED SOURCES:")
        for paper in result["cited_sources"]:
            print("-", paper["title"])
            print(" ", paper["paper_url"])

    finally:
        store.close()


if __name__ == "__main__":
    main()
