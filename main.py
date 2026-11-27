
from rag.literature_service import LiteratureService


def main():
    print("=" * 60)
    print("AUTONOMOUS SCIENTIFIC DISCOVERY AGENT")
    print("Scientific Literature Research Interface")
    print("=" * 60)

    service = LiteratureService()

    try:
        while True:
            print("\nEnter a scientific research question.")
            print("Type 'exit' to quit.")

            query = input("\nResearch question: ").strip()

            if query.lower() in {"exit", "quit"}:
                print("\nClosing research service.")
                break

            if not query:
                print("Please enter a valid question.")
                continue

            try:
                result = service.research_literature(
                    query=query,
                    top_k=5
                )

                print("\n" + "=" * 60)
                print("LITERATURE ANALYSIS")
                print("=" * 60)
                print(result["literature_summary"])

                print("\nSTATUS:", result["status"])

                print("\nCITED RESEARCH PAPERS:")
                for index, paper in enumerate(
                    result.get("cited_sources", []), 1
                ):
                    print(f"\n{index}. {paper['title']}")
                    print("URL:", paper["paper_url"])

                print(
                    "\nCitation checks passed:",
                    result.get("citations_valid", False)
                )

            except Exception as error:
                print(f"\nResearch request failed: {error}")

    except KeyboardInterrupt:
        print("\nApplication interrupted.")

    finally:
        service.close()


if __name__ == "__main__":
    main()
