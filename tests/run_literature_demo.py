
from rag.literature_service import LiteratureService


def main():
    service = LiteratureService()

    try:
        query = (
            "What are the applications and limitations "
            "of machine learning in healthcare?"
        )

        result = service.research_literature(
            query=query,
            top_k=5
        )

        print("\nRESEARCH QUESTION:")
        print(result["query"])

        print("\nSTATUS:")
        print(result["status"])

        print("\nLITERATURE ANALYSIS:")
        print(result["literature_summary"])

        print("\nCITATION VALIDATION:")
        print(result["citations_valid"])

        print("\nRETRIEVED SOURCES:")
        for paper in result["sources"]:
            print("\nTitle:", paper["title"])
            print("URL:", paper["paper_url"])

        print("\nREADY FOR HYPOTHESIS AGENT:")
        print(result["ready_for_hypothesis"])

    finally:
        service.close()


if __name__ == "__main__":
    main()

