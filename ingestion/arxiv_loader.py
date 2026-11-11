import requests
import feedparser

from typing import List, Dict


class ArxivLoader:
    """
    Fetches research papers from the ArXiv API
    and extracts their metadata.
    """

    BASE_URL = "https://export.arxiv.org/api/query"

    def __init__(self):
        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": "ScientificDiscoveryAgent/1.0"
        })

    def search_papers(
    self,
    query: str,
    max_results: int = 10,
    start: int = 0,
    search_field: str = "all",
    sort_by: str = "relevance",
    sort_order: str = "descending"
    ) -> List[Dict]:

        """
        Search ArXiv using different search fields.

        Args:
            query: Research topic.
            max_results: Number of papers to retrieve.
            start: Pagination starting index.
            search_field: all, title, abstract, author, category.
            sort_by: relevance, lastUpdatedDate, submittedDate.
            sort_order: ascending or descending.

        Returns:
            List of research paper metadata.
        """

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100.")

        if start < 0:
            raise ValueError("start cannot be negative.")

        field_mapping = {
            "all": "all",
            "title": "ti",
            "abstract": "abs",
            "author": "au",
            "category": "cat"
        }

        if search_field not in field_mapping:
            raise ValueError(
                f"Invalid search field: {search_field}"
            )

        sort_mapping = {
            "relevance": "relevance",
            "updated": "lastUpdatedDate",
            "submitted": "submittedDate"
        }

        if sort_by not in sort_mapping:
            raise ValueError("Invalid sorting option.")

        if sort_order not in ["ascending", "descending"]:
            raise ValueError("Invalid sort order.")

        arxiv_query = f"{field_mapping[search_field]}:{query}"

        params = {
            "search_query": arxiv_query,
            "start": start,
            "max_results": max_results,
            "sortBy": sort_mapping[sort_by],
            "sortOrder": sort_order
        }

        try:

            response = self.session.get(
                self.BASE_URL,
                params=params,
                timeout=30
            )

            response.raise_for_status()

            feed = feedparser.parse(response.content)

            if feed.bozo and not feed.entries:
                raise ValueError("Unable to parse ArXiv response.")

            papers = []

            seen_ids = set()

            for entry in feed.entries:

                paper = self._extract_metadata(entry)

                if paper["paper_id"] not in seen_ids:

                    papers.append(paper)

                    seen_ids.add(paper["paper_id"])

                return papers

        except requests.exceptions.Timeout:

            raise RuntimeError("ArXiv API request timed out.")

        except requests.exceptions.RequestException as error:

            raise RuntimeError(
                f"Error connecting to ArXiv API: {error}"
            )

    def _extract_metadata(self, entry: Dict) -> Dict:

        """
        Extract structured metadata from an ArXiv entry.
        """

        authors = [
            author.get("name", "")
            for author in entry.get("authors", [])
        ]

        pdf_url = None

        for link in entry.get("links", []):

            if link.get("title") == "pdf":
                pdf_url = link.get("href")
                break

        paper_id = entry.get("id", "").split("/abs/")[-1]

        paper = {

            "paper_id": paper_id,

            "title": " ".join(
                entry.get("title", "").split()
            ),

            "authors": authors,

            "abstract": " ".join(
                entry.get("summary", "").split()
            ),

            "published": entry.get("published", ""),

            "updated": entry.get("updated", ""),

            "categories": [
                category.get("term", "")
                for category in entry.get("tags", [])
            ],

            "doi": entry.get("arxiv_doi", None),

            "paper_url": entry.get("id", ""),

            "pdf_url": pdf_url,

            "source": "arxiv",

            "publication_status": "preprint"

        }

        return paper


if __name__ == "__main__":

    loader = ArxivLoader()

    print("\n" + "=" * 60)
    print("   AUTONOMOUS SCIENTIFIC DISCOVERY AGENT")
    print("          Research Paper Search")
    print("=" * 60)

    while True:

        # Get research topic from the user
        search_query = input(
            "\nEnter your research topic (or type 'exit' to quit): "
        ).strip()

        # Exit condition
        if search_query.lower() == "exit":
            print("\nExiting Research Paper Search. Goodbye!")
            break

        # Validate user input
        if not search_query:
            print("Please enter a valid research topic.")
            continue

        print(f"\nSearching ArXiv for: {search_query}")
        print("Please wait...\n")

        try:

            papers = loader.search_papers(
                query=search_query,
                max_results=10
            )

            if not papers:
                print("No research papers found. Try another topic.")
                continue

            print(f"Successfully retrieved {len(papers)} papers.")

            for index, paper in enumerate(papers, start=1):

                print("\n" + "=" * 70)

                print(f"Paper {index}")
                print("-" * 70)

                print("Title:", paper["title"])

                print("Authors:", ", ".join(paper["authors"]))

                print("Published:", paper["published"])

                print("ArXiv ID:", paper["paper_id"])

                print("Categories:", ", ".join(paper["categories"]))

                print("Paper URL:", paper["paper_url"])

                print("PDF URL:", paper["pdf_url"])

                print("\nAbstract:")
                print(paper["abstract"][:500])

                print()

        except (RuntimeError, ValueError) as error:

            print(f"\nSearch failed: {error}")

            print("Please try again.")