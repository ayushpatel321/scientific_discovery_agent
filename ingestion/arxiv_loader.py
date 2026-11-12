import requests
import feedparser

from typing import List, Dict, Optional
from datetime import datetime


class ArxivLoader:
    """
    ArXiv research paper ingestion module.

    Features:
    - User-driven research search
    - Advanced field-based searching
    - Date filtering
    - Sorting
    - Pagination
    - Duplicate removal
    - Research paper metadata extraction
    """

    BASE_URL = "https://export.arxiv.org/api/query"

    SEARCH_FIELDS = {
        "1": "all",
        "2": "title",
        "3": "abstract",
        "4": "author",
        "5": "category"
    }

    SORT_OPTIONS = {
        "1": "relevance",
        "2": "updated",
        "3": "submitted"
    }

    def __init__(self):

        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": "AutonomousScientificDiscoveryAgent/1.0"
        })

    # --------------------------------------------------
    # 1. SEARCH RESEARCH PAPERS
    # --------------------------------------------------

    def search_papers(
        self,
        query: str,
        max_results: int = 10,
        start: int = 0,
        search_field: str = "all",
        sort_by: str = "relevance",
        sort_order: str = "descending",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None
    ) -> List[Dict]:

        """
        Search ArXiv for research papers.

        Date format: YYYY-MM-DD
        """

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= max_results <= 100:
            raise ValueError(
                "max_results must be between 1 and 100."
            )

        if start < 0:
            raise ValueError("Starting index cannot be negative.")

        field_mapping = {
            "all": "all",
            "title": "ti",
            "abstract": "abs",
            "author": "au",
            "category": "cat"
        }

        if search_field not in field_mapping:
            raise ValueError("Invalid search field.")

        sort_mapping = {
            "relevance": "relevance",
            "updated": "lastUpdatedDate",
            "submitted": "submittedDate"
        }

        if sort_by not in sort_mapping:
            raise ValueError("Invalid sorting option.")

        if sort_order not in ["ascending", "descending"]:
            raise ValueError("Invalid sorting order.")

        # Build ArXiv search query
        arxiv_query = (
            f'{field_mapping[search_field]}:"{query}"'
        )

        # Apply date filtering
        if date_from or date_to:

            if not date_from or not date_to:
                raise ValueError(
                    "Both start and end dates are required."
                )

            try:

                start_date = datetime.strptime(
                    date_from, "%Y-%m-%d"
                )

                end_date = datetime.strptime(
                    date_to, "%Y-%m-%d"
                )

                if start_date > end_date:
                    raise ValueError(
                        "Start date cannot be after end date."
                    )

            except ValueError as error:
                raise ValueError(
                    f"Invalid date range: {error}"
                )

            date_query = (
                f"submittedDate:[{date_from.replace('-', '')}0000 "
                f"TO {date_to.replace('-', '')}2359]"
            )

            arxiv_query += f" AND {date_query}"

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
                timeout=45
            )

            response.raise_for_status()

            feed = feedparser.parse(response.content)

            if feed.bozo and not feed.entries:
                raise RuntimeError(
                    "Unable to parse the ArXiv response."
                )

            papers = []

            seen_ids = set()

            for entry in feed.entries:

                paper = self._extract_metadata(entry)

                if paper["paper_id"] not in seen_ids:

                    papers.append(paper)

                    seen_ids.add(paper["paper_id"])

            return papers

        except requests.exceptions.Timeout:

            raise RuntimeError(
                "ArXiv API request timed out."
            )

        except requests.exceptions.RequestException as error:

            raise RuntimeError(
                f"ArXiv connection failed: {error}"
            )

    # --------------------------------------------------
    # 2. EXTRACT PAPER METADATA
    # --------------------------------------------------

    def _extract_metadata(self, entry: Dict) -> Dict:

        authors = [
            author.get("name", "")
            for author in entry.get("authors", [])
        ]

        pdf_url = None

        for link in entry.get("links", []):

            if link.get("title") == "pdf":

                pdf_url = link.get("href")

                break

        paper_id = (
            entry.get("id", "")
            .split("/abs/")[-1]
        )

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

    # --------------------------------------------------
    # 3. PAGINATION
    # --------------------------------------------------

    def search_multiple_pages(
        self,
        query: str,
        total_results: int = 50,
        page_size: int = 10,
        **kwargs
    ) -> List[Dict]:

        """
        Automatically retrieve multiple pages of papers.
        """

        if total_results < 1:
            raise ValueError("total_results must be positive.")

        if not 1 <= page_size <= 100:
            raise ValueError("page_size must be between 1 and 100.")

        all_papers = []

        seen_ids = set()

        for start in range(0, total_results, page_size):

            current_size = min(
                page_size,
                total_results - start
            )

            papers = self.search_papers(
                query=query,
                max_results=current_size,
                start=start,
                **kwargs
            )

            if not papers:
                break

            for paper in papers:

                if paper["paper_id"] not in seen_ids:

                    all_papers.append(paper)

                    seen_ids.add(paper["paper_id"])

            print(
                f"Retrieved {len(all_papers)} / "
                f"{total_results} papers..."
            )

        return all_papers


# ==================================================
# 4. INTERACTIVE USER INTERFACE
# ==================================================

def main():

    loader = ArxivLoader()

    print("\n" + "=" * 65)

    print("       AUTONOMOUS SCIENTIFIC DISCOVERY AGENT")

    print("               ArXiv Research Search")

    print("=" * 65)

    while True:

        print("\nSEARCH OPTIONS")

        query = input(
            "\nEnter research topic (or 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":

            print("\nThank you for using the research agent.")

            break

        if not query:

            print("Please enter a valid research topic.")

            continue

        # Search field selection
        print("\nSelect Search Field:")

        print("1. All Fields")
        print("2. Title")
        print("3. Abstract")
        print("4. Author")
        print("5. Category")

        field_choice = input(
            "\nEnter choice (1-5): "
        ).strip()

        if field_choice not in loader.SEARCH_FIELDS:

            print("Invalid search field.")

            continue

        search_field = loader.SEARCH_FIELDS[field_choice]

        # Sorting selection
        print("\nSelect Sorting Method:")

        print("1. Relevance")
        print("2. Recently Updated")
        print("3. Recently Submitted")

        sort_choice = input(
            "\nEnter choice (1-3): "
        ).strip()

        if sort_choice not in loader.SORT_OPTIONS:

            print("Invalid sorting option.")

            continue

        sort_by = loader.SORT_OPTIONS[sort_choice]

        # Number of papers
        try:

            total_results = int(
                input("\nHow many papers do you want? ")
            )

            if not 1 <= total_results <= 500:

                print("Please enter a number between 1 and 500.")

                continue

        except ValueError:

            print("Please enter a valid number.")

            continue

        # Date filtering
        date_filter = input(
            "\nApply date filter? (y/n): "
        ).strip().lower()

        date_from = None
        date_to = None

        if date_filter == "y":

            date_from = input(
                "Start date (YYYY-MM-DD): "
            ).strip()

            date_to = input(
                "End date (YYYY-MM-DD): "
            ).strip()

        # Execute search
        print("\n" + "-" * 65)

        print("Searching ArXiv...")

        print("-" * 65)

        try:

            papers = loader.search_multiple_pages(

                query=query,

                total_results=total_results,

                page_size=10,

                search_field=search_field,

                sort_by=sort_by,

                sort_order="descending",

                date_from=date_from,

                date_to=date_to

            )

            print(
                f"\nSearch completed. "
                f"Retrieved {len(papers)} papers."
            )

            # Display results
            for index, paper in enumerate(papers, start=1):

                print("\n" + "=" * 65)

                print(f"PAPER {index}")

                print("=" * 65)

                print("\nTitle:")
                print(paper["title"])

                print("\nAuthors:")
                print(", ".join(paper["authors"]))

                print("\nPublished:")
                print(paper["published"])

                print("\nUpdated:")
                print(paper["updated"])

                print("\nArXiv ID:")
                print(paper["paper_id"])

                print("\nCategories:")
                print(", ".join(paper["categories"]))

                print("\nPaper URL:")
                print(paper["paper_url"])

                print("\nPDF URL:")
                print(paper["pdf_url"])

                print("\nAbstract:")
                print(paper["abstract"][:500])

                print()

        except (RuntimeError, ValueError) as error:

            print(f"\nSearch failed: {error}")

        except KeyboardInterrupt:

            print("\nSearch interrupted by user.")

            break


if __name__ == "__main__":

    main()