import time
import os
import ssl
import certifi

from typing import List, Dict, Optional
from Bio import Entrez
from dotenv import load_dotenv

# Configure trusted SSL certificates
os.environ["SSL_CERT_FILE"] = certifi.where()

# Load environment variables
load_dotenv()


class PubMedLoader:
    """
    PubMed research paper ingestion module.

    Features:
    - User-driven research search
    - PubMed API integration
    - Metadata extraction
    - Abstract extraction
    - DOI extraction
    - Publication information
    - Pagination
    - Duplicate removal
    - Error handling
    """

    def __init__(self):

        self.email = os.getenv("NCBI_EMAIL")

        if not self.email:
            raise ValueError(
                "NCBI_EMAIL is missing. "
                "Add your email address to the .env file."
            )

        Entrez.email = self.email

        # Optional NCBI API key
        api_key = os.getenv("NCBI_API_KEY")

        if api_key:
            Entrez.api_key = api_key

    # --------------------------------------------------
    # 1. SEARCH PUBMED
    # --------------------------------------------------

    def search_papers(
        self,
        query: str,
        max_results: int = 10,
        start: int = 0,
        sort_by: str = "relevance",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None
    ) -> List[Dict]:

        """
        Search PubMed for scientific research papers.

        Args:
            query: Research topic.
            max_results: Number of papers to retrieve.
            start: Pagination starting index.
            sort_by: relevance or date.
            date_from: Start date in YYYY/MM/DD format.
            date_to: End date in YYYY/MM/DD format.

        Returns:
            List of structured research paper metadata.
        """

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= max_results <= 100:
            raise ValueError(
                "max_results must be between 1 and 100."
            )

        if start < 0:
            raise ValueError("Starting index cannot be negative.")

        if sort_by not in ["relevance", "date"]:
            raise ValueError("Invalid sorting option.")

        search_query = query

        # Apply date filtering
        if date_from or date_to:

            if not date_from or not date_to:
                raise ValueError(
                    "Both start and end dates are required."
                )

            try:

                from datetime import datetime

                start_date = datetime.strptime(
                    date_from, "%Y/%m/%d"
                )

                end_date = datetime.strptime(
                    date_to, "%Y/%m/%d"
                )

                if start_date > end_date:
                    raise ValueError(
                        "Start date cannot be after end date."
                    )

            except ValueError as error:

                raise ValueError(
                    f"Invalid date range: {error}"
                )

            search_query += (
                f' AND ("{date_from}"[Date - Publication] : '
                f'"{date_to}"[Date - Publication])'
            )

        try:

            # Search PubMed
            search_handle = Entrez.esearch(
                db="pubmed",
                term=search_query,
                retstart=start,
                retmax=max_results,
                sort=sort_by
            )

            search_results = Entrez.read(search_handle)

            search_handle.close()

            pmids = search_results["IdList"]

            if not pmids:
                return []

            # Retrieve complete metadata
            fetch_handle = Entrez.efetch(
                db="pubmed",
                id=",".join(pmids),
                rettype="xml",
                retmode="xml"
            )

            records = Entrez.read(fetch_handle)

            fetch_handle.close()

            papers = []

            seen_ids = set()

            for record in records["PubmedArticle"]:

                paper = self._extract_metadata(record)

                if paper["paper_id"] not in seen_ids:

                    papers.append(paper)

                    seen_ids.add(paper["paper_id"])

            return papers

        except Exception as error:

            raise RuntimeError(
                f"PubMed API request failed: {error}"
            )

    # --------------------------------------------------
    # 2. EXTRACT ABSTRACT
    # --------------------------------------------------

    def _extract_abstract(self, article) -> str:

        abstract_parts = []

        abstract_data = article.get("Abstract", {})

        for section in abstract_data.get("AbstractText", []):

            text = str(section)

            label = getattr(section, "attributes", {}).get(
                "Label"
            )

            if label:
                text = f"{label}: {text}"

            abstract_parts.append(text)

        return " ".join(abstract_parts)

    # --------------------------------------------------
    # 3. EXTRACT METADATA
    # --------------------------------------------------

    def _extract_metadata(self, record: Dict) -> Dict:

        article = record["MedlineCitation"]["Article"]

        pmid = str(
            record["MedlineCitation"]["PMID"]
        )

        # Extract authors
        authors = []

        for author in article.get("AuthorList", []):

            if "CollectiveName" in author:

                authors.append(
                    str(author["CollectiveName"])
                )

            elif "LastName" in author:

                name = author["LastName"]

                if "ForeName" in author:
                    name = (
                        author["ForeName"] + " " + name
                    )

                authors.append(str(name))

        # Extract DOI
        doi = None

        for article_id in record.get(
            "PubmedData", {}
        ).get("ArticleIdList", []):

            if getattr(
                article_id, "attributes", {}
            ).get("IdType") == "doi":

                doi = str(article_id)

                break

        # Extract publication date
        publication_date = ""

        pub_date = article.get(
            "Journal", {}
        ).get("JournalIssue", {}).get("PubDate", {})

        if "Year" in pub_date:

            publication_date = str(pub_date["Year"])

            if "Month" in pub_date:
                publication_date += (
                    "-" + str(pub_date["Month"])
                )

            if "Day" in pub_date:
                publication_date += (
                    "-" + str(pub_date["Day"])
                )

        # Extract publication types
        publication_types = [
            str(item)
            for item in article.get(
                "PublicationTypeList", []
            )
        ]

        # Extract journal information
        journal = article.get(
            "Journal", {}
        ).get("Title", "")

        # Extract keywords
        keywords = []

        for keyword_group in record[
            "MedlineCitation"
        ].get("KeywordList", []):

            for keyword in keyword_group:

                keywords.append(str(keyword))

        paper = {

            "paper_id": pmid,

            "title": str(
                article.get("ArticleTitle", "")
            ),

            "authors": authors,

            "abstract": self._extract_abstract(article),

            "published": publication_date,

            "updated": "",

            "categories": keywords,

            "doi": doi,

            "journal": str(journal),

            "publication_types": publication_types,

            "paper_url": (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            ),

            "pdf_url": None,

            "source": "pubmed",

            "publication_status": "indexed_in_pubmed"

        }

        return paper

    # --------------------------------------------------
    # 4. PAGINATION
    # --------------------------------------------------

    def search_multiple_pages(
        self,
        query: str,
        total_results: int = 50,
        page_size: int = 10,
        **kwargs
    ) -> List[Dict]:

        if total_results < 1:
            raise ValueError(
                "total_results must be positive."
            )

        if not 1 <= page_size <= 100:
            raise ValueError(
                "page_size must be between 1 and 100."
            )

        all_papers = []

        seen_ids = set()

        for start in range(
            0, total_results, page_size
        ):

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
                f"Retrieved {len(all_papers)} "
                f"/ {total_results} papers..."
            )

            # Respect NCBI request limits
            time.sleep(0.4)

        return all_papers


# ==================================================
# 5. INTERACTIVE USER INTERFACE
# ==================================================

def main():

    try:

        loader = PubMedLoader()

        print("\n" + "=" * 65)

        print("       AUTONOMOUS SCIENTIFIC DISCOVERY AGENT")

        print("                PubMed Research Search")

        print("=" * 65)

        while True:

            query = input(
                "\nEnter research topic "
                "(or type 'exit' to quit): "
            ).strip()

            if query.lower() == "exit":

                print("\nExiting PubMed Search.")

                break

            if not query:

                print("Please enter a valid research topic.")

                continue

            print("\nSelect Sorting Method:")

            print("1. Relevance")
            print("2. Publication Date")

            sort_choice = input(
                "\nEnter choice (1-2): "
            ).strip()

            sort_mapping = {
                "1": "relevance",
                "2": "date"
            }

            if sort_choice not in sort_mapping:

                print("Invalid sorting option.")

                continue

            try:

                total_results = int(
                    input(
                        "\nHow many papers do you want? "
                    )
                )

                if not 1 <= total_results <= 500:

                    print(
                        "Enter a number between 1 and 500."
                    )

                    continue

            except ValueError:

                print("Please enter a valid number.")

                continue

            date_filter = input(
                "\nApply date filter? (y/n): "
            ).strip().lower()

            date_from = None
            date_to = None

            if date_filter == "y":

                date_from = input(
                    "Start date (YYYY/MM/DD): "
                ).strip()

                date_to = input(
                    "End date (YYYY/MM/DD): "
                ).strip()

            print("\nSearching PubMed...")

            papers = loader.search_multiple_pages(

                query=query,

                total_results=total_results,

                page_size=10,

                sort_by=sort_mapping[sort_choice],

                date_from=date_from,

                date_to=date_to

            )

            print(
                f"\nSuccessfully retrieved "
                f"{len(papers)} papers."
            )

            for index, paper in enumerate(
                papers, start=1
            ):

                print("\n" + "=" * 65)

                print(f"PAPER {index}")

                print("=" * 65)

                print("\nTitle:")
                print(paper["title"])

                print("\nAuthors:")
                print(", ".join(paper["authors"]))

                print("\nPublished:")
                print(paper["published"])

                print("\nJournal:")
                print(paper["journal"])

                print("\nPMID:")
                print(paper["paper_id"])

                print("\nDOI:")
                print(paper["doi"])

                print("\nPaper URL:")
                print(paper["paper_url"])

                print("\nAbstract:")
                print(paper["abstract"][:500])

                print("\nPublication Types:")
                print(
                    ", ".join(
                        paper["publication_types"]
                    )
                )

                print()

    except (ValueError, RuntimeError) as error:

        print(f"\nError: {error}")

    except KeyboardInterrupt:

        print("\nSearch interrupted.")


if __name__ == "__main__":

    main()