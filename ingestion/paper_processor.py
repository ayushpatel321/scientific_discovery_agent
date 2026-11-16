
import re
from typing import List, Dict, Optional


class PaperProcessor:
    """
    Preprocess research papers retrieved from ArXiv and PubMed.

    Features:
    1. Text cleaning
    2. Metadata normalization
    3. Duplicate removal
    4. Text chunking
    5. Citation metadata preservation
    """

    def __init__(self, chunk_size=1000, chunk_overlap=150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Invalid chunk_overlap")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # 1. CLEAN TEXT
    def clean_text(self, text: Optional[str]) -> str:
        if not text:
            return ""

        text = str(text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # 2. NORMALIZE PAPER METADATA
    def normalize_paper(self, paper: Dict) -> Dict:
        source = str(paper.get("source", "")).lower().strip()
        paper_id = str(paper.get("paper_id", "")).strip()

        if source not in {"arxiv", "pubmed"}:
            raise ValueError("Unsupported paper source")

        if not paper_id:
            raise ValueError("Missing paper ID")

        # Remove version suffix for ArXiv identity
        base_id = paper_id
        if source == "arxiv":
            base_id = re.sub(r"v\d+$", "", paper_id)

        authors = paper.get("authors") or []

        if isinstance(authors, str):
            authors = [authors]

        authors = [
            self.clean_text(author)
            for author in authors
            if self.clean_text(author)
        ]

        doi = paper.get("doi")
        if doi:
            doi = str(doi).strip().lower()
            doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
            doi = re.sub(r"^doi:", "", doi).strip()
            doi = doi or None

        normalized = {
            "paper_id": paper_id,
            "document_id": f"{source}:{base_id}",
            "source": source,
            "title": self.clean_text(paper.get("title")),
            "authors": authors,
            "abstract": self.clean_text(paper.get("abstract")),
            "published": paper.get("published") or "",
            "updated": paper.get("updated") or "",
            "doi": doi,
            "paper_url": paper.get("paper_url") or "",
            "pdf_url": paper.get("pdf_url"),
            "publication_status": paper.get(
                "publication_status", "unknown"
            ),
            "categories": paper.get("categories") or [],
            "full_text": self.clean_text(paper.get("full_text")),
        }

        # Preserve PubMed-specific information
        if source == "pubmed":
            normalized["journal"] = paper.get("journal") or ""
            normalized["publication_types"] = (
                paper.get("publication_types") or []
            )

        return normalized

    # 3. REMOVE DUPLICATES
    def remove_duplicates(self, papers: List[Dict]) -> List[Dict]:
        unique_papers = []
        seen_ids = set()
        seen_dois = set()

        for paper in papers:
            document_id = paper["document_id"]
            doi = paper.get("doi")

            if document_id in seen_ids:
                continue

            if doi and doi in seen_dois:
                continue

            unique_papers.append(paper)
            seen_ids.add(document_id)

            if doi:
                seen_dois.add(doi)

        return unique_papers

    # 4. SPLIT TEXT INTO CHUNKS
    def chunk_text(self, text: str) -> List[str]:
        text = self.clean_text(text)

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # Prefer ending at a word boundary
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(start + 1, end - self.chunk_overlap)

        return chunks

    # 5. PROCESS PAPERS
    def process_papers(self, papers: List[Dict]) -> List[Dict]:
        normalized_papers = [
            self.normalize_paper(paper)
            for paper in papers
        ]

        unique_papers = self.remove_duplicates(normalized_papers)

        processed_chunks = []

        for paper in unique_papers:
            # Use full text if available, otherwise abstract
            text = paper["full_text"] or paper["abstract"]

            if not text:
                continue

            chunks = self.chunk_text(text)

            for index, chunk in enumerate(chunks):
                processed_chunks.append({
                    "chunk_id": f"{paper['document_id']}:chunk:{index}",
                    "document_id": paper["document_id"],
                    "text": chunk,
                    "title": paper["title"],
                    "source": paper["source"],
                    "paper_id": paper["paper_id"],
                    "authors": paper["authors"],
                    "published": paper["published"],
                    "doi": paper["doi"],
                    "paper_url": paper["paper_url"],
                    "publication_status": paper["publication_status"],
                    "chunk_index": index,
                })

        return processed_chunks


if __name__ == "__main__":
    sample_papers = [
        {
            "paper_id": "2601.12345v1",
            "title": "  Deep Learning in Healthcare ",
            "abstract": "This   paper explores\nmedical AI applications.",
            "authors": ["Researcher A"],
            "source": "arxiv",
            "paper_url": "https://arxiv.org/abs/2601.12345v1",
            "published": "2026-01-15",
        },
        {
            "paper_id": "12345678",
            "title": "Machine Learning in Medicine",
            "abstract": "Machine learning supports clinical research.",
            "authors": ["Researcher B"],
            "source": "pubmed",
            "paper_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
            "published": "2026",
        },
    ]

    processor = PaperProcessor()
    results = processor.process_papers(sample_papers)

    for result in results:
        print(result)
