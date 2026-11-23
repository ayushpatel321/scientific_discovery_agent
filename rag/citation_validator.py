
import re
from typing import Dict, List


class CitationValidator:
    """
    Validate citation references in RAG responses.
    """

    CITATION_PATTERN = re.compile(
        r"\[Source\s+(\d+)\]",
        re.IGNORECASE
    )

    def validate(
        self,
        answer: str,
        sources: List[Dict]
    ) -> Dict:

        if not isinstance(answer, str):
            raise ValueError("Answer must be a string")

        citation_numbers = sorted({
            int(number)
            for number in self.CITATION_PATTERN.findall(answer)
        })

        valid_citations = []
        invalid_citations = []
        metadata_warnings = []

        for number in citation_numbers:

            if number < 1 or number > len(sources):
                invalid_citations.append(number)
                continue

            paper = sources[number - 1]

            valid_citations.append({
                "citation": f"[Source {number}]",
                "title": paper.get("title", ""),
                "paper_id": paper.get("paper_id", ""),
                "source": paper.get("source", ""),
                "url": paper.get("paper_url", ""),
                "doi": paper.get("doi", ""),
            })

            if not paper.get("paper_url"):
                metadata_warnings.append(
                    f"Source {number} has no paper URL"
                )

        return {
            "is_valid": (
                bool(valid_citations)
                and not invalid_citations
                and not metadata_warnings
            ),
            "total_citations": len(citation_numbers),
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "metadata_warnings": metadata_warnings,
            "claim_support_verified": False,
        }
