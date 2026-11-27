
from rag.citation_validator import CitationValidator


def sample_sources():
    return [
        {
            "paper_id": "12345",
            "title": "AI in Healthcare",
            "source": "pubmed",
            "paper_url":
                "https://pubmed.ncbi.nlm.nih.gov/12345/",
            "doi": "10.1000/example",
        }
    ]


def test_valid_citation():
    validator = CitationValidator()

    result = validator.validate(
        "AI supports diagnosis [Source 1].",
        sample_sources()
    )

    assert result["is_valid"] is True
    assert result["total_citations"] == 1


def test_invalid_citation():
    validator = CitationValidator()

    result = validator.validate(
        "This was demonstrated [Source 9].",
        sample_sources()
    )

    assert result["is_valid"] is False
    assert result["invalid_citations"] == [9]


def test_missing_citations():
    validator = CitationValidator()

    result = validator.validate(
        "AI is used in medical research.",
        sample_sources()
    )

    assert result["is_valid"] is False
    assert result["total_citations"] == 0


def test_missing_source_url():
    validator = CitationValidator()
    sources = sample_sources()
    sources[0]["paper_url"] = ""

    result = validator.validate(
        "Medical AI research [Source 1].",
        sources
    )

    assert result["is_valid"] is False
    assert result["metadata_warnings"]
