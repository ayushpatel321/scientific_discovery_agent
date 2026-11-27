import json

import pymupdf as fitz
import pytest

import akanksha_module.pdf_parser as pdf_parser
from akanksha_module.pdf_parser import (
    extract_statistical_findings,
    extract_table_statistical_findings,
    parse_research_paper,
    save_results,
)
from akanksha_module.main import run_pipeline


def create_pdf(path, text=None):
    document = fitz.open()
    if text is not None:
        page = document.new_page()
        page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def create_pdf_with_table(path):
    document = fitz.open()
    page = document.new_page()
    x_positions = [50, 180, 280, 430]
    y_positions = [80, 110, 140]
    for x_position in x_positions:
        page.draw_line(
            (x_position, y_positions[0]),
            (x_position, y_positions[-1]),
            color=(0, 0, 0),
        )
    for y_position in y_positions:
        page.draw_line(
            (x_positions[0], y_position),
            (x_positions[-1], y_position),
            color=(0, 0, 0),
        )

    cells = [
        ["Outcome", "P-value", "95% CI"],
        ["Primary outcome", "0.032", "1.2-3.4"],
    ]
    for row_index, row in enumerate(cells):
        for column_index, value in enumerate(row):
            page.insert_text(
                (x_positions[column_index] + 4, y_positions[row_index] + 20),
                value,
                fontsize=8,
            )
    document.save(path)
    document.close()
    return path


def test_extracts_page_text_and_statistics(tmp_path):
    pdf_path = create_pdf(
        tmp_path / "study.pdf",
        "The treatment effect was significant (p = 0.03), 95% CI [1.2, 3.4].",
    )

    result = parse_research_paper(pdf_path)

    assert result["status"] == "success"
    assert result["pages"][0]["page"] == 1
    assert "treatment effect" in result["pages"][0]["text"]
    assert result["statistical_findings"][0]["type"] == "p_value"
    assert result["statistical_findings"][0]["page"] == 1
    assert "p = 0.03" in result["p_values"]
    assert result["confidence_intervals"] == ["95% CI [1.2, 3.4]"]


def test_p_value_formats_do_not_match_unlabeled_numbers():
    findings = extract_statistical_findings(
        "p < 0.05; p = .001; p = 1.4; Pdrop = 0.1; sample size was 42."
    )

    assert [item["value"] for item in findings] == ["0.05", ".001", "1.4"]
    assert len(findings) == 3


@pytest.mark.parametrize(
    "expression, expected_operator, expected_value",
    [
        ("p = 0.032", "=", "0.032"),
        ("P-value: 0.001", "=", "0.001"),
        ("p < .05", "<", ".05"),
        ("p ≤ 0.01", "≤", "0.01"),
    ],
)
def test_supported_p_value_text_formats(expression, expected_operator, expected_value):
    findings = extract_statistical_findings(
        "Figure 2 caption reports " + expression + " for the primary outcome.",
        page_number=6,
    )

    assert len(findings) == 1
    assert findings[0]["type"] == "p_value"
    assert findings[0]["operator"] == expected_operator
    assert findings[0]["value"] == expected_value
    assert findings[0]["page"] == 6
    assert "Figure 2 caption" in findings[0]["context"]
    assert findings[0]["source"] == "page_text"


@pytest.mark.parametrize(
    "expression, expected_level, expected_lower, expected_upper",
    [
        ("95% CI: 1.2–3.4", 95, "1.2", "3.4"),
        ("95% CI [1.2, 3.4]", 95, "1.2", "3.4"),
        ("CI = (0.25, 0.75)", None, "0.25", "0.75"),
    ],
)
def test_supported_confidence_interval_text_formats(
    expression, expected_level, expected_lower, expected_upper
):
    findings = extract_statistical_findings(
        "Figure 3 caption; treatment estimate, " + expression + ".",
        page_number=7,
    )

    interval = next(item for item in findings if item["type"] == "confidence_interval")
    assert interval["confidence_level"] == expected_level
    assert interval["lower"] == expected_lower
    assert interval["upper"] == expected_upper
    assert interval["page"] == 7
    assert "Figure 3 caption" in interval["context"]


def test_table_headers_associate_statistical_values_with_rows():
    tables = [{
        "page": 4,
        "data": [
            ["Outcome", "P-value", "95% CI"],
            ["Primary outcome", "0.032", "1.2–3.4"],
            ["Secondary outcome", "<0.05", "[0.25, 0.75]"],
        ],
    }, {
        "page": 5,
        "data": [
            ["Outcome", "95% CI lower", "95% CI upper"],
            ["Primary outcome", "1.2", "3.4"],
        ],
    }]

    findings = extract_table_statistical_findings(tables)

    p_values = [item for item in findings if item["type"] == "p_value"]
    intervals = [
        item for item in findings if item["type"] == "confidence_interval"
    ]
    assert [item["operator"] for item in p_values] == ["=", "<"]
    assert [item["value"] for item in p_values] == ["0.032", "0.05"]
    assert [item["lower"] for item in intervals] == ["1.2", "0.25", "1.2"]
    assert [item["upper"] for item in intervals] == ["3.4", "0.75", "3.4"]
    assert [item["page"] for item in findings] == [4, 4, 4, 4, 5]
    assert all(item["source"] == "table" for item in findings)
    assert "Primary outcome" in p_values[0]["context"]
    assert "95% CI" in intervals[0]["context"]


def test_unlabeled_table_numbers_are_not_statistical_findings():
    findings = extract_table_statistical_findings([{
        "page": 2,
        "data": [
            ["Group", "Sample size", "Estimate"],
            ["Control", "42", "1.2"],
        ],
    }])

    assert findings == []


def test_pdf_result_includes_table_statistics_with_provenance(tmp_path, monkeypatch):
    pdf_path = create_pdf(tmp_path / "table.pdf", "Table 1. Study results.")
    monkeypatch.setattr(
        pdf_parser,
        "extract_tables",
        lambda path: [{
            "page": 1,
            "data": [
                ["Outcome", "P-value", "95% CI"],
                ["Primary outcome", "0.032", "1.2–3.4"],
            ],
        }],
    )

    result = parse_research_paper(pdf_path)

    assert result["p_values"] == ["p = 0.032"]
    assert result["confidence_intervals"] == ["95% CI: 1.2–3.4"]
    assert all(item["page"] == 1 for item in result["statistical_findings"])
    assert all(item["source"] == "table" for item in result["statistical_findings"])
    assert all("Primary outcome" in item["context"] for item in result["statistical_findings"])


def test_pdfplumber_table_values_are_parsed_from_generated_pdf(tmp_path):
    pdf_path = create_pdf_with_table(tmp_path / "real_table.pdf")

    result = parse_research_paper(pdf_path)

    assert result["tables"]
    assert result["p_values"] == ["p = 0.032"]
    assert result["confidence_intervals"] == ["95% CI: 1.2-3.4"]
    assert all(item["source"] == "table" for item in result["statistical_findings"])
    assert all(item["page"] == 1 for item in result["statistical_findings"])


def test_caption_statistics_keep_page_and_context_in_pdf_result(tmp_path):
    pdf_path = create_pdf(
        tmp_path / "caption.pdf",
        "Figure 2. Primary outcome: P-value: 0.001; 95% CI: 1.2–3.4.",
    )

    result = parse_research_paper(pdf_path)

    assert len(result["statistical_findings"]) == 2
    assert all(item["page"] == 1 for item in result["statistical_findings"])
    assert all("Figure 2." in item["context"] for item in result["statistical_findings"])


def test_missing_pdf_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        parse_research_paper(tmp_path / "missing.pdf")


def test_corrupt_pdf_returns_error_result(tmp_path):
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"this is not a PDF")

    result = parse_research_paper(pdf_path)

    assert result["status"] == "error"
    assert result["errors"][0]["stage"] == "pdf_open"


def test_empty_pdf_is_reported_without_crashing(tmp_path):
    document = fitz.open()
    document.new_page()
    pdf_path = tmp_path / "empty.pdf"
    document.save(pdf_path)
    document.close()

    result = parse_research_paper(pdf_path)

    assert result["status"] == "success"
    assert result["total_pages"] == 1
    assert result["warnings"]


def test_save_results_writes_json(tmp_path):
    destination = tmp_path / "nested" / "report.json"
    save_results({"status": "success", "pages": []}, destination)

    assert json.loads(destination.read_text(encoding="utf-8"))["status"] == "success"


def test_malformed_p_value_token_is_preserved_for_critic():
    findings = extract_statistical_findings("The result reported p = NaN.")

    assert findings
    assert findings[0]["value"].lower() == "nan"


def test_parser_preserves_malformed_explicit_statistics_for_critic():
    findings = extract_statistical_findings(
        "Malformed p = banana; malformed 95% CI [1.2, ]."
    )

    p_value = next(item for item in findings if item["type"] == "p_value")
    interval = next(
        item for item in findings if item["type"] == "confidence_interval"
    )
    assert p_value["value"] == "banana"
    assert interval["lower"] is None
    assert interval["upper"] is None


def test_unclosed_ci_delimiter_is_not_accepted_as_valid_interval():
    findings = extract_statistical_findings("The result has 95% CI [1.2, 3.4.")

    interval = next(item for item in findings if item["type"] == "confidence_interval")
    assert interval["malformed"] is True
    assert interval["lower"] is None


def test_pipeline_saves_combined_json_report(tmp_path):
    pdf_path = create_pdf(tmp_path / "study.pdf", "The outcome had p = 0.02.")
    report_path = tmp_path / "output" / "report.json"

    report = run_pipeline(
        pdf_path,
        output_path=report_path,
        charts_dir=tmp_path / "charts",
    )

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert saved_report["pdf"]["p_values"] == ["p = 0.02"]
    assert "statistical_critic" in saved_report
    assert "figures" in saved_report
