"""Extract page text, tables, and statistical findings from research PDFs."""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pymupdf as fitz
import pdfplumber

PdfPath = Union[str, os.PathLike]

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_P_VALUE_PATTERN = re.compile(
    r"\bp(?:[\s-]*values?)?\s*(?P<operator><=|>=|=|:|<|>|≤|≥)\s*"
    r"(?P<value>" + _NUMBER + r"|NaN|Inf(?:inity)?|NA|[A-Za-z]+)(?![\w]|\.\d)",
    re.IGNORECASE,
)
_CI_PATTERN = re.compile(
    r"\b(?P<label>"
    r"(?:(?P<level>\d{1,3})\s*%\s*(?:confidence\s+interval|CI))"
    r"|(?:(?:CI|confidence\s+interval)\s*(?P<level_after>\d{1,3})\s*%)"
    r"|(?:CI|confidence\s+interval)"
    r")\s*[:=]?\s*"
    r"(?P<opening>[\[(])?\s*(?P<lower>" + _NUMBER + r")\s*"
    r"(?:[,;]|[\u2013\u2014-]|\bto\b)\s*"
    r"(?P<upper>" + _NUMBER + r")\s*(?P<closing>[\])])?",
    re.IGNORECASE,
)
_MALFORMED_CI_PREFIX = re.compile(
    r"\b(?P<label>"
    r"(?:(?P<level>\d{1,3})\s*%\s*(?:confidence\s+interval|CI))"
    r"|(?:(?:CI|confidence\s+interval)\s*(?P<level_after>\d{1,3})\s*%)"
    r"|(?:CI|confidence\s+interval)"
    r")\s*(?:[:=]\s*|[\[(])",
    re.IGNORECASE,
)
_TABLE_P_VALUE_PATTERN = re.compile(
    r"\s*(?P<operator><=|>=|=|<|>|≤|≥)?\s*(?P<value>" + _NUMBER + r")\s*"
)
_TABLE_CI_RANGE_PATTERN = re.compile(
    r"\s*[\[(]?\s*(?P<lower>" + _NUMBER + r")\s*"
    r"(?:[,;]|[\u2013\u2014-]|\bto\b)\s*"
    r"(?P<upper>" + _NUMBER + r")\s*[\])]?\s*",
    re.IGNORECASE,
)
_TABLE_NUMBER_PATTERN = re.compile(r"\s*(?P<value>" + _NUMBER + r")\s*")
_P_VALUE_HEADER_PATTERN = re.compile(
    r"^\s*p(?:\s*[- ]?\s*values?)?(?:\b|$)", re.IGNORECASE
)
_CI_HEADER_PATTERN = re.compile(r"\b(?:CI|confidence\s+interval)\b", re.IGNORECASE)
_CI_LOWER_HEADER_PATTERN = re.compile(r"\blower\b", re.IGNORECASE)
_CI_UPPER_HEADER_PATTERN = re.compile(r"\bupper\b", re.IGNORECASE)
_CONFIDENCE_LEVEL_PATTERN = re.compile(r"\b(\d{1,3})\s*%", re.IGNORECASE)


def _context(text: str, start: int, end: int, radius: int = 100) -> str:
    """Return a short, whitespace-normalized excerpt around a finding."""
    excerpt = text[max(0, start - radius):min(len(text), end + radius)]
    return " ".join(excerpt.split())


def _effect_measure(context: str) -> Optional[str]:
    """Infer a null value only from clearly named ratio or additive measures."""
    lowered = context.lower()
    if re.search(r"\b(?:odds|risk|hazard)\s+ratio\b|\b(?:or|rr|hr)\s*=", lowered):
        return "ratio"
    if re.search(r"\b(?:mean\s+)?difference\b|\bcoefficient\b", lowered):
        return "additive"
    return None


def extract_statistical_findings(
    text: str, page_number: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Find explicit p-value and confidence-interval expressions in text."""
    positioned_findings = []

    for match in _P_VALUE_PATTERN.finditer(text):
        context = _context(text, match.start(), match.end())
        positioned_findings.append((match.start(), {
            "type": "p_value",
            "raw": match.group(0),
            "operator": "=" if match.group("operator") == ":" else match.group("operator"),
            "value": match.group("value"),
            "page": page_number,
            "context": context,
            "source": "page_text",
        }))

    ci_matches = []
    malformed_ci_starts = set()
    for match in _CI_PATTERN.finditer(text):
        context = _context(text, match.start(), match.end())
        level = match.group("level") or match.group("level_after")
        opening = match.group("opening")
        closing = match.group("closing")
        valid_delimiters = (
            (opening is None and closing is None)
            or (opening == "[" and closing == "]")
            or (opening == "(" and closing == ")")
        )
        if not valid_delimiters:
            malformed_ci_starts.add(match.start())
            positioned_findings.append((match.start(), {
                "type": "confidence_interval",
                "raw": match.group(0),
                "confidence_level": int(level) if level else None,
                "lower": None,
                "upper": None,
                "page": page_number,
                "context": context,
                "source": "page_text",
                "malformed": True,
            }))
            continue
        ci_matches.append(match)
        measure = _effect_measure(context)
        finding: Dict[str, Any] = {
            "type": "confidence_interval",
            "raw": match.group(0),
            "confidence_level": int(level) if level else None,
            "lower": match.group("lower"),
            "upper": match.group("upper"),
            "page": page_number,
            "context": context,
            "source": "page_text",
        }
        if measure:
            finding["effect_measure"] = measure
        positioned_findings.append((match.start(), finding))

    for match in _MALFORMED_CI_PREFIX.finditer(text):
        if (
            match.start() in malformed_ci_starts
            or any(valid.start() <= match.start() < valid.end() for valid in ci_matches)
        ):
            continue
        line_end = text.find("\n", match.end())
        end = min(len(text), match.end() + 80)
        if line_end >= 0:
            end = min(end, line_end)
        raw = text[match.start():end].strip().rstrip(" ,;.")
        level = match.group("level") or match.group("level_after")
        context = _context(text, match.start(), end)
        positioned_findings.append((match.start(), {
            "type": "confidence_interval",
            "raw": raw,
            "confidence_level": int(level) if level else None,
            "lower": None,
            "upper": None,
            "page": page_number,
            "context": context,
            "source": "page_text",
            "malformed": True,
        }))

    return [
        finding for _, finding in sorted(positioned_findings, key=lambda item: item[0])
    ]


def extract_pdf_text(pdf_path: PdfPath) -> List[Dict[str, Any]]:
    """Extract text from each page, retaining one-based page numbers."""
    pages = []
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            pages.append({"page": page_number, "text": page.get_text("text")})
    return pages


def extract_tables(pdf_path: PdfPath) -> List[Dict[str, Any]]:
    """Extract tables with pdfplumber and include the source page number."""
    extracted_tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables() or []:
                extracted_tables.append({"page": page_number, "data": table})
    return extracted_tables


def extract_table_statistical_findings(
    tables: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Find labeled statistics in table text and in explicitly labeled columns."""
    findings = []
    seen = set()

    for table_number, table in enumerate(tables, start=1):
        rows = table.get("data") or []
        page_number = table.get("page")
        if not isinstance(rows, list):
            continue

        header_index = None
        header = []
        p_columns = []
        ci_columns = []
        ci_lower_columns = []
        ci_upper_columns = []
        for row_index, row in enumerate(rows[:3]):
            if not isinstance(row, (list, tuple)):
                continue
            row_headers = [_table_cell_text(cell) for cell in row]
            row_p_columns = [
                index for index, cell in enumerate(row_headers)
                if _P_VALUE_HEADER_PATTERN.match(cell)
            ]
            row_ci_columns = [
                index for index, cell in enumerate(row_headers)
                if _CI_HEADER_PATTERN.search(cell)
            ]
            row_ci_lower_columns = [
                index for index, cell in enumerate(row_headers)
                if _CI_HEADER_PATTERN.search(cell)
                and _CI_LOWER_HEADER_PATTERN.search(cell)
            ]
            row_ci_upper_columns = [
                index for index, cell in enumerate(row_headers)
                if _CI_HEADER_PATTERN.search(cell)
                and _CI_UPPER_HEADER_PATTERN.search(cell)
            ]
            if row_p_columns or row_ci_columns:
                header_index = row_index
                header = row_headers
                p_columns = row_p_columns
                ci_columns = row_ci_columns
                ci_lower_columns = row_ci_lower_columns
                ci_upper_columns = row_ci_upper_columns
                break

        for row_index, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                continue
            cells = [_table_cell_text(cell) for cell in row]
            if not any(cells):
                continue
            context_parts = []
            if header:
                context_parts.append("Table headers: {}".format(" | ".join(header)))
            context_parts.append("Table row: {}".format(" | ".join(cells)))
            table_context = " ; ".join(context_parts)

            inline = extract_statistical_findings(
                " | ".join(cells), page_number
            )
            for finding in inline:
                finding["source"] = "table"
                finding["table_number"] = table_number
                finding["row_number"] = row_index + 1
                finding["context"] = table_context
                _append_unique_table_finding(findings, seen, finding)

            if header_index is None or row_index <= header_index:
                continue

            for column_index in p_columns:
                if column_index >= len(cells):
                    continue
                cell = cells[column_index]
                if _P_VALUE_PATTERN.search(cell):
                    continue
                match = _TABLE_P_VALUE_PATTERN.fullmatch(cell)
                if not match:
                    continue
                operator = match.group("operator") or "="
                value = match.group("value")
                finding = {
                    "type": "p_value",
                    "raw": "p {} {}".format(operator, value),
                    "operator": operator,
                    "value": value,
                    "page": page_number,
                    "context": table_context,
                    "source": "table",
                    "table_number": table_number,
                    "row_number": row_index + 1,
                }
                _append_unique_table_finding(findings, seen, finding)

            for column_index in ci_columns:
                if column_index >= len(cells):
                    continue
                cell = cells[column_index]
                match = _TABLE_CI_RANGE_PATTERN.fullmatch(cell)
                if not match:
                    continue
                level_match = _CONFIDENCE_LEVEL_PATTERN.search(header[column_index])
                level = int(level_match.group(1)) if level_match else None
                finding = {
                    "type": "confidence_interval",
                    "raw": "{}: {}".format(header[column_index], cell),
                    "confidence_level": level,
                    "lower": match.group("lower"),
                    "upper": match.group("upper"),
                    "page": page_number,
                    "context": table_context,
                    "source": "table",
                    "table_number": table_number,
                    "row_number": row_index + 1,
                }
                measure = _effect_measure(table_context)
                if measure:
                    finding["effect_measure"] = measure
                _append_unique_table_finding(findings, seen, finding)

            for lower_column in ci_lower_columns:
                for upper_column in ci_upper_columns:
                    if lower_column >= len(cells) or upper_column >= len(cells):
                        continue
                    lower_match = _TABLE_NUMBER_PATTERN.fullmatch(cells[lower_column])
                    upper_match = _TABLE_NUMBER_PATTERN.fullmatch(cells[upper_column])
                    if not lower_match or not upper_match:
                        continue
                    lower_level_match = _CONFIDENCE_LEVEL_PATTERN.search(
                        header[lower_column]
                    )
                    upper_level_match = _CONFIDENCE_LEVEL_PATTERN.search(
                        header[upper_column]
                    )
                    lower_level = (
                        int(lower_level_match.group(1))
                        if lower_level_match else None
                    )
                    upper_level = (
                        int(upper_level_match.group(1))
                        if upper_level_match else None
                    )
                    if (
                        lower_level is not None
                        and upper_level is not None
                        and lower_level != upper_level
                    ):
                        continue
                    level = (
                        lower_level if lower_level is not None else upper_level
                    )
                    lower = lower_match.group("value")
                    upper = upper_match.group("value")
                    label = "{}% CI".format(level) if level else "CI"
                    finding = {
                        "type": "confidence_interval",
                        "raw": "{}: {}, {}".format(label, lower, upper),
                        "confidence_level": level,
                        "lower": lower,
                        "upper": upper,
                        "page": page_number,
                        "context": table_context,
                        "source": "table",
                        "table_number": table_number,
                        "row_number": row_index + 1,
                    }
                    measure = _effect_measure(table_context)
                    if measure:
                        finding["effect_measure"] = measure
                    _append_unique_table_finding(findings, seen, finding)

    return findings


def _table_cell_text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _append_unique_table_finding(
    findings: List[Dict[str, Any]],
    seen: set,
    finding: Dict[str, Any],
) -> None:
    """Avoid counting the same cell twice when both header and text patterns match."""
    if finding["type"] == "p_value":
        value_key = (finding.get("operator"), finding.get("value"))
    else:
        value_key = (
            finding.get("confidence_level"),
            finding.get("lower"),
            finding.get("upper"),
        )
    key = (
        finding.get("page"),
        finding.get("table_number"),
        finding.get("row_number"),
        finding["type"],
        value_key,
    )
    if key not in seen:
        findings.append(finding)
        seen.add(key)


def extract_p_values(text: str) -> List[str]:
    """Return raw, explicitly labeled p-value expressions."""
    return [
        match.group(0)
        for match in _P_VALUE_PATTERN.finditer(text)
    ]


def extract_confidence_intervals(text: str) -> List[str]:
    """Return raw confidence-interval expressions."""
    return [
        match.group(0)
        for match in _CI_PATTERN.finditer(text)
    ]


def _base_result(pdf_path: PdfPath) -> Dict[str, Any]:
    return {
        "file_name": os.path.basename(os.fspath(pdf_path)),
        "status": "success",
        "total_pages": 0,
        "pages": [],
        "tables": [],
        "p_values": [],
        "confidence_intervals": [],
        "statistical_findings": [],
        "errors": [],
        "warnings": [],
    }


def parse_research_paper(pdf_path: PdfPath) -> Dict[str, Any]:
    """Parse a PDF, returning partial results and explicit errors when possible.

    A missing path raises ``FileNotFoundError``. Invalid or damaged PDFs return
    an error result so an integrating application can still report the failure.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError("PDF not found: {}".format(path))

    result = _base_result(path)
    try:
        with fitz.open(path) as document:
            result["total_pages"] = len(document)
            for page_number, page in enumerate(document, start=1):
                try:
                    text = page.get_text("text")
                    result["pages"].append({"page": page_number, "text": text})
                    result["statistical_findings"].extend(
                        extract_statistical_findings(text, page_number)
                    )
                except Exception as error:
                    result["errors"].append({
                        "stage": "text_extraction",
                        "page": page_number,
                        "message": str(error),
                    })
    except Exception as error:
        result["status"] = "error"
        result["errors"].append({
            "stage": "pdf_open",
            "message": str(error),
        })
        return result

    if result["total_pages"] == 0:
        result["warnings"].append("The PDF contains no pages.")
    elif not any(page["text"].strip() for page in result["pages"]):
        result["warnings"].append(
            "No selectable text was extracted; the PDF may be image-only."
        )

    try:
        result["tables"] = extract_tables(path)
    except Exception as error:
        result["errors"].append({
            "stage": "table_extraction",
            "message": str(error),
        })
    result["statistical_findings"].extend(
        extract_table_statistical_findings(result["tables"])
    )

    result["p_values"] = [
        finding["raw"] for finding in result["statistical_findings"]
        if finding["type"] == "p_value"
    ]
    result["confidence_intervals"] = [
        finding["raw"] for finding in result["statistical_findings"]
        if finding["type"] == "confidence_interval"
    ]
    if result["errors"]:
        result["status"] = "partial" if result["pages"] else "error"
    return result


def save_results(result: Dict[str, Any], output_path: PdfPath) -> None:
    """Write a JSON-compatible result to disk, creating its parent directory."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse a scientific PDF.")
    parser.add_argument("pdf_path", help="Path to the research PDF")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).parent / "output" / "research_output.json"),
        help="Where to save the JSON result",
    )
    arguments = parser.parse_args()
    parsed = parse_research_paper(arguments.pdf_path)
    save_results(parsed, arguments.output)
    print("Parsing status: {}".format(parsed["status"]))
    print("Saved report to: {}".format(arguments.output))
