"""Run the PDF, figure, and statistical-critic stages as one local pipeline."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

if __package__:
    from .chart_parser import extract_charts
    from .critic_agent import validate_findings
    from .pdf_parser import parse_research_paper
else:
    from chart_parser import extract_charts
    from critic_agent import validate_findings
    from pdf_parser import parse_research_paper

PdfPath = Union[str, Path]


def save_report(report: Dict[str, Any], output_path: PdfPath) -> None:
    """Save a JSON report, creating its parent folder if needed."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2, ensure_ascii=False)


def run_pipeline(
    pdf_path: PdfPath,
    output_path: Optional[PdfPath] = None,
    charts_dir: Optional[PdfPath] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Parse a research PDF and return/save a combined JSON-compatible report."""
    module_dir = Path(__file__).parent
    report_path = Path(output_path) if output_path else (
        module_dir / "output" / "research_output.json"
    )
    pdf_result = parse_research_paper(pdf_path)
    chart_result = extract_charts(
        pdf_path,
        output_dir=charts_dir or (module_dir / "output" / "charts"),
    )
    critic_result = validate_findings(
        pdf_result["statistical_findings"], alpha=alpha
    )

    statuses = (pdf_result["status"], chart_result["status"])
    overall_status = (
        "error" if "error" in statuses
        else "partial" if "partial" in statuses
        else "success"
    )
    report = {
        "status": overall_status,
        "source_file": str(pdf_path),
        "pdf": pdf_result,
        "figures": chart_result,
        "statistical_critic": critic_result,
    }
    save_report(report, report_path)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract research PDF text, tables, figures, and statistics."
    )
    parser.add_argument("pdf_path", help="Path to the research PDF")
    parser.add_argument(
        "--output",
        help="Report JSON path (default: akanksha_module/output/research_output.json)",
    )
    parser.add_argument(
        "--charts-dir",
        help="Figure output directory (default: akanksha_module/output/charts)",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    arguments = parser.parse_args()

    try:
        report = run_pipeline(
            arguments.pdf_path,
            output_path=arguments.output,
            charts_dir=arguments.charts_dir,
            alpha=arguments.alpha,
        )
    except FileNotFoundError as error:
        report_path = Path(arguments.output) if arguments.output else (
            Path(__file__).parent / "output" / "research_output.json"
        )
        report = {
            "status": "error",
            "source_file": arguments.pdf_path,
            "error": str(error),
        }
        save_report(report, report_path)
        print("Could not read the input PDF: {}".format(error))
        return 1

    print("Pipeline status: {}".format(report["status"]))
    print("Report saved to: {}".format(report["report_path"]))
    return 0 if report["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())