# Autonomous Scientific Discovery Agent — `akanksha_module`

This folder contains the scientific-PDF work for the team project. It provides
three focused components and a small pipeline that can also be called from the
main multi-agent application.

## My responsibilities

1. **Scientific PDF parsing** — page-wise text, tables, p-values, and confidence
   intervals.
2. **Research chart and figure extraction** — embedded PDF images and page
   renderings for vector artwork.
3. **Statistical Critic Agent** — rule-based checks of p-values, confidence
   intervals, and carefully matched p-value/interval pairs.

## Features

- PyMuPDF reads page text and extracts embedded images; pdfplumber extracts
  tables.
- Statistical results retain the source page, raw expression, and nearby text.
  Common forms such as `p = 0.032`, `P-value: 0.001`, `p < .05`,
  `p ≤ 0.01`, `95% CI: 1.2–3.4`, `95% CI [1.2, 3.4]`, and
  `CI = (0.25, 0.75)` are recognized.
- Page text, including selectable figure captions, is scanned for explicitly
  labeled statistics. Table rows are also scanned for labeled expressions and
  for numeric values under explicit `p-value` or `CI` column headers. A table
  CI can be a range in one cell or bounds in separate lower/upper CI columns.
  Table findings include their page, table/row numbers, and header/row context.
- PDF opening, text extraction, table extraction, and figure extraction report
  errors in their results. A missing input path raises `FileNotFoundError`.
- Duplicate embedded images are written once and record the pages on which they
  occur. Pages with vector drawings and no embedded image are rendered to PNG.
- The critic checks p-values against the configurable alpha (default `0.05`),
  validates interval bounds, and checks for null-value crossing when the effect
  measure is known. Each result includes status, severity, explanation, and a
  suggested action.
- Consistency comparisons run only when outcome, population, estimate, method,
  and a compatible confidence level are explicitly available and match.
  Warnings request human review; they do not declare a paper wrong.

## Folder structure

```text
akanksha_module/
├── pdf_parser.py
├── chart_parser.py
├── critic_agent.py
├── main.py
├── requirements.txt
├── README.md
├── tests/
│   ├── test_pdf_parser.py
│   ├── test_chart_parser.py
│   └── test_critic_agent.py
├── sample_papers/
└── output/
    └── charts/                 # Created as needed
```

## Installation

From this directory, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The module uses PyMuPDF, pdfplumber, pandas, NumPy, SciPy, Pillow,
opencv-python, and pytest. pandas, NumPy, SciPy, and OpenCV are included to
match the project requirements; the current extraction logic does not claim
chart digitization.

## Run the module

From the repository root, pass the path to a local scientific PDF:

```powershell
python .\akanksha_module\main.py .\akanksha_module\sample_papers\sample.pdf
```

Optional output controls:

```powershell
python .\akanksha_module\main.py .\paper.pdf `
  --output .\akanksha_module\output\research_output.json `
  --charts-dir .\akanksha_module\output\charts `
  --alpha 0.05
```

The default combined JSON report is written to
`akanksha_module/output/research_output.json`. Extracted images and rendered
vector-art pages are written to `akanksha_module/output/charts/`.

## Example report

The pipeline report has this general shape (paths and context shortened):

```json
{
  "status": "success",
  "source_file": "study.pdf",
  "pdf": {
    "file_name": "study.pdf",
    "status": "success",
    "total_pages": 1,
    "pages": [{"page": 1, "text": "The treatment effect was p = 0.03 ..."}],
    "tables": [],
    "p_values": ["p = 0.03"],
    "confidence_intervals": ["95% CI [1.2, 3.4]"],
    "statistical_findings": [
      {
        "type": "p_value",
        "raw": "p = 0.03",
        "operator": "=",
        "value": "0.03",
        "page": 1,
        "context": "The treatment effect was p = 0.03 ..."
      }
    ],
    "errors": [],
    "warnings": []
  },
  "figures": {
    "status": "success",
    "figures": [
      {
        "page": 1,
        "pages": [1],
        "filename": "page_001_image_001.png",
        "path": "output/charts/page_001_image_001.png",
        "width": 600,
        "height": 400,
        "source": "embedded_image",
        "xref": 12
      }
    ],
    "errors": [],
    "warnings": []
  },
  "statistical_critic": {
    "status": "completed",
    "alpha": 0.05,
    "results": [
      {
        "status": "valid",
        "finding": "p = 0.03",
        "severity": "info",
        "explanation": "The expression is within the valid p-value range; the result meets the alpha=0.05 significance threshold.",
        "suggested_action": "Confirm the test, outcome, and alpha level in the original analysis."
      }
    ]
  }
}
```

## Run tests

From the repository root:

```powershell
python -m pytest .\akanksha_module\tests -q
```

Tests generate small PDFs and images locally with PyMuPDF and Pillow. No
internet access or downloaded papers are needed.

## Integrate with the team application

Call the pipeline from Python and use the returned dictionary as the agent
handoff payload:

```python
from akanksha_module.main import run_pipeline

report = run_pipeline(
    "path/to/paper.pdf",
    output_path="akanksha_module/output/research_output.json",
    charts_dir="akanksha_module/output/charts",
    alpha=0.05,
)
```

For finer integration, call the stages directly:

```python
from akanksha_module.pdf_parser import parse_research_paper
from akanksha_module.chart_parser import extract_charts
from akanksha_module.critic_agent import validate_findings

parsed = parse_research_paper("path/to/paper.pdf")
figures = extract_charts("path/to/paper.pdf")
critique = validate_findings(parsed["statistical_findings"], alpha=0.05)
```

The PDF parser returns `statistical_findings` as structured dictionaries and
also preserves `p_values` and `confidence_intervals` as raw-string lists for
simple consumers. Critic warnings should be presented as review prompts to a
human or downstream agent, not as authoritative statistical conclusions.

## Known limitations

- Scanned PDFs may have no selectable text; OCR is not implemented.
- Tables and layout reading vary with PDF quality and layout.
- Vector fallback renders an entire page containing drawings. It does not
  isolate a chart from surrounding page content.
- Embedded images are extracted, but plotted points, axes, and series values
  are **not digitized**.
- Statistical pattern matching finds explicit labels and cannot infer missing
  study design, test assumptions, outcomes, or metadata reliably.
- Table values are inferred only from explicit p-value or CI headers. Complex
  multi-level or badly extracted tables may still need manual review. A caption
  is searchable only when its text is selectable in the PDF.
- Null-value checks use `0` for known additive measures and `1` for known ratio
  measures. Unknown measures are not assigned a null value.
- A p-value and confidence interval are compared only when all matching keys
  (outcome, population, estimate, method) are provided and the interval's
  confidence level corresponds to the selected alpha. Even then, apparent
  disagreement may be due to rounding or different valid methods.
- This is a transparent rule-based helper, not a substitute for expert
  statistical review or a claim that a publication is incorrect.
- The bundled sample is a machine-learning paper rather than a statistical
  results paper. It has no explicit p-value or confidence-interval findings;
  numeric values and model labels such as `Pdrop` are intentionally not treated
  as reported statistical results.