"""Akanksha Module — PDF parsing, figure extraction, and statistical critique."""

from .main import run_pipeline
from .pdf_parser import parse_research_paper
from .chart_parser import extract_charts
from .critic_agent import validate_findings, run_critic

__all__ = [
    "run_pipeline",
    "parse_research_paper",
    "extract_charts",
    "validate_findings",
    "run_critic",
]
