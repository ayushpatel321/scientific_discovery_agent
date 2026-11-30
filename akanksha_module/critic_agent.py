"""Rule-based review of extracted p-values and confidence intervals.

This critic highlights items that deserve review; it does not judge whether a
paper, analysis, or scientific conclusion is correct.
"""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_P_VALUE_EXPRESSION = re.compile(
    r"\bp(?:[\s-]*values?)?\s*(<=|>=|=|:|<|>|≤|≥)\s*(" + _NUMBER + r")",
    re.IGNORECASE,
)
_CI_RANGE = re.compile(
    r"[\[(]?\s*(?P<lower>" + _NUMBER + r")\s*"
    r"(?:[,;]|[\u2013\u2014-]|\bto\b)\s*"
    r"(?P<upper>" + _NUMBER + r")\s*[\])]?",
    re.IGNORECASE,
)


def _result(
    status: str,
    finding: Any,
    severity: str,
    explanation: str,
    suggested_action: str,
) -> Dict[str, Any]:
    return {
        "status": status,
        "finding": finding,
        "severity": severity,
        "explanation": explanation,
        "suggested_action": suggested_action,
    }


def _p_value_parts(finding: Any) -> Tuple[Optional[str], Any, str]:
    if isinstance(finding, dict):
        operator = finding.get("operator")
        value = finding.get("value")
        if operator and value is not None:
            normalized_operator = "=" if operator == ":" else str(operator)
            return normalized_operator, value, str(finding.get("raw", finding))
        raw = str(finding.get("raw", ""))
    else:
        raw = str(finding)
    match = _P_VALUE_EXPRESSION.search(raw)
    if match:
        operator = "=" if match.group(1) == ":" else match.group(1)
        return operator, match.group(2), raw
    return None, None, raw


def _significance(operator: str, value: float, alpha: float) -> Optional[bool]:
    if operator == "=":
        return value < alpha
    if operator in ("<", "≤"):
        return True if value <= alpha else None
    if operator == "<=":
        return True if value <= alpha else None
    if operator in (">", "≥"):
        return False if value >= alpha else None
    if operator == ">=":
        return False if value >= alpha else None
    return None


def validate_p_value(finding: Any, alpha: float = 0.05) -> Dict[str, Any]:
    """Validate one exact or inequality p-value and assess its significance."""
    operator, raw_value, raw_finding = _p_value_parts(finding)
    if operator is None or raw_value is None:
        return _result(
            "invalid", raw_finding, "warning",
            "The p-value is missing an understood operator or numeric value.",
            "Check the source text and enter an expression such as p = 0.03.",
        )
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return _result(
            "invalid", raw_finding, "warning",
            "The p-value value is not numeric.",
            "Verify the reported value in the paper before interpreting it.",
        )
    if not math.isfinite(value) or not 0 <= value <= 1:
        return _result(
            "invalid", raw_finding, "warning",
            "A p-value or inequality threshold must be a finite number from 0 to 1.",
            "Check for a transcription, parsing, or reporting error.",
        )

    significant = _significance(operator, value, alpha)
    if significant is None:
        meaning = "the inequality alone does not determine significance at alpha={}".format(alpha)
    elif significant:
        meaning = "the result meets the alpha={} significance threshold".format(alpha)
    else:
        meaning = "the result does not meet the alpha={} significance threshold".format(alpha)
    return _result(
        "valid", raw_finding, "info",
        "The expression is within the valid p-value range; {}.".format(meaning),
        "Confirm the test, outcome, and alpha level in the original analysis.",
    )


def _interval_parts(finding: Any) -> Tuple[Any, Any, Any, str]:
    if isinstance(finding, dict):
        lower = finding.get("lower")
        upper = finding.get("upper")
        level = finding.get("confidence_level")
        raw = str(finding.get("raw", finding))
        if finding.get("malformed"):
            return None, None, level, raw
        if lower is None or upper is None:
            match = _CI_RANGE.search(raw)
            if match:
                lower = lower if lower is not None else match.group("lower")
                upper = upper if upper is not None else match.group("upper")
        if level is None:
            match = re.search(r"\b(\d{1,3})\s*%", raw)
            level = int(match.group(1)) if match else None
        return lower, upper, level, raw

    raw = str(finding)
    match = _CI_RANGE.search(raw)
    level_match = re.search(r"\b(\d{1,3})\s*%", raw)
    return (
        match.group("lower") if match else None,
        match.group("upper") if match else None,
        int(level_match.group(1)) if level_match else None,
        raw,
    )


def _null_value(finding: Any) -> Optional[float]:
    if not isinstance(finding, dict):
        return None
    explicit = finding.get("null_value")
    if explicit is not None:
        try:
            value = float(explicit)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None
    measure = str(finding.get("effect_measure", "")).lower().replace("-", "_")
    if measure in ("ratio", "odds_ratio", "risk_ratio", "hazard_ratio", "or", "rr", "hr"):
        return 1.0
    if measure in ("additive", "difference", "mean_difference", "coefficient"):
        return 0.0
    context = str(finding.get("context", "")).lower()
    if re.search(r"\b(?:odds|risk|hazard)\s+ratio\b", context):
        return 1.0
    if re.search(r"\b(?:mean\s+)?difference\b|\bcoefficient\b", context):
        return 0.0
    return None


def validate_confidence_interval(finding: Any) -> Dict[str, Any]:
    """Validate interval bounds and, when known, report whether its null is crossed."""
    lower_raw, upper_raw, level, raw_finding = _interval_parts(finding)
    if lower_raw is None or upper_raw is None:
        return _result(
            "invalid", raw_finding, "warning",
            "The confidence interval is missing numeric lower or upper bounds, or is malformed.",
            "Check the original report and provide both interval endpoints.",
        )
    try:
        lower = float(lower_raw)
        upper = float(upper_raw)
    except (TypeError, ValueError):
        return _result(
            "invalid", raw_finding, "warning",
            "One or both confidence-interval bounds are not numeric.",
            "Verify both bounds against the paper.",
        )
    if not math.isfinite(lower) or not math.isfinite(upper):
        return _result(
            "invalid", raw_finding, "warning",
            "Confidence-interval bounds must be finite numbers.",
            "Check the reported interval and parsing output.",
        )
    if lower > upper:
        return _result(
            "invalid", raw_finding, "warning",
            "The lower confidence-interval bound is greater than the upper bound.",
            "Check whether the endpoints were reversed during reporting or extraction.",
        )
    if level is not None:
        try:
            numeric_level = float(level)
        except (TypeError, ValueError):
            numeric_level = float("nan")
        if not math.isfinite(numeric_level) or not 0 < numeric_level < 100:
            return _result(
                "invalid", raw_finding, "warning",
                "The stated confidence level must be numeric and between 0% and 100%.",
                "Verify the confidence level in the source document.",
            )

    null = _null_value(finding)
    if null is None:
        explanation = "The interval bounds are ordered and finite."
        action = "Confirm the confidence level and effect measure in the original analysis."
    else:
        crosses_null = lower <= null <= upper
        relation = "crosses" if crosses_null else "does not cross"
        explanation = (
            "The interval bounds are ordered and finite, and the interval {} "
            "the null value {} for this effect measure."
        ).format(relation, null)
        action = (
            "Review this interval alongside its estimate, outcome, and analysis method."
        )
    return _result("valid", raw_finding, "info", explanation, action)


def _metadata_matches(p_value: Dict[str, Any], interval: Dict[str, Any]) -> bool:
    required = ("outcome", "population", "estimate", "method")
    for key in required:
        left = str(p_value.get(key, "")).strip().casefold()
        right = str(interval.get(key, "")).strip().casefold()
        if not left or left != right:
            return False
    return True


def _consistency_results(
    findings: List[Any],
    alpha: float,
) -> List[Dict[str, Any]]:
    p_findings = [
        item for item in findings
        if isinstance(item, dict) and item.get("type") == "p_value"
    ]
    intervals = [
        item for item in findings
        if isinstance(item, dict) and item.get("type") == "confidence_interval"
    ]
    results = []
    expected_level = (1 - alpha) * 100

    for p_finding in p_findings:
        for interval in intervals:
            level = interval.get("confidence_level")
            if not _metadata_matches(p_finding, interval):
                continue
            try:
                compatible_level = (
                    level is not None
                    and math.isfinite(float(level))
                    and abs(float(level) - expected_level) <= 0.01
                )
            except (TypeError, ValueError):
                compatible_level = False
            if not compatible_level:
                continue

            p_validation = validate_p_value(p_finding, alpha)
            interval_validation = validate_confidence_interval(interval)
            if p_validation["status"] != "valid" or interval_validation["status"] != "valid":
                continue
            operator, raw_value, _ = _p_value_parts(p_finding)
            try:
                significant = _significance(operator, float(raw_value), alpha)
            except (TypeError, ValueError):
                significant = None
            null = _null_value(interval)
            lower, upper, _, _ = _interval_parts(interval)
            if significant is None or null is None:
                continue
            excludes_null = float(upper) < null or float(lower) > null
            if significant != excludes_null:
                results.append(_result(
                    "warning",
                    {
                        "p_value": p_finding.get("raw", p_finding),
                        "confidence_interval": interval.get("raw", interval),
                    },
                    "warning",
                    "The matched p-value and {}% confidence interval imply different "
                    "significance conclusions for the same declared outcome, population, "
                    "estimate, and method. This can have legitimate explanations and is "
                    "not proof of an error.".format(level),
                    "Have a statistician verify the estimate, test, interval method, "
                    "rounding, and whether both findings refer to the same analysis.",
                ))
    return results


def validate_findings(
    findings: List[Any],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Validate statistical findings and conservatively compare matched pairs."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")

    results = []
    for finding in findings:
        finding_type = finding.get("type") if isinstance(finding, dict) else None
        if finding_type == "confidence_interval" or (
            isinstance(finding, str) and re.search(r"\b(?:CI|confidence interval)\b", finding, re.I)
        ):
            results.append(validate_confidence_interval(finding))
        elif finding_type == "p_value" or (
            isinstance(finding, str) and re.search(r"\bp(?:[\s-]*values?)?\s*(?:=|:|<|>|≤|≥)", finding, re.I)
        ):
            results.append(validate_p_value(finding, alpha))
        else:
            results.append(_result(
                "not_assessed", finding, "info",
                "The finding type is not recognized as a p-value or confidence interval.",
                "Provide a finding with type 'p_value' or 'confidence_interval'.",
            ))

    if not any(
        (isinstance(item, dict) and item.get("type") == "confidence_interval")
        or (isinstance(item, str) and re.search(r"\b(?:CI|confidence interval)\b", item, re.I))
        for item in findings
    ):
        results.append(_result(
            "not_assessed", "confidence intervals", "info",
            "No confidence-interval finding was supplied; interval validation was not possible.",
            "Supply extracted confidence intervals when they are available in the paper.",
        ))

    results.extend(_consistency_results(findings, alpha))
    warnings = sum(item["status"] in ("warning", "invalid") for item in results)
    status = "review" if warnings else "completed"
    return {
        "status": status,
        "alpha": alpha,
        "results": results,
    }


def run_critic(findings: List[Any], alpha: float = 0.05) -> Dict[str, Any]:
    """Public convenience alias for ``validate_findings``."""
    return validate_findings(findings, alpha)