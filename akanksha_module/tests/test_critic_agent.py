from akanksha_module.critic_agent import (
    validate_confidence_interval,
    validate_findings,
    validate_p_value,
)


def test_valid_p_value_reports_significance():
    result = validate_p_value({"type": "p_value", "raw": "p = 0.03", "value": "0.03", "operator": "="})

    assert result["status"] == "valid"
    assert "meets" in result["explanation"]


def test_invalid_p_value_outside_zero_to_one():
    result = validate_p_value({"type": "p_value", "raw": "p = 1.2", "value": "1.2", "operator": "="})

    assert result["status"] == "invalid"
    assert "0 to 1" in result["explanation"]


def test_malformed_p_value_is_flagged():
    assert validate_p_value("p = not-a-number")["status"] == "invalid"


def test_inequality_p_value_is_distinguished():
    significant = validate_p_value("p < 0.05")
    not_significant = validate_p_value("p > 0.05")

    assert "meets" in significant["explanation"]
    assert "does not meet" in not_significant["explanation"]


def test_critic_independently_validates_known_reported_formats():
    p_value = validate_p_value("P-value: 0.001")
    interval = validate_confidence_interval("95% CI: 1.2–3.4")

    assert p_value["status"] == "valid"
    assert "meets" in p_value["explanation"]
    assert interval["status"] == "valid"
    assert "ordered and finite" in interval["explanation"]


def test_valid_ci_reports_when_it_crosses_additive_null():
    result = validate_confidence_interval({
        "type": "confidence_interval",
        "raw": "95% CI [-0.2, 0.4]",
        "confidence_level": 95,
        "lower": "-0.2",
        "upper": "0.4",
        "effect_measure": "difference",
    })

    assert result["status"] == "valid"
    assert "crosses the null value 0.0" in result["explanation"]


def test_ci_for_ratio_uses_null_of_one():
    result = validate_confidence_interval({
        "type": "confidence_interval",
        "raw": "95% CI [0.8, 1.2]",
        "confidence_level": 95,
        "lower": "0.8",
        "upper": "1.2",
        "effect_measure": "risk_ratio",
    })

    assert "crosses the null value 1.0" in result["explanation"]


def test_reversed_ci_is_invalid():
    result = validate_confidence_interval({
        "type": "confidence_interval",
        "raw": "95% CI [3, 1]",
        "confidence_level": 95,
        "lower": "3",
        "upper": "1",
    })

    assert result["status"] == "invalid"
    assert "lower" in result["explanation"]


def test_missing_ci_bounds_are_invalid():
    assert validate_confidence_interval("95% CI")["status"] == "invalid"


def test_malformed_confidence_level_is_invalid():
    result = validate_confidence_interval({
        "type": "confidence_interval",
        "raw": "unknown% CI [1, 2]",
        "confidence_level": "unknown",
        "lower": "1",
        "upper": "2",
    })

    assert result["status"] == "invalid"


def test_matched_p_value_and_ci_inconsistency_is_a_human_review_warning():
    findings = [
        {
            "type": "p_value",
            "raw": "p = 0.01",
            "operator": "=",
            "value": "0.01",
            "outcome": "blood pressure",
            "population": "adults",
            "estimate": "treatment effect",
            "method": "wald",
        },
        {
            "type": "confidence_interval",
            "raw": "95% CI [0.8, 1.2]",
            "confidence_level": 95,
            "lower": "0.8",
            "upper": "1.2",
            "effect_measure": "risk_ratio",
            "outcome": "blood pressure",
            "population": "adults",
            "estimate": "treatment effect",
            "method": "wald",
        },
    ]

    result = validate_findings(findings)

    consistency_warnings = [
        item for item in result["results"]
        if item["severity"] == "warning"
    ]
    assert consistency_warnings
    assert "not proof of an error" in consistency_warnings[-1]["explanation"]


def test_consistency_not_compared_when_metadata_does_not_match():
    findings = [
        {
            "type": "p_value", "raw": "p = 0.01", "operator": "=",
            "value": "0.01", "outcome": "A", "population": "adults",
            "estimate": "effect", "method": "wald",
        },
        {
            "type": "confidence_interval", "raw": "95% CI [0.8, 1.2]",
            "confidence_level": 95, "lower": "0.8", "upper": "1.2",
            "effect_measure": "risk_ratio", "outcome": "B",
            "population": "adults", "estimate": "effect", "method": "wald",
        },
    ]

    result = validate_findings(findings)

    assert not any(item["severity"] == "warning" for item in result["results"])
