from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from distill_abm.eval.doe_full import _fit_anova, analyze_factorial_anova


def test_analyze_factorial_anova_generates_table(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "Case study": ["Fauna", "Fauna", "Grazing", "Grazing"],
            "LLM": ["GPT", "Claude", "GPT", "Claude"],
            "Role": ["Yes", "No", "Yes", "No"],
            "BLEU": [0.4, 0.3, 0.5, 0.45],
            "ROUGE": [0.5, 0.35, 0.55, 0.5],
        }
    )
    source = tmp_path / "anova_input.csv"
    out = tmp_path / "anova_output.csv"
    frame.to_csv(source, index=False)

    result = analyze_factorial_anova(source, out, max_interaction_order=2)

    assert result is not None
    assert out.exists()
    assert "Feature" in result.columns
    assert "BLEU" in result.columns


def test_analyze_factorial_anova_includes_string_dtype_prompt_factors(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "Summarizer": pd.Series(
                ["none", "none", "bart", "bart", "none", "none", "bart", "bart"],
                dtype="string",
            ),
            "Evidence": pd.Series(
                ["plot", "table", "plot", "table", "plot", "table", "plot", "table"],
                dtype="string",
            ),
            "Role": pd.Series(["off", "off", "off", "off", "on", "on", "on", "on"], dtype="string"),
            "Insights": pd.Series(["off", "off", "on", "on", "off", "off", "on", "on"], dtype="string"),
            "Example": pd.Series(["off", "on", "off", "on", "off", "on", "off", "on"], dtype="string"),
            "BLEU": [0.10, 0.20, 0.30, 0.40, 0.15, 0.25, 0.35, 0.45],
        }
    )
    source = tmp_path / "anova_prompt_flags.csv"
    out = tmp_path / "anova_prompt_flags_out.csv"
    frame.to_csv(source, index=False)

    result = analyze_factorial_anova(source, out, max_interaction_order=2)

    assert result is not None
    assert {"Summarizer", "Evidence", "Role", "Insights", "Example"}.issubset(set(result["Feature"]))


def test_analyze_factorial_anova_handles_single_varying_factor(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "Model": ["Qwen", "Qwen", "Qwen", "Qwen"],
            "WithExamples": ["Yes", "No", "Yes", "No"],
            "BLEU": [0.4, 0.2, 0.45, 0.25],
        }
    )
    source = tmp_path / "single_factor_input.csv"
    out = tmp_path / "single_factor_output.csv"
    frame.to_csv(source, index=False)

    result = analyze_factorial_anova(source, out, max_interaction_order=2)

    assert result is not None
    assert out.exists()
    assert "WithExamples" in set(result["Feature"])


def test_analyze_factorial_anova_returns_none_for_unreadable_csv(tmp_path: Path) -> None:
    """Test that analyze_factorial_anova returns None for unreadable CSV path."""
    unreadable_path = tmp_path / "nonexistent.csv"
    output_path = tmp_path / "output.csv"

    result = analyze_factorial_anova(unreadable_path, output_path)

    assert result is None
    # Output file should not be created
    assert not output_path.exists()


def test_analyze_factorial_anova_returns_none_for_invalid_csv_content(tmp_path: Path) -> None:
    """Test that analyze_factorial_anova returns None for invalid CSV content."""
    invalid_csv = tmp_path / "invalid.csv"
    invalid_csv.write_text("not,a,valid,csv\n", encoding="utf-8")
    output_path = tmp_path / "output.csv"

    result = analyze_factorial_anova(invalid_csv, output_path)

    assert result is None


def test_analyze_factorial_anova_returns_none_for_empty_dataframe(tmp_path: Path) -> None:
    """Test that analyze_factorial_anova returns None for empty DataFrame."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("Case study,LLM,Role,BLEU\n", encoding="utf-8")
    output_path = tmp_path / "output.csv"

    result = analyze_factorial_anova(empty_csv, output_path)

    assert result is None


def test_analyze_factorial_anova_returns_none_for_missing_factors_or_metrics(tmp_path: Path) -> None:
    """Test that analyze_factorial_anova returns None when no factors or metrics identified."""
    # DataFrame with no numeric columns (metrics)
    frame = pd.DataFrame(
        {
            "Case study": ["Fauna", "Grazing"],
            "LLM": ["GPT", "Claude"],
        }
    )
    source = tmp_path / "no_metrics.csv"
    out = tmp_path / "output.csv"
    frame.to_csv(source, index=False)

    result = analyze_factorial_anova(source, out)

    assert result is None


def test_analyze_factorial_anova_returns_none_for_zero_variance_metric(tmp_path: Path) -> None:
    """Test that analyze_factorial_anova returns None when metric has zero variance."""
    frame = pd.DataFrame(
        {
            "Case study": ["Fauna", "Fauna", "Grazing", "Grazing"],
            "LLM": ["GPT", "Claude", "GPT", "Claude"],
            "BLEU": [0.5, 0.5, 0.5, 0.5],  # All same values - zero variance
        }
    )
    source = tmp_path / "zero_variance.csv"
    out = tmp_path / "output.csv"
    frame.to_csv(source, index=False)

    result = analyze_factorial_anova(source, out)

    # Returns None when total sum_sq is 0
    assert result is None or result.empty


def _crossed_design(response: Callable[[str, str, int], float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"A": a, "B": b, "y": response(a, b, replicate)}
            for a in ("low", "high")
            for b in ("x", "y", "z")
            for replicate in range(3)
        ]
    )


def test_main_effect_is_not_counted_again_inside_its_interactions(tmp_path: Path) -> None:
    source = tmp_path / "main_effect_only.csv"
    _crossed_design(lambda a, b, replicate: 10.0 if a == "high" else 0.0).to_csv(source, index=False)

    result = analyze_factorial_anova(source, tmp_path / "out.csv", max_interaction_order=2)

    assert result is not None
    contributions = result.set_index("Feature")["y"]
    assert contributions["A"] == pytest.approx(100.0)
    assert contributions["B"] == pytest.approx(0.0)
    assert contributions["A_AND_B"] == pytest.approx(0.0)


def test_fit_anova_matches_statsmodels_type_two_table() -> None:
    frame = _crossed_design(lambda a, b, replicate: len(a) * ord(b) % 7 + replicate**2 + (a == "high") * 2.5)
    frame = frame.drop(index=[0, 7])  # unbalanced, so Type I, II and III differ

    expected = anova_lm(smf.ols("y ~ C(A) + C(B) + C(A):C(B)", data=frame).fit(), typ=2)["sum_sq"]
    actual = _fit_anova(frame, "y", ["A", "B"], 2)["sum_sq"]

    assert actual.to_dict() == pytest.approx(expected.to_dict())


def test_fit_anova_handles_designs_where_statsmodels_table_is_undefined() -> None:
    saturated = pd.DataFrame({"A": list("aabb"), "B": list("xyxy"), "y": [1.0, 3.0, 2.0, 7.0]})

    sums = _fit_anova(saturated, "y", ["A", "B"], 2)["sum_sq"]

    assert sums.to_dict() == pytest.approx({"C(A)": 6.25, "C(B)": 12.25, "C(A):C(B)": 2.25, "Residual": 0.0})


def test_zero_interaction_order_still_reports_main_effects() -> None:
    frame = _crossed_design(lambda a, b, replicate: 10.0 if a == "high" else 0.0)

    assert _fit_anova(frame, "y", ["A", "B"], 0).index.to_list() == ["C(A)", "C(B)", "Residual"]


def test_inseparable_factors_get_no_contribution_instead_of_dropping_the_metric(tmp_path: Path) -> None:
    source = tmp_path / "confounded.csv"
    pd.DataFrame({"A": ["a", "b"], "B": ["x", "y"], "score": [0.25, 0.5]}).to_csv(source, index=False)

    result = analyze_factorial_anova(source, tmp_path / "out.csv", max_interaction_order=2)

    assert result is not None
    assert result.set_index("Feature")["score"].to_dict() == {"A": 0.0, "B": 0.0, "A_AND_B": 0.0}


def test_fit_anova_accepts_column_names_that_are_not_python_identifiers() -> None:
    frame = pd.DataFrame({"class": ["a", "b", "a", "b"], "1st score %": [0.1, 0.9, 0.2, 0.8]})

    assert _fit_anova(frame, "1st score %", ["class"], 2).loc["C(class)", "sum_sq"] == pytest.approx(0.49)


def test_fit_anova_fails_loudly_without_statsmodels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "statsmodels.regression.linear_model", None)
    frame = pd.DataFrame({"Role": ["Yes", "No", "Yes", "No"], "BLEU": [0.4, 0.3, 0.5, 0.45]})

    with pytest.raises(ImportError):
        _fit_anova(frame, "BLEU", ["Role"], 2)


def test_fit_anova_does_not_hide_runtime_analysis_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "Role": ["Yes", "No", "Yes", "No"],
            "BLEU": [0.4, 0.3, 0.5, 0.45],
        }
    )

    def failing_ols(*args: object, **kwargs: object) -> None:
        raise ValueError("anova failed")

    monkeypatch.setattr("statsmodels.regression.linear_model.OLS", failing_ols)

    with pytest.raises(ValueError, match="anova failed"):
        _fit_anova(frame, "BLEU", ["Role"], 2)
