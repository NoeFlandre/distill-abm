"""Full factorial ANOVA analysis for factor contribution inspection."""

from __future__ import annotations

from functools import reduce
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from distill_abm.eval.doe import (
    clean_name,
    clean_statsmodels_feature_name,
    identify_factors_and_metrics,
)


def analyze_factorial_anova(
    csv_path: Path,
    output_csv: Path,
    max_interaction_order: int = 2,
) -> pd.DataFrame | None:
    """Build ANOVA contribution table for factor and interaction effects."""
    frame = _read_input(csv_path)
    if frame is None:
        return None
    prepared = _prepare_columns(frame)
    if prepared is None:
        return None
    clean_df, clean_factors, clean_metrics, reverse_map = prepared
    contributions = _collect_contributions(clean_df, clean_factors, clean_metrics, reverse_map, max_interaction_order)
    if not contributions:
        return None
    result = _finalize_table(contributions, clean_factors, max_interaction_order)
    result.to_csv(output_csv, index=False, float_format="%.8f")
    return result


def _read_input(csv_path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return None


def _prepare_columns(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, str]] | None:
    factors, metrics = identify_factors_and_metrics(frame)
    if not factors or not metrics:
        return None
    mapping = {name: clean_name(name) for name in [*factors, *metrics]}
    reverse_map = {clean: original for original, clean in mapping.items()}
    clean_df = frame.rename(columns=mapping).copy()
    return clean_df, [mapping[name] for name in factors], [mapping[name] for name in metrics], reverse_map


def _collect_contributions(
    frame: pd.DataFrame,
    factors: list[str],
    metrics: list[str],
    reverse_map: dict[str, str],
    max_interaction_order: int,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for metric in metrics:
        metric_rows = _analyze_metric(frame.copy(), metric, factors, max_interaction_order, reverse_map)
        rows.extend(metric_rows)
    return rows


def _analyze_metric(
    frame: pd.DataFrame,
    metric: str,
    factors: list[str],
    max_interaction_order: int,
    reverse_map: dict[str, str],
) -> list[dict[str, float | str]]:
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    analysis = frame.dropna(subset=[metric, *factors]).copy()
    if analysis[metric].nunique() < 2:
        return []
    varying_factors: list[str] = []
    for factor in factors:
        analysis[factor] = analysis[factor].astype(str)
        if analysis[factor].nunique() >= 2:
            varying_factors.append(factor)
    if not varying_factors:
        return []
    anova = _fit_anova(analysis, metric, varying_factors, max_interaction_order)
    response = analysis[metric].astype(float)
    total = float(((response - response.mean()) ** 2).sum())
    output_metric = reverse_map.get(metric, metric)
    return _anova_rows(anova, total, output_metric)


def _fit_anova(
    frame: pd.DataFrame,
    metric: str,
    factors: list[str],
    max_interaction_order: int,
) -> pd.DataFrame:
    """Return Type II sums of squares, one row per effect plus the residual.

    Each effect is the drop in residual variance when it joins a model that already holds every
    effect not containing it, so an interaction never absorbs its own main effects. Comparing fits
    directly also covers saturated and partially crossed designs, where ``anova_lm`` yields NaN.
    """
    from statsmodels.regression.linear_model import OLS

    response = frame[metric].to_numpy(dtype=float)
    highest_order = max(1, max_interaction_order)
    effects = [combo for order in range(1, highest_order + 1) for combo in combinations(factors, order)]
    main_columns = {factor: pd.get_dummies(frame[factor], drop_first=True).to_numpy(dtype=float) for factor in factors}
    columns = {effect: reduce(_interaction_columns, [main_columns[factor] for factor in effect]) for effect in effects}
    fitted: dict[frozenset[tuple[str, ...]], float] = {}

    def residual_sum_squares(included: list[tuple[str, ...]]) -> float:
        key = frozenset(included)
        if key not in fitted:
            design = np.column_stack([np.ones(len(response)), *(columns[effect] for effect in included)])
            fitted[key] = float(OLS(response, design).fit().ssr)
        return fitted[key]

    negligible = residual_sum_squares([]) * 1e-12
    sums = {}
    for effect in effects:
        others = [other for other in effects if not set(effect) <= set(other)]
        sums[effect] = residual_sum_squares(others) - residual_sum_squares([*others, effect])
    values = [*sums.values(), residual_sum_squares(effects)]
    names = [":".join(f"C({factor})" for factor in effect) for effect in sums]
    return pd.DataFrame(
        {"sum_sq": [value if value > negligible else 0.0 for value in values]},
        index=[*names, "Residual"],
    )


def _interaction_columns(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply every column of one factor's design block with every column of another's."""
    return np.column_stack([left[:, [index]] * right for index in range(left.shape[1])])


def _anova_rows(anova: pd.DataFrame, total_sum: float, metric_name: str) -> list[dict[str, float | str]]:
    output: list[dict[str, float | str]] = []
    for feature in anova.index:
        if feature == "Residual":
            continue
        sum_sq = float(anova.loc[feature, "sum_sq"])
        contribution = (sum_sq / total_sum) * 100 if total_sum > 0 else 0.0
        output.append(
            {
                "Feature": clean_statsmodels_feature_name(feature),
                "Metric": metric_name,
                "Contribution (%)": contribution,
            }
        )
    return output


def _finalize_table(
    rows: list[dict[str, float | str]],
    factors: list[str],
    max_interaction_order: int,
) -> pd.DataFrame:
    result = pd.DataFrame(rows).pivot(index="Feature", columns="Metric", values="Contribution (%)")
    result = result.fillna(0.0)
    for expected in _expected_features(factors, max_interaction_order):
        if expected not in result.index:
            result.loc[expected] = 0.0
    result = result.sort_index().reset_index().rename_axis(None, axis=1)
    return result


def _expected_features(factors: list[str], max_interaction_order: int) -> set[str]:
    main = [clean_statsmodels_feature_name(f"C({factor})") for factor in factors]
    features = set(main)
    for order in range(2, max_interaction_order + 1):
        for combo in combinations(main, order):
            features.add("_AND_".join(sorted(combo)))
    return features
