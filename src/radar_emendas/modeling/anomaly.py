"""Stratified robust anomaly detection and cohort-aware ML scoring with XAI.

All scores measure statistical atypicality relative to peer cohorts and must not
be interpreted as legal proof of irregularity.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

MAD_CONSISTENCY_CONSTANT = 0.6745

DEFAULT_IFOREST_FEATURES: tuple[str, ...] = (
    "log1p_amount_per_capita",
    "log1p_amount_brl",
    "log1p_amendment_count",
    "pix_share",
    "author_hhi",
    "zero_vote_amount_share",
    "log1p_weighted_electoral_disconnect",
)


def compute_stratified_modified_zscore(
    df: pl.DataFrame,
    *,
    value_col: str = "log1p_amount_per_capita",
    group_cols: list[str] | tuple[str, ...] = ("fiscal_year", "population_tier"),
    threshold: float = 3.5,
) -> pl.DataFrame:
    """Compute Modified Z-Score (median + MAD) within stratified peer cohorts.

    Groups by `group_cols` (e.g., fiscal year and population tier) to prevent
    regulatory-regime leakage and small-municipality per-capita volatility bias.
    When MAD is zero (constant stratum), the score safely defaults to 0.0.
    """
    if df.is_empty():
        return df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("stratum_median"),
            pl.lit(None, dtype=pl.Float64).alias("stratum_mad"),
            pl.lit(None, dtype=pl.Float64).alias("modified_z_score"),
            pl.lit(None, dtype=pl.Boolean).alias("is_statistical_outlier"),
        )

    groups = list(group_cols)
    with_median = df.with_columns(
        pl.col(value_col).median().over(groups).alias("stratum_median"),
    )
    with_mad = with_median.with_columns(
        (pl.col(value_col) - pl.col("stratum_median")).abs().median().over(groups).alias(
            "stratum_mad"
        )
    )
    return with_mad.with_columns(
        pl.when(pl.col("stratum_mad") > 0)
        .then(
            MAD_CONSISTENCY_CONSTANT
            * (pl.col(value_col) - pl.col("stratum_median"))
            / pl.col("stratum_mad")
        )
        .otherwise(0.0)
        .alias("modified_z_score")
    ).with_columns(
        (pl.col("modified_z_score").abs() >= threshold).alias("is_statistical_outlier")
    )


def _format_top_contributors(
    contributions: np.ndarray,
    feature_names: Sequence[str],
    *,
    top_k: int = 3,
) -> list[str]:
    """Serialize top-k feature atypicality drivers per row as compact JSON."""
    formatted: list[str] = []
    for row in contributions:
        ranked = sorted(
            zip(feature_names, row.tolist(), strict=True),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]
        payload = [{"feature": name, "contribution": round(float(val), 4)} for name, val in ranked]
        formatted.append(json.dumps(payload, ensure_ascii=False))
    return formatted


def _explain_cohort_isolation_forest(
    model: object,
    matrix: np.ndarray,
    feature_names: Sequence[str],
    *,
    use_shap: bool = True,
    max_shap_rows: int = 2000,
) -> list[str]:
    """Produce per-row feature attributions via SHAP TreeExplainer or robust fallback."""
    if use_shap and matrix.shape[0] <= max_shap_rows:
        try:
            import shap

            explainer = shap.TreeExplainer(model)
            shap_values = np.asarray(explainer.shap_values(matrix), dtype=float)
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 0]
            # Negative SHAP values push decision_function downward (more atypical)
            return _format_top_contributors(-shap_values, feature_names)
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.debug("Falling back to robust feature z-scores for XAI: %s", exc)

    medians = np.median(matrix, axis=0)
    mads = np.median(np.abs(matrix - medians), axis=0)
    safe_scale = np.where(mads > 1e-9, mads / MAD_CONSISTENCY_CONSTANT, np.std(matrix, axis=0))
    safe_scale = np.where(safe_scale > 1e-9, safe_scale, 1.0)
    z_contrib = (matrix - medians) / safe_scale
    return _format_top_contributors(z_contrib, feature_names)


def compute_cohort_isolation_forest(
    df: pl.DataFrame,
    *,
    feature_cols: Sequence[str] = DEFAULT_IFOREST_FEATURES,
    cohort_cols: Sequence[str] = ("source_system", "fiscal_year"),
    contamination: float = 0.05,
    min_cohort_size: int = 15,
    random_seed: int = 42,
    use_shap: bool = True,
) -> pl.DataFrame:
    """Fit Isolation Forest strictly inside each temporal cohort to prevent leakage."""
    if df.is_empty():
        return df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("iforest_atypicality"),
            pl.lit(None, dtype=pl.String).alias("top_contributing_features"),
        )

    available_features = [col for col in feature_cols if col in df.columns]
    if not available_features:
        raise ValueError("None of the requested Isolation Forest feature columns exist in df.")

    valid_cohorts = [col for col in cohort_cols if col in df.columns]
    indexed = df.with_row_index("_row_idx")
    cohort_frames = (
        indexed.partition_by(valid_cohorts, maintain_order=True)
        if valid_cohorts
        else [indexed]
    )

    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import RobustScaler
    except ImportError:  # pragma: no cover - graceful fallback when ml group is absent
        logger.warning("scikit-learn not installed; defaulting iforest_atypicality to 0.0.")
        return df.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("iforest_atypicality"),
            pl.lit("[]", dtype=pl.String).alias("top_contributing_features"),
        )

    scored_parts: list[pl.DataFrame] = []
    for part in cohort_frames:
        n_rows = part.height
        if n_rows < min_cohort_size:
            scored_parts.append(
                part.with_columns(
                    pl.lit(0.0, dtype=pl.Float64).alias("iforest_atypicality"),
                    pl.lit("[]", dtype=pl.String).alias("top_contributing_features"),
                )
            )
            continue

        raw_matrix = (
            part.select([pl.col(c).cast(pl.Float64).fill_null(0.0) for c in available_features])
            .to_numpy()
        )
        scaled = RobustScaler().fit_transform(raw_matrix)
        model = IsolationForest(
            n_estimators=200,
            contamination=min(max(contamination, 0.005), 0.25),
            random_state=random_seed,
            n_jobs=1,
        )
        model.fit(scaled)
        # Higher raw_anomaly means more isolated / atypical
        raw_anomaly = -model.decision_function(scaled)
        low, high = float(np.min(raw_anomaly)), float(np.max(raw_anomaly))
        if high - low > 1e-12:
            norm_scores = 100.0 * (raw_anomaly - low) / (high - low)
        else:
            norm_scores = np.zeros(n_rows, dtype=float)

        explanations = _explain_cohort_isolation_forest(
            model,
            scaled,
            available_features,
            use_shap=use_shap,
        )
        scored_parts.append(
            part.with_columns(
                pl.Series("iforest_atypicality", norm_scores, dtype=pl.Float64),
                pl.Series("top_contributing_features", explanations, dtype=pl.String),
            )
        )

    combined = pl.concat(scored_parts, how="vertical").sort("_row_idx").drop("_row_idx")
    return combined


def score_municipality_atypicality(
    df: pl.DataFrame,
    *,
    random_seed: int = 42,
    zscore_threshold: float = 3.5,
    use_shap: bool = True,
) -> pl.DataFrame:
    """Compute composite stratified statistical atypicality (0..100) and audit risk priority.

    Combines stratified Modified Z-Score (60% weight on positive tail) and cohort-isolated
    Isolation Forest atypicality (40% weight). High scores indicate statistical deviation
    from peer cohorts for audit prioritization—not legal proof of wrongdoing.
    """
    if df.is_empty():
        return df

    z_groups = tuple(
        col for col in ("source_system", "fiscal_year", "population_tier") if col in df.columns
    )
    with_z = compute_stratified_modified_zscore(
        df,
        value_col="log1p_amount_per_capita",
        group_cols=z_groups or ("fiscal_year", "population_tier"),
        threshold=zscore_threshold,
    )
    with_iforest = compute_cohort_isolation_forest(
        with_z,
        random_seed=random_seed,
        use_shap=use_shap,
    )

    # Map positive Modified Z-Score smoothly onto [0, 100] (saturating around z=6.0)
    z_component = (
        pl.col("modified_z_score").fill_null(0.0).clip(lower_bound=0.0, upper_bound=6.0)
        / 6.0
        * 100.0
    )
    iforest_component = pl.col("iforest_atypicality").fill_null(0.0).clip(0.0, 100.0)
    composite_expr = (0.60 * z_component + 0.40 * iforest_component).round(2)

    return with_iforest.with_columns(composite_expr.alias("atypicality_score")).with_columns(
        pl.when(pl.col("atypicality_score") >= 75.0)
        .then(pl.lit("high"))
        .when(pl.col("atypicality_score") >= 50.0)
        .then(pl.lit("elevated"))
        .when(pl.col("atypicality_score") >= 25.0)
        .then(pl.lit("moderate"))
        .otherwise(pl.lit("low"))
        .alias("risk_priority")
    )
