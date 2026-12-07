"""Stratified robust anomaly detection for municipal and amendment cohorts.

All scores measure statistical atypicality relative to peer cohorts and must not
be interpreted as legal proof of irregularity.
"""

from __future__ import annotations

import polars as pl

MAD_CONSISTENCY_CONSTANT = 0.6745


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
