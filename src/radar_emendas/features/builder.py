"""Feature engineering transformations with stratification and temporal hygiene."""

from __future__ import annotations

import polars as pl


def assign_population_tier(population_col: str = "population") -> pl.Expr:
    """Classify Brazilian municipalities into standard IBGE-aligned population tiers."""
    pop = pl.col(population_col)
    return (
        pl.when(pop <= 10_000)
        .then(pl.lit("micro_up_to_10k"))
        .when(pop <= 50_000)
        .then(pl.lit("small_10k_to_50k"))
        .when(pop <= 100_000)
        .then(pl.lit("medium_50k_to_100k"))
        .when(pop <= 500_000)
        .then(pl.lit("large_100k_to_500k"))
        .otherwise(pl.lit("metropolis_over_500k"))
        .alias("population_tier")
    )


def compute_per_capita_features(
    df: pl.DataFrame,
    *,
    amount_col: str = "amount_brl",
    population_col: str = "population",
) -> pl.DataFrame:
    """Compute per-capita values, `log1p` transform, and population stratification tier."""
    per_capita_expr = (
        pl.when(pl.col(population_col) > 0)
        .then(pl.col(amount_col) / pl.col(population_col))
        .otherwise(None)
    )
    return df.with_columns(
        assign_population_tier(population_col),
        per_capita_expr.alias("amount_per_capita"),
        per_capita_expr.clip(lower_bound=0.0).log1p().alias("log1p_amount_per_capita"),
    )


def compute_electoral_disconnect(
    df: pl.DataFrame,
    *,
    amount_share_col: str = "municipality_amount_share",
    vote_share_col: str = "municipality_vote_share",
    epsilon: float = 1e-4,
) -> pl.DataFrame:
    """Measure the ratio between funding share and electoral vote share in a municipality.

    High values highlight transfers sent outside a parliamentarian's electoral base
    ("emendas sem voto") while avoiding division-by-zero instability via `epsilon`.
    """
    return df.with_columns(
        (pl.col(amount_share_col) / (pl.col(vote_share_col).clip(lower_bound=0.0) + epsilon)).alias(
            "electoral_disconnect_ratio"
        ),
        (pl.col(vote_share_col).fill_null(0.0) == 0.0).alias("zero_vote_municipality"),
    )
