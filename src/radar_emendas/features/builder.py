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
    When author-resolution metadata (`author_type`, `author_matched_tse`) is present,
    collective or unmatched authors are excluded from zero-vote attribution.
    """
    raw_ratio = pl.col(amount_share_col) / (pl.col(vote_share_col).clip(lower_bound=0.0) + epsilon)
    zero_vote_raw = pl.col(vote_share_col).fill_null(0.0) == 0.0

    if "author_type" in df.columns and "author_matched_tse" in df.columns:
        eligible = (pl.col("author_type") == "individual") & pl.col("author_matched_tse").fill_null(
            False
        )
        return df.with_columns(
            pl.when(eligible).then(raw_ratio).otherwise(None).alias("electoral_disconnect_ratio"),
            (eligible & zero_vote_raw).alias("zero_vote_municipality"),
        )

    return df.with_columns(
        raw_ratio.alias("electoral_disconnect_ratio"),
        zero_vote_raw.alias("zero_vote_municipality"),
    )


def build_municipality_year_features(
    funding_df: pl.DataFrame,
    author_disconnect_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build fiscal-year-safe municipality feature matrix for stratified anomaly scoring."""
    if funding_df.is_empty():
        return funding_df

    enriched = compute_per_capita_features(funding_df).with_columns(
        pl.col("amount_brl").clip(lower_bound=0.0).log1p().alias("log1p_amount_brl"),
        pl.col("amendment_count")
        .cast(pl.Float64)
        .clip(lower_bound=0.0)
        .log1p()
        .alias("log1p_amendment_count"),
        pl.col("pix_share").fill_null(0.0).clip(0.0, 1.0).alias("pix_share"),
        pl.col("author_hhi").fill_null(1.0).clip(0.0, 1.0).alias("author_hhi"),
    )

    if author_disconnect_df is None or author_disconnect_df.is_empty():
        return enriched.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("zero_vote_amount_share"),
            pl.lit(0.0, dtype=pl.Float64).alias("log1p_weighted_electoral_disconnect"),
        )

    scored_authors = (
        author_disconnect_df
        if "electoral_disconnect_ratio" in author_disconnect_df.columns
        else compute_electoral_disconnect(author_disconnect_df)
    )
    if "author_matched_tse" in scored_authors.columns:
        scored_authors = scored_authors.filter(
            pl.col("author_matched_tse").fill_null(False)
            & (pl.col("author_type") == "individual")
        )
    if scored_authors.is_empty():
        return enriched.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("zero_vote_amount_share"),
            pl.lit(0.0, dtype=pl.Float64).alias("log1p_weighted_electoral_disconnect"),
        )
    muni_electoral = scored_authors.group_by(["source_system", "fiscal_year", "ibge_code"]).agg(
        (
            pl.when(pl.col("zero_vote_municipality"))
            .then(pl.col("amount_brl"))
            .otherwise(0.0)
            .sum()
            / pl.col("amount_brl").sum().clip(lower_bound=1e-9)
        ).alias("zero_vote_amount_share"),
        (
            (pl.col("electoral_disconnect_ratio") * pl.col("amount_brl")).sum()
            / pl.col("amount_brl").sum().clip(lower_bound=1e-9)
        )
        .clip(lower_bound=0.0)
        .log1p()
        .alias("log1p_weighted_electoral_disconnect"),
    )
    return enriched.join(
        muni_electoral,
        on=["source_system", "fiscal_year", "ibge_code"],
        how="left",
    ).with_columns(
        pl.col("zero_vote_amount_share").fill_null(0.0),
        pl.col("log1p_weighted_electoral_disconnect").fill_null(0.0),
    )
