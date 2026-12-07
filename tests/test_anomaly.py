"""Tests for stratified features, robust anomaly detection, and CNAE NLP matching."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from radar_emendas.features.builder import (
    compute_electoral_disconnect,
    compute_per_capita_features,
)
from radar_emendas.modeling.anomaly import compute_stratified_modified_zscore
from radar_emendas.modeling.nlp import max_cnae_cosine_similarity


def test_stratified_modified_zscore_flags_true_outlier() -> None:
    df = pl.DataFrame(
        {
            "fiscal_year": [2024] * 7,
            "ibge_code": [f"110000{i}" for i in range(7)],
            "population": [8_000, 8_500, 9_000, 7_500, 8_200, 8_800, 8_100],
            "amount_brl": [
                80_000.0,
                90_000.0,
                100_000.0,
                85_000.0,
                95_000.0,
                110_000.0,
                50_000_000.0,  # Extreme statistical outlier in micro tier
            ],
        }
    )

    enriched = compute_per_capita_features(df)
    scored = compute_stratified_modified_zscore(enriched, threshold=3.5)

    outliers = scored.filter(pl.col("is_statistical_outlier"))
    assert outliers.height == 1
    assert outliers["ibge_code"].to_list() == ["1100006"]


def test_modified_zscore_handles_zero_mad_and_empty_frame() -> None:
    constant_df = pl.DataFrame(
        {
            "fiscal_year": [2024, 2024, 2024],
            "population_tier": ["micro_up_to_10k"] * 3,
            "log1p_amount_per_capita": [2.5, 2.5, 2.5],
        }
    )
    scored = compute_stratified_modified_zscore(constant_df)
    assert scored["modified_z_score"].to_list() == [0.0, 0.0, 0.0]
    assert scored["is_statistical_outlier"].to_list() == [False, False, False]

    empty_df = constant_df.clear()
    empty_scored = compute_stratified_modified_zscore(empty_df)
    assert empty_scored.is_empty()
    assert "modified_z_score" in empty_scored.columns


def test_electoral_disconnect_handles_zero_vote_municipality() -> None:
    df = pl.DataFrame(
        {
            "municipality_amount_share": [0.25, 0.25],
            "municipality_vote_share": [0.0, 0.25],
        }
    )
    result = compute_electoral_disconnect(df, epsilon=1e-4)

    ratios = result["electoral_disconnect_ratio"].to_list()
    assert ratios[0] > ratios[1] * 100
    assert result["zero_vote_municipality"].to_list() == [True, False]


def test_max_cnae_cosine_similarity_uses_secondary_cnaes() -> None:
    contract_vec = np.array([1.0, 0.0, 0.0])
    primary_cnae = np.array([0.0, 1.0, 0.0])  # Orthogonal primary CNAE
    secondary_cnae = np.array([0.9, 0.1, 0.0])  # Highly compatible secondary CNAE

    score = max_cnae_cosine_similarity(contract_vec, [primary_cnae, secondary_cnae])
    assert score > 0.99

    with pytest.raises(ValueError, match="at least one"):
        max_cnae_cosine_similarity(contract_vec, [])
