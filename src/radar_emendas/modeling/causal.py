"""Causal inference specifications and econometric estimators for policy evaluation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from scipy import stats


class EventStudySpec(BaseModel):
    """Specification for staggered Difference-in-Differences event-study designs."""

    outcome_col: str = Field(description="Target municipal indicator (e.g., ideb_score).")
    treatment_col: str = Field(description="Exposure indicator or continuous BRL per capita.")
    unit_col: str = Field(default="ibge_code")
    time_col: str = Field(default="year")
    pre_periods: int = Field(
        default=3,
        ge=1,
        description="Pre-treatment leads for parallel trends.",
    )
    post_periods: int = Field(
        default=2,
        ge=1,
        description="Post-treatment lags for delayed impact.",
    )
    covariates: list[str] = Field(default_factory=list)


class CloseElectionRDDSpec(BaseModel):
    """Specification for close-election Regression Discontinuity Design (RDD)."""

    outcome_col: str
    running_variable_col: str = Field(
        default="allied_mayor_vote_margin",
        description="Signed vote-share margin centered at 0.0.",
    )
    bandwidth: float = Field(default=0.05, gt=0.0, le=0.5)
    polynomial_order: int = Field(default=1, ge=1, le=2)
    outcome_lag_years: int = Field(default=2, ge=1, le=4)


class EventStudyPoint(BaseModel):
    """Single relative-period coefficient from a TWFE Event-Study regression."""

    event_time: int
    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_obs: int


class EventStudyResult(BaseModel):
    """Event-Study DiD estimates and joint pre-trend parallel-trends diagnostics."""

    outcome_col: str
    treatment_col: str
    reference_event_time: int
    n_units: int
    n_obs: int
    points: list[EventStudyPoint]
    pre_trend_wald_stat: float | None = None
    pre_trend_pvalue: float | None = None
    parallel_trends_pass: bool | None = None
    methodological_note: str


class CATEStratumResult(BaseModel):
    """Heterogeneous treatment effect estimate within a single municipality stratum."""

    stratum_col: str
    stratum_value: str
    n_units: int
    n_obs: int
    att_estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float


class RDDResult(BaseModel):
    """Local polynomial sharp RDD estimate at the vote-margin cutoff."""

    outcome_col: str
    running_variable_col: str
    bandwidth: float
    polynomial_order: int
    kernel: Literal["triangular"] = "triangular"
    n_left: int
    n_right: int
    local_ate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float


def _twoway_demean(
    matrix: np.ndarray,
    unit_idx: np.ndarray,
    time_idx: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Project out unit and time fixed effects via alternating group-mean subtraction."""
    result = matrix.astype(np.float64, copy=True)
    n_units = int(unit_idx.max()) + 1
    n_times = int(time_idx.max()) + 1
    unit_counts = np.maximum(np.bincount(unit_idx, minlength=n_units).astype(np.float64), 1.0)
    time_counts = np.maximum(np.bincount(time_idx, minlength=n_times).astype(np.float64), 1.0)

    n_cols = result.shape[1]
    for _ in range(max_iter):
        prev = result.copy()
        for col in range(n_cols):
            u_sums = np.bincount(unit_idx, weights=result[:, col], minlength=n_units)
            result[:, col] -= (u_sums / unit_counts)[unit_idx]
            t_sums = np.bincount(time_idx, weights=result[:, col], minlength=n_times)
            result[:, col] -= (t_sums / time_counts)[time_idx]
        if float(np.max(np.abs(result - prev))) < tol:
            break
    return result


def _cluster_robust_vcov(
    x_mat: np.ndarray,
    resid: np.ndarray,
    cluster_idx: np.ndarray,
) -> np.ndarray:
    """Compute Liang-Zeger / Cameron-Miller CR1 cluster-robust covariance matrix."""
    n_obs, n_params = x_mat.shape
    n_clusters = int(cluster_idx.max()) + 1
    bread = np.linalg.pinv(x_mat.T @ x_mat)
    scores = x_mat * resid[:, None]
    cluster_scores = np.zeros((n_clusters, n_params), dtype=np.float64)
    np.add.at(cluster_scores, cluster_idx, scores)
    meat = cluster_scores.T @ cluster_scores
    scale = (n_clusters / max(n_clusters - 1, 1)) * ((n_obs - 1) / max(n_obs - n_params, 1))
    return scale * (bread @ meat @ bread)


def _solve_twfe(
    y: np.ndarray,
    x_mat: np.ndarray,
    unit_idx: np.ndarray,
    time_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Demean `[y, X]` with unit+time FEs and return `(beta, se, vcov)` with CR1 SEs."""
    combined = np.column_stack([y, x_mat])
    demeaned = _twoway_demean(combined, unit_idx, time_idx)
    y_dm = demeaned[:, 0]
    x_dm = demeaned[:, 1:]
    beta, *_ = np.linalg.lstsq(x_dm, y_dm, rcond=None)
    resid = y_dm - x_dm @ beta
    vcov = _cluster_robust_vcov(x_dm, resid, unit_idx)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return beta, se, vcov


def estimate_event_study_did(
    panel_df: pl.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    unit_col: str = "ibge_code",
    time_col: str = "year",
    treatment_year: int = 2023,
    reference_period: int = -1,
) -> EventStudyResult:
    """Estimate a two-way fixed-effects Event-Study DiD with unit-clustered SEs."""
    clean = (
        panel_df.select([unit_col, time_col, outcome_col, treatment_col])
        .drop_nulls()
        .with_columns(
            pl.col(unit_col).cast(pl.String),
            pl.col(time_col).cast(pl.Int32),
            pl.col(outcome_col).cast(pl.Float64),
            pl.col(treatment_col).cast(pl.Float64),
        )
        .filter(pl.len().over(unit_col) >= 2)
    )

    if clean.height == 0:
        return EventStudyResult(
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            reference_event_time=reference_period,
            n_units=0,
            n_obs=0,
            points=[],
            methodological_note="Insufficient observations with >= 2 panel periods.",
        )

    years = clean[time_col].to_numpy()
    rel_times_arr = years - int(treatment_year)
    unique_rel = sorted({int(t) for t in rel_times_arr})

    if reference_period in unique_rel:
        ref_t = reference_period
    else:
        negatives = [t for t in unique_rel if t < 0]
        ref_t = max(negatives) if negatives else unique_rel[0]

    event_periods = [t for t in unique_rel if t != ref_t]
    _, unit_idx = np.unique(clean[unit_col].to_numpy(), return_inverse=True)
    _, time_idx = np.unique(years, return_inverse=True)
    n_units = int(unit_idx.max()) + 1
    n_obs = clean.height

    if not event_periods:
        return EventStudyResult(
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            reference_event_time=ref_t,
            n_units=n_units,
            n_obs=n_obs,
            points=[],
            methodological_note="Single time period observed; cannot identify dynamic effects.",
        )

    treat = clean[treatment_col].to_numpy()
    y = clean[outcome_col].to_numpy()
    x_cols = [((rel_times_arr == t).astype(np.float64) * treat) for t in event_periods]
    x_mat = np.column_stack(x_cols)

    beta, se, vcov = _solve_twfe(y, x_mat, unit_idx, time_idx)
    dof = max(n_units - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df=dof))

    points: list[EventStudyPoint] = []
    for idx, rel_t in enumerate(event_periods):
        est = float(beta[idx])
        se_i = float(se[idx])
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(est / se_i), df=dof))) if se_i > 1e-12 else 1.0
        n_t = int(np.sum(rel_times_arr == rel_t))
        points.append(
            EventStudyPoint(
                event_time=rel_t,
                estimate=est,
                std_error=se_i,
                ci_lower=est - t_crit * se_i,
                ci_upper=est + t_crit * se_i,
                p_value=p_val,
                n_obs=n_t,
            )
        )

    pre_indices = [idx for idx, rel_t in enumerate(event_periods) if rel_t < 0]
    wald_stat: float | None = None
    pre_pval: float | None = None
    parallel_pass: bool | None = None
    if pre_indices:
        b_pre = beta[pre_indices]
        v_pre = vcov[np.ix_(pre_indices, pre_indices)]
        wald_raw = float(b_pre.T @ np.linalg.pinv(v_pre) @ b_pre)
        wald_stat = max(wald_raw, 0.0)
        pre_pval = float(stats.chi2.sf(wald_stat, df=len(pre_indices)))
        parallel_pass = pre_pval >= 0.05

    note = (
        f"TWFE Event-Study anchored at t={ref_t} (treatment_year={treatment_year}); "
        "SEs clustered at municipality level (CR1). Contemporaneous 2023 results capture "
        "short-run association and require multi-year post lags for medium-term causal claims."
    )
    return EventStudyResult(
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        reference_event_time=ref_t,
        n_units=n_units,
        n_obs=n_obs,
        points=points,
        pre_trend_wald_stat=wald_stat,
        pre_trend_pvalue=pre_pval,
        parallel_trends_pass=parallel_pass,
        methodological_note=note,
    )


def estimate_stratified_cate(
    panel_df: pl.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    stratum_col: str,
    unit_col: str = "ibge_code",
    time_col: str = "year",
    treatment_year: int = 2023,
) -> list[CATEStratumResult]:
    """Estimate heterogeneous post-treatment ATT via TWFE within each stratum."""
    if stratum_col not in panel_df.columns:
        return []

    base = (
        panel_df.select([unit_col, time_col, outcome_col, treatment_col, stratum_col])
        .drop_nulls()
        .with_columns(
            pl.col(unit_col).cast(pl.String),
            pl.col(time_col).cast(pl.Int32),
            pl.col(outcome_col).cast(pl.Float64),
            pl.col(treatment_col).cast(pl.Float64),
            pl.col(stratum_col).cast(pl.String),
        )
    )
    strata = sorted({str(v) for v in base[stratum_col].to_list()})
    results: list[CATEStratumResult] = []

    for stratum in strata:
        sub = base.filter(pl.col(stratum_col) == stratum).filter(pl.len().over(unit_col) >= 2)
        if sub.height < 4:
            continue
        years = sub[time_col].to_numpy()
        post_treat = (years >= int(treatment_year)).astype(np.float64) * sub[
            treatment_col
        ].to_numpy()
        if np.std(post_treat) < 1e-12:
            continue

        _, unit_idx = np.unique(sub[unit_col].to_numpy(), return_inverse=True)
        _, time_idx = np.unique(years, return_inverse=True)
        n_units = int(unit_idx.max()) + 1
        if n_units < 2:
            continue

        y = sub[outcome_col].to_numpy()
        beta, se, _ = _solve_twfe(y, post_treat[:, None], unit_idx, time_idx)
        est = float(beta[0])
        se_val = float(se[0])
        dof = max(n_units - 1, 1)
        t_crit = float(stats.t.ppf(0.975, df=dof))
        p_val = (
            float(2.0 * (1.0 - stats.t.cdf(abs(est / se_val), df=dof)))
            if se_val > 1e-12
            else 1.0
        )
        results.append(
            CATEStratumResult(
                stratum_col=stratum_col,
                stratum_value=stratum,
                n_units=n_units,
                n_obs=sub.height,
                att_estimate=est,
                std_error=se_val,
                ci_lower=est - t_crit * se_val,
                ci_upper=est + t_crit * se_val,
                p_value=p_val,
            )
        )
    return results


def estimate_close_election_rdd(
    df: pl.DataFrame,
    spec: CloseElectionRDDSpec,
) -> RDDResult:
    """Estimate sharp local polynomial RDD with triangular kernel and HC1 SEs."""
    clean = (
        df.select([spec.outcome_col, spec.running_variable_col])
        .drop_nulls()
        .with_columns(
            pl.col(spec.outcome_col).cast(pl.Float64),
            pl.col(spec.running_variable_col).cast(pl.Float64),
        )
        .filter(pl.col(spec.running_variable_col).abs() <= spec.bandwidth)
    )
    x = clean[spec.running_variable_col].to_numpy()
    y = clean[spec.outcome_col].to_numpy()
    treated = (x >= 0.0).astype(np.float64)
    n_left = int(np.sum(treated == 0.0))
    n_right = int(np.sum(treated == 1.0))

    if n_left < 3 or n_right < 3:
        raise ValueError(
            f"Insufficient observations within bandwidth {spec.bandwidth}: "
            f"left={n_left}, right={n_right}."
        )

    weights = np.maximum(0.0, 1.0 - np.abs(x) / spec.bandwidth)
    cols = [np.ones_like(x), treated, x, treated * x]
    if spec.polynomial_order == 2:
        x2 = x**2
        cols.extend([x2, treated * x2])
    x_mat = np.column_stack(cols)

    sqrt_w = np.sqrt(weights)
    xw = x_mat * sqrt_w[:, None]
    yw = y * sqrt_w
    beta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    resid = y - x_mat @ beta

    n_obs, n_params = x_mat.shape
    bread = np.linalg.pinv(xw.T @ xw)
    weighted_scores = x_mat * (weights * resid)[:, None]
    meat = weighted_scores.T @ weighted_scores
    hc1_scale = n_obs / max(n_obs - n_params, 1)
    vcov = hc1_scale * (bread @ meat @ bread)

    est = float(beta[1])
    se_val = float(np.sqrt(max(vcov[1, 1], 0.0)))
    dof = max(n_obs - n_params, 1)
    t_crit = float(stats.t.ppf(0.975, df=dof))
    p_val = (
        float(2.0 * (1.0 - stats.t.cdf(abs(est / se_val), df=dof))) if se_val > 1e-12 else 1.0
    )

    return RDDResult(
        outcome_col=spec.outcome_col,
        running_variable_col=spec.running_variable_col,
        bandwidth=spec.bandwidth,
        polynomial_order=spec.polynomial_order,
        n_left=n_left,
        n_right=n_right,
        local_ate=est,
        std_error=se_val,
        ci_lower=est - t_crit * se_val,
        ci_upper=est + t_crit * se_val,
        p_value=p_val,
    )
