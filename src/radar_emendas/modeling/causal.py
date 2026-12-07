"""Causal inference and econometric study specifications."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EventStudySpec(BaseModel):
    """Specification for staggered Difference-in-Differences event-study designs."""

    outcome_col: str = Field(description="Target municipal indicator (e.g., ideb_score).")
    treatment_col: str = Field(description="Exposure indicator or continuous BRL per capita.")
    unit_col: str = Field(default="ibge_code")
    time_col: str = Field(default="fiscal_year")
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
