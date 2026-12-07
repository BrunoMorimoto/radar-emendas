"""Mixed-Integer Linear Programming (MILP) optimizer for audit prioritization."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp


class AuditCandidate(BaseModel):
    """Candidate amendment or municipality scored for statistical atypicality."""

    candidate_id: str
    label: str
    region: str
    atypicality_score: float = Field(ge=0.0, le=100.0)
    amount_brl: float = Field(gt=0.0)
    audit_effort_hours: float = Field(default=8.0, gt=0.0)


class AuditOptimizationConstraints(BaseModel):
    """Operational constraints for prescriptive audit portfolio selection."""

    max_items: int = Field(gt=0)
    max_effort_hours: float = Field(gt=0.0)
    min_per_region: dict[str, int] = Field(default_factory=dict)


class AuditPlan(BaseModel):
    """Optimal audit portfolio produced by the MILP solver."""

    selected: list[AuditCandidate]
    total_amount_brl: float
    total_effort_hours: float
    objective_value: float
    solver_status: str


def _candidate_utility(candidate: AuditCandidate) -> float:
    """Compute risk-weighted materiality utility (log-scaled BRL avoids megacity dominance)."""
    return candidate.atypicality_score * math.log1p(candidate.amount_brl)


def optimize_audit_portfolio(
    candidates: list[AuditCandidate],
    constraints: AuditOptimizationConstraints,
) -> AuditPlan:
    """Select an optimal audit portfolio maximizing atypicality-weighted materiality.

    Solves a binary MILP via SciPy's HiGHS backend subject to maximum item count,
    maximum total audit effort hours, and optional minimum coverage per region.
    """
    if not candidates:
        return AuditPlan(
            selected=[],
            total_amount_brl=0.0,
            total_effort_hours=0.0,
            objective_value=0.0,
            solver_status="empty_candidates",
        )

    n = len(candidates)
    utilities = np.array([_candidate_utility(c) for c in candidates], dtype=float)
    objective_c = -utilities  # milp minimizes c^T x

    constraint_rows: list[np.ndarray] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []

    # 1. Max items constraint: sum(x_i) <= max_items
    constraint_rows.append(np.ones(n, dtype=float))
    lower_bounds.append(0.0)
    upper_bounds.append(float(constraints.max_items))

    # 2. Max effort constraint: sum(effort_i * x_i) <= max_effort_hours
    constraint_rows.append(np.array([c.audit_effort_hours for c in candidates], dtype=float))
    lower_bounds.append(0.0)
    upper_bounds.append(float(constraints.max_effort_hours))

    # 3. Optional regional coverage floors: sum_{i in region}(x_i) >= min_count
    for region, min_count in constraints.min_per_region.items():
        if min_count <= 0:
            continue
        row = np.array([1.0 if c.region == region else 0.0 for c in candidates], dtype=float)
        constraint_rows.append(row)
        lower_bounds.append(float(min_count))
        upper_bounds.append(float(n))

    linear_constraint = LinearConstraint(
        A=np.vstack(constraint_rows),
        lb=np.array(lower_bounds, dtype=float),
        ub=np.array(upper_bounds, dtype=float),
    )

    result = milp(
        c=objective_c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=linear_constraint,
    )

    if not result.success or result.x is None:
        raise ValueError(f"Audit optimization infeasible or failed: {result.message}")

    selected = [
        candidates[idx] for idx, decision in enumerate(result.x) if round(float(decision)) == 1
    ]
    selected.sort(key=_candidate_utility, reverse=True)

    return AuditPlan(
        selected=selected,
        total_amount_brl=sum(c.amount_brl for c in selected),
        total_effort_hours=sum(c.audit_effort_hours for c in selected),
        objective_value=float(-result.fun) if result.fun is not None else 0.0,
        solver_status=result.message,
    )
