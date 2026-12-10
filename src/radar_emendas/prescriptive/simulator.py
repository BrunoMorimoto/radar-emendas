"""Counterfactual budget reallocation simulator integrating causal and risk signals."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linprog

SIMULATION_DISCLAIMER = (
    "Simulacao contrafactual condicional sob aproximacao linear de retornos marginais; "
    "utilize como apoio prescritivo de alocacao, nao como garantia causal deterministica."
)


class ReallocationCandidate(BaseModel):
    """Municipality candidate entering counterfactual amendment budget simulation."""

    ibge_code: str
    municipality_name: str
    uf: str
    region: str
    population_reference: int = Field(gt=0)
    baseline_allocation_brl: float = Field(ge=0.0)
    atypicality_score: float = Field(ge=0.0, le=100.0)
    vagueness_index: float = Field(default=50.0, ge=0.0, le=100.0)
    baseline_outcome: float = Field(ge=0.0)
    marginal_impact_per_million: float


class ReallocationConstraints(BaseModel):
    """Operational and equity constraints for counterfactual budget reallocation."""

    reallocation_fraction: float = Field(default=0.20, ge=0.0, le=1.0)
    max_per_capita_brl: float = Field(default=2500.0, gt=0.0)
    min_region_budget_share: dict[str, float] = Field(default_factory=dict)
    max_atypicality_recipient: float = Field(default=65.0, ge=0.0, le=100.0)


class ReallocationAllocationRow(BaseModel):
    """Simulated budget allocation vs. baseline for a single municipality."""

    ibge_code: str
    municipality_name: str
    uf: str
    region: str
    baseline_brl: float
    simulated_brl: float
    delta_brl: float
    expected_outcome_gain: float


class ReallocationSimulationResult(BaseModel):
    """Aggregate and municipal results of counterfactual budget reallocation."""

    total_budget_brl: float
    reallocated_budget_brl: float
    baseline_weighted_impact: float
    simulated_weighted_impact: float
    expected_net_gain: float
    solver_status: str
    disclaimer: str = SIMULATION_DISCLAIMER
    gainers_count: int = 0
    losers_count: int = 0
    regional_deltas_brl: dict[str, float] = Field(default_factory=dict)
    allocations: list[ReallocationAllocationRow]


def _efficiency_weight(candidate: ReallocationCandidate) -> float:
    """Combine marginal outcome return, educational need gap, and governance quality."""
    need_factor = max(0.5, 10.0 - candidate.baseline_outcome) / 5.0
    gov_factor = max(
        0.1,
        (1.0 - 0.5 * (candidate.vagueness_index / 100.0))
        * (1.0 - 0.5 * (candidate.atypicality_score / 100.0)),
    )
    marginal_per_brl = max(candidate.marginal_impact_per_million, 0.05) * 1e-6
    return marginal_per_brl * need_factor * gov_factor


def simulate_counterfactual_reallocation(
    candidates: list[ReallocationCandidate],
    constraints: ReallocationConstraints,
) -> ReallocationSimulationResult:
    """Solve linear program maximizing expected outcome impact under budget conservation."""
    if not candidates:
        return ReallocationSimulationResult(
            total_budget_brl=0.0,
            reallocated_budget_brl=0.0,
            baseline_weighted_impact=0.0,
            simulated_weighted_impact=0.0,
            expected_net_gain=0.0,
            solver_status="empty_candidates",
            allocations=[],
        )

    baseline = np.array([c.baseline_allocation_brl for c in candidates], dtype=np.float64)
    total_budget = float(np.sum(baseline))
    if total_budget <= 0.0:
        rows = [
            ReallocationAllocationRow(
                ibge_code=c.ibge_code,
                municipality_name=c.municipality_name,
                uf=c.uf,
                region=c.region,
                baseline_brl=0.0,
                simulated_brl=0.0,
                delta_brl=0.0,
                expected_outcome_gain=0.0,
            )
            for c in candidates
        ]
        return ReallocationSimulationResult(
            total_budget_brl=0.0,
            reallocated_budget_brl=0.0,
            baseline_weighted_impact=0.0,
            simulated_weighted_impact=0.0,
            expected_net_gain=0.0,
            solver_status="zero_budget",
            allocations=rows,
        )

    weights = np.array([_efficiency_weight(c) for c in candidates], dtype=np.float64)
    bounds: list[tuple[float, float]] = []
    upper_vals = np.zeros(len(candidates), dtype=np.float64)
    for idx, c in enumerate(candidates):
        lb = max(0.0, (1.0 - constraints.reallocation_fraction) * c.baseline_allocation_brl)
        if c.atypicality_score > constraints.max_atypicality_recipient:
            ub = c.baseline_allocation_brl
        else:
            pop_cap = constraints.max_per_capita_brl * float(c.population_reference)
            growth_cap = 3.0 * c.baseline_allocation_brl + 1_000_000.0
            ub = max(c.baseline_allocation_brl, min(pop_cap, growth_cap))
        bounds.append((lb, ub))
        upper_vals[idx] = ub

    a_eq = np.ones((1, len(candidates)), dtype=np.float64)

    a_ub_rows: list[np.ndarray] = []
    b_ub_vals: list[float] = []
    for region, min_share in constraints.min_region_budget_share.items():
        if min_share <= 0.0:
            continue
        mask = np.array([1.0 if c.region == region else 0.0 for c in candidates], dtype=np.float64)
        if np.sum(mask) == 0.0:
            continue
        region_max = float(np.sum(upper_vals * mask))
        feasible_floor = min(min_share * total_budget, region_max)
        a_ub_rows.append(-mask)
        b_ub_vals.append(-feasible_floor)

    # Solve in R$ millions so objective coefficients stay well above HiGHS solver tolerances
    scale = 1_000_000.0
    bounds_scaled = [(lb / scale, ub / scale) for lb, ub in bounds]
    b_eq_scaled = np.array([total_budget / scale], dtype=np.float64)
    b_ub_scaled = (
        np.array([val / scale for val in b_ub_vals], dtype=np.float64) if a_ub_rows else None
    )

    res = linprog(
        c=-(weights * scale),
        A_ub=np.vstack(a_ub_rows) if a_ub_rows else None,
        b_ub=b_ub_scaled,
        A_eq=a_eq,
        b_eq=b_eq_scaled,
        bounds=bounds_scaled,
        method="highs",
    )

    if not res.success or res.x is None:
        raise ValueError(f"Counterfactual reallocation infeasible or failed: {res.message}")

    simulated = np.asarray(res.x, dtype=np.float64) * scale
    baseline_impact = float(np.dot(baseline, weights))
    simulated_impact = float(np.dot(simulated, weights))
    reallocated = 0.5 * float(np.sum(np.abs(simulated - baseline)))

    gainers_count = 0
    losers_count = 0
    regional_deltas: dict[str, float] = {}
    rows: list[ReallocationAllocationRow] = []
    for idx, c in enumerate(candidates):
        sim_i = float(simulated[idx])
        base_i = float(baseline[idx])
        delta_i = sim_i - base_i
        if delta_i > 1.0:
            gainers_count += 1
        elif delta_i < -1.0:
            losers_count += 1
        regional_deltas[c.region] = regional_deltas.get(c.region, 0.0) + delta_i
        rows.append(
            ReallocationAllocationRow(
                ibge_code=c.ibge_code,
                municipality_name=c.municipality_name,
                uf=c.uf,
                region=c.region,
                baseline_brl=round(base_i, 2),
                simulated_brl=round(sim_i, 2),
                delta_brl=round(delta_i, 2),
                expected_outcome_gain=float(delta_i * weights[idx]),
            )
        )

    rows.sort(key=lambda r: r.delta_brl, reverse=True)
    return ReallocationSimulationResult(
        total_budget_brl=round(total_budget, 2),
        reallocated_budget_brl=round(reallocated, 2),
        baseline_weighted_impact=baseline_impact,
        simulated_weighted_impact=simulated_impact,
        expected_net_gain=simulated_impact - baseline_impact,
        solver_status=res.message,
        gainers_count=gainers_count,
        losers_count=losers_count,
        regional_deltas_brl={k: round(v, 2) for k, v in regional_deltas.items()},
        allocations=rows,
    )
