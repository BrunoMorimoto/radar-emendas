"""Tests for the prescriptive MILP audit portfolio optimizer."""

from __future__ import annotations

import pytest

from radar_emendas.prescriptive.optimizer import (
    AuditCandidate,
    AuditOptimizationConstraints,
    optimize_audit_portfolio,
)


def _sample_candidates() -> list[AuditCandidate]:
    return [
        AuditCandidate(
            candidate_id="M1",
            label="Municipio Norte A",
            region="Norte",
            atypicality_score=92.0,
            amount_brl=5_000_000.0,
            audit_effort_hours=12.0,
        ),
        AuditCandidate(
            candidate_id="M2",
            label="Municipio Nordeste A",
            region="Nordeste",
            atypicality_score=88.0,
            amount_brl=4_000_000.0,
            audit_effort_hours=10.0,
        ),
        AuditCandidate(
            candidate_id="M3",
            label="Municipio Sul A",
            region="Sul",
            atypicality_score=40.0,
            amount_brl=1_000_000.0,
            audit_effort_hours=8.0,
        ),
        AuditCandidate(
            candidate_id="M4",
            label="Municipio Sudeste A",
            region="Sudeste",
            atypicality_score=85.0,
            amount_brl=3_500_000.0,
            audit_effort_hours=16.0,
        ),
    ]


def test_milp_respects_budget_and_regional_floor() -> None:
    constraints = AuditOptimizationConstraints(
        max_items=2,
        max_effort_hours=24.0,
        min_per_region={"Sul": 1},
    )
    plan = optimize_audit_portfolio(_sample_candidates(), constraints)

    selected_ids = {item.candidate_id for item in plan.selected}
    assert len(plan.selected) == 2
    assert "M3" in selected_ids  # Enforced regional coverage floor
    assert "M1" in selected_ids  # Highest remaining utility within 24h budget (8 + 12 = 20h)
    assert plan.total_effort_hours <= 24.0
    assert plan.objective_value > 0.0


def test_milp_raises_when_constraints_infeasible() -> None:
    constraints = AuditOptimizationConstraints(
        max_items=1,
        max_effort_hours=5.0,
        min_per_region={"Norte": 1},
    )
    with pytest.raises(ValueError, match="infeasible|failed"):
        optimize_audit_portfolio(_sample_candidates(), constraints)


def test_milp_handles_empty_candidates() -> None:
    constraints = AuditOptimizationConstraints(max_items=3, max_effort_hours=40.0)
    plan = optimize_audit_portfolio([], constraints)

    assert plan.selected == []
    assert plan.total_amount_brl == 0.0
    assert plan.solver_status == "empty_candidates"
