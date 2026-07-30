"""Explicit orchestration for the submitted V4 policy.

The submission accumulated eleven historical wrappers.  This module expresses
their final behavior directly: floor capture, reserved portfolio budget,
dual-genotype funnel eligibility, tail reclaim, and repair-candidate selection.
"""

from __future__ import annotations

import time
from typing import Any

from ogc_nexus.config import DEFAULT_ARM_LABELS, V4_CONFIG, V4Config
from ogc_nexus.construction.dense_polygon import select_gb5_v2_selection
from ogc_nexus.domain.codec import solution_to_placements
from ogc_nexus.optimization.early_floor import build_obj1_prefix_cp_floor
from ogc_nexus.optimization.small_cp import small_cp_profile
from ogc_nexus.search.funnel import (
    NEXUS_KERNEL_FUNNEL_SOURCE,
    run_kernel_funnel_evolutionary,
)
from ogc_nexus.search.portfolio import (
    PortfolioArmOutcome,
    PortfolioResult,
    build_p3_arm_portfolio_candidate,
)
from ogc_nexus.validation.official import validate_solution


class V4Runtime:
    """Per-call state for the final V4 pipeline; no module monkeypatches."""

    def __init__(self, config: V4Config = V4_CONFIG) -> None:
        self.config = config
        self.floor_context: dict[str, Any] = {}
        self.stage_budget: dict[str, Any] = {}
        self.tail_report: dict[str, Any] = {}
        self.funnel_report: dict[str, Any] = {}

    def build_floor(
        self,
        prob_info: dict,
        *,
        deadline: float,
        construction_budget_seconds: float,
    ):
        """Build the early verified floor and retain only eligibility metadata."""

        result = build_obj1_prefix_cp_floor(
            prob_info,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
        )
        self.floor_context.clear()
        solution = getattr(result, "solution", None)
        objective = getattr(result, "objective", None)
        if solution is None or objective is None or float(objective) <= 0.0:
            return result
        try:
            placements = solution_to_placements(solution)
            obj1 = sum(
                max(
                    0,
                    placement.exit_time
                    - int(prob_info["blocks"][block_id]["due_date"]),
                )
                for block_id, placement in placements.items()
            )
            share = (
                float(prob_info["weights"]["w1"])
                * float(obj1)
                / float(objective)
            )
            self.floor_context.update(
                objective=float(objective),
                obj1=float(obj1),
                weighted_obj1_share=share,
                n_blocks=len(prob_info["blocks"]),
            )
        except Exception:
            self.floor_context.clear()
        return result

    def _funnel_eligibility(self, available: float) -> tuple[bool, str]:
        if int(self.floor_context.get("n_blocks", 0)) < self.config.funnel_min_blocks:
            return False, "BLOCK_COUNT_BELOW_MINIMUM"
        if (
            float(self.floor_context.get("weighted_obj1_share", 0.0))
            < self.config.funnel_min_weighted_obj1_share
        ):
            return False, "OBJ1_SHARE_BELOW_THRESHOLD"
        if available < self.config.funnel_min_window_seconds:
            return False, "WINDOW_BELOW_THRESHOLD"
        return True, "ELIGIBLE"

    def build_portfolio(
        self,
        prob_info: dict,
        *,
        deadline: float,
        construction_budget_seconds: float,
        arms,
        workers: int,
        target_seconds: float,
        assignment_time_floor: float = 0.0,
        **portfolio_kwargs: Any,
    ) -> PortfolioResult:
        """Run either the eligible V4 funnel or the unchanged arm portfolio."""

        full_deadline = float(deadline)
        reserve = min(
            self.config.downstream_reserve_cap_seconds,
            self.config.downstream_reserve_fraction
            * max(0.0, float(construction_budget_seconds)),
        )
        portfolio_deadline = full_deadline - reserve
        available = max(0.0, portfolio_deadline - time.monotonic())
        eligible, eligibility_reason = self._funnel_eligibility(available)
        cp_profile = small_cp_profile(prob_info)
        reclaim = eligible and cp_profile is None and full_deadline > portfolio_deadline
        effective_deadline = full_deadline if reclaim else portfolio_deadline

        self.stage_budget.clear()
        self.stage_budget.update(
            full_heavy_deadline=full_deadline,
            portfolio_deadline=portfolio_deadline,
            downstream_reserved_seconds=reserve,
            portfolio_window_remaining_at_start=available,
        )
        self.tail_report.clear()
        self.tail_report.update(
            eligible=eligible,
            eligibility_reason=eligibility_reason,
            small_cp_profile=cp_profile,
            original_portfolio_deadline=portfolio_deadline,
            full_heavy_deadline=full_deadline,
            effective_funnel_deadline=effective_deadline,
            reclaimed_seconds=max(0.0, effective_deadline - portfolio_deadline),
            reclaimed=reclaim,
            reason=(
                "NO_GUIDED_REPAIR_AND_NO_SMALL_CP"
                if reclaim
                else "SMALL_CP_TAIL_PROTECTED"
                if cp_profile is not None
                else eligibility_reason
            ),
        )

        if not eligible:
            return build_p3_arm_portfolio_candidate(
                prob_info,
                deadline=portfolio_deadline,
                construction_budget_seconds=construction_budget_seconds,
                arms=arms,
                workers=workers,
                target_seconds=target_seconds,
                assignment_time_floor=max(
                    self.config.assignment_time_floor,
                    assignment_time_floor,
                ),
                **portfolio_kwargs,
            )
        return self._build_funnel_portfolio(
            prob_info,
            deadline=effective_deadline,
            construction_budget_seconds=construction_budget_seconds,
            workers=workers,
        )

    def _build_funnel_portfolio(
        self,
        prob_info: dict,
        *,
        deadline: float,
        construction_budget_seconds: float,
        workers: int,
    ) -> PortfolioResult:
        started = time.monotonic()
        policy = select_gb5_v2_selection(
            prob_info,
            max(
                self.config.funnel_policy_budget_seconds,
                float(construction_budget_seconds),
            ),
        ).policy
        result = run_kernel_funnel_evolutionary(
            prob_info,
            deadline=float(deadline),
            policy=policy,
            max_workers=max(1, min(4, int(workers))),
            enable_placement_lane=True,
            placement_lane_seconds=self.config.placement_lane_seconds,
        )
        official = (
            None
            if result.solution is None
            else validate_solution(prob_info, result.solution)
        )
        feasible = bool(official is not None and official.feasible)
        objective = (
            float(official.objective)
            if feasible and official.objective is not None
            else None
        )
        components = {} if official is None else (official.result or {})
        arm = PortfolioArmOutcome(
            label="rank_funnel",
            status=("NO_SOLUTION" if official is None else official.status),
            objective=objective,
            obj1=components.get("obj1"),
            obj2=components.get("obj2"),
            obj3=components.get("obj3"),
            seconds=time.monotonic() - started,
        )
        self.funnel_report.clear()
        self.funnel_report.update(
            eligible=True,
            reason="ELIGIBLE",
            available_seconds=max(0.0, float(deadline) - started),
            floor=dict(self.floor_context),
            stopped_by=result.stopped_by,
            policy={
                "profile": policy.profile,
                "probes": policy.polygon_overflow_probes,
                "native_orientation": policy.polygon_orientation_limit,
                "expanded_orientation": (
                    max(policy.polygon_orientation_limit, 8)
                    if policy.aspect_friendly
                    else max(policy.polygon_orientation_limit, 4)
                ),
            },
            winner=result.winner_name,
            winner_generation=result.winner_generation,
            objective=objective,
            obj1=components.get("obj1"),
            base_trajectories=len(result.base_trajectories),
            breeding_trajectories=len(result.breeding_trajectories),
            deep_trajectories=len(result.deep_trajectories),
            deep_specs=[spec.name for spec in result.deep_specs],
            trajectories=[
                {
                    "name": row.name,
                    "generation": row.generation,
                    "objective": row.objective,
                    "obj1": row.obj1,
                    "iterations": row.iterations,
                    "placement_key_count": (
                        0 if row.placement_keys is None else len(row.placement_keys)
                    ),
                }
                for row in (
                    *result.base_trajectories,
                    *result.breeding_trajectories,
                    *result.deep_trajectories,
                )
            ],
            elapsed=time.monotonic() - started,
        )
        return PortfolioResult(
            source=NEXUS_KERNEL_FUNNEL_SOURCE,
            solution=(result.solution if objective is not None else None),
            best_label=("rank_funnel" if objective is not None else None),
            best_objective=objective,
            best_assignment=None,
            guided_solution=None,
            guided_objective=None,
            guided_label=None,
            guided_assignment=None,
            guided_candidates=(),
            recoverable={},
            arms=(arm,),
            targets={},
            workers=max(1, min(4, int(workers))),
            elapsed=time.monotonic() - started,
        )

    def report(self) -> dict[str, object]:
        return {
            "floor_context": dict(self.floor_context),
            "stage_budget": dict(self.stage_budget),
            "tail_reclaim": dict(self.tail_report),
            "dual_genotype_funnel": dict(self.funnel_report),
        }


def select_repair_candidates(
    portfolio: PortfolioResult,
    count: int,
):
    """Preserve one default and one wide-family repair anchor, then keep-best."""

    limit = max(0, int(count))
    if not limit:
        return ()
    rows = tuple(portfolio.guided_candidates)
    default_rows = tuple(row for row in rows if row[1] in DEFAULT_ARM_LABELS)
    extra_rows = tuple(row for row in rows if row[1] not in DEFAULT_ARM_LABELS)
    anchors = []
    if default_rows:
        anchors.append(min(default_rows, key=lambda row: (row[0], row[1])))
    if extra_rows:
        anchors.append(min(extra_rows, key=lambda row: (row[0], row[1])))
    anchors.sort(
        key=lambda row: (
            row[0] - portfolio.recoverable.get(row[1], 0.0),
            row[0],
            row[1],
        )
    )

    original = portfolio.top_guided(max(limit, len(rows)))
    merged = []
    seen = set()
    for row in (*anchors, *original):
        if row[1] in seen:
            continue
        seen.add(row[1])
        merged.append(row)
        if len(merged) >= limit:
            break
    return tuple(merged)


__all__ = ["V4Runtime", "select_repair_candidates"]
