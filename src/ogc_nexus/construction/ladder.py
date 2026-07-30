"""Concurrent construction insurance for time-sensitive large instances.

The primary exact-polygon build keeps the full deadline while a low-priority
child builds a cheap depth-zero floor. Both paths are organizer-checker gated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.geometry.polygon import build_fast_dense_bitset_schedule

from ogc_nexus.geometry.kernel_polygon import dense_builder
from ogc_nexus.construction.dense_polygon import select_gb5_v2_selection
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution


# Cheaper rungs, tried in order after the profile depth fails.  ``None`` means
# "the depth the production policy selected".  Depth 0 disables exact polygon
# overflow entirely and is the AABB-only predecessor of the current builder,
# measured at 2.4-2.5 seconds on 250-block instances.
@dataclass(frozen=True, slots=True)
class RungOutcome:
    """One attempted rung."""

    probes: int
    status: str
    objective: float | None
    seconds: float


@dataclass(frozen=True, slots=True)
class LadderResult:
    """First rung that produced an officially verified solution."""

    source: str
    solution: dict | None
    objective: float | None
    accepted_probes: int | None
    rungs: tuple[RungOutcome, ...]
    elapsed: float

    @property
    def degraded(self) -> bool:
        """True when a cheaper rung than the profile depth was accepted."""

        return bool(self.rungs) and len(self.rungs) > 1 and self.solution is not None


P3_INSURED_SOURCE = "NEXUS_V4_INSURED_FLOOR"

# Cheap insurance rung.  Depth 0 disables exact polygon overflow and measured
# 2.4-2.6 seconds on 250-block instances.
INSURANCE_PROBES = 0

_FORK: dict[str, Any] = {}


def _insurance_child(_: int) -> dict[str, Any]:
    """Child entry: build and officially verify the cheap rung.

    The child lowers its own scheduling priority first.  Measured on prob_40 --
    the one instance whose build fills 99.4% of the horizon -- an unniced child
    moved the parent from a 1.5-second margin to 0.7 seconds.  The insurance is
    worth a small margin loss (a timeout becomes 135x better instead of
    catastrophic) but there is no reason to pay more of it than necessary, and
    the child only needs about 2.5 seconds of a 56-second window.
    """

    try:
        import os

        os.nice(19)
    except Exception:
        pass

    prob_info = _FORK["prob_info"]
    policy = _FORK["policy"]
    deadline = _FORK["deadline"]
    started = time.monotonic()
    try:
        schedule = dense_builder()(
            prob_info,
            deadline=deadline,
            empty_state_lookahead=0,
            order_policy=policy.order_policy,
            placement_policy=policy.placement_policy,
            objective_aware_bays=policy.objective_aware_bays,
            polygon_overflow_probes=INSURANCE_PROBES,
            polygon_probe_policy=policy.polygon_probe_policy,
            polygon_orientation_limit=policy.polygon_orientation_limit,
            polygon_vertex_contacts=policy.polygon_vertex_contacts,
            polygon_candidate_mode=policy.polygon_candidate_mode,
            interior_predicate=policy.interior_predicate,
            candidate_breadth_probes=policy.candidate_breadth_probes,
            third_orientation_max_aspect=policy.third_orientation_max_aspect,
        )
        candidate = placements_to_solution(schedule.placements)
    except Exception as exc:
        return {
            "status": f"ERROR {type(exc).__name__}",
            "objective": None,
            "solution": None,
            "seconds": time.monotonic() - started,
        }
    outcome = validate_solution(prob_info, candidate)
    return {
        "status": outcome.status,
        "objective": (
            float(outcome.objective)
            if outcome.feasible and outcome.objective is not None
            else None
        ),
        "solution": (
            candidate if outcome.feasible and outcome.objective is not None else None
        ),
        "seconds": time.monotonic() - started,
    }


def build_with_insurance(
    prob_info: dict[str, Any],
    *,
    deadline: float,
    construction_budget_seconds: float,
    insurance: bool = True,
) -> LadderResult:
    """Run the profile build on the full horizon with a concurrent cheap rung."""

    import multiprocessing as mp

    started = time.monotonic()
    policy = select_gb5_v2_selection(prob_info, construction_budget_seconds).policy
    outcomes: list[RungOutcome] = []

    pool = None
    pending = None
    if insurance and policy.polygon_overflow_probes != INSURANCE_PROBES:
        _FORK.clear()
        _FORK.update(prob_info=prob_info, policy=policy, deadline=deadline)
        try:
            pool = mp.get_context("fork").Pool(processes=1)
            pending = pool.apply_async(_insurance_child, (0,))
        except Exception:
            pool = None
            pending = None

    primary_started = time.monotonic()
    primary_solution: dict | None = None
    primary_objective: float | None = None
    try:
        schedule = dense_builder()(
            prob_info,
            deadline=deadline,
            empty_state_lookahead=0,
            order_policy=policy.order_policy,
            placement_policy=policy.placement_policy,
            objective_aware_bays=policy.objective_aware_bays,
            polygon_overflow_probes=policy.polygon_overflow_probes,
            polygon_probe_policy=policy.polygon_probe_policy,
            polygon_orientation_limit=policy.polygon_orientation_limit,
            polygon_vertex_contacts=policy.polygon_vertex_contacts,
            polygon_candidate_mode=policy.polygon_candidate_mode,
            interior_predicate=policy.interior_predicate,
            candidate_breadth_probes=policy.candidate_breadth_probes,
            third_orientation_max_aspect=policy.third_orientation_max_aspect,
        )
        candidate = placements_to_solution(schedule.placements)
        outcome = validate_solution(prob_info, candidate)
        if outcome.feasible and outcome.objective is not None:
            primary_solution = candidate
            primary_objective = float(outcome.objective)
        outcomes.append(
            RungOutcome(
                probes=policy.polygon_overflow_probes,
                status=outcome.status,
                objective=primary_objective,
                seconds=time.monotonic() - primary_started,
            )
        )
    except Exception as exc:
        outcomes.append(
            RungOutcome(
                probes=policy.polygon_overflow_probes,
                status=f"ERROR {type(exc).__name__}",
                objective=None,
                seconds=time.monotonic() - primary_started,
            )
        )

    insured_solution: dict | None = None
    insured_objective: float | None = None
    if pending is not None:
        # Only collect the child when the parent has nothing; otherwise the
        # parent's answer is strictly better and waiting would burn the return
        # margin for no reason.
        if primary_solution is None:
            try:
                row = pending.get(timeout=max(0.0, deadline - time.monotonic()))
                insured_solution = row.get("solution")
                insured_objective = row.get("objective")
                outcomes.append(
                    RungOutcome(
                        probes=INSURANCE_PROBES,
                        status=row.get("status", "UNKNOWN"),
                        objective=insured_objective,
                        seconds=float(row.get("seconds", 0.0)),
                    )
                )
            except Exception:
                outcomes.append(
                    RungOutcome(
                        probes=INSURANCE_PROBES,
                        status="INSURANCE_UNAVAILABLE",
                        objective=None,
                        seconds=0.0,
                    )
                )
        if pool is not None:
            pool.terminate()
            pool.join()
        _FORK.clear()

    if primary_solution is not None:
        return LadderResult(
            source=P3_INSURED_SOURCE,
            solution=primary_solution,
            objective=primary_objective,
            accepted_probes=policy.polygon_overflow_probes,
            rungs=tuple(outcomes),
            elapsed=time.monotonic() - started,
        )
    return LadderResult(
        source=P3_INSURED_SOURCE,
        solution=insured_solution,
        objective=insured_objective,
        accepted_probes=None if insured_solution is None else INSURANCE_PROBES,
        rungs=tuple(outcomes),
        elapsed=time.monotonic() - started,
    )


__all__ = [
    "INSURANCE_PROBES",
    "LadderResult",
    "P3_INSURED_SOURCE",
    "RungOutcome",
    "build_with_insurance",
]
