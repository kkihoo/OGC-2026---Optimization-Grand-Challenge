"""Parallel multi-start trajectories for dispatch-rank search.

Each worker is single-threaded and pickle-safe. The parent rechecks every
promotable trajectory with the organizer checker.
"""

from __future__ import annotations

import concurrent.futures
import functools
import multiprocessing
import os
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable


@dataclass(frozen=True, slots=True)
class RankTrajectorySpec:
    """One deterministic SWO trajectory."""

    name: str
    generation: int
    seed: int
    initial_jitter: float
    initial_ranks: dict[int, int] | None = None
    jitter_order: str = "priority"
    orientation_limit: int | None = None
    placement_keys: dict[int, float] | None = None


@dataclass(frozen=True, slots=True)
class RankTrajectoryElite:
    """One retained rank parent; the flag records parent-checker verification."""

    iteration: int
    objective: float
    obj1: float
    ranks: dict[int, int]
    solution: dict
    orientation_limit: int
    official_rechecked: bool = False
    placement_keys: dict[int, float] | None = None


@dataclass(frozen=True, slots=True)
class RankTrajectoryOutcome:
    """Lean, pickle-safe child result."""

    name: str
    generation: int
    seed: int
    initial_jitter: float
    solution: dict | None
    objective: float | None
    obj1: float | None
    best_ranks: dict[int, int] | None
    baseline_objective: float | None
    baseline_obj1: float | None
    iterations: int
    improvements: int
    best_iteration: int
    checker_calls: int
    build_failures: int
    stopped_by: str
    elapsed: float
    official_rechecked: bool = False
    error: str | None = None
    jitter_order: str = "priority"
    orientation_limit: int | None = None
    elites: tuple[RankTrajectoryElite, ...] = ()
    candidate_validation: str = "official"
    objective_screen_enabled: bool = False
    screened_candidates: int = 0
    placement_keys: dict[int, float] | None = None


FIRST_GENERATION: tuple[tuple[str, int, float, str], ...] = (
    ("native_deterministic", 0, 0.00, "native"),
    ("native_j010_seed37", 37, 0.10, "native"),
    ("native_j020_seed53", 53, 0.20, "native"),
    ("expanded_j010_seed37", 37, 0.10, "expanded"),
)

def first_generation_specs(
    native_orientation: int = 3,
    expanded_orientation: int = 8,
) -> tuple[RankTrajectorySpec, ...]:
    return tuple(
        RankTrajectorySpec(
            name,
            1,
            seed,
            jitter,
            orientation_limit=(
                native_orientation
                if orientation_kind == "native"
                else expanded_orientation
            ),
        )
        for name, seed, jitter, orientation_kind in FIRST_GENERATION
    )


def multi_elite_restart_specs(
    elites: Iterable[RankTrajectoryElite],
    generation: int = 2,
) -> tuple[RankTrajectorySpec, ...]:
    """Restart several parents instead of assuming the best parent breeds best.

    P33 falsified that assumption: a rank at 7,834,134 restarted to 7,549,456,
    while the later 7,807,202 rank restarted only to 7,641,195.  So the slots
    must cover more than one parent.

    They must also cover more than one jitter *magnitude*, and the earlier plan
    -- parent-0 at 0.00 and 0.05, parents 1/2 at 0.00 -- lost that.  Measured on
    the two instances that carry 59% of the public headroom mass, with the
    official checker:

      P38 restart winner  jitter 0.05    41,538,715 -> 39,580,568  obj1 2961->2826
      P27 restart winner  jitter 0.005   24,985,659 -> 24,924,508  obj1 1717->1716

    P27's winning magnitude was **0.005**, which that plan does not generate at
    all.  And the jitter-0.00 restart of the best parent returned *exactly* the
    parent objective with ``improvements=0`` on both instances -- squeaky is
    deterministic from a given rank vector, so re-running a converged parent
    without perturbation re-derives it.

    Parent score is not offspring potential, however.  With the expanded O4
    lane enabled on P38, its 40,808,455 elite outranked the native-j20
    41,538,715 elite, yet only the latter produced 39,580,568 under 5% jitter.
    P33 separately needs the best lane's runner-up without jitter.  The four
    slots therefore cover: best parent at the two measured winning magnitudes,
    best-lane runner-up unperturbed, and the best other-lane parent at 5%.
    This preserves all measured P27/P33/P38 breeding paths without assuming
    that the numerically best parent is the most fertile one.
    """

    parents = list(elites)[:3]
    if not parents:
        return ()
    while len(parents) < 3:
        parents.append(parents[0])
    plan = (
        ("elite0_j0005", parents[0], 17, 0.005),
        ("elite0_j005", parents[0], 37, 0.05),
        ("elite1_j000", parents[1], 0, 0.00),
        ("elite2_j005", parents[2], 37, 0.05),
    )
    return tuple(
        RankTrajectorySpec(
            name=f"g{generation}_{name}" if generation != 2 else name,
            generation=generation,
            seed=seed,
            initial_jitter=jitter,
            initial_ranks=dict(parent.ranks),
            jitter_order="lexical_block_id",
            orientation_limit=parent.orientation_limit,
            placement_keys=(
                None
                if parent.placement_keys is None
                else dict(parent.placement_keys)
            ),
        )
        for name, parent, seed, jitter in plan
    )


def _run_trajectory(payload: tuple[Any, ...]) -> RankTrajectoryOutcome:
    (
        prob_info,
        policy,
        spec,
        deadline,
        search_probes,
        orientation_limit,
        max_iterations,
        final_candidates,
        candidate_validation,
    ) = payload

    # Keep each process single-threaded.  Four independent rank trajectories
    # are the four useful cores; nested BLAS/OpenMP threads only add contention.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    try:
        from ogc_nexus.geometry.kernel_polygon import (
            build_kernel_dense_bitset_schedule,
        )
        from ogc_nexus.search.placement_keys import build_with_placement_keys
        from ogc_nexus.search.priority import search_priority_order

        used_orientation_limit = (
            orientation_limit
            if spec.orientation_limit is None
            else spec.orientation_limit
        )
        builder = build_kernel_dense_bitset_schedule
        if spec.placement_keys:
            builder = functools.partial(
                build_with_placement_keys,
                placement_keys=dict(spec.placement_keys),
                builder=build_kernel_dense_bitset_schedule,
            )
        result = search_priority_order(
            prob_info,
            deadline=deadline,
            search_probes=search_probes,
            final_probes=search_probes,
            orientation_limit=used_orientation_limit,
            final_orientation_limit=used_orientation_limit,
            final_reserve_seconds=0.0,
            final_candidates=final_candidates,
            max_iterations=max_iterations,
            credit_mode="squeaky",
            policy=policy,
            seed=spec.seed,
            initial_jitter=spec.initial_jitter,
            jitter_order=spec.jitter_order,
            initial_ranks=spec.initial_ranks,
            builder=builder,
            candidate_validation=candidate_validation,
        )
        return RankTrajectoryOutcome(
            name=spec.name,
            generation=spec.generation,
            seed=spec.seed,
            initial_jitter=spec.initial_jitter,
            solution=result.solution,
            objective=result.objective,
            obj1=result.obj1,
            best_ranks=(
                None if result.best_ranks is None else dict(result.best_ranks)
            ),
            baseline_objective=result.baseline_objective,
            baseline_obj1=result.baseline_obj1,
            iterations=result.iterations,
            improvements=result.improvements,
            best_iteration=result.best_iteration,
            checker_calls=result.checker_calls,
            build_failures=result.build_failures,
            stopped_by=result.stopped_by,
            elapsed=result.elapsed,
            jitter_order=spec.jitter_order,
            orientation_limit=(
                orientation_limit
                if spec.orientation_limit is None
                else spec.orientation_limit
            ),
            candidate_validation=result.candidate_validation,
            objective_screen_enabled=result.objective_screen_enabled,
            screened_candidates=result.screened_candidates,
            placement_keys=(
                None
                if spec.placement_keys is None
                else dict(spec.placement_keys)
            ),
            elites=tuple(
                RankTrajectoryElite(
                    iteration=finalist.iteration,
                    objective=finalist.objective,
                    obj1=finalist.obj1,
                    ranks=dict(finalist.ranks),
                    solution=finalist.solution,
                    orientation_limit=used_orientation_limit,
                    placement_keys=(
                        None
                        if spec.placement_keys is None
                        else dict(spec.placement_keys)
                    ),
                )
                for finalist in result.finalists[:final_candidates]
            ),
        )
    except Exception as exc:  # one failed lane must not kill the portfolio
        return RankTrajectoryOutcome(
            name=spec.name,
            generation=spec.generation,
            seed=spec.seed,
            initial_jitter=spec.initial_jitter,
            solution=None,
            objective=None,
            obj1=None,
            best_ranks=None,
            baseline_objective=None,
            baseline_obj1=None,
            iterations=0,
            improvements=0,
            best_iteration=-1,
            checker_calls=0,
            build_failures=1,
            stopped_by="WORKER_EXCEPTION",
            elapsed=0.0,
            error=f"{type(exc).__name__}: {exc}",
            jitter_order=spec.jitter_order,
            orientation_limit=(
                orientation_limit
                if spec.orientation_limit is None
                else spec.orientation_limit
            ),
            placement_keys=(
                None
                if spec.placement_keys is None
                else dict(spec.placement_keys)
            ),
        )


def _execute_generation(
    prob_info: dict,
    policy: Any,
    specs: Iterable[RankTrajectorySpec],
    *,
    deadline: float,
    search_probes: int,
    orientation_limit: int,
    max_iterations: int,
    final_candidates: int,
    max_workers: int,
    candidate_validation: str = "official",
    executor: Any = None,
) -> list[RankTrajectoryOutcome]:
    specs = tuple(specs)
    if not specs:
        return []
    payloads = [
        (
            prob_info,
            policy,
            spec,
            deadline,
            search_probes,
            orientation_limit,
            max_iterations,
            final_candidates,
            candidate_validation,
        )
        for spec in specs
    ]
    if max_workers <= 1:
        return [_run_trajectory(payload) for payload in payloads]

    def collect(pool) -> list[RankTrajectoryOutcome]:
        outcomes: list[RankTrajectoryOutcome] = []
        futures = [pool.submit(_run_trajectory, payload) for payload in payloads]
        for future in concurrent.futures.as_completed(futures):
            try:
                outcomes.append(future.result())
            except Exception as exc:
                # A broken process has no solution to promote.  The other
                # futures are still collected by the context manager.
                outcomes.append(
                    RankTrajectoryOutcome(
                        name="broken_worker",
                        generation=specs[0].generation,
                        seed=-1,
                        initial_jitter=0.0,
                        solution=None,
                        objective=None,
                        obj1=None,
                        best_ranks=None,
                        baseline_objective=None,
                        baseline_obj1=None,
                        iterations=0,
                        improvements=0,
                        best_iteration=-1,
                        checker_calls=0,
                        build_failures=1,
                        stopped_by="BROKEN_PROCESS",
                        elapsed=0.0,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        outcomes.sort(key=lambda item: (item.generation, item.name))
        return outcomes

    if executor is not None:
        return collect(executor)

    # A clean process keeps geometry caches and module-level kernel patches
    # lane-local.  Callers with several dependent waves may provide one pool and
    # avoid paying spawn/import three times in a short window.
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(max_workers, len(specs)),
        mp_context=context,
    ) as owned_executor:
        return collect(owned_executor)


def officially_recheck_trajectories(
    prob_info: dict,
    trajectories: Iterable[RankTrajectoryOutcome],
    *,
    validator: Callable[[dict, dict], Any] | None = None,
    recheck_elites: bool = False,
) -> tuple[RankTrajectoryOutcome, ...]:
    """Fail closed and replace child winner scores with parent official scores.

    Rechecking every finalist is deliberately opt-in.  A four-lane generation
    can retain 32 finalists, but generation 2 consumes only three of them.
    The run path first chooses those three candidates, checks exactly those,
    and never spends the return margin validating unused rank vectors.
    """

    if validator is None:
        from ogc_nexus.validation.official import validate_solution

        validator = validate_solution
    checked: list[RankTrajectoryOutcome] = []
    for trajectory in trajectories:
        if trajectory.solution is None:
            checked.append(trajectory)
            continue
        try:
            outcome = validator(prob_info, trajectory.solution)
        except Exception as exc:
            checked.append(
                replace(
                    trajectory,
                    solution=None,
                    objective=None,
                    obj1=None,
                    best_ranks=None,
                    elites=(),
                    stopped_by="PARENT_CHECKER_EXCEPTION",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        if not outcome.feasible or outcome.objective is None:
            checked.append(
                replace(
                    trajectory,
                    solution=None,
                    objective=None,
                    obj1=None,
                    best_ranks=None,
                    elites=(),
                    stopped_by="PARENT_REJECTED",
                )
            )
            continue
        checked_elites = trajectory.elites
        if recheck_elites:
            checked_elites = officially_recheck_elites(
                prob_info,
                trajectory.elites,
                validator=validator,
            )
        checked.append(
            replace(
                trajectory,
                objective=float(outcome.objective),
                obj1=float((outcome.result or {}).get("obj1", 0.0)),
                official_rechecked=True,
                elites=tuple(checked_elites),
            )
        )
    return tuple(checked)


def officially_recheck_elites(
    prob_info: dict,
    elites: Iterable[RankTrajectoryElite],
    *,
    validator: Callable[[dict, dict], Any] | None = None,
) -> tuple[RankTrajectoryElite, ...]:
    """Parent-check only the rank parents that will actually be restarted."""

    if validator is None:
        from ogc_nexus.validation.official import validate_solution

        validator = validate_solution
    checked: list[RankTrajectoryElite] = []
    for elite in elites:
        try:
            outcome = validator(prob_info, elite.solution)
        except Exception:
            continue
        if not outcome.feasible or outcome.objective is None:
            continue
        checked.append(
            replace(
                elite,
                objective=float(outcome.objective),
                obj1=float((outcome.result or {}).get("obj1", 0.0)),
                official_rechecked=True,
            )
        )
    return tuple(checked)


def select_official_best(
    trajectories: Iterable[RankTrajectoryOutcome],
) -> RankTrajectoryOutcome | None:
    valid = [
        trajectory
        for trajectory in trajectories
        if trajectory.official_rechecked
        and trajectory.solution is not None
        and trajectory.objective is not None
    ]
    if not valid:
        return None
    return min(
        valid,
        key=lambda item: (
            float(item.objective),
            float("inf") if item.obj1 is None else float(item.obj1),
            item.generation,
            item.name,
        ),
    )


def select_restart_elites(
    trajectories: Iterable[RankTrajectoryOutcome],
    *,
    limit: int = 3,
) -> tuple[RankTrajectoryElite, ...]:
    """Choose a small diverse candidate set for subsequent parent checking."""

    valid = sorted(
        (
            trajectory
            for trajectory in trajectories
            if trajectory.official_rechecked
            and trajectory.objective is not None
            and trajectory.elites
        ),
        key=lambda trajectory: (
            float(trajectory.objective),
            trajectory.name,
        ),
    )
    if not valid or limit <= 0:
        return ()

    candidates: list[RankTrajectoryElite] = []
    # The best lane contributes two parents because P33's second-best parent
    # bred the best child.  Other lanes then contribute one each before any
    # remaining same-lane elites are considered.
    candidates.extend(valid[0].elites[:2])
    candidates.extend(trajectory.elites[0] for trajectory in valid[1:])
    candidates.extend(
        elite
        for trajectory in valid
        for elite in trajectory.elites[2:]
    )

    selected: list[RankTrajectoryElite] = []
    seen: set[tuple[object, ...]] = set()
    for elite in candidates:
        signature = (
            tuple(sorted(elite.ranks.items())),
            None
            if elite.placement_keys is None
            else tuple(sorted(elite.placement_keys.items())),
        )
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(elite)
        if len(selected) >= limit:
            break
    return tuple(selected)


__all__ = [
    "FIRST_GENERATION",
    "RankTrajectoryElite",
    "RankTrajectoryOutcome",
    "RankTrajectorySpec",
    "first_generation_specs",
    "multi_elite_restart_specs",
    "officially_recheck_elites",
    "officially_recheck_trajectories",
    "select_official_best",
    "select_restart_elites",
]
