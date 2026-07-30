"""Two-fidelity evolutionary SWO for a short portfolio window.

Depth zero is used only as a rank-order surrogate.  Four base trajectories and
one rank-breeding wave run cheaply; at most four structurally diverse rank
vectors are then decoded from scratch at the production polygon depth.  Every
returned schedule is officially checked in its child and again in the parent.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import time
from dataclasses import dataclass, replace
from typing import Any, Iterable

from ogc_nexus.search.evolutionary import (
    officially_recheck_breeding_pairs,
    rank_breeding_specs,
    select_rank_breeding_pairs,
)
from ogc_nexus.search.multistart import (
    RankTrajectoryOutcome,
    RankTrajectorySpec,
    _execute_generation,
    _run_trajectory,
    first_generation_specs,
    multi_elite_restart_specs,
    officially_recheck_elites,
    officially_recheck_trajectories,
    select_official_best,
    select_restart_elites,
)
from ogc_nexus.search.placement_keys import sparse_placement_keys


NEXUS_KERNEL_FUNNEL_SOURCE = "NEXUS_V4_DUAL_GENOTYPE_FUNNEL"


@dataclass(frozen=True, slots=True)
class KernelFunnelResult:
    source: str
    solution: dict | None
    objective: float | None
    obj1: float | None
    winner_name: str | None
    winner_generation: int | None
    base_trajectories: tuple[RankTrajectoryOutcome, ...]
    breeding_trajectories: tuple[RankTrajectoryOutcome, ...]
    deep_trajectories: tuple[RankTrajectoryOutcome, ...]
    deep_specs: tuple[RankTrajectorySpec, ...]
    stopped_by: str
    elapsed: float


def _outcome_spec(
    outcome: RankTrajectoryOutcome,
    *,
    name: str,
    generation: int,
) -> RankTrajectorySpec:
    return RankTrajectorySpec(
        name=name,
        generation=generation,
        seed=0,
        initial_jitter=0.0,
        initial_ranks=(
            None
            if outcome.best_ranks is None
            else dict(outcome.best_ranks)
        ),
        jitter_order="lexical_block_id",
        orientation_limit=outcome.orientation_limit,
    )


def _deep_funnel_specs(
    base_specs: tuple[RankTrajectorySpec, ...],
    base: Iterable[RankTrajectoryOutcome],
    breeding: Iterable[RankTrajectoryOutcome],
    *,
    limit: int = 4,
) -> tuple[RankTrajectorySpec, ...]:
    """Keep orientation diversity, a base winner, and a bred winner."""

    base = tuple(base)
    breeding = tuple(breeding)
    selected: list[RankTrajectorySpec] = []
    seen: set[tuple[object, ...]] = set()

    def add(spec: RankTrajectorySpec) -> None:
        signature = (
            spec.orientation_limit,
            None
            if spec.initial_ranks is None
            else tuple(sorted(spec.initial_ranks.items())),
        )
        if signature in seen or len(selected) >= limit:
            return
        seen.add(signature)
        selected.append(spec)

    # The expanded baseline is a measured 60-second win on P33/P38 even before
    # SWO moves once.  Keep it independent of surrogate ranking quality.
    expanded = next(
        (spec for spec in base_specs if spec.name.startswith("expanded_")),
        None,
    )
    if expanded is not None:
        add(
            RankTrajectorySpec(
                name="deep_expanded_baseline",
                generation=3,
                seed=0,
                initial_jitter=0.0,
                initial_ranks=None,
                jitter_order="lexical_block_id",
                orientation_limit=expanded.orientation_limit,
            )
        )

    ordered_base = sorted(
        (row for row in base if row.objective is not None),
        key=lambda row: (float(row.objective), row.name),
    )
    ordered_breeding = sorted(
        (row for row in breeding if row.objective is not None),
        key=lambda row: (float(row.objective), row.name),
    )
    if ordered_base:
        add(
            _outcome_spec(
                ordered_base[0],
                name=f"deep_base_{ordered_base[0].name}",
                generation=3,
            )
        )
    if ordered_breeding:
        add(
            _outcome_spec(
                ordered_breeding[0],
                name=f"deep_bred_{ordered_breeding[0].name}",
                generation=3,
            )
        )

    elites = sorted(
        (
            elite
            for row in (*ordered_breeding, *ordered_base)
            for elite in row.elites
        ),
        key=lambda elite: (
            float(elite.objective),
            float(elite.obj1),
            elite.orientation_limit,
            elite.iteration,
        ),
    )
    elite_order = (
        (1, 0, *range(2, len(elites)))
        if len(elites) >= 2
        else tuple(range(len(elites)))
    )
    for index in elite_order:
        elite = elites[index]
        add(
            RankTrajectorySpec(
                name=f"deep_elite_{index}",
                generation=3,
                seed=0,
                initial_jitter=0.0,
                initial_ranks=dict(elite.ranks),
                jitter_order="lexical_block_id",
                orientation_limit=elite.orientation_limit,
            )
        )

    # Fill a sparse funnel with native baselines.  These also act as a decoded
    # construction floor if a shallow trajectory failed before exporting ranks.
    for spec in base_specs:
        add(
            RankTrajectorySpec(
                name=f"deep_baseline_{spec.name}",
                generation=3,
                seed=0,
                initial_jitter=0.0,
                initial_ranks=None,
                jitter_order="lexical_block_id",
                orientation_limit=spec.orientation_limit,
            )
        )
    return tuple(selected)


def _run_kernel_funnel_evolutionary_inner(
    prob_info: dict,
    *,
    deadline: float,
    policy: Any,
    max_workers: int = 4,
    max_iterations: int = 400,
    base_fraction: float = 0.36,
    breeding_fraction: float = 0.24,
    minimum_base_seconds: float = 8.0,
    minimum_breeding_seconds: float = 6.0,
    minimum_deep_seconds: float = 9.0,
    return_margin: float = 1.0,
    executor: Any = None,
) -> KernelFunnelResult:
    """Run two shallow rank generations and one deep parallel decode wave."""

    started = time.monotonic()
    outer_deadline = float(deadline) - max(0.0, float(return_margin))
    available = max(0.0, outer_deadline - started)
    empty = KernelFunnelResult(
        source=NEXUS_KERNEL_FUNNEL_SOURCE,
        solution=None,
        objective=None,
        obj1=None,
        winner_name=None,
        winner_generation=None,
        base_trajectories=(),
        breeding_trajectories=(),
        deep_trajectories=(),
        deep_specs=(),
        stopped_by="INSUFFICIENT_WINDOW",
        elapsed=time.monotonic() - started,
    )
    minimum_total = (
        minimum_base_seconds
        + minimum_breeding_seconds
        + minimum_deep_seconds
    )
    if available < minimum_total:
        return empty

    max_workers = max(1, min(4, int(max_workers)))
    native_orientation = int(policy.polygon_orientation_limit)
    expanded_orientation = (
        max(native_orientation, 8)
        if bool(getattr(policy, "aspect_friendly", False))
        else max(native_orientation, 4)
    )
    base_specs = first_generation_specs(
        native_orientation,
        expanded_orientation,
    )
    if max_workers < len(base_specs):
        preferred_names = (
            "expanded_j010_seed37",
            "native_j010_seed37",
            "native_j020_seed53",
            "native_deterministic",
        )
        by_name = {spec.name: spec for spec in base_specs}
        base_specs = tuple(by_name[name] for name in preferred_names[:max_workers])
    base_seconds = max(minimum_base_seconds, available * base_fraction)
    breed_seconds = max(minimum_breeding_seconds, available * breeding_fraction)
    if base_seconds + breed_seconds + minimum_deep_seconds > available:
        excess = base_seconds + breed_seconds + minimum_deep_seconds - available
        cut = min(excess, max(0.0, base_seconds - minimum_base_seconds))
        base_seconds -= cut
        excess -= cut
        breed_seconds -= min(
            excess,
            max(0.0, breed_seconds - minimum_breeding_seconds),
        )

    base_deadline = min(outer_deadline, started + base_seconds)
    raw_base = _execute_generation(
        prob_info,
        policy,
        base_specs,
        deadline=base_deadline,
        search_probes=0,
        orientation_limit=native_orientation,
        max_iterations=max_iterations,
        final_candidates=2,
        max_workers=max_workers,
        candidate_validation="objective_screen",
        executor=executor,
    )
    base = officially_recheck_trajectories(prob_info, raw_base)

    breed_start = time.monotonic()
    breed_deadline = min(outer_deadline, breed_start + breed_seconds)
    pairs = officially_recheck_breeding_pairs(
        prob_info,
        select_rank_breeding_pairs(base),
    )
    breed_specs = rank_breeding_specs(pairs, generation=2)
    if not breed_specs:
        parents = officially_recheck_elites(
            prob_info,
            select_restart_elites(base),
        )
        breed_specs = multi_elite_restart_specs(parents, generation=2)
    breed_specs = tuple(breed_specs[:max_workers])
    breeding: tuple[RankTrajectoryOutcome, ...] = ()
    if (
        breed_specs
        and breed_deadline - time.monotonic() >= minimum_breeding_seconds
    ):
        raw_breed = _execute_generation(
            prob_info,
            policy,
            breed_specs,
            deadline=breed_deadline,
            search_probes=0,
            orientation_limit=native_orientation,
            max_iterations=max_iterations,
            final_candidates=2,
            max_workers=max_workers,
            candidate_validation="objective_screen",
            executor=executor,
        )
        breeding = officially_recheck_trajectories(prob_info, raw_breed)

    deep_specs = _deep_funnel_specs(
        base_specs,
        base,
        breeding,
        limit=max_workers,
    )
    deep_remaining = outer_deadline - time.monotonic()
    deep: tuple[RankTrajectoryOutcome, ...] = ()
    stopped_by = "NO_DEEP_TIME"
    if deep_specs and deep_remaining >= minimum_deep_seconds:
        raw_deep = _execute_generation(
            prob_info,
            policy,
            deep_specs,
            deadline=outer_deadline,
            search_probes=int(policy.polygon_overflow_probes),
            orientation_limit=native_orientation,
            max_iterations=max_iterations,
            final_candidates=1,
            max_workers=max_workers,
            candidate_validation="objective_screen",
            executor=executor,
        )
        deep = officially_recheck_trajectories(prob_info, raw_deep)
        stopped_by = "DEEP_COMPLETED"

    winner = select_official_best((*base, *breeding, *deep))
    if winner is None:
        stopped_by = "NO_OFFICIAL_WINNER"
    return KernelFunnelResult(
        source=NEXUS_KERNEL_FUNNEL_SOURCE,
        solution=None if winner is None else winner.solution,
        objective=None if winner is None else winner.objective,
        obj1=None if winner is None else winner.obj1,
        winner_name=None if winner is None else winner.name,
        winner_generation=None if winner is None else winner.generation,
        base_trajectories=tuple(base),
        breeding_trajectories=tuple(breeding),
        deep_trajectories=tuple(deep),
        deep_specs=deep_specs,
        stopped_by=stopped_by,
        elapsed=time.monotonic() - started,
    )


def _run_legacy_then_placement_lane(payload: tuple[Any, ...]):
    """Preserve the measured legacy window, then search a second genotype.

    The short funnel recovered a downstream interval that has no repair or CP
    consumer on eligible large profiles.  The legacy rank lane already reached
    its measured P26/P40 winners in the pre-recovery window, so only the newly
    recovered tail is spent on sparse placement-row keys.  Both keyed children
    use the production-depth constructor and return independently checkable
    outcomes; the parent retains sole promotion authority.
    """

    (
        prob_info,
        policy,
        full_deadline,
        search_probes,
        native_orientation,
        expanded_orientation,
        max_iterations,
        candidate_validation,
        placement_seconds,
    ) = payload
    now = time.monotonic()
    total = max(0.0, float(full_deadline) - now)
    desired_reserve = max(15.0, total * 0.20)
    reserve = min(
        max(0.0, float(placement_seconds)),
        desired_reserve,
        max(0.0, total - 25.0),
    )
    legacy_deadline = float(full_deadline) - reserve
    legacy_spec = RankTrajectorySpec(
        name="legacy_full_native",
        generation=0,
        seed=0,
        initial_jitter=0.0,
        initial_ranks=None,
        jitter_order="priority",
        orientation_limit=int(native_orientation),
    )
    legacy = _run_trajectory(
        (
            prob_info,
            policy,
            legacy_spec,
            legacy_deadline,
            int(search_probes),
            int(native_orientation),
            int(max_iterations),
            1,
            candidate_validation,
        )
    )
    outcomes = [legacy]
    remaining = max(0.0, float(full_deadline) - time.monotonic())
    if remaining < 4.0:
        return tuple(outcomes)

    n_blocks = len(prob_info.get("blocks", ()))
    first_keys = sparse_placement_keys(
        n_blocks,
        mutation_rate=0.01,
        seed=1006,
    )
    # P38's production-depth keyed baseline takes about six seconds.  Give the
    # known-safe first genotype one complete decode, then leave the larger
    # slice to the inherited rank/orientation/placement combination.
    midpoint = time.monotonic() + remaining * 0.44
    first_spec = RankTrajectorySpec(
        name="placement_s001_seed1006_native",
        generation=1,
        seed=0,
        initial_jitter=0.0,
        initial_ranks=None,
        jitter_order="priority",
        orientation_limit=int(native_orientation),
        placement_keys=first_keys,
    )
    outcomes.append(
        _run_trajectory(
            (
                prob_info,
                policy,
                first_spec,
                min(float(full_deadline), midpoint),
                int(search_probes),
                int(native_orientation),
                int(max_iterations),
                1,
                candidate_validation,
            )
        )
    )

    remaining = max(0.0, float(full_deadline) - time.monotonic())
    if remaining < 3.0:
        return tuple(outcomes)
    second_keys = dict(first_keys)
    second_keys.update(sparse_placement_keys(
        n_blocks,
        mutation_rate=0.005,
        seed=2017,
    ))
    combined_orientation = (
        int(expanded_orientation)
        if total >= 120.0
        else int(native_orientation)
    )
    orientation_name = "expanded" if total >= 120.0 else "native"
    second_spec = RankTrajectorySpec(
        name=(
            "placement_elite1006_mut2017_"
            f"{orientation_name}_rankj005"
        ),
        generation=2,
        seed=17,
        initial_jitter=0.005,
        initial_ranks=(
            None
            if legacy.best_ranks is None
            else dict(legacy.best_ranks)
        ),
        jitter_order="lexical_block_id",
        orientation_limit=combined_orientation,
        placement_keys=second_keys,
    )
    outcomes.append(
        _run_trajectory(
            (
                prob_info,
                policy,
                second_spec,
                float(full_deadline),
                int(search_probes),
                int(native_orientation),
                int(max_iterations),
                1,
                candidate_validation,
            )
        )
    )
    return tuple(outcomes)


def run_kernel_funnel_evolutionary(
    prob_info: dict,
    *,
    deadline: float,
    policy: Any,
    max_workers: int = 4,
    max_iterations: int = 400,
    base_fraction: float = 0.36,
    breeding_fraction: float = 0.24,
    minimum_base_seconds: float = 8.0,
    minimum_breeding_seconds: float = 6.0,
    minimum_deep_seconds: float = 9.0,
    return_margin: float = 1.0,
    enable_placement_lane: bool = False,
    placement_lane_seconds: float = 120.0,
) -> KernelFunnelResult:
    """Reuse one process pool across all dependent short-window waves."""

    max_workers = max(1, min(4, int(max_workers)))
    kwargs = {
        "deadline": deadline,
        "policy": policy,
        "max_workers": max_workers,
        "max_iterations": max_iterations,
        "base_fraction": base_fraction,
        "breeding_fraction": breeding_fraction,
        "minimum_base_seconds": minimum_base_seconds,
        "minimum_breeding_seconds": minimum_breeding_seconds,
        "minimum_deep_seconds": minimum_deep_seconds,
        "return_margin": return_margin,
    }
    if max_workers <= 1:
        return _run_kernel_funnel_evolutionary_inner(
            prob_info,
            **kwargs,
        )
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
    ) as executor:
        native_orientation = int(policy.polygon_orientation_limit)
        expanded_orientation = (
            max(native_orientation, 8)
            if bool(getattr(policy, "aspect_friendly", False))
            else max(native_orientation, 4)
        )
        outer_deadline = float(deadline) - max(0.0, float(return_margin))
        if enable_placement_lane:
            legacy_future = executor.submit(
                _run_legacy_then_placement_lane,
                (
                    prob_info,
                    policy,
                    outer_deadline,
                    int(policy.polygon_overflow_probes),
                    native_orientation,
                    expanded_orientation,
                    max_iterations,
                    "objective_screen",
                    placement_lane_seconds,
                ),
            )
        else:
            legacy_spec = RankTrajectorySpec(
                name="legacy_full_native",
                generation=0,
                seed=0,
                initial_jitter=0.0,
                initial_ranks=None,
                jitter_order="priority",
                orientation_limit=native_orientation,
            )
            legacy_future = executor.submit(
                _run_trajectory,
                (
                    prob_info,
                    policy,
                    legacy_spec,
                    outer_deadline,
                    int(policy.polygon_overflow_probes),
                    native_orientation,
                    max_iterations,
                    1,
                    "objective_screen",
                ),
            )
        result = _run_kernel_funnel_evolutionary_inner(
            prob_info,
            executor=executor,
            max_workers=max_workers - 1,
            **{key: value for key, value in kwargs.items() if key != "max_workers"},
        )
        try:
            raw_outer = legacy_future.result()
            if isinstance(raw_outer, RankTrajectoryOutcome):
                raw_outer = (raw_outer,)
            checked_legacy = officially_recheck_trajectories(
                prob_info,
                tuple(raw_outer),
            )
        except Exception:
            checked_legacy = ()
        legacy = select_official_best(checked_legacy)
        deep = (*result.deep_trajectories, *checked_legacy)
        if (
            legacy is not None
            and (
                result.objective is None
                or float(legacy.objective) < float(result.objective)
            )
        ):
            return replace(
                result,
                solution=legacy.solution,
                objective=float(legacy.objective),
                obj1=legacy.obj1,
                winner_name=legacy.name,
                winner_generation=legacy.generation,
                deep_trajectories=tuple(deep),
            )
        return replace(result, deep_trajectories=tuple(deep))


__all__ = [
    "KernelFunnelResult",
    "NEXUS_KERNEL_FUNNEL_SOURCE",
    "run_kernel_funnel_evolutionary",
]
