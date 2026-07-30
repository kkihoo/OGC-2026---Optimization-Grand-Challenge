"""Production OBJ1 prefix rollout with a verified unchanged-build floor.

The late repair stack can only move blocks after the constructor has already
consumed the useful early space.  This module intervenes one level higher: it
forks four input-only construction trajectories at the first nontrivial
release epoch and keeps the lowest organizer-verified complete solution.

The four lanes are:

* the unchanged ``off`` construction;
* one deterministic workload-prefix action under ``off``;
* one input-only assignment target, optionally combined with that action;
* a niced depth-0 insurance construction.

No instance identifier, reference solution, incumbent score, or benchmark
telemetry participates in routing.  Profiles outside the measured OBJ1 regime
fail open to the existing insured builder.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ogc_nexus.construction import dense_bitset
from ogc_nexus.geometry.polygon import build_fast_dense_bitset_schedule
from ogc_nexus.construction.dense_polygon import select_gb5_v2_selection
from ogc_nexus.optimization.small_cp import small_cp_profile
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution

from ogc_nexus.optimization.assignment import (
    AssignmentTarget,
    footprint_area,
    solve_assignment_target,
)
from ogc_nexus.construction.ladder import build_with_insurance


P3_OBJ1_PREFIX_SOURCE = "P3_OBJ1_PREFIX_RACE_4CORE"
PRESSURE_THRESHOLD = 0.60
ASSIGNMENT_SECONDS = 2.0
BASE_GRACE_FRACTION = 0.12
BASE_GRACE_MIN_SECONDS = 1.0
CAPACITY_GRACE_FRACTION = 0.30
CAPACITY_GRACE_MAX_SECONDS = 7.0
KNIFE_EDGE_BLOCKS = 250
KNIFE_EDGE_MEAN_PROCESSING = 15.0
PREFIX_RACE_MIN_MEAN_PROCESSING = 10.0
PREFIX_RACE_MIN_W1 = 1000.0
SERVER_CORE_CAP = 4

_FORK: dict[str, Any] = {}


@dataclass(frozen=True, slots=True)
class OrderFix:
    """One priority-slot permutation at one release epoch."""

    day: int
    source: tuple[int, ...]
    target: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.day) is not int or self.day < 0:
            raise ValueError("order-fix day must be a nonnegative exact int")
        if len(self.source) < 2 or set(self.source) != set(self.target):
            raise ValueError("order-fix source/target must be equal nontrivial sets")
        if len(set(self.source)) != len(self.source):
            raise ValueError("order-fix source contains duplicates")


@dataclass(frozen=True, slots=True)
class PrefixState:
    """Small immutable constructor-prefix intervention."""

    bay_fixes: tuple[tuple[int, int], ...] = ()
    order_fixes: tuple[OrderFix, ...] = ()

    def __post_init__(self) -> None:
        if tuple(sorted(self.bay_fixes)) != self.bay_fixes:
            raise ValueError("bay fixes must be sorted")
        if len({block_id for block_id, _bay in self.bay_fixes}) != len(
            self.bay_fixes
        ):
            raise ValueError("bay fixes contain duplicate blocks")
        days = [fix.day for fix in self.order_fixes]
        if days != sorted(days) or len(set(days)) != len(days):
            raise ValueError("order fixes must have unique sorted days")

    def with_bay(self, block_id: int, bay_id: int) -> "PrefixState":
        fixes = dict(self.bay_fixes)
        fixes[int(block_id)] = int(bay_id)
        return PrefixState(tuple(sorted(fixes.items())), self.order_fixes)

    def with_order(
        self,
        day: int,
        source: Sequence[int],
        target: Sequence[int],
    ) -> "PrefixState":
        fixes = {fix.day: fix for fix in self.order_fixes}
        fixes[int(day)] = OrderFix(
            int(day),
            tuple(int(value) for value in source),
            tuple(int(value) for value in target),
        )
        return PrefixState(
            self.bay_fixes,
            tuple(fixes[key] for key in sorted(fixes)),
        )

    def payload(self) -> dict[str, object]:
        return {
            "bay_fixes": {
                str(block_id): bay_id for block_id, bay_id in self.bay_fixes
            },
            "order_fixes": [
                {
                    "day": fix.day,
                    "source": list(fix.source),
                    "target": list(fix.target),
                }
                for fix in self.order_fixes
            ],
        }

    def signature(self) -> str:
        payload = json.dumps(
            self.payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class CandidateState:
    """Named prefix action selected before any construction is scored."""

    label: str
    state: PrefixState


@dataclass(frozen=True, slots=True)
class PrefixLaneOutcome:
    """Detached child result retained by the parent."""

    label: str
    status: str
    solution: dict[str, Any] | None
    objective: float | None
    stage: int | None
    wall_seconds: float
    assignment_status: str | None = None
    assignment_optimal: bool | None = None

    @property
    def feasible(self) -> bool:
        return (
            self.solution is not None
            and self.objective is not None
            and self.stage == 5
        )


@dataclass(frozen=True, slots=True)
class Obj1PrefixFloorResult:
    """Drop-in construction-floor result for ``p3_repair_entry``."""

    source: str
    solution: dict[str, Any] | None
    objective: float | None
    winner_label: str | None
    guided_label: str | None
    guided_lane_label: str | None
    pressure: float | None
    policy: Any | None
    release_epoch_day: int | None
    production_epoch_order: tuple[int, ...]
    action: CandidateState | None
    lanes: tuple[PrefixLaneOutcome, ...]
    elapsed: float
    legacy_reason: str | None


def prefix_race_eligibility(problem: Mapping[str, Any]) -> tuple[bool, str]:
    """Route only the measured OBJ1 regime; malformed input fails open."""

    blocks = problem.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return False, "INVALID_BLOCKS_FAIL_OPEN"
    try:
        mean_processing = math.fsum(
            float(block["processing_time"]) for block in blocks
        ) / len(blocks)
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return False, "INVALID_PROCESSING_FAIL_OPEN"
    if not math.isfinite(mean_processing):
        return False, "INVALID_PROCESSING_FAIL_OPEN"
    if mean_processing < PREFIX_RACE_MIN_MEAN_PROCESSING:
        return False, "SHORT_PROCESSING_LEGACY"
    if (
        len(blocks) >= KNIFE_EDGE_BLOCKS
        and mean_processing >= KNIFE_EDGE_MEAN_PROCESSING
    ):
        return False, "LARGE_LONG_PROCESSING_KNIFE_EDGE"
    weights = problem.get("weights")
    if not isinstance(weights, Mapping):
        return False, "INVALID_WEIGHTS_FAIL_OPEN"
    try:
        w1 = float(weights["w1"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "INVALID_W1_FAIL_OPEN"
    if not math.isfinite(w1) or w1 < 0.0:
        return False, "INVALID_W1_FAIL_OPEN"
    if w1 < PREFIX_RACE_MIN_W1:
        return False, "LOW_OBJ1_WEIGHT_LEGACY"
    return True, "ELIGIBLE"


def exact_footprint_time_pressure(problem: Mapping[str, Any]) -> float:
    """Exact footprint demand divided by aggregate bay-time capacity."""

    blocks = problem["blocks"]
    bays = problem["bays"]
    if not blocks or not bays:
        raise ValueError("problem must contain blocks and bays")
    first_release = min(int(block["release_time"]) for block in blocks)
    last_due = max(int(block["due_date"]) for block in blocks)
    horizon = last_due - first_release
    capacity = math.fsum(
        float(bay["width"]) * float(bay["height"]) for bay in bays
    )
    demand = math.fsum(
        footprint_area(block) * int(block["processing_time"])
        for block in blocks
    )
    denominator = capacity * horizon
    if (
        not math.isfinite(demand)
        or not math.isfinite(denominator)
        or demand < 0.0
        or denominator <= 0.0
    ):
        raise ValueError("invalid footprint-time pressure inputs")
    return demand / denominator


def select_guided_target(
    problem: Mapping[str, Any],
    *,
    pressure_threshold: float = PRESSURE_THRESHOLD,
) -> tuple[str, float]:
    """Choose one assignment target from immutable instance features."""

    if (
        not math.isfinite(float(pressure_threshold))
        or not 0.0 < float(pressure_threshold) < 1.0
    ):
        raise ValueError("pressure threshold must be finite and within (0, 1)")
    pressure = exact_footprint_time_pressure(problem)
    label = (
        "capacity"
        if len(problem["bays"]) <= 3 or pressure >= pressure_threshold
        else "balance@0.05"
    )
    return label, pressure


def first_release_epoch(
    problem: Mapping[str, Any],
    *,
    minimum_size: int = 3,
) -> tuple[int, tuple[int, ...]]:
    """Return the first release cohort large enough to permute."""

    by_release: dict[int, list[int]] = {}
    for block_id, block in enumerate(problem["blocks"]):
        by_release.setdefault(int(block["release_time"]), []).append(block_id)
    for day in sorted(by_release):
        if len(by_release[day]) >= minimum_size:
            return day, tuple(by_release[day])
    raise ValueError("problem has no qualifying release epoch")


def production_epoch_order(
    problem: Mapping[str, Any],
    policy: Any,
    *,
    minimum_size: int = 3,
) -> tuple[int, tuple[int, ...]]:
    """Reproduce the constructor order at the selected input-only epoch."""

    day, released = first_release_epoch(problem, minimum_size=minimum_size)
    blocks = problem["blocks"]
    boxes = tuple(
        dense_bitset._shape_boxes(block, include_geometry=False)
        for block in blocks
    )
    ordered = tuple(
        sorted(
            released,
            key=lambda block_id: dense_bitset._order_key(
                blocks,
                boxes,
                block_id,
                policy.order_policy,
                day,
                atc_decay=2.0,
                atc_processing_exponent=1.0,
                atc_area_exponent=0.0,
            ),
        )
    )
    return day, ordered


def unique_root_hedge(
    problem: Mapping[str, Any],
    *,
    maximum_gap: float = 5.0,
) -> tuple[int, int] | None:
    """Use a unique root's second preference only when the loss is tiny."""

    blocks = problem["blocks"]
    first_day = min(int(block["release_time"]) for block in blocks)
    roots = [
        block_id
        for block_id, block in enumerate(blocks)
        if int(block["release_time"]) == first_day
    ]
    if len(roots) != 1 or len(problem["bays"]) < 2:
        return None
    block_id = roots[0]
    preferences = [
        float(value) for value in blocks[block_id]["bay_preferences"]
    ]
    ranked = sorted(
        range(len(preferences)),
        key=lambda bay_id: (-preferences[bay_id], bay_id),
    )
    if preferences[ranked[0]] - preferences[ranked[1]] > maximum_gap:
        return None
    return block_id, ranked[1]


def _front(source: Sequence[int], block_id: int) -> tuple[int, ...]:
    return (
        int(block_id),
        *(int(value) for value in source if value != block_id),
    )


def heavy_equal_processing_ties(
    problem: Mapping[str, Any],
    order: Sequence[int],
) -> tuple[int, ...]:
    """Sort only equal-processing slots by decreasing workload."""

    result = [int(value) for value in order]
    positions: dict[int, list[int]] = {}
    for index, block_id in enumerate(result):
        processing = int(problem["blocks"][block_id]["processing_time"])
        positions.setdefault(processing, []).append(index)
    for indexes in positions.values():
        members = sorted(
            (result[index] for index in indexes),
            key=lambda block_id: (
                -int(problem["blocks"][block_id]["workload"]),
                block_id,
            ),
        )
        for index, block_id in zip(indexes, members, strict=True):
            result[index] = block_id
    return tuple(result)


def adaptive_candidate(
    problem: Mapping[str, Any],
    *,
    day: int,
    source: Sequence[int],
) -> CandidateState:
    """Select one structural action without building or scoring a solution."""

    source_tuple = tuple(int(value) for value in source)
    blocks = problem["blocks"]
    max_workload = min(
        source_tuple,
        key=lambda block_id: (-int(blocks[block_id]["workload"]), block_id),
    )
    processing = [
        int(blocks[block_id]["processing_time"]) for block_id in source_tuple
    ]
    hedge = unique_root_hedge(problem)
    use_minimum = (
        hedge is not None
        or max_workload == source_tuple[0]
        or len(set(processing)) < len(processing)
    )
    if not use_minimum:
        return CandidateState(
            "adaptive_max_workload_front",
            PrefixState().with_order(
                day,
                source_tuple,
                _front(source_tuple, max_workload),
            ),
        )
    min_workload = min(
        source_tuple,
        key=lambda block_id: (int(blocks[block_id]["workload"]), block_id),
    )
    state = PrefixState()
    if hedge is not None:
        state = state.with_bay(*hedge)
    target = heavy_equal_processing_ties(
        problem,
        _front(source_tuple, min_workload),
    )
    return CandidateState(
        "adaptive_min_workload_front_heavy_ties",
        state.with_order(day, source_tuple, target),
    )


def priority_slot_donors(
    baseline_order: Sequence[int],
    candidate_order: Sequence[int],
) -> dict[int, int]:
    """Map candidate blocks to the baseline blocks owning their rank slots."""

    baseline = tuple(int(block_id) for block_id in baseline_order)
    candidate = tuple(int(block_id) for block_id in candidate_order)
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate order lengths differ")
    if len(set(baseline)) != len(baseline):
        raise ValueError("baseline order contains duplicate block ids")
    if set(baseline) != set(candidate):
        raise ValueError("order-slot intervention requires identical block sets")
    return {
        candidate_block: baseline[index]
        for index, candidate_block in enumerate(candidate)
    }


def make_multi_order_override(
    original: Callable[..., tuple],
    *,
    order_fixes: Sequence[OrderFix],
) -> Callable[..., tuple]:
    """Apply priority-slot permutations only at explicitly fixed epochs."""

    donors = {
        fix.day: priority_slot_donors(fix.source, fix.target)
        for fix in order_fixes
    }

    def overridden(
        blocks: list[dict],
        shape_boxes: tuple,
        block_id: int,
        order_policy: str,
        reference_time: int,
        **kwargs: Any,
    ) -> tuple:
        donor = donors.get(int(reference_time), {}).get(int(block_id))
        return original(
            blocks,
            shape_boxes,
            block_id if donor is None else donor,
            order_policy,
            reference_time,
            **kwargs,
        )

    return overridden


def make_bay_map_override(
    original: Callable[..., Any],
    *,
    forced_bay_ids: Mapping[int, int],
) -> Callable[..., Any]:
    """Force a small explicit block-to-bay prefix."""

    forced = {
        int(block_id): int(bay_id)
        for block_id, bay_id in forced_bay_ids.items()
    }

    def overridden(*args: Any, **kwargs: Any) -> Any:
        block_id = int(args[1] if len(args) > 1 else kwargs["block_id"])
        target_bay_id = forced.get(block_id)
        if target_bay_id is None:
            return original(*args, **kwargs)
        changed = dict(kwargs)
        changed["placement_policy"] = "target_bay"
        changed["target_bay_id"] = target_bay_id
        return original(*args, **changed)

    return overridden


@contextmanager
def _dense_intervention(
    *,
    order_override: Callable[..., tuple] | None = None,
    bay_override: Callable[..., Any] | None = None,
):
    original_order = dense_bitset._order_key
    original_choose = dense_bitset._choose_placement
    if order_override is not None:
        dense_bitset._order_key = order_override
    if bay_override is not None:
        dense_bitset._choose_placement = bay_override
    try:
        yield
    finally:
        dense_bitset._order_key = original_order
        dense_bitset._choose_placement = original_choose


def policy_for_baseline_label(policy: Any, baseline_label: str) -> Any:
    """Apply an optional order-policy suffix to an immutable policy."""

    if "/" not in baseline_label:
        return policy
    _target, _separator, order_policy = baseline_label.partition("/")
    if not order_policy:
        raise ValueError("baseline label has an empty order-policy suffix")
    return dataclasses.replace(policy, order_policy=order_policy)


def _parse_target_label(label: str) -> tuple[str, float | None]:
    if "@" not in label:
        return label, None
    mode, _separator, raw_epsilon = label.partition("@")
    return mode, float(raw_epsilon)


def _resolve_assignment(
    problem: dict[str, Any],
    *,
    baseline_label: str,
    assignment_seconds: float,
) -> tuple[dict[int, int] | None, AssignmentTarget | None]:
    target_name = baseline_label.split("/", 1)[0]
    if target_name == "off":
        return None, None
    mode, epsilon = _parse_target_label(target_name)
    target = solve_assignment_target(
        problem,
        mode=mode,
        time_limit=assignment_seconds,
        workers=1,
        seed=0,
        epsilon=0.25 if epsilon is None else epsilon,
    )
    if target.assignment is None:
        raise RuntimeError(f"assignment target {target_name!r} was not solved")
    return target.target_bay_ids(), target


def _policy_kwargs(
    policy: Any,
    *,
    target_bay_ids: dict[int, int] | None,
) -> dict[str, Any]:
    placement_policy = policy.placement_policy
    extra: dict[str, Any] = {}
    if target_bay_ids is not None:
        placement_policy = "target_bay"
        extra["target_bay_ids"] = target_bay_ids
    return {
        "deadline": None,
        "empty_state_lookahead": 0,
        "order_policy": policy.order_policy,
        "placement_policy": placement_policy,
        "objective_aware_bays": policy.objective_aware_bays,
        "polygon_overflow_probes": policy.polygon_overflow_probes,
        "polygon_probe_policy": policy.polygon_probe_policy,
        "polygon_orientation_limit": policy.polygon_orientation_limit,
        "polygon_vertex_contacts": policy.polygon_vertex_contacts,
        "polygon_candidate_mode": policy.polygon_candidate_mode,
        "interior_predicate": policy.interior_predicate,
        "candidate_breadth_probes": policy.candidate_breadth_probes,
        "third_orientation_max_aspect": policy.third_orientation_max_aspect,
        **extra,
    }


def _run_lane(task: Mapping[str, Any]) -> PrefixLaneOutcome:
    """Fork child: build one lane and accept only official Stage 5."""

    if task.get("nice") is True:
        try:
            import os

            os.nice(19)
        except Exception:
            pass
    started = time.monotonic()
    assignment: AssignmentTarget | None = None
    try:
        state: PrefixState = task["state"]
        policy = policy_for_baseline_label(
            _FORK["policy"],
            str(task["baseline_label"]),
        )
        target_bay_ids, assignment = _resolve_assignment(
            _FORK["problem"],
            baseline_label=str(task["baseline_label"]),
            assignment_seconds=float(task.get("assignment_seconds", 2.0)),
        )
        if (
            assignment is not None
            and task.get("require_optimal_assignment", True)
            and not assignment.proven_optimal
        ):
            raise RuntimeError("assignment target did not prove optimality")

        bay_override = (
            None
            if not state.bay_fixes
            else make_bay_map_override(
                dense_bitset._choose_placement,
                forced_bay_ids=dict(state.bay_fixes),
            )
        )
        order_override = (
            None
            if not state.order_fixes
            else make_multi_order_override(
                dense_bitset._order_key,
                order_fixes=state.order_fixes,
            )
        )
        kwargs = _policy_kwargs(policy, target_bay_ids=target_bay_ids)
        if task.get("polygon_overflow_probes") is not None:
            kwargs["polygon_overflow_probes"] = int(
                task["polygon_overflow_probes"]
            )
        kwargs["deadline"] = float(_FORK["deadline"])
        with _dense_intervention(
            order_override=order_override,
            bay_override=bay_override,
        ):
            schedule = build_fast_dense_bitset_schedule(
                _FORK["problem"],
                **kwargs,
            )
        solution = placements_to_solution(schedule.placements)
        outcome = validate_solution(_FORK["problem"], solution)
        if (
            not outcome.feasible
            or outcome.stage != 5
            or outcome.objective is None
        ):
            return PrefixLaneOutcome(
                label=str(task["label"]),
                status=outcome.status,
                solution=None,
                objective=None,
                stage=outcome.stage,
                wall_seconds=time.monotonic() - started,
                assignment_status=(
                    None if assignment is None else assignment.status
                ),
                assignment_optimal=(
                    None if assignment is None else assignment.proven_optimal
                ),
            )
        return PrefixLaneOutcome(
            label=str(task["label"]),
            status=outcome.status,
            solution=solution,
            objective=float(outcome.objective),
            stage=outcome.stage,
            wall_seconds=time.monotonic() - started,
            assignment_status=None if assignment is None else assignment.status,
            assignment_optimal=(
                None if assignment is None else assignment.proven_optimal
            ),
        )
    except Exception as exc:
        return PrefixLaneOutcome(
            label=str(task["label"]),
            status=f"ERROR {type(exc).__name__}: {exc}"[:400],
            solution=None,
            objective=None,
            stage=None,
            wall_seconds=time.monotonic() - started,
            assignment_status=None if assignment is None else assignment.status,
            assignment_optimal=(
                None if assignment is None else assignment.proven_optimal
            ),
        )


def _cancelled_lane(label: str, *, reason: str) -> PrefixLaneOutcome:
    return PrefixLaneOutcome(
        label=label,
        status=reason,
        solution=None,
        objective=None,
        stage=None,
        wall_seconds=0.0,
    )


def select_prefix_winner(
    lanes: Sequence[PrefixLaneOutcome],
) -> PrefixLaneOutcome | None:
    """Keep the best Stage-5 lane, preferring unchanged base on exact ties."""

    feasible = [lane for lane in lanes if lane.feasible]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda lane: (
            float(lane.objective),
            0 if lane.label == "base_off" else 1,
            lane.label,
        ),
    )


def _execute_with_base_grace(
    tasks: Sequence[Mapping[str, Any]],
    *,
    absolute_deadline: float,
    base_label: str = "base_off",
    grace_fraction: float = BASE_GRACE_FRACTION,
    minimum_grace_seconds: float = BASE_GRACE_MIN_SECONDS,
    maximum_grace_seconds: float | None = None,
) -> tuple[PrefixLaneOutcome, ...]:
    """Collect ready lanes, then bound waiting after unchanged base finishes."""

    context = mp.get_context("fork")
    pool = context.Pool(processes=min(SERVER_CORE_CAP, len(tasks)))
    iterator = pool.imap_unordered(_run_lane, tasks)
    rows: list[PrefixLaneOutcome] = []
    pending = {str(task["label"]): task for task in tasks}
    collect_deadline = absolute_deadline
    try:
        while pending:
            remaining = collect_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                row = iterator.next(timeout=remaining)
            except mp.TimeoutError:
                break
            except StopIteration:
                break
            pending.pop(row.label, None)
            rows.append(row)
            if row.label == base_label:
                grace = max(
                    float(minimum_grace_seconds),
                    float(grace_fraction) * max(0.0, row.wall_seconds),
                )
                if maximum_grace_seconds is not None:
                    grace = min(grace, float(maximum_grace_seconds))
                collect_deadline = min(
                    collect_deadline,
                    time.monotonic() + grace,
                )
    finally:
        if pending:
            pool.terminate()
        else:
            pool.close()
        pool.join()

    reason = (
        "CANCELLED_AFTER_BASE_GRACE"
        if time.monotonic() < absolute_deadline
        else "CANCELLED_AT_RACE_DEADLINE"
    )
    rows.extend(
        _cancelled_lane(label, reason=reason)
        for label in pending
    )
    return tuple(rows)


def _wrap_legacy(
    problem: dict[str, Any],
    *,
    deadline: float,
    construction_budget_seconds: float,
    reason: str,
    started: float,
) -> Obj1PrefixFloorResult:
    legacy = build_with_insurance(
        problem,
        deadline=deadline,
        construction_budget_seconds=construction_budget_seconds,
    )
    return Obj1PrefixFloorResult(
        source=legacy.source,
        solution=legacy.solution,
        objective=legacy.objective,
        winner_label=None,
        guided_label=None,
        guided_lane_label=None,
        pressure=None,
        policy=None,
        release_epoch_day=None,
        production_epoch_order=(),
        action=None,
        lanes=(),
        elapsed=time.monotonic() - started,
        legacy_reason=reason,
    )


def _build_prefix_race(
    problem: dict[str, Any],
    *,
    deadline: float,
    construction_budget_seconds: float,
    assignment_seconds: float,
    pressure_threshold: float,
    started: float,
) -> Obj1PrefixFloorResult:
    selection = select_gb5_v2_selection(problem, construction_budget_seconds)
    policy = policy_for_baseline_label(selection.policy, "off")
    day, source = production_epoch_order(problem, policy)
    action = adaptive_candidate(problem, day=day, source=source)
    guided_label, pressure = select_guided_target(
        problem,
        pressure_threshold=pressure_threshold,
    )
    empty = PrefixState()
    guided_uses_action = (
        guided_label != "capacity"
        and "adaptive_max" in action.label
    )
    guided_prefix = action.label if guided_uses_action else "base"
    guided_lane_label = f"{guided_prefix}/{guided_label}"
    tasks = (
        {
            "label": "base_off",
            "baseline_label": "off",
            "state": empty,
            "polygon_overflow_probes": None,
            "nice": False,
        },
        {
            "label": f"{action.label}/off",
            "baseline_label": "off",
            "state": action.state,
            "polygon_overflow_probes": None,
            "nice": False,
        },
        {
            "label": guided_lane_label,
            "baseline_label": guided_label,
            "assignment_seconds": assignment_seconds,
            "require_optimal_assignment": True,
            "state": action.state if guided_uses_action else empty,
            "polygon_overflow_probes": None,
            "nice": False,
        },
        {
            "label": "depth0_insurance",
            "baseline_label": "off",
            "state": empty,
            "polygon_overflow_probes": 0,
            "nice": True,
        },
    )

    _FORK.clear()
    _FORK.update(
        problem=problem,
        policy=policy,
        deadline=deadline,
    )
    try:
        lanes = _execute_with_base_grace(
            tasks,
            absolute_deadline=deadline,
            grace_fraction=(
                BASE_GRACE_FRACTION
                if guided_uses_action
                else CAPACITY_GRACE_FRACTION
            ),
            maximum_grace_seconds=(
                None if guided_uses_action else CAPACITY_GRACE_MAX_SECONDS
            ),
        )
    finally:
        _FORK.clear()

    winner = select_prefix_winner(lanes)
    return Obj1PrefixFloorResult(
        source=P3_OBJ1_PREFIX_SOURCE,
        solution=None if winner is None else winner.solution,
        objective=None if winner is None else winner.objective,
        winner_label=None if winner is None else winner.label,
        guided_label=guided_label,
        guided_lane_label=guided_lane_label,
        pressure=pressure,
        policy=policy,
        release_epoch_day=day,
        production_epoch_order=tuple(source),
        action=action,
        lanes=lanes,
        elapsed=time.monotonic() - started,
        legacy_reason=None,
    )


def build_obj1_prefix_floor(
    problem: dict[str, Any],
    *,
    deadline: float,
    construction_budget_seconds: float,
    assignment_seconds: float = ASSIGNMENT_SECONDS,
    pressure_threshold: float = PRESSURE_THRESHOLD,
) -> Obj1PrefixFloorResult:
    """Build the verified OBJ1 floor, failing open to legacy insurance."""

    started = time.monotonic()
    try:
        cp_guarded = small_cp_profile(problem) is not None
    except Exception:
        cp_guarded = True
    if cp_guarded:
        return _wrap_legacy(
            problem,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
            reason="SMALL_CP_PROFILE",
            started=started,
        )
    eligible, reason = prefix_race_eligibility(problem)
    if not eligible:
        return _wrap_legacy(
            problem,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
            reason=reason,
            started=started,
        )
    if (
        not math.isfinite(float(assignment_seconds))
        or float(assignment_seconds) <= 0.0
    ):
        return _wrap_legacy(
            problem,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
            reason="INVALID_ASSIGNMENT_SECONDS_FAIL_OPEN",
            started=started,
        )
    try:
        return _build_prefix_race(
            problem,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
            assignment_seconds=float(assignment_seconds),
            pressure_threshold=pressure_threshold,
            started=started,
        )
    except Exception as exc:
        return _wrap_legacy(
            problem,
            deadline=deadline,
            construction_budget_seconds=construction_budget_seconds,
            reason=f"RACE_SETUP_FAIL_OPEN_{type(exc).__name__}",
            started=started,
        )


__all__ = [
    "ASSIGNMENT_SECONDS",
    "CandidateState",
    "Obj1PrefixFloorResult",
    "OrderFix",
    "P3_OBJ1_PREFIX_SOURCE",
    "PRESSURE_THRESHOLD",
    "PrefixLaneOutcome",
    "PrefixState",
    "SERVER_CORE_CAP",
    "adaptive_candidate",
    "build_obj1_prefix_floor",
    "exact_footprint_time_pressure",
    "prefix_race_eligibility",
    "production_epoch_order",
    "select_prefix_winner",
    "select_guided_target",
]
