"""Relocate blocks that missed an assignment target.

Each move preserves every other placement and occupancy duration, then passes
the complete candidate through the organizer checker before promotion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import math

from ogc_nexus.geometry.candidates import integer_candidate_coordinates, shape_geometry
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.domain.types import Placement
from utils import Bay, Block, check_entry


P3_TARGET_REPAIR_SOURCE = "NEXUS_V4_TARGET_REPAIR"


@dataclass(frozen=True, slots=True)
class RepairMove:
    """One accepted relocation."""

    block_id: int
    from_bay: int
    to_bay: int
    from_entry: int
    to_entry: int
    objective_before: float
    objective_after: float

    @property
    def gain(self) -> float:
        return self.objective_before - self.objective_after


@dataclass(frozen=True, slots=True)
class RepairResult:
    """Outcome of one bounded repair pass."""

    source: str
    solution: dict
    objective: float | None
    moves: tuple[RepairMove, ...]
    misplaced_before: int
    misplaced_after: int
    checker_calls: int
    candidates_tested: int
    rejected_infeasible: int
    rejected_not_better: int
    best_rejected_delta: float | None
    elapsed: float
    stopped_by: str

    @property
    def gain(self) -> float:
        return sum(move.gain for move in self.moves)


def _preference_loss(prob_info: dict, block_id: int, bay_id: int) -> int:
    preferences = prob_info["blocks"][block_id]["bay_preferences"]
    return int(max(preferences) - preferences[bay_id])


def misplaced_blocks(
    prob_info: dict,
    placements: dict[int, Placement],
    target_bay_ids: dict[int, int],
) -> tuple[tuple[int, int], ...]:
    """Return ``(weighted_loss, block_id)`` for blocks outside their target bay.

    Sorted by the weighted preference loss actually paid, largest first: that is
    the quantity this operator can recover, and the diagnosis showed it is
    concentrated in very few blocks.
    """

    w3 = prob_info["weights"]["w3"]
    rows: list[tuple[int, int]] = []
    for block_id, target in target_bay_ids.items():
        placement = placements.get(block_id)
        if placement is None or placement.bay_id == target:
            continue
        paid = _preference_loss(prob_info, block_id, placement.bay_id)
        recoverable = paid - _preference_loss(prob_info, block_id, target)
        if recoverable <= 0:
            continue
        rows.append((int(w3 * recoverable), block_id))
    rows.sort(key=lambda row: (-row[0], row[1]))
    return tuple(rows)


def _residents(
    prob_info: dict,
    placements: dict[int, Placement],
    *,
    bay_id: int,
    start: int,
    end: int,
    exclude: int,
) -> list[Block]:
    """Blocks occupying ``bay_id`` at any point inside ``[start, end)``."""

    residents: list[Block] = []
    for block_id, placement in placements.items():
        if block_id == exclude or placement.bay_id != bay_id:
            continue
        if placement.entry_time < end and start < placement.exit_time:
            residents.append(
                Block(
                    block_id=block_id,
                    block_data=prob_info["blocks"][block_id],
                    x=placement.x,
                    y=placement.y,
                    orient_idx=placement.shape_idx,
                )
            )
    return residents


def candidate_entry_times(
    prob_info: dict,
    placements: dict[int, Placement],
    *,
    block_id: int,
    target_bay: int,
    limit: int,
) -> tuple[int, ...]:
    """Original ENTRY first, then the times when target-bay space frees up.

    Room in a full bay appears exactly when a resident leaves, so resident EXIT
    times are the only interesting later starts.  Times that would push the
    block past its due date come last, since they trade obj3 for obj1.
    """

    placement = placements[block_id]
    block = prob_info["blocks"][block_id]
    release = int(block["release_time"])
    due = int(block["due_date"])
    duration = placement.exit_time - placement.entry_time

    times: list[int] = []
    if placement.entry_time >= release:
        times.append(placement.entry_time)
    frees = sorted(
        {
            other.exit_time
            for other_id, other in placements.items()
            if other_id != block_id
            and other.bay_id == target_bay
            and other.exit_time > placement.entry_time
        }
    )
    on_time = [t for t in frees if t >= release and t + duration <= due]
    late = [t for t in frees if t >= release and t + duration > due]
    for value in on_time + late:
        if value not in times:
            times.append(value)
    return tuple(times[:limit])


def exhaustive_fits(
    prob_info: dict,
    *,
    block_id: int,
    bay: Bay,
    residents: list[Block],
    limit: int,
    deadline: float,
    check_entry_fn=check_entry,
) -> list[tuple[int, int, int]]:
    """Every integer anchor in the bay, over every orientation, first-fit order.

    The bounded generator exists to keep construction cheap, and it costs real
    objective here.  An exhaustive integer scan of the misplaced blocks found a
    legal placement in the target bay -- at the block's own ENTRY time -- for 4
    of prob_11's 22 misplaced blocks and 9 of prob_13's 43, where the bounded
    24-anchor two-orientation generator found 0 and 1.  Same ENTRY time means no
    tardiness risk, so those are pure recoveries.

    This is affordable precisely because it runs on a handful of blocks after
    construction, never inside it.
    """

    block_data = prob_info["blocks"][block_id]
    found: list[tuple[int, int, int]] = []
    for shape_idx, shape in enumerate(block_data["shape"]):
        if time.monotonic() >= deadline or len(found) >= limit:
            break
        bounds = shape_geometry(shape).bounds
        x_lower = math.ceil(-bounds.min_x)
        x_upper = math.floor(bay.width - bounds.max_x)
        y_lower = math.ceil(-bounds.min_y)
        y_upper = math.floor(bay.height - bounds.max_y)
        for x in range(x_lower, x_upper + 1):
            if time.monotonic() >= deadline or len(found) >= limit:
                break
            for y in range(y_lower, y_upper + 1):
                try:
                    obstructed = check_entry_fn(
                        bay,
                        residents,
                        Block(
                            block_id=block_id,
                            block_data=block_data,
                            x=x,
                            y=y,
                            orient_idx=shape_idx,
                        ),
                        fast=True,
                    )
                except Exception:
                    continue
                if not obstructed:
                    found.append((x, y, shape_idx))
                    break
    return found


def repair_target_misplacements(
    prob_info: dict,
    solution: dict,
    target_bay_ids: dict[int, int],
    *,
    deadline: float,
    max_checker_calls: int = 400,
    time_limit_per_block: int = 6,
    coordinates_per_orientation: int = 24,
    fits_per_time: int = 6,
    orientation_limit: int = 2,
    exhaustive_first_time: bool = True,
    exhaustive_fits_limit: int = 3,
    max_passes: int = 1,
    validate_fn=validate_solution,
    check_entry_fn=check_entry,
) -> RepairResult:
    """Try to move each misplaced block into its target bay, checker-gated.

    ``max_passes`` defaults to 1 because extra passes were measured and rejected.
    A pass does leave work behind (prob_11 ends 22 -> 19 misplaced, prob_13
    43 -> 32), and every accepted move frees space in the block's old bay, so a
    second pass restricted to blocks targeting a *vacated* bay looked promising.
    It gained exactly nothing on prob_9/11/13 while costing 3-20 extra seconds
    and 4-57 extra checker calls; on prob_13 pass two ran into the deadline.

    The reason is fragmentation, again: a departing block frees precisely its own
    footprint at its own position, and the blocks queued for that bay are
    different shapes that do not fit that particular hole.  The parameter is kept
    so the experiment stays reproducible, not because raising it helps.
    """

    started = time.monotonic()
    base = validate_fn(prob_info, solution)
    if not base.feasible or base.objective is None:
        raise ValueError("repair requires an officially verified input solution")

    placements = solution_to_placements(solution)
    best_solution = solution
    best_objective = float(base.objective)
    checker_calls = 1
    candidates_tested = 0
    rejected_infeasible = 0
    rejected_not_better = 0
    best_rejected_delta: float | None = None
    moves: list[RepairMove] = []
    stopped_by = "EXHAUSTED"

    queue = misplaced_blocks(prob_info, placements, target_bay_ids)
    misplaced_before = len(queue)
    bays = [Bay.from_dict(data, index) for index, data in enumerate(prob_info["bays"])]
    passes_run = 0
    vacated: set[int] | None = None

    for pass_index in range(max(1, int(max_passes))):
        if pass_index:
            if not vacated:
                stopped_by = "NO_NEW_ROOM"
                break
            queue = tuple(
                row
                for row in misplaced_blocks(prob_info, placements, target_bay_ids)
                if target_bay_ids[row[1]] in vacated
            )
            if not queue:
                stopped_by = "NO_NEW_ROOM"
                break
        vacated = set()
        passes_run = pass_index + 1
        pass_moves = 0

        for _, block_id in queue:
            if time.monotonic() >= deadline:
                stopped_by = "DEADLINE"
                break
            if checker_calls >= max_checker_calls:
                stopped_by = "CHECKER_BUDGET"
                break

            target_bay = target_bay_ids[block_id]
            placement = placements[block_id]
            duration = placement.exit_time - placement.entry_time
            shapes = prob_info["blocks"][block_id]["shape"]
            accepted = False

            for entry_time in candidate_entry_times(
                prob_info,
                placements,
                block_id=block_id,
                target_bay=target_bay,
                limit=time_limit_per_block,
            ):
                if accepted or time.monotonic() >= deadline:
                    break
                exit_time = entry_time + duration
                residents = _residents(
                    prob_info,
                    placements,
                    bay_id=target_bay,
                    start=entry_time,
                    end=exit_time,
                    exclude=block_id,
                )
                fits: list[tuple[int, int, int]] = []
                for shape_idx in range(min(orientation_limit, len(shapes))):
                    coordinates = integer_candidate_coordinates(
                        shapes[shape_idx],
                        bays[target_bay],
                        residents,
                        limit=coordinates_per_orientation,
                    )
                    for x, y in coordinates:
                        try:
                            obstructed = check_entry_fn(
                                bays[target_bay],
                                residents,
                                Block(
                                    block_id=block_id,
                                    block_data=prob_info["blocks"][block_id],
                                    x=x,
                                    y=y,
                                    orient_idx=shape_idx,
                                ),
                                fast=True,
                            )
                        except Exception:
                            continue
                        if not obstructed:
                            fits.append((x, y, shape_idx))
                            if len(fits) >= fits_per_time:
                                break
                    if len(fits) >= fits_per_time:
                        break

                if (
                    not fits
                    and exhaustive_first_time
                    and entry_time == placement.entry_time
                ):
                    # The bay had free area but the bounded generator saw none of
                    # it. Scan every integer anchor, still at the original ENTRY
                    # time so tardiness cannot change.
                    fits = exhaustive_fits(
                        prob_info,
                        block_id=block_id,
                        bay=bays[target_bay],
                        residents=residents,
                        limit=exhaustive_fits_limit,
                        deadline=deadline,
                        check_entry_fn=check_entry_fn,
                    )

                for x, y, shape_idx in fits:
                    if time.monotonic() >= deadline:
                        stopped_by = "DEADLINE"
                        break
                    if checker_calls >= max_checker_calls:
                        stopped_by = "CHECKER_BUDGET"
                        break
                    trial = dict(placements)
                    trial[block_id] = replace(
                        placement,
                        bay_id=target_bay,
                        x=x,
                        y=y,
                        shape_idx=shape_idx,
                        entry_time=entry_time,
                        exit_time=exit_time,
                    )
                    candidate = placements_to_solution(trial.values())
                    candidates_tested += 1
                    outcome = validate_fn(prob_info, candidate)
                    checker_calls += 1
                    if not outcome.feasible or outcome.objective is None:
                        rejected_infeasible += 1
                        continue
                    if float(outcome.objective) >= best_objective:
                        # Feasible but not an improvement: record how close it came,
                        # because a positive obj3 recovery can still lose to obj2 or
                        # obj1 and that distinction decides whether single-block
                        # relocation is the right neighbourhood at all.
                        rejected_not_better += 1
                        delta = float(outcome.objective) - best_objective
                        if best_rejected_delta is None or delta < best_rejected_delta:
                            best_rejected_delta = delta
                        continue
                    moves.append(
                        RepairMove(
                            block_id=block_id,
                            from_bay=placement.bay_id,
                            to_bay=target_bay,
                            from_entry=placement.entry_time,
                            to_entry=entry_time,
                            objective_before=best_objective,
                            objective_after=float(outcome.objective),
                        )
                    )
                    placements = trial
                    best_solution = candidate
                    best_objective = float(outcome.objective)
                    accepted = True
                    pass_moves += 1
                    # Only a bay that just lost a resident can offer new room to
                    # a block that was already proven blocked.
                    vacated.add(placement.bay_id)
                    break

        if not pass_moves:
            stopped_by = "NO_IMPROVEMENT" if stopped_by == "EXHAUSTED" else stopped_by
            break
        if stopped_by in ("DEADLINE", "CHECKER_BUDGET"):
            break

    return RepairResult(
        source=P3_TARGET_REPAIR_SOURCE,
        solution=best_solution,
        objective=best_objective,
        moves=tuple(moves),
        misplaced_before=misplaced_before,
        misplaced_after=len(misplaced_blocks(prob_info, placements, target_bay_ids)),
        checker_calls=checker_calls,
        candidates_tested=candidates_tested,
        rejected_infeasible=rejected_infeasible,
        rejected_not_better=rejected_not_better,
        best_rejected_delta=best_rejected_delta,
        elapsed=time.monotonic() - started,
        stopped_by=f"{stopped_by}/passes={passes_run}",
    )


__all__ = [
    "P3_TARGET_REPAIR_SOURCE",
    "RepairMove",
    "RepairResult",
    "candidate_entry_times",
    "misplaced_blocks",
    "repair_target_misplacements",
]
