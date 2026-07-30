"""CP-SAT bay-assignment targets for load balance and preferences.

The model reads immutable problem data and returns targets, never a schedule.
The construction and official checker remain responsible for realizability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ortools.sat.python import cp_model


U_SCALE = 10_000
MODES = ("pure", "capacity", "balance", "concurrent")

# ``concurrent`` mode defaults.  ``windows`` is the number of equal time buckets
# the horizon is cut into; every bucket yields one necessary space-time
# condition per bay, so more buckets means a tighter and more realizable target.
# ``fill`` is the packing efficiency allowed inside a bucket: irregular polygons
# never tile a bay perfectly, so demanding 100% of the bay's space-time is what
# produced targets the constructor could not realize.
DEFAULT_WINDOWS = 12
DEFAULT_FILL = 0.8


@dataclass(frozen=True, slots=True)
class AssignmentTarget:
    """One immutable global bay-assignment proposal."""

    mode: str
    status: str
    proven_optimal: bool
    assignment: tuple[int, ...] | None
    obj2: float | None
    obj3: float | None
    weighted_23: float | None
    horizon: int | None
    epsilon: float | None
    wall_seconds: float

    def target_bay_ids(self) -> dict[int, int] | None:
        """Return the dense-constructor injection mapping."""

        if self.assignment is None:
            return None
        return {index: bay for index, bay in enumerate(self.assignment)}


def polygon_area(points: list[list[float]]) -> float:
    """Exact shoelace area of one layer polygon."""

    total = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        total += float(x1) * float(y2) - float(x2) * float(y1)
    return abs(total) / 2.0


def footprint_area(block: dict[str, Any]) -> float:
    """Smallest layer-0 footprint across the listed orientations.

    Orientations are rigid transforms, so their areas agree; the minimum keeps
    the capacity condition necessary even if that ever stops holding.
    """

    areas = [
        polygon_area(shape["layers"][0])
        for shape in block["shape"]
        if shape.get("layers")
    ]
    if not areas:
        raise ValueError("block has no layer-0 polygon")
    return min(areas)


def minimum_occupancy(
    *,
    release: int,
    due: int,
    processing: int,
    start: int,
    end: int,
) -> int:
    """Least time a block must spend inside ``[start, end)``.

    Standard energetic reasoning: the block cannot finish before
    ``release + processing`` and cannot start after ``due - processing``, so the
    part of its processing that is forced inside the window is bounded by the
    left shift, the right shift, the window length, and its own duration.

    Using ``due`` makes this a *necessary* condition only for schedules with no
    tardiness, which is exactly the regime this target aims at (obj1 = 0 on the
    prob_9-prob_20 family).  Where tardiness is unavoidable the value is a
    heuristic guide, not a bound -- and the official checker, not this model,
    decides what is accepted.
    """

    span = end - start
    if span <= 0 or processing <= 0:
        return 0
    left = (release + processing) - start
    right = end - (due - processing)
    return max(0, min(processing, span, left, right))


def exact_assignment_components(
    prob_info: dict[str, Any], assignment: tuple[int, ...] | list[int]
) -> dict[str, float]:
    """Evaluate obj2/obj3 exactly the way the official checker does."""

    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    n_bays = len(bays)
    if len(assignment) != len(blocks):
        raise ValueError("assignment length must match the block count")
    loads = [0.0] * n_bays
    obj3 = 0.0
    for index, bay in enumerate(assignment):
        if type(bay) is not int or not 0 <= bay < n_bays:
            raise ValueError("assignment entries must be valid bay indices")
        block = blocks[index]
        loads[bay] += block["workload"]
        obj3 += max(block["bay_preferences"]) - block["bay_preferences"][bay]
    areas = [bay["width"] * bay["height"] for bay in bays]
    avg_area = sum(areas) / n_bays
    u = [avg_area / area for area in areas]
    if n_bays >= 2:
        obj2 = float(
            math.floor(
                max(
                    abs(u[j] * loads[j] - u[k] * loads[k])
                    for j in range(n_bays)
                    for k in range(n_bays)
                    if j != k
                )
            )
        )
    else:
        obj2 = 0.0
    weights = prob_info["weights"]
    return {
        "obj2": obj2,
        "obj3": float(obj3),
        "weighted_23": weights["w2"] * obj2 + weights["w3"] * float(obj3),
    }


def solve_assignment_target(
    prob_info: dict[str, Any],
    *,
    mode: str = "capacity",
    time_limit: float = 10.0,
    workers: int = 1,
    seed: int = 0,
    epsilon: float = 0.25,
    windows: int = DEFAULT_WINDOWS,
    fill: float = DEFAULT_FILL,
) -> AssignmentTarget:
    """Minimize ``w2*obj2 + w3*obj3`` over bay assignments."""

    if mode not in MODES:
        raise ValueError(f"unsupported mode {mode!r}")
    if mode == "balance" and (
        not math.isfinite(float(epsilon)) or float(epsilon) < 0.0
    ):
        raise ValueError("epsilon must be finite and nonnegative")
    if mode == "concurrent":
        if type(windows) is not int or windows <= 0:
            raise ValueError("windows must be a positive Python int")
        if not math.isfinite(float(fill)) or not 0.0 < float(fill) <= 1.0:
            raise ValueError("fill must be finite and within (0, 1]")
    if not math.isfinite(float(time_limit)) or float(time_limit) <= 0.0:
        raise ValueError("time_limit must be finite and positive")

    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    weights = prob_info["weights"]
    n_blocks = len(blocks)
    n_bays = len(bays)
    if n_blocks == 0 or n_bays == 0:
        raise ValueError("prob_info must contain blocks and bays")

    areas = [bay["width"] * bay["height"] for bay in bays]
    avg_area = sum(areas) / n_bays
    u_scaled = [int(round(U_SCALE * avg_area / area)) for area in areas]

    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{i}_{j}") for j in range(n_bays)]
        for i in range(n_blocks)
    ]
    for row in x:
        model.AddExactlyOne(row)

    scaled_loads = [
        sum(
            int(blocks[i]["workload"]) * u_scaled[j] * x[i][j]
            for i in range(n_blocks)
        )
        for j in range(n_bays)
    ]
    max_scaled = max(u_scaled) * sum(int(block["workload"]) for block in blocks)
    imbalance = model.NewIntVar(0, max(1, max_scaled), "imbalance")
    for j in range(n_bays):
        for k in range(n_bays):
            if j != k:
                model.Add(imbalance >= scaled_loads[j] - scaled_loads[k])

    preference_loss = sum(
        (max(blocks[i]["bay_preferences"]) - blocks[i]["bay_preferences"][j])
        * x[i][j]
        for i in range(n_blocks)
        for j in range(n_bays)
    )

    horizon: int | None = None
    applied_epsilon: float | None = None
    if mode == "concurrent":
        # Peak-concurrency conditions.  The horizon-average constraint used by
        # ``capacity``/``balance`` is what made earlier targets unrealizable: a
        # bay can satisfy the average while being several times oversubscribed
        # inside a busy window, and blocks in a bay must fit *simultaneously*.
        horizon = max(int(block["due_date"]) for block in blocks)
        footprints = [footprint_area(block) for block in blocks]
        edges = [
            int(round(horizon * index / windows)) for index in range(windows + 1)
        ]
        for start, end in zip(edges, edges[1:]):
            if end <= start:
                continue
            occupancy = [
                minimum_occupancy(
                    release=int(blocks[i]["release_time"]),
                    due=int(blocks[i]["due_date"]),
                    processing=int(blocks[i]["processing_time"]),
                    start=start,
                    end=end,
                )
                for i in range(n_blocks)
            ]
            demands = [
                int(math.floor(footprints[i] * occupancy[i]))
                for i in range(n_blocks)
            ]
            if not any(demands):
                continue
            for j in range(n_bays):
                capacity = int(math.floor(areas[j] * (end - start) * float(fill)))
                model.Add(
                    sum(
                        demands[i] * x[i][j]
                        for i in range(n_blocks)
                        if demands[i]
                    )
                    <= capacity
                )
    elif mode in ("capacity", "balance"):
        demands = [
            int(math.floor(footprint_area(block) * int(block["processing_time"])))
            for block in blocks
        ]
        if mode == "capacity":
            horizon = max(int(block["due_date"]) for block in blocks)
            for j in range(n_bays):
                capacity = int(math.floor(areas[j] * horizon))
                model.Add(
                    sum(demands[i] * x[i][j] for i in range(n_blocks)) <= capacity
                )
        else:
            applied_epsilon = float(epsilon)
            total_demand = sum(demands)
            total_area = sum(areas)
            for j in range(n_bays):
                share = total_demand * areas[j] / total_area
                capacity = int(math.floor(share * (1.0 + applied_epsilon)))
                model.Add(
                    sum(demands[i] * x[i][j] for i in range(n_blocks)) <= capacity
                )

    # obj2 enters the true objective through floor(imbalance / U_SCALE);
    # dropping the floor can only understate the modelled cost, so the result
    # stays a valid lower bound on w2*obj2 + w3*obj3.
    model.Minimize(
        weights["w2"] * imbalance + weights["w3"] * U_SCALE * preference_loss
    )

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    solver.parameters.max_time_in_seconds = float(time_limit)
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return AssignmentTarget(
            mode=mode,
            status=status_name,
            proven_optimal=False,
            assignment=None,
            obj2=None,
            obj3=None,
            weighted_23=None,
            horizon=horizon,
            epsilon=applied_epsilon,
            wall_seconds=solver.WallTime(),
        )

    assignment = tuple(
        next(j for j in range(n_bays) if solver.Value(x[i][j]) == 1)
        for i in range(n_blocks)
    )
    exact = exact_assignment_components(prob_info, assignment)
    return AssignmentTarget(
        mode=mode,
        status=status_name,
        proven_optimal=status == cp_model.OPTIMAL,
        assignment=assignment,
        obj2=exact["obj2"],
        obj3=exact["obj3"],
        weighted_23=exact["weighted_23"],
        horizon=horizon,
        epsilon=applied_epsilon,
        wall_seconds=solver.WallTime(),
    )


__all__ = [
    "AssignmentTarget",
    "MODES",
    "U_SCALE",
    "exact_assignment_components",
    "DEFAULT_FILL",
    "DEFAULT_WINDOWS",
    "footprint_area",
    "minimum_occupancy",
    "polygon_area",
    "solve_assignment_target",
]
