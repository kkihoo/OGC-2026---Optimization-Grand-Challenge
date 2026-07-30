"""Whole-instance CP refinement for small profiles.

A verified incumbent seeds one conservative space-time model. Timeout,
rejection, or non-improvement returns the incumbent unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time

from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.domain.types import Placement
SCALE = 10_000


class GlobalCpError(RuntimeError):
    """Stable failure at the whole-instance CP boundary."""


class _DeadlineExpired(GlobalCpError):
    pass


@dataclass(frozen=True, slots=True)
class GlobalCpConfig:
    """Problem-independent limits for one whole-instance refinement."""

    full_pair_cap: int = 150
    workers: int = 4
    assignment_seconds_cap: float = 1.5
    assignment_fraction: float = 0.18
    minimum_seconds: float = 2.0
    return_reserve: float = 0.35
    preserve_incumbent_tardiness: bool = True

    def validate(self) -> None:
        if type(self.full_pair_cap) is not int or not 1 <= self.full_pair_cap <= 300:
            raise ValueError("full_pair_cap must be an exact int in [1, 300]")
        if type(self.workers) is not int or not 1 <= self.workers <= 4:
            raise ValueError("workers must be an exact int in [1, 4]")
        for name, value in (
            ("assignment_seconds_cap", self.assignment_seconds_cap),
            ("assignment_fraction", self.assignment_fraction),
            ("minimum_seconds", self.minimum_seconds),
            ("return_reserve", self.return_reserve),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 < float(self.assignment_fraction) < 1.0:
            raise ValueError("assignment_fraction must be in (0, 1)")
        if type(self.preserve_incumbent_tardiness) is not bool:
            raise TypeError("preserve_incumbent_tardiness must be bool")


@dataclass(frozen=True, slots=True)
class _Mode:
    bay: int
    orient: int
    x_low: int
    x_high: int
    y_low: int
    y_high: int
    left_offset: int
    bottom_offset: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class AssignmentCertificate:
    assignment: tuple[int, ...]
    lower_bound: float
    unavoidable_tardiness: int
    assignment_objective: int
    balance: int
    preference: int
    balance_scale: int
    primary_status: str
    nearest_status: str | None
    nearest_move_count: int | None


def _remaining(deadline: float, reserve: float = 0.0) -> float:
    value = float(deadline) - time.monotonic() - float(reserve)
    if value <= 0.0:
        raise _DeadlineExpired("whole-instance CP deadline expired")
    return value


def _exact_integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise GlobalCpError(f"{name} must not be boolean")
    try:
        floating = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GlobalCpError(f"{name} must be numeric") from exc
    if not math.isfinite(floating) or not floating.is_integer():
        raise GlobalCpError(f"{name} must be a finite integer")
    return int(floating)


def _scaled_floor(value: float) -> int:
    return math.floor(float(value) * SCALE + 1e-7)


def _scaled_ceil(value: float) -> int:
    return math.ceil(float(value) * SCALE - 1e-7)


def _bbox(block: dict, orient: int) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for layer in block["shape"][orient]["layers"]:
        if layer is None:
            continue
        for x_value, y_value in layer:
            xs.append(float(x_value))
            ys.append(float(y_value))
    if not xs:
        raise GlobalCpError(f"orientation {orient} has no polygon vertices")
    return min(xs), min(ys), max(xs), max(ys)


def _build_modes(prob_info: dict) -> tuple[tuple[_Mode, ...], ...]:
    all_modes: list[tuple[_Mode, ...]] = []
    for block_id, block in enumerate(prob_info["blocks"]):
        block_modes: list[_Mode] = []
        for bay_id, bay in enumerate(prob_info["bays"]):
            unique: dict[tuple[int, ...], _Mode] = {}
            for orient in range(len(block["shape"])):
                min_x, min_y, max_x, max_y = _bbox(block, orient)
                x_low = math.ceil(-min_x - 1e-9)
                x_high = math.floor(float(bay["width"]) - max_x + 1e-9)
                y_low = math.ceil(-min_y - 1e-9)
                y_high = math.floor(float(bay["height"]) - max_y + 1e-9)
                if x_low > x_high or y_low > y_high:
                    continue
                left_offset = _scaled_floor(min_x)
                bottom_offset = _scaled_floor(min_y)
                mode = _Mode(
                    bay=bay_id,
                    orient=orient,
                    x_low=int(x_low),
                    x_high=int(x_high),
                    y_low=int(y_low),
                    y_high=int(y_high),
                    left_offset=left_offset,
                    bottom_offset=bottom_offset,
                    width=max(1, _scaled_ceil(max_x) - left_offset),
                    height=max(1, _scaled_ceil(max_y) - bottom_offset),
                )
                signature = (
                    mode.x_low,
                    mode.x_high,
                    mode.y_low,
                    mode.y_high,
                    mode.left_offset,
                    mode.bottom_offset,
                    mode.width,
                    mode.height,
                )
                previous = unique.get(signature)
                if previous is None or mode.orient < previous.orient:
                    unique[signature] = mode
            candidates = sorted(
                unique.values(),
                key=lambda item: (item.width * item.height, item.width, item.orient),
            )
            kept = [
                mode
                for mode in candidates
                if not any(
                    other.width <= mode.width
                    and other.height <= mode.height
                    and (
                        other.width < mode.width
                        or other.height < mode.height
                    )
                    for other in candidates
                )
            ]
            block_modes.extend(kept or candidates[:1])
        if not block_modes:
            raise GlobalCpError(f"block {block_id} has no integer-anchor fit")
        all_modes.append(tuple(block_modes))
    return tuple(all_modes)


def _assignment_inputs(
    prob_info: dict,
    modes: Sequence[Sequence[_Mode]],
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[int, int, int],
]:
    blocks = prob_info["blocks"]
    compatible = tuple(
        tuple(sorted({mode.bay for mode in block_modes}))
        for block_modes in modes
    )
    workload = tuple(
        _exact_integer(block["workload"], f"block {block_id} workload")
        for block_id, block in enumerate(blocks)
    )
    preferences: list[tuple[int, ...]] = []
    maxima: list[int] = []
    for block_id, block in enumerate(blocks):
        values = tuple(
            _exact_integer(value, f"block {block_id} bay preference")
            for value in block["bay_preferences"]
        )
        if len(values) != len(prob_info["bays"]):
            raise GlobalCpError(f"block {block_id} preference length mismatch")
        preferences.append(values)
        maxima.append(max(values))
    weights = prob_info.get("weights", {})
    weight_values = tuple(
        _exact_integer(weights.get(name, 1), name)
        for name in ("w1", "w2", "w3")
    )
    return (
        compatible,
        workload,
        tuple(preferences),
        tuple(maxima),
        weight_values,
    )


def certified_assignment_plan(
    prob_info: dict,
    *,
    seconds: float,
    reference_assignment: Sequence[int] | None = None,
    modes: Sequence[Sequence[_Mode]] | None = None,
) -> tuple[AssignmentCertificate | None, dict[str, object]]:
    """Solve the original-problem assignment relaxation to proven optimality."""

    from ortools.sat.python import cp_model

    started = time.monotonic()
    try:
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise GlobalCpError("assignment seconds must be finite and positive")
        built_modes = _build_modes(prob_info) if modes is None else tuple(
            tuple(values) for values in modes
        )
        compatible, workload, preferences, pref_max, weights = _assignment_inputs(
            prob_info, built_modes
        )
        n_blocks = len(prob_info["blocks"])
        n_bays = len(prob_info["bays"])
        if reference_assignment is not None and len(reference_assignment) != n_blocks:
            raise GlobalCpError("reference assignment length mismatch")

        model = cp_model.CpModel()
        choose: dict[tuple[int, int], object] = {}
        for block_id, bays in enumerate(compatible):
            if not bays:
                raise GlobalCpError(f"block {block_id} has no compatible bay")
            literals = []
            for bay_id in bays:
                literal = model.NewBoolVar(f"assign_{block_id}_{bay_id}")
                choose[(block_id, bay_id)] = literal
                literals.append(literal)
            model.AddExactlyOne(literals)

        if n_bays < 2:
            balance = model.NewConstant(0)
            balance_scale = 1
        else:
            bay_areas = [
                _exact_integer(bay["width"], f"bay {bay_id} width")
                * _exact_integer(bay["height"], f"bay {bay_id} height")
                for bay_id, bay in enumerate(prob_info["bays"])
            ]
            if any(area <= 0 for area in bay_areas):
                raise GlobalCpError("bay areas must be positive")
            area_lcm = math.lcm(*bay_areas)
            area_sum = sum(bay_areas)
            balance_scale = n_bays * area_lcm
            coefficients = [area_sum * area_lcm // area for area in bay_areas]
            normalized_upper = max(coefficients) * sum(workload)
            normalized = []
            for bay_id in range(n_bays):
                variable = model.NewIntVar(
                    0, normalized_upper, f"normalized_load_{bay_id}"
                )
                model.Add(
                    variable
                    == sum(
                        coefficients[bay_id]
                        * workload[block_id]
                        * choose[(block_id, bay_id)]
                        for block_id in range(n_blocks)
                        if (block_id, bay_id) in choose
                    )
                )
                normalized.append(variable)
            maximum = model.NewIntVar(0, normalized_upper, "load_max")
            minimum = model.NewIntVar(0, normalized_upper, "load_min")
            model.AddMaxEquality(maximum, normalized)
            model.AddMinEquality(minimum, normalized)
            scaled_range = model.NewIntVar(0, normalized_upper, "scaled_range")
            model.Add(scaled_range == maximum - minimum)
            balance = model.NewIntVar(
                0, normalized_upper // balance_scale + 1, "official_balance"
            )
            model.Add(scaled_range >= balance * balance_scale)
            model.Add(
                scaled_range <= balance * balance_scale + balance_scale - 1
            )

        preference_upper = sum(
            pref_max[block_id]
            - min(preferences[block_id][bay] for bay in compatible[block_id])
            for block_id in range(n_blocks)
        )
        preference = model.NewIntVar(
            0, max(0, preference_upper), "preference_loss"
        )
        model.Add(
            preference
            == sum(
                (
                    pref_max[block_id]
                    - preferences[block_id][bay_id]
                )
                * choose[(block_id, bay_id)]
                for block_id in range(n_blocks)
                for bay_id in compatible[block_id]
            )
        )
        _w1, w2, w3 = weights
        assignment_objective = w2 * balance + w3 * preference
        model.Minimize(assignment_objective)

        primary = cp_model.CpSolver()
        primary.parameters.max_time_in_seconds = max(0.05, 0.65 * seconds)
        primary.parameters.num_search_workers = 1
        primary.parameters.random_seed = 20266721
        primary_status_code = primary.Solve(model)
        primary_status = primary.StatusName(primary_status_code)
        if primary_status_code != cp_model.OPTIMAL:
            return None, {
                "status": primary_status,
                "certified": False,
                "elapsed": time.monotonic() - started,
            }
        optimum = int(round(primary.ObjectiveValue()))
        primary_assignment = tuple(
            next(
                bay_id
                for bay_id in compatible[block_id]
                if primary.Value(choose[(block_id, bay_id)])
            )
            for block_id in range(n_blocks)
        )

        selected_solver = primary
        selected_assignment = primary_assignment
        nearest_status: str | None = None
        nearest_move_count: int | None = None
        elapsed = time.monotonic() - started
        if reference_assignment is not None and seconds - elapsed >= 0.05:
            model.Add(assignment_objective == optimum)
            moves = []
            for block_id, raw_bay in enumerate(reference_assignment):
                bay_id = int(raw_bay)
                variable = choose.get((block_id, bay_id))
                moves.append(1 if variable is None else 1 - variable)
            hamming = sum(moves)
            model.Minimize(hamming)
            for block_id, bay_id in enumerate(primary_assignment):
                for candidate_bay in compatible[block_id]:
                    model.AddHint(
                        choose[(block_id, candidate_bay)],
                        int(candidate_bay == bay_id),
                    )
            nearest = cp_model.CpSolver()
            nearest.parameters.max_time_in_seconds = max(
                0.05, seconds - elapsed
            )
            nearest.parameters.num_search_workers = 1
            nearest.parameters.random_seed = 20267721
            nearest_code = nearest.Solve(model)
            nearest_status = nearest.StatusName(nearest_code)
            if nearest_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                selected_solver = nearest
                selected_assignment = tuple(
                    next(
                        bay_id
                        for bay_id in compatible[block_id]
                        if nearest.Value(choose[(block_id, bay_id)])
                    )
                    for block_id in range(n_blocks)
                )
                nearest_move_count = sum(
                    selected_assignment[block_id]
                    != int(reference_assignment[block_id])
                    for block_id in range(n_blocks)
                )

        blocks = prob_info["blocks"]
        unavoidable = sum(
            max(
                0,
                _exact_integer(block["release_time"], "release_time")
                + _exact_integer(block["processing_time"], "processing_time")
                - _exact_integer(block["due_date"], "due_date"),
            )
            for block in blocks
        )
        selected_balance = int(selected_solver.Value(balance))
        selected_preference = int(selected_solver.Value(preference))
        lower_bound = float(weights[0] * unavoidable + optimum)
        certificate = AssignmentCertificate(
            assignment=selected_assignment,
            lower_bound=lower_bound,
            unavoidable_tardiness=unavoidable,
            assignment_objective=optimum,
            balance=selected_balance,
            preference=selected_preference,
            balance_scale=balance_scale,
            primary_status=primary_status,
            nearest_status=nearest_status,
            nearest_move_count=nearest_move_count,
        )
        return certificate, {
            "status": "OPTIMAL",
            "certified": True,
            "lower_bound": lower_bound,
            "unavoidable_tardiness": unavoidable,
            "assignment_objective": optimum,
            "balance": selected_balance,
            "preference": selected_preference,
            "nearest_status": nearest_status,
            "nearest_move_count": nearest_move_count,
            "elapsed": time.monotonic() - started,
        }
    except (GlobalCpError, ValueError, OverflowError) as exc:
        return None, {
            "status": "UNSUPPORTED",
            "certified": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed": time.monotonic() - started,
        }


def _mode_for_hint(
    choices: Sequence[_Mode],
    placement: Placement,
) -> tuple[_Mode, int, int]:
    exact = next(
        (
            mode
            for mode in choices
            if mode.orient == placement.shape_idx
            and mode.x_low <= placement.x <= mode.x_high
            and mode.y_low <= placement.y <= mode.y_high
        ),
        None,
    )
    mode = exact if exact is not None else min(
        choices,
        key=lambda item: (
            item.width * item.height,
            item.width,
            item.height,
            item.orient,
        ),
    )
    x = min(max(placement.x, mode.x_low), mode.x_high)
    y = min(max(placement.y, mode.y_low), mode.y_high)
    return mode, x, y


def _whole_instance_cp(
    prob_info: dict,
    placements: dict[int, Placement],
    modes: Sequence[Sequence[_Mode]],
    certificate: AssignmentCertificate,
    *,
    deadline: float,
    config: GlobalCpConfig,
) -> tuple[tuple[Placement, ...] | None, dict[str, object]]:
    from ortools.sat.python import cp_model

    started = time.monotonic()
    blocks = prob_info["blocks"]
    n_blocks = len(blocks)
    horizon = max(
        max((int(block["due_date"]) for block in blocks), default=0),
        max((int(block["release_time"]) for block in blocks), default=0),
    ) + sum(int(block["processing_time"]) for block in blocks)
    model = cp_model.CpModel()
    starts: list[object] = []
    ends: list[object] = []
    tardy: list[object] = []
    origins_x: list[object] = []
    origins_y: list[object] = []
    lefts: list[object] = []
    rights: list[object] = []
    bottoms: list[object] = []
    tops: list[object] = []
    choose: dict[tuple[int, int], object] = {}
    target_modes: list[tuple[_Mode, ...]] = []
    hint_modes: list[_Mode] = []
    hint_xs: list[int] = []
    hint_ys: list[int] = []

    for block_id, block in enumerate(blocks):
        release = int(block["release_time"])
        processing = int(block["processing_time"])
        due = int(block["due_date"])
        target_bay = certificate.assignment[block_id]
        choices = tuple(
            mode for mode in modes[block_id] if mode.bay == target_bay
        )
        if not choices:
            return None, {
                "status": "TARGET_BAY_UNASSIGNABLE",
                "block_id": block_id,
                "elapsed": time.monotonic() - started,
            }
        target_modes.append(choices)
        start_var = model.NewIntVar(
            release, horizon - processing, f"entry_{block_id}"
        )
        end_var = model.NewIntVar(
            release + processing, horizon, f"exit_{block_id}"
        )
        model.Add(end_var >= start_var + processing)
        late_var = model.NewIntVar(
            0, max(0, horizon - due), f"tardy_{block_id}"
        )
        model.AddMaxEquality(late_var, [0, end_var - due])
        placement = placements[block_id]
        model.AddHint(start_var, placement.entry_time)
        model.AddHint(end_var, placement.exit_time)
        starts.append(start_var)
        ends.append(end_var)
        tardy.append(late_var)

        x_low = min(mode.x_low for mode in choices)
        x_high = max(mode.x_high for mode in choices)
        y_low = min(mode.y_low for mode in choices)
        y_high = max(mode.y_high for mode in choices)
        x_var = model.NewIntVar(x_low, x_high, f"x_{block_id}")
        y_var = model.NewIntVar(y_low, y_high, f"y_{block_id}")
        left_low = min(
            mode.x_low * SCALE + mode.left_offset for mode in choices
        )
        left_high = max(
            mode.x_high * SCALE + mode.left_offset for mode in choices
        )
        right_low = min(
            mode.x_low * SCALE + mode.left_offset + mode.width
            for mode in choices
        )
        right_high = max(
            mode.x_high * SCALE + mode.left_offset + mode.width
            for mode in choices
        )
        bottom_low = min(
            mode.y_low * SCALE + mode.bottom_offset for mode in choices
        )
        bottom_high = max(
            mode.y_high * SCALE + mode.bottom_offset for mode in choices
        )
        top_low = min(
            mode.y_low * SCALE + mode.bottom_offset + mode.height
            for mode in choices
        )
        top_high = max(
            mode.y_high * SCALE + mode.bottom_offset + mode.height
            for mode in choices
        )
        left_var = model.NewIntVar(left_low, left_high, f"left_{block_id}")
        right_var = model.NewIntVar(right_low, right_high, f"right_{block_id}")
        bottom_var = model.NewIntVar(
            bottom_low, bottom_high, f"bottom_{block_id}"
        )
        top_var = model.NewIntVar(top_low, top_high, f"top_{block_id}")
        origins_x.append(x_var)
        origins_y.append(y_var)
        lefts.append(left_var)
        rights.append(right_var)
        bottoms.append(bottom_var)
        tops.append(top_var)

        hint_mode, hint_x, hint_y = _mode_for_hint(
            choices, placement
        )
        hint_modes.append(hint_mode)
        hint_xs.append(hint_x)
        hint_ys.append(hint_y)
        model.AddHint(x_var, hint_x)
        model.AddHint(y_var, hint_y)
        literals = []
        for mode_index, mode in enumerate(choices):
            active = model.NewBoolVar(
                f"mode_{block_id}_{target_bay}_{mode.orient}_{mode_index}"
            )
            choose[(block_id, mode_index)] = active
            literals.append(active)
            model.Add(x_var >= mode.x_low).OnlyEnforceIf(active)
            model.Add(x_var <= mode.x_high).OnlyEnforceIf(active)
            model.Add(y_var >= mode.y_low).OnlyEnforceIf(active)
            model.Add(y_var <= mode.y_high).OnlyEnforceIf(active)
            model.Add(
                left_var == x_var * SCALE + mode.left_offset
            ).OnlyEnforceIf(active)
            model.Add(right_var == left_var + mode.width).OnlyEnforceIf(active)
            model.Add(
                bottom_var == y_var * SCALE + mode.bottom_offset
            ).OnlyEnforceIf(active)
            model.Add(top_var == bottom_var + mode.height).OnlyEnforceIf(active)
            model.AddHint(active, int(mode == hint_mode))
        model.AddExactlyOne(literals)

    pair_count = 0
    for first in range(n_blocks):
        for second in range(first + 1, n_blocks):
            if certificate.assignment[first] != certificate.assignment[second]:
                continue
            pair_count += 1
            first_left = model.NewBoolVar(f"left_{first}_{second}")
            second_left = model.NewBoolVar(f"left_{second}_{first}")
            first_below = model.NewBoolVar(f"below_{first}_{second}")
            second_below = model.NewBoolVar(f"below_{second}_{first}")
            first_time = model.NewBoolVar(f"time_{first}_{second}")
            second_time = model.NewBoolVar(f"time_{second}_{first}")
            model.Add(rights[first] <= lefts[second]).OnlyEnforceIf(first_left)
            model.Add(rights[second] <= lefts[first]).OnlyEnforceIf(second_left)
            model.Add(tops[first] <= bottoms[second]).OnlyEnforceIf(first_below)
            model.Add(tops[second] <= bottoms[first]).OnlyEnforceIf(second_below)
            model.Add(ends[first] <= starts[second]).OnlyEnforceIf(first_time)
            model.Add(ends[second] <= starts[first]).OnlyEnforceIf(second_time)
            alternatives = (
                first_left,
                second_left,
                first_below,
                second_below,
                first_time,
                second_time,
            )
            model.AddBoolOr(alternatives)

            first_mode = hint_modes[first]
            second_mode = hint_modes[second]
            first_box = (
                hint_xs[first] * SCALE + first_mode.left_offset,
                hint_ys[first] * SCALE + first_mode.bottom_offset,
            )
            second_box = (
                hint_xs[second] * SCALE + second_mode.left_offset,
                hint_ys[second] * SCALE + second_mode.bottom_offset,
            )
            hints = (
                first_box[0] + first_mode.width <= second_box[0],
                second_box[0] + second_mode.width <= first_box[0],
                first_box[1] + first_mode.height <= second_box[1],
                second_box[1] + second_mode.height <= first_box[1],
                placements[first].exit_time <= placements[second].entry_time,
                placements[second].exit_time <= placements[first].entry_time,
            )
            if any(hints):
                selected = hints.index(True)
                for index, variable in enumerate(alternatives):
                    model.AddHint(variable, int(index == selected))

    incumbent_tardiness = sum(
        max(0, placements[block_id].exit_time - int(blocks[block_id]["due_date"]))
        for block_id in range(n_blocks)
    )
    if config.preserve_incumbent_tardiness:
        model.Add(sum(tardy) <= incumbent_tardiness)
    model.Minimize(sum(tardy))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(
        0.05, _remaining(deadline, config.return_reserve)
    )
    solver.parameters.num_search_workers = config.workers
    solver.parameters.random_seed = 20260721
    status_code = solver.Solve(model)
    status = solver.StatusName(status_code)
    report: dict[str, object] = {
        "status": status,
        "pair_count": pair_count,
        "branches": solver.NumBranches(),
        "conflicts": solver.NumConflicts(),
        "solver_wall": solver.WallTime(),
        "elapsed": time.monotonic() - started,
    }
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, report

    decisions: list[Placement] = []
    for block_id, choices in enumerate(target_modes):
        selected_mode = next(
            (
                mode
                for mode_index, mode in enumerate(choices)
                if solver.Value(choose[(block_id, mode_index)])
            ),
            None,
        )
        if selected_mode is None:
            report["status"] = "DECODE_MISSING_MODE"
            return None, report
        decisions.append(
            Placement(
                block_id=block_id,
                bay_id=selected_mode.bay,
                x=int(solver.Value(origins_x[block_id])),
                y=int(solver.Value(origins_y[block_id])),
                shape_idx=selected_mode.orient,
                entry_time=int(solver.Value(starts[block_id])),
                exit_time=int(solver.Value(ends[block_id])),
            )
        )
    report["solver_tardiness"] = int(round(solver.ObjectiveValue()))
    report["best_tardiness_bound"] = float(solver.BestObjectiveBound())
    return tuple(decisions), report


def _commit_candidate(
    prob_info: dict,
    incumbent: dict,
    decisions: Sequence[Placement],
    *,
    old_objective: float,
    lower_bound: float,
) -> tuple[dict, dict[str, object]]:
    candidate = placements_to_solution(decisions)
    outcome = validate_solution(prob_info, candidate)
    report: dict[str, object] = {"patch_blocks": len(decisions)}
    try:
        objective = float(outcome.objective) if outcome.objective is not None else None
    except (TypeError, ValueError, OverflowError):
        objective = None
    if not outcome.feasible or outcome.stage != 5 or objective is None:
        report["status"] = "CHECKER_REJECT"
        report["checker_status"] = outcome.status
        report["checker_error"] = outcome.error
        return incumbent, report
    if not math.isfinite(objective) or objective >= float(old_objective) - 1e-9:
        report.update(
            status="NO_OFFICIAL_IMPROVEMENT",
            candidate_objective=objective,
        )
        return incumbent, report
    report.update(
        status="ACCEPTED",
        before=float(old_objective),
        after=objective,
        gain=float(old_objective) - objective,
        lower_bound=float(lower_bound),
        proven_optimal=abs(objective - float(lower_bound)) <= 1e-9,
    )
    return candidate, report


def small_cp_profile(prob_info: dict) -> str | None:
    """Return the problem-id-free profile proven useful by BayBridge GB3."""

    blocks = prob_info.get("blocks")
    bays = prob_info.get("bays")
    if type(blocks) is not list or type(bays) is not list or not blocks:
        return None
    try:
        average_processing = sum(
            float(block["processing_time"]) for block in blocks
        ) / len(blocks)
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None
    if not math.isfinite(average_processing) or average_processing >= 10.0:
        return None
    if len(blocks) <= 100:
        return "GENERAL_LE_100_SHORT_PROCESSING"
    if len(blocks) == 150 and len(bays) == 2:
        return "CERTIFIED_150_TWO_BAY_SHORT_PROCESSING"
    return None


def refine_incumbent(
    prob_info: dict,
    incumbent: dict,
    *,
    deadline: float,
    config: GlobalCpConfig = GlobalCpConfig(),
) -> tuple[dict, dict[str, object]]:
    """Apply at most one officially promoted whole-instance CP replacement."""

    started = time.monotonic()
    config.validate()
    if type(prob_info) is not dict or type(incumbent) is not dict:
        raise TypeError("prob_info and incumbent must be exact dicts")
    profile = small_cp_profile(prob_info)
    report: dict[str, object] = {
        "stage": "NEXUS_V1_SMALL_CP_VERIFICATION_LANE",
        "status": "NOT_RUN",
        "profile": profile,
        "non_portfolio": True,
        "complete_solver_race": False,
        "whole_instance": True,
        "proven_optimal": False,
    }
    try:
        if profile is None:
            report["status"] = "PROFILE_SKIP"
            return incumbent, report
        if len(prob_info.get("blocks", ())) > config.full_pair_cap:
            report["status"] = "SIZE_CAP"
            return incumbent, report
        if _remaining(deadline) < config.minimum_seconds:
            report["status"] = "NO_TIME"
            return incumbent, report

        incumbent_outcome = validate_solution(prob_info, incumbent)
        if (
            not incumbent_outcome.feasible
            or incumbent_outcome.stage != 5
            or incumbent_outcome.objective is None
        ):
            report["status"] = "INCUMBENT_REJECT"
            return incumbent, report
        old_objective = float(incumbent_outcome.objective)
        placements = solution_to_placements(incumbent)
        if set(placements) != set(range(len(prob_info["blocks"]))):
            report["status"] = "INCUMBENT_BLOCK_SET_REJECT"
            return incumbent, report

        modes = _build_modes(prob_info)
        reference = tuple(placements[index].bay_id for index in range(len(placements)))
        assignment_seconds = min(
            float(config.assignment_seconds_cap),
            max(
                0.10,
                float(config.assignment_fraction)
                * _remaining(deadline, config.return_reserve),
            ),
        )
        certificate, assignment_report = certified_assignment_plan(
            prob_info,
            seconds=assignment_seconds,
            reference_assignment=reference,
            modes=modes,
        )
        report["assignment"] = assignment_report
        if certificate is None:
            report["status"] = "NO_CERTIFIED_ASSIGNMENT"
            return incumbent, report
        report["lower_bound"] = certificate.lower_bound
        if abs(old_objective - certificate.lower_bound) <= 1e-9:
            report.update(
                status="INCUMBENT_PROVEN_OPTIMAL",
                before=old_objective,
                after=old_objective,
                proven_optimal=True,
            )
            return incumbent, report
        if _remaining(deadline, config.return_reserve) < 0.20:
            report["status"] = "NO_CP_TIME"
            return incumbent, report

        decisions, cp_report = _whole_instance_cp(
            prob_info,
            placements,
            modes,
            certificate,
            deadline=deadline,
            config=config,
        )
        report["cp"] = cp_report
        if decisions is None:
            report["status"] = "NO_CP_CANDIDATE"
            return incumbent, report
        candidate, commit_report = _commit_candidate(
            prob_info,
            incumbent,
            decisions,
            old_objective=old_objective,
            lower_bound=certificate.lower_bound,
        )
        report["commit"] = commit_report
        report["status"] = str(commit_report.get("status", "COMMIT_UNKNOWN"))
        report["proven_optimal"] = bool(commit_report.get("proven_optimal", False))
        for name in ("before", "after", "gain"):
            if name in commit_report:
                report[name] = commit_report[name]
        return candidate, report
    except _DeadlineExpired:
        report["status"] = "TIMEOUT"
        return incumbent, report
    except Exception as exc:
        report.update(status="EXCEPTION", error=f"{type(exc).__name__}: {exc}")
        return incumbent, report
    finally:
        report["elapsed"] = time.monotonic() - started


__all__ = [
    "AssignmentCertificate",
    "GlobalCpConfig",
    "GlobalCpError",
    "certified_assignment_plan",
    "refine_incumbent",
    "small_cp_profile",
]
