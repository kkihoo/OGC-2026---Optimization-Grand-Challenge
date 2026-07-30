"""Independent Per-Bay Strict Serial fallback construction.

At most one block is resident in each bay.  ``global_serial=True`` strengthens
this to at most one resident block across the complete instance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from ogc_nexus.validation.official import individually_fits
from ogc_nexus.domain.types import IndividualFit, Placement
from ogc_nexus.domain.codec import placements_to_solution


class NoIndividualFitError(RuntimeError):
    def __init__(self, block_id: int) -> None:
        super().__init__(
            f"block {block_id} has no checker-confirmed integer fit in any bay"
        )
        self.block_id = block_id


def _deduplicated(values: Iterable[int]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _axis_candidates(lower: int, upper: int) -> list[int]:
    if lower > upper:
        return []
    midpoint = (lower + upper) // 2
    return _deduplicated(
        (midpoint, lower, upper, lower + 1, upper - 1)
    )


def _candidate_coordinates(shape: dict, bay: dict) -> Iterable[tuple[int, int]]:
    layers = [layer for layer in shape.get("layers", []) if layer]
    if not layers or not layers[0]:
        return

    ref_x, ref_y = layers[0][0]
    vertices = [vertex for layer in layers for vertex in layer]
    min_x = min(vertex[0] for vertex in vertices)
    max_x = max(vertex[0] for vertex in vertices)
    min_y = min(vertex[1] for vertex in vertices)
    max_y = max(vertex[1] for vertex in vertices)

    x_lower = math.ceil(ref_x - min_x)
    x_upper = math.floor(ref_x + bay["width"] - max_x)
    y_lower = math.ceil(ref_y - min_y)
    y_upper = math.floor(ref_y + bay["height"] - max_y)

    for x in _axis_candidates(x_lower, x_upper):
        for y in _axis_candidates(y_lower, y_upper):
            yield x, y


def find_individual_fits(prob_info: dict, block_id: int) -> list[IndividualFit]:
    """Return at most one verified coordinate for every fitting bay/orientation."""

    block = prob_info["blocks"][block_id]
    fits: list[IndividualFit] = []
    for bay_id, bay in enumerate(prob_info["bays"]):
        for shape_idx, shape in enumerate(block["shape"]):
            for x, y in _candidate_coordinates(shape, bay):
                fit = IndividualFit(
                    block_id=block_id,
                    bay_id=bay_id,
                    x=x,
                    y=y,
                    shape_idx=shape_idx,
                )
                if individually_fits(prob_info, fit):
                    fits.append(fit)
                    break
    return fits


def _normalized_imbalance(
    prob_info: dict,
    workloads: list[float],
    candidate_bay: int,
    candidate_workload: float,
) -> float:
    areas = [bay["width"] * bay["height"] for bay in prob_info["bays"]]
    if len(areas) < 2:
        return 0.0
    average_area = sum(areas) / len(areas)
    factors = [average_area / area for area in areas]
    projected = list(workloads)
    projected[candidate_bay] += candidate_workload
    normalized = [factors[j] * projected[j] for j in range(len(areas))]
    return max(normalized) - min(normalized)


def build_pbss_placements(
    prob_info: dict,
    *,
    global_serial: bool = False,
    order_policy: str = "release",
    individual_fit_cache: dict[int, tuple[IndividualFit, ...]] | None = None,
) -> list[Placement]:
    """Construct a deterministic serial schedule with checker-confirmed fits."""

    bays = prob_info["bays"]
    blocks = prob_info["blocks"]
    if not bays:
        raise ValueError("at least one bay is required")

    weights = prob_info.get("weights", {})
    w1 = float(weights.get("w1", 1.0))
    w2 = float(weights.get("w2", 1.0))
    w3 = float(weights.get("w3", 1.0))

    if order_policy not in {"release", "edd", "slack"}:
        raise ValueError("order_policy must be 'release', 'edd', or 'slack'")
    if individual_fit_cache is not None and not isinstance(individual_fit_cache, dict):
        raise TypeError("individual_fit_cache must be a dict or None")

    order = sorted(
        range(len(blocks)),
        key=lambda block_id: _order_key(blocks, block_id, order_policy),
    )

    bay_available = [0] * len(bays)
    global_available = 0
    workloads = [0.0] * len(bays)
    placements: list[Placement] = []

    for block_id in order:
        block = blocks[block_id]
        if individual_fit_cache is not None and block_id in individual_fit_cache:
            fits = individual_fit_cache[block_id]
            if (
                not isinstance(fits, tuple)
                or any(
                    not isinstance(fit, IndividualFit) or fit.block_id != block_id
                    for fit in fits
                )
            ):
                raise TypeError(f"invalid cached fits for block {block_id}")
        else:
            fits = tuple(find_individual_fits(prob_info, block_id))
            if individual_fit_cache is not None:
                individual_fit_cache[block_id] = fits
        if not fits:
            raise NoIndividualFitError(block_id)

        release = int(block["release_time"])
        due = int(block["due_date"])
        duration = max(int(block["processing_time"]), 1)
        workload = float(block["workload"])
        preferences = block["bay_preferences"]
        max_preference = max(preferences)

        def fit_key(fit: IndividualFit) -> tuple:
            available = global_available if global_serial else bay_available[fit.bay_id]
            entry = max(release, available)
            exit_time = entry + duration
            tardiness = max(0, exit_time - due)
            imbalance = _normalized_imbalance(
                prob_info, workloads, fit.bay_id, workload
            )
            preference_loss = max_preference - preferences[fit.bay_id]
            score = w1 * tardiness + w2 * imbalance + w3 * preference_loss
            return (
                score,
                exit_time,
                preference_loss,
                fit.bay_id,
                fit.shape_idx,
                fit.x,
                fit.y,
            )

        chosen = min(fits, key=fit_key)
        available = global_available if global_serial else bay_available[chosen.bay_id]
        entry_time = max(release, available)
        exit_time = entry_time + duration

        placement = Placement(
            block_id=block_id,
            bay_id=chosen.bay_id,
            x=chosen.x,
            y=chosen.y,
            shape_idx=chosen.shape_idx,
            entry_time=entry_time,
            exit_time=exit_time,
        )
        placements.append(placement)
        workloads[chosen.bay_id] += workload
        if global_serial:
            global_available = exit_time
        else:
            bay_available[chosen.bay_id] = exit_time

    return placements


def _order_key(
    blocks: list[dict],
    block_id: int,
    order_policy: str,
) -> tuple[int, int, int, int, int]:
    block = blocks[block_id]
    release = int(block["release_time"])
    due = int(block["due_date"])
    processing = max(int(block["processing_time"]), 1)
    slack = due - release - processing
    if order_policy == "edd":
        return due, release, processing, slack, block_id
    if order_policy == "slack":
        return slack, due, release, processing, block_id
    return release, due, processing, slack, block_id

def build_safe_fallback(prob_info: dict) -> dict:
    """Return the globally serial, officially checkable safety schedule."""

    placements = build_pbss_placements(
        prob_info,
        global_serial=True,
        order_policy="release",
    )
    return placements_to_solution(placements)


__all__ = [
    "NoIndividualFitError",
    "build_pbss_placements",
    "build_safe_fallback",
]
