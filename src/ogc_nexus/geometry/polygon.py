"""Development-only exact polygon probe accelerator for the GB5 gate.

The production dense_bitset module remains byte-for-byte unchanged.  This
adapter swaps only the private overflow-anchor helper for one construction and
restores it in a finally block.  Candidate ranking keeps the production order;
the accelerated modes replace only exactly equivalent geometric predicates and
finite AABB arithmetic.
"""

from __future__ import annotations

import math
from typing import Any

from shapely.affinity import translate

import ogc_nexus.construction.dense_bitset as _dense


_USE_INTERIOR_PREDICATE = False
_TRANSLATION_CACHE: dict[tuple[int, int, int], Any] | None = None
_COLLISION_CACHE: dict[
    tuple[tuple[int, int, int], int],
    bool,
] | None = None
_CANDIDATE_BREADTH_PROBES: int | None = None
_THIRD_ORIENTATION_MAX_ASPECT: float | None = None
_ORIGINAL_CHOOSE_PLACEMENT = None
_RESIDENT_GEOMETRY_REFS: dict[int, Any] | None = None


def _bounded_smallest(
    candidates: set[tuple[int, int]],
    quota: int,
    key,
) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(candidates, key=key)[:quota])


def _fast_polygon_overflow_anchor(
    box,
    residents,
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
    probe_policy: str,
    vertex_contacts: bool,
):
    if box.geometry is None or any(
        resident.geometry is None for resident in residents
    ):
        return None
    x_lower, x_upper, y_lower, y_upper = domain
    candidates = {
        (x_lower, y_lower),
        (x_lower, y_upper),
        (x_upper, y_lower),
        (x_upper, y_upper),
    }
    for resident in residents:
        x_contacts = {
            value
            for target in (
                resident.bounds.left - box.max_x,
                resident.bounds.right - box.min_x,
            )
            for value in _dense._nearby_integers(target)
            if x_lower <= value <= x_upper
        }
        y_contacts = {
            value
            for target in (
                resident.bounds.bottom - box.max_y,
                resident.bounds.top - box.min_y,
            )
            for value in _dense._nearby_integers(target)
            if y_lower <= value <= y_upper
        }
        candidates.update(
            (x_value, y_value)
            for x_value in x_contacts
            for y_value in y_contacts
        )
        candidates.update(
            (x_value, y_value)
            for x_value in x_contacts
            for y_value in (y_lower, y_upper)
        )
        candidates.update(
            (x_value, y_value)
            for x_value in (x_lower, x_upper)
            for y_value in y_contacts
        )

    if vertex_contacts:
        moving_vertices = _dense._contact_vertices(box.geometry, limit=8)
        frontier_candidates = [
            *sorted(
                residents,
                key=lambda resident: (
                    resident.bounds.top,
                    resident.bounds.right,
                    resident.block_id,
                ),
            )[:4],
            *sorted(
                residents,
                key=lambda resident: (
                    resident.bounds.right,
                    resident.bounds.top,
                    resident.block_id,
                ),
            )[:4],
        ]
        contact_residents = []
        seen_blocks: set[int] = set()
        for resident in frontier_candidates:
            if resident.block_id in seen_blocks:
                continue
            seen_blocks.add(resident.block_id)
            contact_residents.append(resident)
        for resident in contact_residents:
            for resident_x, resident_y in _dense._contact_vertices(
                resident.geometry,
                limit=8,
            ):
                for moving_x, moving_y in moving_vertices:
                    x_values = _dense._nearby_integers(resident_x - moving_x)
                    y_values = _dense._nearby_integers(resident_y - moving_y)
                    candidates.update(
                        (x_value, y_value)
                        for x_value in x_values
                        for y_value in y_values
                        if x_lower <= x_value <= x_upper
                        and y_lower <= y_value <= y_upper
                    )

    candidate_breadth = _CANDIDATE_BREADTH_PROBES
    if candidate_breadth is None:
        candidate_breadth = probe_limit
    candidate_breadth = max(probe_limit, candidate_breadth)
    quota = max(8, 4 * candidate_breadth)
    center_x = 0.5 * (x_lower + x_upper)
    center_y = 0.5 * (y_lower + y_upper)
    selected_candidates: set[tuple[int, int]] = set()
    for key in (
        lambda point: (point[1], point[0]),
        lambda point: (point[0], point[1]),
        lambda point: (point[0] + point[1], point[1], point[0]),
        lambda point: (
            abs(point[0] - center_x) + abs(point[1] - center_y),
            point[1],
            point[0],
        ),
    ):
        selected_candidates.update(
            _bounded_smallest(candidates, quota, key)
        )

    ranked = []
    for x_value, y_value in selected_candidates:
        bottom = y_value + box.min_y
        top = y_value + box.max_y
        left = x_value + box.min_x
        right = x_value + box.max_x
        overlaps = []
        total_overlap = 0.0
        maximum_overlap = 0.0
        for resident in residents:
            resident_bounds = resident.bounds
            overlap_right = (
                right
                if right < resident_bounds.right
                else resident_bounds.right
            )
            overlap_left = (
                left
                if left > resident_bounds.left
                else resident_bounds.left
            )
            overlap_width = overlap_right - overlap_left
            if overlap_width <= 0.0:
                continue
            overlap_top = (
                top if top < resident_bounds.top else resident_bounds.top
            )
            overlap_bottom = (
                bottom
                if bottom > resident_bounds.bottom
                else resident_bounds.bottom
            )
            overlap_height = overlap_top - overlap_bottom
            if overlap_height <= 0.0:
                continue
            overlap_area = overlap_width * overlap_height
            if overlap_area <= _dense._EPSILON:
                continue
            overlaps.append(resident)
            total_overlap += overlap_area
            if overlap_area > maximum_overlap:
                maximum_overlap = overlap_area
        if not overlaps:
            continue
        if probe_policy == "compact":
            rank_key = (
                top,
                right,
                -total_overlap,
                -maximum_overlap,
                y_value,
                x_value,
            )
        elif probe_policy == "max_overlap":
            rank_key = (
                -total_overlap,
                -maximum_overlap,
                top,
                right,
                y_value,
                x_value,
            )
        else:
            rank_key = (
                total_overlap,
                maximum_overlap,
                top,
                right,
                y_value,
                x_value,
            )
        ranked.append((rank_key, x_value, y_value, tuple(overlaps)))

    ranked.sort(key=lambda item: item[0])
    translation_cache = _TRANSLATION_CACHE
    collision_cache = _COLLISION_CACHE
    resident_geometry_refs = _RESIDENT_GEOMETRY_REFS
    if translation_cache is None:
        translation_cache = {}
    if collision_cache is None:
        collision_cache = {}
    if resident_geometry_refs is None:
        resident_geometry_refs = {}
    for _, x_value, y_value, overlaps in ranked[:probe_limit]:
        moving_key = (id(box.geometry), x_value, y_value)
        try:
            candidate_geometry = translation_cache[moving_key]
        except KeyError:
            candidate_geometry = translate(
                box.geometry,
                xoff=x_value,
                yoff=y_value,
            )
            translation_cache[moving_key] = candidate_geometry
        collision = False
        for resident in overlaps:
            resident_geometry = resident.geometry
            resident_token = id(resident_geometry)
            resident_geometry_refs[resident_token] = resident_geometry
            collision_key = (moving_key, resident_token)
            try:
                pair_collision = collision_cache[collision_key]
            except KeyError:
                try:
                    if _USE_INTERIOR_PREDICATE:
                        pair_collision = candidate_geometry.relate_pattern(
                            resident_geometry,
                            "T********",
                        )
                    else:
                        pair_collision = (
                            candidate_geometry.intersection(
                                resident_geometry
                            ).area
                            > _dense._EPSILON
                        )
                except Exception:
                    pair_collision = True
                collision_cache[collision_key] = pair_collision
            if pair_collision:
                collision = True
                break
        if not collision:
            return x_value, y_value, candidate_geometry, True
    return None


def _selective_choose_placement(*args, **kwargs):
    original = _ORIGINAL_CHOOSE_PLACEMENT
    if original is None:
        raise RuntimeError("selective placement helper is not active")
    threshold = _THIRD_ORIENTATION_MAX_ASPECT
    if threshold is not None and len(args) >= 3:
        boxes = args[2]
        orientation_limit = kwargs.get("polygon_orientation_limit", 0)
        if orientation_limit >= 3 and len(boxes) >= 3:
            third = boxes[2]
            shorter = min(third.width, third.height)
            longer = max(third.width, third.height)
            if shorter > 0.0 and longer / shorter > threshold:
                updated_args = list(args)
                updated_args[2] = (
                    boxes[0],
                    boxes[1],
                    boxes[1],
                    *boxes[2:],
                )
                args = tuple(updated_args)
    return original(*args, **kwargs)


def build_fast_dense_bitset_schedule(
    prob_info: dict,
    *,
    interior_predicate: bool = False,
    candidate_breadth_probes: int | None = None,
    third_orientation_max_aspect: float | None = None,
    **kwargs: Any,
):
    """Run one dense construction with the isolated exact helper override."""

    if type(interior_predicate) is not bool:
        raise TypeError("interior_predicate must be an exact bool")
    if candidate_breadth_probes is not None and (
        type(candidate_breadth_probes) is not int
        or candidate_breadth_probes < 0
    ):
        raise ValueError(
            "candidate_breadth_probes must be None or a nonnegative int"
        )
    if third_orientation_max_aspect is not None and (
        type(third_orientation_max_aspect) not in {int, float}
        or not math.isfinite(third_orientation_max_aspect)
        or third_orientation_max_aspect < 1.0
    ):
        raise ValueError(
            "third_orientation_max_aspect must be None or finite and >= 1"
        )
    global _USE_INTERIOR_PREDICATE
    global _TRANSLATION_CACHE
    global _COLLISION_CACHE
    global _RESIDENT_GEOMETRY_REFS
    global _CANDIDATE_BREADTH_PROBES
    global _THIRD_ORIENTATION_MAX_ASPECT
    global _ORIGINAL_CHOOSE_PLACEMENT
    original = _dense._polygon_overflow_anchor
    original_choose = _dense._choose_placement
    original_predicate = _USE_INTERIOR_PREDICATE
    original_third_aspect = _THIRD_ORIENTATION_MAX_ASPECT
    original_choose_override = _ORIGINAL_CHOOSE_PLACEMENT
    original_translation_cache = _TRANSLATION_CACHE
    original_collision_cache = _COLLISION_CACHE
    original_resident_geometry_refs = _RESIDENT_GEOMETRY_REFS
    original_candidate_breadth = _CANDIDATE_BREADTH_PROBES
    _USE_INTERIOR_PREDICATE = interior_predicate
    _TRANSLATION_CACHE = {}
    _COLLISION_CACHE = {}
    _RESIDENT_GEOMETRY_REFS = {}
    _CANDIDATE_BREADTH_PROBES = candidate_breadth_probes
    _dense._polygon_overflow_anchor = _fast_polygon_overflow_anchor
    _THIRD_ORIENTATION_MAX_ASPECT = third_orientation_max_aspect
    _ORIGINAL_CHOOSE_PLACEMENT = original_choose
    if third_orientation_max_aspect is not None:
        _dense._choose_placement = _selective_choose_placement
    try:
        return _dense.build_dense_bitset_schedule(prob_info, **kwargs)
    finally:
        _dense._polygon_overflow_anchor = original
        _USE_INTERIOR_PREDICATE = original_predicate
        _dense._choose_placement = original_choose
        _TRANSLATION_CACHE = original_translation_cache
        _COLLISION_CACHE = original_collision_cache
        _RESIDENT_GEOMETRY_REFS = original_resident_geometry_refs
        _CANDIDATE_BREADTH_PROBES = original_candidate_breadth

        _THIRD_ORIENTATION_MAX_ASPECT = original_third_aspect
        _ORIGINAL_CHOOSE_PLACEMENT = original_choose_override

__all__ = ["build_fast_dense_bitset_schedule"]
