"""Fail-open NEXUS polygon adapter with compiled contact-candidate selection.

This module is an experiment-only replacement for the public builder symbol.
The frozen v2/v3 entry modules and archives are not modified.  Exact polygon
collision remains the existing Shapely ``intersection().area > EPS`` test;
only the mathematically identical integer contact-candidate generation and
four bounded selections are delegated to the compiled extension.
"""

from __future__ import annotations

from typing import Any

from shapely.affinity import translate

import ogc_nexus.construction.dense_bitset as _dense
import ogc_nexus.geometry.polygon as _base


_PYTHON_BUILD = _base.build_fast_dense_bitset_schedule
_PYTHON_ANCHOR = _base._fast_polygon_overflow_anchor

try:
    from ogc_nexus.native import nexus_anchor_kernel as _compiled

    _HAVE_COMPILED = True
except Exception:
    _compiled = None
    _HAVE_COMPILED = False


_KERNEL_CALLS = 0
_KERNEL_FALLBACKS = 0
_KERNEL_CANDIDATES = 0


def kernel_available() -> bool:
    """Return whether the CPython extension imported successfully."""

    return _HAVE_COMPILED


def kernel_telemetry() -> dict[str, int | bool]:
    """Return detached development counters."""

    return {
        "available": _HAVE_COMPILED,
        "calls": _KERNEL_CALLS,
        "fallbacks": _KERNEL_FALLBACKS,
        "selected_candidates": _KERNEL_CANDIDATES,
    }


def reset_kernel_telemetry() -> None:
    """Reset development counters before an isolated benchmark."""

    global _KERNEL_CALLS, _KERNEL_FALLBACKS, _KERNEL_CANDIDATES
    _KERNEL_CALLS = 0
    _KERNEL_FALLBACKS = 0
    _KERNEL_CANDIDATES = 0


def _kernel_polygon_overflow_anchor(
    box,
    residents,
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
    probe_policy: str,
    vertex_contacts: bool,
):
    global _KERNEL_CALLS, _KERNEL_FALLBACKS, _KERNEL_CANDIDATES
    _KERNEL_CALLS += 1
    if (
        not _HAVE_COMPILED
        or vertex_contacts
        or box.geometry is None
        or any(resident.geometry is None for resident in residents)
    ):
        _KERNEL_FALLBACKS += 1
        return _PYTHON_ANCHOR(
            box,
            residents,
            domain,
            probe_limit=probe_limit,
            probe_policy=probe_policy,
            vertex_contacts=vertex_contacts,
        )

    candidate_breadth = _base._CANDIDATE_BREADTH_PROBES
    try:
        selected_candidates = _compiled.selected_contact_candidates(
            box.min_x,
            box.max_x,
            box.min_y,
            box.max_y,
            residents,
            domain,
            probe_limit,
            candidate_breadth,
        )
    except Exception:
        _KERNEL_FALLBACKS += 1
        return _PYTHON_ANCHOR(
            box,
            residents,
            domain,
            probe_limit=probe_limit,
            probe_policy=probe_policy,
            vertex_contacts=vertex_contacts,
        )
    _KERNEL_CANDIDATES += len(selected_candidates)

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
    translation_cache = _base._TRANSLATION_CACHE
    collision_cache = _base._COLLISION_CACHE
    resident_geometry_refs = _base._RESIDENT_GEOMETRY_REFS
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
                    if _base._USE_INTERIOR_PREDICATE:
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


def build_kernel_dense_bitset_schedule(
    prob_info: dict,
    **kwargs: Any,
):
    """Run one construction with the isolated candidate-kernel override."""

    original_anchor = _base._fast_polygon_overflow_anchor
    _base._fast_polygon_overflow_anchor = _kernel_polygon_overflow_anchor
    try:
        return _PYTHON_BUILD(prob_info, **kwargs)
    finally:
        _base._fast_polygon_overflow_anchor = original_anchor


__all__ = [
    "build_kernel_dense_bitset_schedule",
    "kernel_available",
    "kernel_telemetry",
    "reset_kernel_telemetry",
]
