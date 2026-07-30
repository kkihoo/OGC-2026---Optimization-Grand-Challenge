"""Final compiled polygon backend: anchors, ranking, and collision screens."""

from __future__ import annotations

import os
from typing import Any

from shapely.affinity import translate

import ogc_nexus.construction.dense_bitset as _dense
import ogc_nexus.geometry.polygon as _base
from ogc_nexus.native import nexus_anchor_kernel as _candidate_kernel
from ogc_nexus.native import nexus_rank_kernel as _rank_kernel
try:
    from ogc_nexus.native import nexus_rank_topk_kernel as _rank_topk_kernel
except Exception:  # optional acceleration; preserve the audited v3 path
    _rank_topk_kernel = None
from ogc_nexus.geometry.triangle_collision import (
    classify_area_threshold,
    make_triangle_union_meta as make_union_meta,
)
from ogc_nexus.geometry import anchor_backend as _v1


_KERNEL_CALLS = 0
_KERNEL_FALLBACKS = 0
_KERNEL_CANDIDATES = 0
_KERNEL_RANKED = 0
_TOPK_CALLS = 0
_SCREEN_CALLS = 0
_SCREEN_DISJOINT = 0
_SCREEN_COLLISION = 0
_SHAPELY_FALLBACKS = 0
_AUDIT_CHECKS = 0
_AUDIT_MISMATCHES = 0
_AUDIT_SCREENS = False
_META_CACHE: dict[int, tuple[object, object]] | None = None


def _topk_enabled() -> bool:
    return (
        _rank_topk_kernel is not None
        and os.environ.get("OGC_ENABLE_TOPK_RANK", "").strip() == "1"
        and os.environ.get("OGC_DISABLE_TOPK_RANK", "").strip() != "1"
    )


def kernel_available() -> bool:
    return (
        _v1.kernel_available()
        and _rank_kernel is not None
        and classify_area_threshold is not None
    )

KERNEL_DISABLE_ENV = "OGC_DISABLE_KERNEL"


def resolve_dense_builder() -> Any:
    """Return the compiled builder when available and enabled."""

    if os.environ.get(KERNEL_DISABLE_ENV) == "1" or not kernel_available():
        return None
    return build_kernel_dense_bitset_schedule


def dense_builder() -> Any:
    """Return the compiled builder, falling back to the pure Python path."""

    return resolve_dense_builder() or _base.build_fast_dense_bitset_schedule


def set_screen_audit(enabled: bool) -> None:
    global _AUDIT_SCREENS
    if type(enabled) is not bool:
        raise TypeError("enabled must be an exact bool")
    _AUDIT_SCREENS = enabled


def kernel_telemetry() -> dict[str, int | bool]:
    return {
        "available": kernel_available(),
        "calls": _KERNEL_CALLS,
        "fallbacks": _KERNEL_FALLBACKS,
        "selected_candidates": _KERNEL_CANDIDATES,
        "ranked_candidates": _KERNEL_RANKED,
        "topk_available": _rank_topk_kernel is not None,
        "topk_enabled": _topk_enabled(),
        "topk_calls": _TOPK_CALLS,
        "screen_calls": _SCREEN_CALLS,
        "screen_disjoint": _SCREEN_DISJOINT,
        "screen_collision": _SCREEN_COLLISION,
        "shapely_fallbacks": _SHAPELY_FALLBACKS,
        "audit_checks": _AUDIT_CHECKS,
        "audit_mismatches": _AUDIT_MISMATCHES,
    }


def reset_kernel_telemetry() -> None:
    global _KERNEL_CALLS
    global _KERNEL_FALLBACKS
    global _KERNEL_CANDIDATES
    global _KERNEL_RANKED
    global _TOPK_CALLS
    global _SCREEN_CALLS
    global _SCREEN_DISJOINT
    global _SCREEN_COLLISION
    global _SHAPELY_FALLBACKS
    global _AUDIT_CHECKS
    global _AUDIT_MISMATCHES
    _KERNEL_CALLS = 0
    _KERNEL_FALLBACKS = 0
    _KERNEL_CANDIDATES = 0
    _KERNEL_RANKED = 0
    _TOPK_CALLS = 0
    _SCREEN_CALLS = 0
    _SCREEN_DISJOINT = 0
    _SCREEN_COLLISION = 0
    _SHAPELY_FALLBACKS = 0
    _AUDIT_CHECKS = 0
    _AUDIT_MISMATCHES = 0


def _meta(geometry):
    global _META_CACHE
    cache = _META_CACHE
    if cache is None:
        cache = {}
        _META_CACHE = cache
    token = id(geometry)
    cached = cache.get(token)
    if cached is not None and cached[0] is geometry:
        return cached[1]
    value = make_union_meta(geometry)
    cache[token] = (geometry, value)
    return value


def _exact_pair(candidate_geometry, resident_geometry) -> bool:
    return (
        candidate_geometry.intersection(resident_geometry).area
        > _dense._EPSILON
    )


def _combined_kernel_polygon_overflow_anchor(
    box,
    residents,
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
    probe_policy: str,
    vertex_contacts: bool,
):
    global _KERNEL_CALLS
    global _KERNEL_FALLBACKS
    global _KERNEL_CANDIDATES
    global _KERNEL_RANKED
    global _TOPK_CALLS
    global _SCREEN_CALLS
    global _SCREEN_DISJOINT
    global _SCREEN_COLLISION
    global _SHAPELY_FALLBACKS
    global _AUDIT_CHECKS
    global _AUDIT_MISMATCHES
    _KERNEL_CALLS += 1
    if (
        not kernel_available()
        or vertex_contacts
        or box.geometry is None
        or any(resident.geometry is None for resident in residents)
    ):
        _KERNEL_FALLBACKS += 1
        return _v1._PYTHON_ANCHOR(
            box,
            residents,
            domain,
            probe_limit=probe_limit,
            probe_policy=probe_policy,
            vertex_contacts=vertex_contacts,
        )

    candidate_breadth = _base._CANDIDATE_BREADTH_PROBES
    try:
        selected_candidates = _candidate_kernel.selected_contact_candidates(
            box.min_x,
            box.max_x,
            box.min_y,
            box.max_y,
            residents,
            domain,
            probe_limit,
            candidate_breadth,
        )
        policy_code = {
            "compact": 0,
            "max_overlap": 1,
            "min_overlap": 2,
        }[probe_policy]
        if not _topk_enabled():
            ranked_indices = _rank_kernel.rank_contact_candidates(
                box.min_x,
                box.max_x,
                box.min_y,
                box.max_y,
                selected_candidates,
                residents,
                policy_code,
                _dense._EPSILON,
            )
            ranked_count = len(ranked_indices)
        else:
            ranked_indices, ranked_count = (
                _rank_topk_kernel.rank_contact_candidates_topk(
                    box.min_x,
                    box.max_x,
                    box.min_y,
                    box.max_y,
                    selected_candidates,
                    residents,
                    policy_code,
                    probe_limit,
                    _dense._EPSILON,
                )
            )
            _TOPK_CALLS += 1
        moving_meta = _meta(box.geometry)
    except Exception:
        _KERNEL_FALLBACKS += 1
        return _v1._kernel_polygon_overflow_anchor(
            box,
            residents,
            domain,
            probe_limit=probe_limit,
            probe_policy=probe_policy,
            vertex_contacts=vertex_contacts,
        )

    _KERNEL_CANDIDATES += len(selected_candidates)
    _KERNEL_RANKED += ranked_count
    ranked_indices.sort(key=lambda item: item[0])

    translation_cache = _base._TRANSLATION_CACHE
    collision_cache = _base._COLLISION_CACHE
    resident_geometry_refs = _base._RESIDENT_GEOMETRY_REFS
    if translation_cache is None:
        translation_cache = {}
    if collision_cache is None:
        collision_cache = {}
    if resident_geometry_refs is None:
        resident_geometry_refs = {}

    for _, x_value, y_value, overlap_indices in ranked_indices[:probe_limit]:
        moving_key = (id(box.geometry), x_value, y_value)
        candidate_geometry = translation_cache.get(moving_key)
        collision = False
        for resident_index in overlap_indices:
            resident_geometry = residents[resident_index].geometry
            resident_token = id(resident_geometry)
            resident_geometry_refs[resident_token] = resident_geometry
            collision_key = (moving_key, resident_token)
            try:
                pair_collision = collision_cache[collision_key]
            except KeyError:
                classification = 0
                try:
                    _SCREEN_CALLS += 1
                    classification = classify_area_threshold(
                        moving_meta,
                        x_value,
                        y_value,
                        _meta(resident_geometry),
                        epsilon=_dense._EPSILON,
                    )
                except Exception:
                    classification = 0

                if classification == -1:
                    _SCREEN_DISJOINT += 1
                    pair_collision = False
                elif classification == 1:
                    _SCREEN_COLLISION += 1
                    pair_collision = True
                else:
                    _SHAPELY_FALLBACKS += 1
                    try:
                        if candidate_geometry is None:
                            candidate_geometry = translate(
                                box.geometry,
                                xoff=x_value,
                                yoff=y_value,
                            )
                            translation_cache[moving_key] = candidate_geometry
                        pair_collision = _exact_pair(
                            candidate_geometry,
                            resident_geometry,
                        )
                    except Exception:
                        pair_collision = True

                if _AUDIT_SCREENS and classification != 0:
                    _AUDIT_CHECKS += 1
                    try:
                        if candidate_geometry is None:
                            candidate_geometry = translate(
                                box.geometry,
                                xoff=x_value,
                                yoff=y_value,
                            )
                            translation_cache[moving_key] = candidate_geometry
                        exact_collision = _exact_pair(
                            candidate_geometry,
                            resident_geometry,
                        )
                    except Exception:
                        exact_collision = True
                    if exact_collision != pair_collision:
                        _AUDIT_MISMATCHES += 1
                    pair_collision = exact_collision

                collision_cache[collision_key] = pair_collision
            if pair_collision:
                collision = True
                break
        if not collision:
            if candidate_geometry is None:
                candidate_geometry = translate(
                    box.geometry,
                    xoff=x_value,
                    yoff=y_value,
                )
                translation_cache[moving_key] = candidate_geometry
            return x_value, y_value, candidate_geometry, True
    return None


def build_kernel_dense_bitset_schedule(
    prob_info: dict,
    **kwargs: Any,
):
    """Run one construction with all meaning-preserving kernel tranches."""

    global _META_CACHE
    original_anchor = _base._fast_polygon_overflow_anchor
    original_meta_cache = _META_CACHE
    _META_CACHE = {}
    _base._fast_polygon_overflow_anchor = (
        _combined_kernel_polygon_overflow_anchor
    )
    try:
        return _v1._PYTHON_BUILD(prob_info, **kwargs)
    finally:
        _base._fast_polygon_overflow_anchor = original_anchor
        _META_CACHE = original_meta_cache


__all__ = [
    "dense_builder",
    "resolve_dense_builder",
    "build_kernel_dense_bitset_schedule",
    "kernel_available",
    "kernel_telemetry",
    "reset_kernel_telemetry",
    "set_screen_audit",
]
