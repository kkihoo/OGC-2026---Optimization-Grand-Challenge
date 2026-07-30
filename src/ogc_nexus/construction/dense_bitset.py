"""Exact fractional-AABB event packing on an integer-anchor bitset grid.

The organizer requires integer reference coordinates, while the polygon and
its bounding box may be fractional.  For one orientation and bay, every legal
reference coordinate therefore lies on a small integer grid.  Each resident
AABB forbids a Cartesian product of integer x/y intervals; row bitsets union
those products without constructing MaxRects free rectangles.

Full AABBs are kept interior-disjoint.  This is deliberately conservative:
it proves containment, every same-layer non-overlap, and every cross-layer
crane l1 <= l2 condition before the final official replay.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ogc_nexus.geometry.candidates import shape_geometry
from ogc_nexus.domain.types import Placement


_EPSILON = 1e-9


class DenseBitsetError(RuntimeError):
    """A complete exact-AABB schedule could not be constructed."""


class DenseBitsetTimeout(DenseBitsetError):
    """The absolute constructor deadline expired."""


@dataclass(frozen=True, slots=True)
class DenseBitsetResult:
    placements: tuple[Placement, ...]
    entry_epochs: int
    peak_residents: int
    max_aabb_utilization: float
    polygon_overflow_placements: int
    failed_placement_attempts: int
    priority_bypass_entries: int
    reservation_stops: int
    protected_next_exit_opportunities: int
    protected_bypass_rejections: int


@dataclass(frozen=True, slots=True)
class _ShapeBox:
    shape_idx: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    geometry: BaseGeometry | None
    # Layer count, carried because ``geometry`` is the *union* of the layers and
    # loses the vertical structure entirely.  The crane's j >= k rule means an
    # existing layer j obstructs every new layer k <= j, so a block's layer count
    # is the depth of the sweep shadow it casts over its own footprint.  Ranking
    # anchors without it treats a one-layer block and a five-layer block as
    # equally costly to future arrivals, which they are not.
    layer_count: int = 1

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class _Bounds:
    left: float
    bottom: float
    right: float
    top: float

    @property
    def area(self) -> float:
        return (self.right - self.left) * (self.top - self.bottom)


@dataclass(frozen=True, slots=True)
class _Packed:
    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int
    bounds: _Bounds
    exit_time: int
    geometry: BaseGeometry | None
    polygon_overflow: bool
    layer_count: int = 1


def build_dense_bitset_schedule(
    prob_info: dict,
    *,
    deadline: float | None = None,
    empty_state_lookahead: int = 0,
    order_policy: str = "edd",
    placement_policy: str = "bottom_left",
    objective_aware_bays: bool = False,
    polygon_overflow_probes: int = 0,
    polygon_probe_policy: str = "min_overlap",
    polygon_orientation_limit: int = 1,
    polygon_vertex_contacts: bool = False,
    polygon_candidate_mode: str = "fallback",
    atc_decay: float = 2.0,
    atc_processing_exponent: float = 1.0,
    atc_area_exponent: float = 0.0,
    blocked_priority_bypass_limit: int | None = None,
    protect_next_exit_opportunity: bool = False,
    future_fit_limit: int = 0,
    target_start_times: dict[int, int] | None = None,
    target_bay_ids: dict[int, int] | None = None,
    target_order_weight: float = 1.0,
) -> DenseBitsetResult:
    """Continuously refill exact AABB space and return only a complete result."""

    blocks = prob_info.get("blocks")
    bays = prob_info.get("bays")
    if not isinstance(blocks, list):
        raise TypeError("prob_info['blocks'] must be a list")
    if not isinstance(bays, list) or not bays:
        raise ValueError("prob_info['bays'] must be a non-empty list")
    if type(empty_state_lookahead) is not int or empty_state_lookahead < 0:
        raise ValueError("empty_state_lookahead must be a nonnegative Python int")
    if order_policy not in {
        "edd",
        "mdd",
        "slack",
        "atc",
        "atc_k1",
        "atc_k3",
        "atc_k4",
        "atc_k5",
        "atc_k6",
        "atc_density",
        "atc_area",
        "spt",
    }:
        raise ValueError("unsupported bitset order_policy")
    if placement_policy not in {
        "bottom_left",
        "balanced",
        "preference",
        "future_fit",
        "target_bay",
    }:
        raise ValueError("unsupported bitset placement_policy")
    if type(objective_aware_bays) is not bool:
        raise TypeError("objective_aware_bays must be a Python bool")
    if type(polygon_overflow_probes) is not int or polygon_overflow_probes < 0:
        raise ValueError("polygon_overflow_probes must be a nonnegative Python int")
    if polygon_probe_policy not in {"min_overlap", "compact", "max_overlap"}:
        raise ValueError("unsupported polygon_probe_policy")
    if type(polygon_orientation_limit) is not int or polygon_orientation_limit < 1:
        raise ValueError("polygon_orientation_limit must be a positive Python int")
    if type(polygon_vertex_contacts) is not bool:
        raise TypeError("polygon_vertex_contacts must be a Python bool")
    if polygon_candidate_mode not in {"fallback", "compete"}:
        raise ValueError("unsupported polygon_candidate_mode")
    if not math.isfinite(atc_decay) or atc_decay <= 0.0:
        raise ValueError("atc_decay must be positive and finite")
    for name, value in (
        ("atc_processing_exponent", atc_processing_exponent),
        ("atc_area_exponent", atc_area_exponent),
    ):
        if not math.isfinite(value) or not -4.0 <= value <= 4.0:
            raise ValueError(f"{name} must be finite and in [-4, 4]")
    if (
        blocked_priority_bypass_limit is not None
        and (
            type(blocked_priority_bypass_limit) is not int
            or blocked_priority_bypass_limit < 0
        )
    ):
        raise ValueError(
            "blocked_priority_bypass_limit must be None or a nonnegative "
            "Python int"
        )
    if type(protect_next_exit_opportunity) is not bool:
        raise TypeError("protect_next_exit_opportunity must be a Python bool")
    if type(future_fit_limit) is not int or future_fit_limit < 0:
        raise ValueError("future_fit_limit must be a nonnegative Python int")
    if placement_policy == "future_fit" and future_fit_limit == 0:
        raise ValueError("future_fit placement requires a positive future_fit_limit")
    for name, mapping in (
        ("target_start_times", target_start_times),
        ("target_bay_ids", target_bay_ids),
    ):
        if mapping is not None and (
            not isinstance(mapping, dict)
            or any(type(key) is not int or type(value) is not int for key, value in mapping.items())
        ):
            raise TypeError(f"{name} must be None or an int-to-int dict")
    if (
        not math.isfinite(target_order_weight)
        or not 0.0 <= target_order_weight <= 1.0
    ):
        raise ValueError("target_order_weight must be finite and in [0, 1]")
    _check_deadline(deadline)
    if not blocks:
        return DenseBitsetResult((), 0, 0, 0.0, 0, 0, 0, 0, 0, 0)

    bay_sizes = tuple(
        (float(bay["width"]), float(bay["height"]))
        for bay in bays
    )
    if any(width <= 0.0 or height <= 0.0 for width, height in bay_sizes):
        raise ValueError("bay extents must be positive")
    total_bay_area = sum(width * height for width, height in bay_sizes)
    shape_boxes = tuple(
        _shape_boxes(
            block,
            include_geometry=polygon_overflow_probes > 0,
        )
        for block in blocks
    )
    for block_id, boxes in enumerate(shape_boxes):
        if not any(
            _anchor_domain(box, width, height) is not None
            for box in boxes
            for width, height in bay_sizes
        ):
            raise DenseBitsetError(
                f"block {block_id} has no integer-anchor exact-AABB fit"
            )

    remaining = set(range(len(blocks)))
    active: list[_Packed] = []
    placements: list[Placement] = []
    bay_loads = [0.0] * len(bays)
    current_time = min(int(block["release_time"]) for block in blocks)
    entry_epochs = 0
    peak_residents = 0
    max_utilization = 0.0
    overflow_count = 0
    failed_placement_attempts = 0
    priority_bypass_entries = 0
    reservation_stops = 0
    protected_next_exit_opportunities = 0
    protected_bypass_rejections = 0

    while remaining or active:
        _check_deadline(deadline)
        active = [item for item in active if item.exit_time > current_time]
        residents_by_bay: list[list[_Packed]] = [[] for _ in bays]
        resident_area = [0.0] * len(bays)
        for item in active:
            residents_by_bay[item.bay_id].append(item)
            resident_area[item.bay_id] += item.bounds.area

        lookahead = empty_state_lookahead if not active else 0
        eligible = [
            block_id
            for block_id in remaining
            if int(blocks[block_id]["release_time"])
            <= current_time + lookahead
        ]
        base_order = sorted(
            eligible,
            key=lambda block_id: _order_key(
                blocks,
                shape_boxes,
                block_id,
                order_policy,
                current_time,
                atc_decay=atc_decay,
                atc_processing_exponent=atc_processing_exponent,
                atc_area_exponent=atc_area_exponent,
            ),
        )
        if target_start_times is None or target_order_weight == 0.0:
            ordered = base_order
        else:
            target_order = sorted(
                base_order,
                key=lambda block_id: target_start_times.get(block_id, 10**12),
            )
            if target_order_weight == 1.0:
                ordered = target_order
            else:
                base_rank = {
                    block_id: rank for rank, block_id in enumerate(base_order)
                }
                target_rank = {
                    block_id: rank for rank, block_id in enumerate(target_order)
                }
                ordered = sorted(
                    base_order,
                    key=lambda block_id: (
                        (1.0 - target_order_weight) * base_rank[block_id]
                        + target_order_weight * target_rank[block_id],
                        base_rank[block_id],
                    ),
                )

        entered = 0
        event_time = current_time
        blocked_higher_priority = 0
        protected_block_id: int | None = None
        protected_next_exit: int | None = None
        blocked_priority_ids: list[int] = []
        for scan_index, block_id in enumerate(ordered):
            if scan_index % 8 == 0:
                _check_deadline(deadline)
            release = int(blocks[block_id]["release_time"])
            candidate_entry = max(event_time, release)
            duration = max(int(blocks[block_id]["processing_time"]), 1)
            candidate_exit = candidate_entry + duration
            future_fit_ids = _future_fit_targets(
                blocks,
                remaining,
                block_id=block_id,
                blocked_priority_ids=blocked_priority_ids,
                current_time=event_time,
                candidate_exit=candidate_exit,
                limit=future_fit_limit,
            )
            choice = _choose_placement(
                prob_info,
                block_id,
                shape_boxes[block_id],
                bay_sizes,
                residents_by_bay,
                resident_area,
                bay_loads,
                placement_policy=placement_policy,
                objective_aware_bays=objective_aware_bays,
                polygon_overflow_probes=polygon_overflow_probes,
                polygon_probe_policy=polygon_probe_policy,
                polygon_orientation_limit=polygon_orientation_limit,
                polygon_vertex_contacts=polygon_vertex_contacts,
                polygon_candidate_mode=polygon_candidate_mode,
                future_fit_block_ids=future_fit_ids,
                all_shape_boxes=shape_boxes,
                active=active,
                current_time=event_time,
                candidate_exit=candidate_exit,
                target_bay_id=(
                    None
                    if target_bay_ids is None
                    else target_bay_ids.get(block_id)
                ),
            )
            if choice is None:
                failed_placement_attempts += 1
                blocked_higher_priority += 1
                blocked_priority_ids.append(block_id)
                if (
                    protect_next_exit_opportunity
                    and protected_block_id is None
                ):
                    next_exit_candidates = [
                        item.exit_time
                        for item in active
                        if item.exit_time > event_time
                    ]
                    if next_exit_candidates:
                        candidate_next_exit = min(next_exit_candidates)
                        duration = max(
                            int(blocks[block_id]["processing_time"]),
                            1,
                        )
                        due_date = int(blocks[block_id]["due_date"])
                        if candidate_next_exit + duration >= due_date:
                            future_residents = [
                                [
                                    item
                                    for item in bay_residents
                                    if item.exit_time > candidate_next_exit
                                ]
                                for bay_residents in residents_by_bay
                            ]
                            future_area = [
                                sum(item.bounds.area for item in bay_residents)
                                for bay_residents in future_residents
                            ]
                            future_choice = _choose_placement(
                                prob_info,
                                block_id,
                                shape_boxes[block_id],
                                bay_sizes,
                                future_residents,
                                future_area,
                                bay_loads,
                                placement_policy=placement_policy,
                                objective_aware_bays=objective_aware_bays,
                                polygon_overflow_probes=polygon_overflow_probes,
                                polygon_probe_policy=polygon_probe_policy,
                                polygon_orientation_limit=(
                                    polygon_orientation_limit
                                ),
                                polygon_vertex_contacts=polygon_vertex_contacts,
                                polygon_candidate_mode=polygon_candidate_mode,
                            )
                            if future_choice is not None:
                                protected_block_id = block_id
                                protected_next_exit = candidate_next_exit
                                protected_next_exit_opportunities += 1
                if (
                    blocked_priority_bypass_limit is not None
                    and blocked_higher_priority
                    > blocked_priority_bypass_limit
                ):
                    reservation_stops += 1
                    break
                continue
            if (
                protected_block_id is not None
                and protected_next_exit is not None
            ):
                (
                    candidate_bay_id,
                    candidate_x,
                    candidate_y,
                    candidate_box,
                    candidate_bounds,
                    candidate_geometry,
                    candidate_overflow,
                ) = choice
                candidate_release = int(blocks[block_id]["release_time"])
                candidate_entry = max(event_time, candidate_release)
                candidate_duration = max(
                    int(blocks[block_id]["processing_time"]),
                    1,
                )
                candidate_exit = candidate_entry + candidate_duration
                if candidate_entry < protected_next_exit < candidate_exit:
                    hypothetical = _Packed(
                        block_id=block_id,
                        bay_id=candidate_bay_id,
                        x=candidate_x,
                        y=candidate_y,
                        shape_idx=candidate_box.shape_idx,
                        bounds=candidate_bounds,
                        exit_time=candidate_exit,
                        geometry=candidate_geometry,
                        polygon_overflow=candidate_overflow,
                        layer_count=candidate_box.layer_count,
                    )
                    future_residents = [
                        [
                            item
                            for item in bay_residents
                            if item.exit_time > protected_next_exit
                        ]
                        for bay_residents in residents_by_bay
                    ]
                    future_residents[candidate_bay_id].append(hypothetical)
                    future_area = [
                        sum(item.bounds.area for item in bay_residents)
                        for bay_residents in future_residents
                    ]
                    protected_choice = _choose_placement(
                        prob_info,
                        protected_block_id,
                        shape_boxes[protected_block_id],
                        bay_sizes,
                        future_residents,
                        future_area,
                        bay_loads,
                        placement_policy=placement_policy,
                        objective_aware_bays=objective_aware_bays,
                        polygon_overflow_probes=polygon_overflow_probes,
                        polygon_probe_policy=polygon_probe_policy,
                        polygon_orientation_limit=polygon_orientation_limit,
                        polygon_vertex_contacts=polygon_vertex_contacts,
                        polygon_candidate_mode=polygon_candidate_mode,
                    )
                    if protected_choice is None:
                        protected_bypass_rejections += 1
                        continue
            if blocked_higher_priority:
                priority_bypass_entries += 1
            bay_id, x, y, box, bounds, world_geometry, overflow = choice
            event_time = max(event_time, release)
            item = _Packed(
                block_id=block_id,
                bay_id=bay_id,
                x=x,
                y=y,
                shape_idx=box.shape_idx,
                bounds=bounds,
                exit_time=event_time + duration,
                geometry=world_geometry,
                polygon_overflow=overflow,
                layer_count=box.layer_count,
            )
            active.append(item)
            residents_by_bay[bay_id].append(item)
            resident_area[bay_id] += bounds.area
            bay_loads[bay_id] += float(blocks[block_id]["workload"])
            placements.append(
                Placement(
                    block_id=block_id,
                    bay_id=bay_id,
                    x=x,
                    y=y,
                    shape_idx=box.shape_idx,
                    entry_time=event_time,
                    exit_time=item.exit_time,
                )
            )
            remaining.remove(block_id)
            entered += 1
            overflow_count += int(overflow)

        if entered:
            entry_epochs += 1
        peak_residents = max(peak_residents, len(active))
        max_utilization = max(
            max_utilization,
            sum(item.bounds.area for item in active) / total_bay_area,
        )
        if not remaining and not active:
            break
        if remaining and not active and eligible and not entered:
            raise DenseBitsetError(
                "eligible block cannot fit an empty exact-AABB state"
            )

        next_times = [
            item.exit_time for item in active if item.exit_time > event_time
        ]
        next_times.extend(
            int(blocks[block_id]["release_time"])
            for block_id in remaining
            if int(blocks[block_id]["release_time"]) > event_time
        )
        if not next_times:
            raise DenseBitsetError("bitset event frontier failed to advance")
        current_time = min(next_times)

    return DenseBitsetResult(
        placements=tuple(placements),
        entry_epochs=entry_epochs,
        peak_residents=peak_residents,
        max_aabb_utilization=max_utilization,
        polygon_overflow_placements=overflow_count,
        failed_placement_attempts=failed_placement_attempts,
        priority_bypass_entries=priority_bypass_entries,
        reservation_stops=reservation_stops,
        protected_next_exit_opportunities=(
            protected_next_exit_opportunities
        ),
        protected_bypass_rejections=protected_bypass_rejections,
    )


def _shape_boxes(
    block_data: dict,
    *,
    include_geometry: bool,
) -> tuple[_ShapeBox, ...]:
    boxes: list[_ShapeBox] = []
    for shape_idx, shape in enumerate(block_data.get("shape", [])):
        raw = shape_geometry(shape).bounds
        box = _ShapeBox(
            shape_idx=shape_idx,
            min_x=float(raw.min_x),
            min_y=float(raw.min_y),
            max_x=float(raw.max_x),
            max_y=float(raw.max_y),
            geometry=_shape_union(shape) if include_geometry else None,
            layer_count=max(
                1,
                sum(1 for layer in shape.get("layers", ()) if len(layer) >= 3),
            ),
        )
        if box.width > 0.0 and box.height > 0.0:
            boxes.append(box)
    if not boxes:
        raise DenseBitsetError("block has no positive-area orientation")
    boxes.sort(
        key=lambda box: (
            box.area,
            max(box.width, box.height),
            box.shape_idx,
        )
    )
    return tuple(boxes)


def _shape_union(shape: dict) -> BaseGeometry:
    raw_layers = shape.get("layers", [])
    layers = [layer for layer in raw_layers if len(layer) >= 3]
    if not layers:
        return Polygon(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    reference_x, reference_y = layers[0][0]
    polygons: list[BaseGeometry] = []
    for layer in layers:
        polygon = Polygon(
            (
                float(vertex[0] - reference_x),
                float(vertex[1] - reference_y),
            )
            for vertex in layer
        )
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > _EPSILON:
            polygons.append(polygon)
    if not polygons:
        raise DenseBitsetError("orientation has no valid positive-area layer")
    return unary_union(polygons)


def _choose_placement(
    prob_info: dict,
    block_id: int,
    boxes: tuple[_ShapeBox, ...],
    bay_sizes: tuple[tuple[float, float], ...],
    residents_by_bay: list[list[_Packed]],
    resident_area: list[float],
    bay_loads: list[float],
    *,
    placement_policy: str,
    objective_aware_bays: bool,
    polygon_overflow_probes: int,
    polygon_probe_policy: str,
    polygon_orientation_limit: int,
    polygon_vertex_contacts: bool,
    polygon_candidate_mode: str,
    future_fit_block_ids: tuple[int, ...] = (),
    all_shape_boxes: tuple[tuple[_ShapeBox, ...], ...] = (),
    active: list[_Packed] | None = None,
    current_time: int = 0,
    candidate_exit: int = 0,
    target_bay_id: int | None = None,
) -> tuple[
    int,
    int,
    int,
    _ShapeBox,
    _Bounds,
    BaseGeometry,
    bool,
] | None:
    passes = (False,) if polygon_overflow_probes == 0 else (False, True)
    overall_best: tuple[
        tuple,
        tuple[int, int, int, _ShapeBox, _Bounds, BaseGeometry, bool],
    ] | None = None
    for overflow_only in passes:
        best: tuple[
            tuple,
            tuple[int, int, int, _ShapeBox, _Bounds, BaseGeometry, bool],
        ] | None = None
        pass_boxes = (
            boxes[:polygon_orientation_limit]
            if overflow_only
            else boxes
        )
        for box in pass_boxes:
            for bay_id, (width, height) in enumerate(bay_sizes):
                anchor = _first_free_anchor(
                    box,
                    width,
                    height,
                    residents_by_bay[bay_id],
                    polygon_overflow_probes=polygon_overflow_probes,
                    polygon_probe_policy=polygon_probe_policy,
                    polygon_vertex_contacts=polygon_vertex_contacts,
                    overflow_only=overflow_only,
                )
                if anchor is None:
                    continue
                x, y, candidate_geometry, overflow = anchor
                bounds = _Bounds(
                    left=x + box.min_x,
                    bottom=y + box.min_y,
                    right=x + box.max_x,
                    top=y + box.max_y,
                )
                area = width * height
                projected_fill = (resident_area[bay_id] + box.area) / area
                normalized_top = bounds.top / height
                normalized_right = bounds.right / width
                preference_key = _bay_objective_key(
                    prob_info,
                    block_id,
                    bay_id,
                    bay_loads,
                )
                if placement_policy == "target_bay":
                    spatial_key = (
                        bay_id != target_bay_id,
                        *preference_key,
                        projected_fill,
                        normalized_top,
                        normalized_right,
                    )
                elif placement_policy == "future_fit":
                    hypothetical = _Packed(
                        block_id=block_id,
                        bay_id=bay_id,
                        x=x,
                        y=y,
                        shape_idx=box.shape_idx,
                        bounds=bounds,
                        exit_time=candidate_exit,
                        geometry=candidate_geometry,
                        polygon_overflow=overflow,
                        layer_count=box.layer_count,
                    )
                    future_key = _future_fit_loss(
                        prob_info,
                        future_fit_block_ids,
                        all_shape_boxes,
                        bay_sizes,
                        active or [],
                        hypothetical,
                        current_time=current_time,
                    )
                    spatial_key = (
                        *future_key,
                        *preference_key,
                        projected_fill,
                        normalized_top,
                        normalized_right,
                    )
                elif placement_policy == "balanced":
                    spatial_key = (
                        projected_fill,
                        normalized_top,
                        normalized_right,
                    )
                elif placement_policy == "preference":
                    spatial_key = (
                        *preference_key,
                        projected_fill,
                        normalized_top,
                        normalized_right,
                    )
                else:
                    spatial_key = (
                        bounds.top,
                        bounds.right,
                        projected_fill,
                    )
                key = (
                    *spatial_key,
                    *(preference_key if objective_aware_bays else ()),
                    box.area,
                    bay_id,
                    box.shape_idx,
                    y,
                    x,
                )
                if candidate_geometry is not None:
                    world_geometry = candidate_geometry
                elif box.geometry is not None:
                    world_geometry = translate(box.geometry, xoff=x, yoff=y)
                else:
                    world_geometry = None
                value = (
                    bay_id,
                    x,
                    y,
                    box,
                    bounds,
                    world_geometry,
                    overflow,
                )
                candidate = (key, value)
                if best is None or candidate[0] < best[0]:
                    best = candidate
        if best is None:
            continue
        if polygon_candidate_mode == "fallback":
            return best[1]
        if overall_best is None or best[0] < overall_best[0]:
            overall_best = best
    return None if overall_best is None else overall_best[1]


def _future_fit_targets(
    blocks: list[dict],
    remaining: set[int],
    *,
    block_id: int,
    blocked_priority_ids: list[int],
    current_time: int,
    candidate_exit: int,
    limit: int,
) -> tuple[int, ...]:
    if limit <= 0 or candidate_exit <= current_time:
        return ()
    blocked = [
        target_id
        for target_id in blocked_priority_ids
        if target_id in remaining and target_id != block_id
    ]
    blocked_set = set(blocked)
    future = [
        target_id
        for target_id in remaining
        if target_id != block_id
        and target_id not in blocked_set
        and current_time < int(blocks[target_id]["release_time"]) < candidate_exit
    ]
    future.sort(
        key=lambda target_id: (
            float(blocks[target_id]["due_date"]),
            float(blocks[target_id]["release_time"]),
            -float(blocks[target_id]["processing_time"]),
            target_id,
        )
    )
    return tuple((*blocked, *future)[:limit])


def _future_fit_loss(
    prob_info: dict,
    target_ids: tuple[int, ...],
    all_shape_boxes: tuple[tuple[_ShapeBox, ...], ...],
    bay_sizes: tuple[tuple[float, float], ...],
    active: list[_Packed],
    candidate: _Packed,
    *,
    current_time: int,
) -> tuple[int, int]:
    if not target_ids:
        return (0, 0)
    blocks = prob_info["blocks"]
    lost_count = 0
    urgency_loss = 0
    for target_id in target_ids:
        release = max(current_time, int(blocks[target_id]["release_time"]))
        if release >= candidate.exit_time:
            continue
        event_times = {release}
        event_times.update(
            item.exit_time
            for item in active
            if release < item.exit_time < candidate.exit_time
        )
        for event_time in sorted(event_times):
            projected = [
                item for item in active if item.exit_time > event_time
            ]
            if not _has_exact_aabb_fit(
                all_shape_boxes[target_id],
                bay_sizes,
                projected,
            ):
                continue
            after = list(projected)
            if candidate.exit_time > event_time:
                after.append(candidate)
            if not _has_exact_aabb_fit(
                all_shape_boxes[target_id],
                bay_sizes,
                after,
            ):
                lost_count += 1
                duration = max(
                    int(blocks[target_id]["processing_time"]),
                    1,
                )
                due = int(blocks[target_id]["due_date"])
                urgency_loss += max(1, event_time + duration - due + 1)
            break
    return lost_count, urgency_loss


def _has_exact_aabb_fit(
    boxes: tuple[_ShapeBox, ...],
    bay_sizes: tuple[tuple[float, float], ...],
    residents: list[_Packed],
) -> bool:
    residents_by_bay: list[list[_Packed]] = [
        [] for _ in bay_sizes
    ]
    for resident in residents:
        residents_by_bay[resident.bay_id].append(resident)
    for box in boxes:
        for bay_id, (width, height) in enumerate(bay_sizes):
            if _first_free_anchor(
                box,
                width,
                height,
                residents_by_bay[bay_id],
                polygon_overflow_probes=0,
                polygon_probe_policy="min_overlap",
                polygon_vertex_contacts=False,
            ) is not None:
                return True
    return False


def _first_free_anchor(
    box: _ShapeBox,
    bay_width: float,
    bay_height: float,
    residents: list[_Packed],
    *,
    polygon_overflow_probes: int,
    polygon_probe_policy: str,
    polygon_vertex_contacts: bool,
    overflow_only: bool = False,
) -> tuple[int, int, BaseGeometry | None, bool] | None:
    domain = _anchor_domain(box, bay_width, bay_height)
    if domain is None:
        return None
    if overflow_only:
        if polygon_overflow_probes <= 0 or not residents:
            return None
        return _polygon_overflow_anchor(
            box,
            residents,
            domain,
            probe_limit=polygon_overflow_probes,
            probe_policy=polygon_probe_policy,
            vertex_contacts=polygon_vertex_contacts,
        )
    x_lower, x_upper, y_lower, y_upper = domain
    row_count = y_upper - y_lower + 1
    column_count = x_upper - x_lower + 1
    full_mask = (1 << column_count) - 1
    forbidden = [0] * row_count

    for resident in residents:
        x_first = max(
            x_lower,
            math.floor(resident.bounds.left - box.max_x + _EPSILON) + 1,
        )
        x_last = min(
            x_upper,
            math.ceil(resident.bounds.right - box.min_x - _EPSILON) - 1,
        )
        y_first = max(
            y_lower,
            math.floor(resident.bounds.bottom - box.max_y + _EPSILON) + 1,
        )
        y_last = min(
            y_upper,
            math.ceil(resident.bounds.top - box.min_y - _EPSILON) - 1,
        )
        if x_first > x_last or y_first > y_last:
            continue
        width = x_last - x_first + 1
        mask = ((1 << width) - 1) << (x_first - x_lower)
        for y_value in range(y_first, y_last + 1):
            forbidden[y_value - y_lower] |= mask

    for row_index, row_mask in enumerate(forbidden):
        available = full_mask & ~row_mask
        if not available:
            continue
        first_bit = available & -available
        x_value = x_lower + first_bit.bit_length() - 1
        return x_value, y_lower + row_index, None, False
    return None


def _polygon_overflow_anchor(
    box: _ShapeBox,
    residents: list[_Packed],
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
    probe_policy: str,
    vertex_contacts: bool,
) -> tuple[int, int, BaseGeometry, bool] | None:
    """Probe ranked contact anchors with exact union polygons."""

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
            for value in _nearby_integers(target)
            if x_lower <= value <= x_upper
        }
        y_contacts = {
            value
            for target in (
                resident.bounds.bottom - box.max_y,
                resident.bounds.top - box.min_y,
            )
            for value in _nearby_integers(target)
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
        moving_vertices = _contact_vertices(box.geometry, limit=8)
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
        contact_residents: list[_Packed] = []
        seen_blocks: set[int] = set()
        for resident in frontier_candidates:
            if resident.block_id in seen_blocks:
                continue
            seen_blocks.add(resident.block_id)
            contact_residents.append(resident)
        for resident in contact_residents:
            for resident_x, resident_y in _contact_vertices(
                resident.geometry,
                limit=8,
            ):
                for moving_x, moving_y in moving_vertices:
                    x_values = _nearby_integers(resident_x - moving_x)
                    y_values = _nearby_integers(resident_y - moving_y)
                    candidates.update(
                        (x_value, y_value)
                        for x_value in x_values
                        for y_value in y_values
                        if x_lower <= x_value <= x_upper
                        and y_lower <= y_value <= y_upper
                    )

    quota = max(8, 4 * probe_limit)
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
        selected_candidates.update(sorted(candidates, key=key)[:quota])

    ranked: list[tuple[tuple, int, int, tuple[_Packed, ...]]] = []
    for x_value, y_value in selected_candidates:
        bottom = y_value + box.min_y
        top = y_value + box.max_y
        left = x_value + box.min_x
        right = x_value + box.max_x
        overlaps: list[_Packed] = []
        total_overlap = 0.0
        maximum_overlap = 0.0
        for resident in residents:
            overlap_width = max(
                0.0,
                min(right, resident.bounds.right)
                - max(left, resident.bounds.left),
            )
            overlap_height = max(
                0.0,
                min(top, resident.bounds.top)
                - max(bottom, resident.bounds.bottom),
            )
            overlap_area = overlap_width * overlap_height
            if overlap_area <= _EPSILON:
                continue
            overlaps.append(resident)
            total_overlap += overlap_area
            maximum_overlap = max(maximum_overlap, overlap_area)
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
        ranked.append(
            (
                rank_key,
                x_value,
                y_value,
                tuple(overlaps),
            )
        )

    ranked.sort(key=lambda item: item[0])
    for _, x_value, y_value, overlaps in ranked[:probe_limit]:
        candidate_geometry = translate(
            box.geometry,
            xoff=x_value,
            yoff=y_value,
        )
        try:
            collision = any(
                candidate_geometry.intersection(resident.geometry).area
                > _EPSILON
                for resident in overlaps
            )
        except Exception:
            collision = True
        if not collision:
            return x_value, y_value, candidate_geometry, True
    return None


def _nearby_integers(value: float) -> tuple[int, ...]:
    return tuple(dict.fromkeys((math.floor(value), math.ceil(value))))


def _contact_vertices(
    geometry: BaseGeometry,
    *,
    limit: int,
) -> tuple[tuple[float, float], ...]:
    """Return a deterministic bounded sample of polygon boundary vertices."""

    points: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()

    def add_polygon(polygon: BaseGeometry) -> None:
        rings = [polygon.exterior, *polygon.interiors]
        for ring in rings:
            for raw_x, raw_y in tuple(ring.coords)[:-1]:
                point = (float(raw_x), float(raw_y))
                if point in seen or not all(math.isfinite(value) for value in point):
                    continue
                seen.add(point)
                points.append(point)

    if geometry.geom_type == "Polygon":
        add_polygon(geometry)
    else:
        for part in getattr(geometry, "geoms", ()):
            if part.geom_type == "Polygon":
                add_polygon(part)

    if len(points) <= limit:
        return tuple(points)

    selected: list[tuple[float, float]] = []
    selected_set: set[tuple[float, float]] = set()
    directions = (
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
    )
    for dx, dy in directions:
        point = min(
            points,
            key=lambda value: (dx * value[0] + dy * value[1], value),
        )
        if point not in selected_set:
            selected_set.add(point)
            selected.append(point)
    if len(selected) < limit:
        remaining = [point for point in points if point not in selected_set]
        slots = limit - len(selected)
        for index in range(slots):
            point = remaining[(index * len(remaining)) // slots]
            if point not in selected_set:
                selected_set.add(point)
                selected.append(point)
    return tuple(selected[:limit])


def _anchor_domain(
    box: _ShapeBox,
    bay_width: float,
    bay_height: float,
) -> tuple[int, int, int, int] | None:
    x_lower = math.ceil(-box.min_x - _EPSILON)
    x_upper = math.floor(bay_width - box.max_x + _EPSILON)
    y_lower = math.ceil(-box.min_y - _EPSILON)
    y_upper = math.floor(bay_height - box.max_y + _EPSILON)
    if x_lower > x_upper or y_lower > y_upper:
        return None
    return x_lower, x_upper, y_lower, y_upper


def _order_key(
    blocks: list[dict],
    shape_boxes: tuple[tuple[_ShapeBox, ...], ...],
    block_id: int,
    order_policy: str,
    reference_time: int,
    *,
    atc_decay: float,
    atc_processing_exponent: float,
    atc_area_exponent: float,
) -> tuple:
    block = blocks[block_id]
    release = int(block["release_time"])
    processing = max(int(block["processing_time"]), 1)
    due = int(block["due_date"])
    slack = due - release - processing
    area = min(box.area for box in shape_boxes[block_id])
    if order_policy == "slack":
        return slack, due, -area, release, block_id
    if order_policy == "mdd":
        return (
            max(due, reference_time + processing),
            processing,
            due,
            -area,
            block_id,
        )
    if order_policy == "spt":
        return processing, due, slack, area, release, block_id
    if order_policy in {
        "atc",
        "atc_k1",
        "atc_k3",
        "atc_k4",
        "atc_k5",
        "atc_k6",
        "atc_density",
        "atc_area",
    }:
        mean_processing = sum(
            max(int(candidate["processing_time"]), 1)
            for candidate in blocks
        ) / len(blocks)
        decay = {
            "atc_k1": 1.0,
            "atc_k3": 3.0,
            "atc_k4": 4.0,
            "atc_k5": 5.0,
            "atc_k6": 6.0,
        }.get(order_policy, atc_decay)
        processing_exponent = atc_processing_exponent
        area_exponent = atc_area_exponent
        if order_policy == "atc_density":
            area_exponent = -0.5
        elif order_policy == "atc_area":
            area_exponent = -1.0
        urgency = math.exp(
            -max(due - processing - reference_time, 0)
            / (decay * mean_processing)
        )
        urgency *= area ** area_exponent
        urgency /= processing ** processing_exponent
        return -urgency, due, processing, -area, block_id
    return due, slack, -area, release, block_id


def _bay_objective_key(
    prob_info: dict,
    block_id: int,
    bay_id: int,
    bay_loads: list[float],
) -> tuple[float, float]:
    block = prob_info["blocks"][block_id]
    preferences = block["bay_preferences"]
    preference_loss = float(max(preferences) - preferences[bay_id])
    bay = prob_info["bays"][bay_id]
    area = float(bay["width"]) * float(bay["height"])
    normalized_load = (
        bay_loads[bay_id] + float(block["workload"])
    ) / area
    return preference_loss, normalized_load


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise DenseBitsetTimeout("dense bitset deadline reached")
