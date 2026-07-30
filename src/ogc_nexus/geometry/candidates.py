"""Deterministic integer placement candidates for parallel construction.

The generator is geometry-only: it proposes a bounded set of bay-boundary and
resident-contact coordinates for construction and repair.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from ogc_nexus.domain.replay import ReplayAssignment, ReplayState
from ogc_nexus.domain.types import IndividualFit
from utils import Bay, Block


@dataclass(frozen=True, slots=True)
class Bounds:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def __post_init__(self) -> None:
        values = (self.min_x, self.min_y, self.max_x, self.max_y)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("bounds must be finite")
        if self.min_x > self.max_x or self.min_y > self.max_y:
            raise ValueError("bounds are inverted")


@dataclass(frozen=True, slots=True)
class ShapeGeometry:
    """All coordinates are relative to the official reference vertex."""

    bounds: Bounds
    vertices: tuple[tuple[float, float], ...]


def shape_geometry(shape: dict) -> ShapeGeometry:
    """Resolve all non-empty layers relative to layer-0's first vertex."""

    raw_layers = shape.get("layers", [])
    layers = [layer for layer in raw_layers if layer]
    if not layers:
        return ShapeGeometry(
            bounds=Bounds(0.0, 0.0, 1.0, 1.0),
            vertices=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        )

    ref_x, ref_y = layers[0][0]
    relative: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for layer in layers:
        for vertex in layer:
            if len(vertex) != 2:
                raise ValueError(f"invalid polygon vertex: {vertex!r}")
            point = (float(vertex[0] - ref_x), float(vertex[1] - ref_y))
            if not all(math.isfinite(value) for value in point):
                raise ValueError("shape vertices must be finite")
            if point not in seen:
                seen.add(point)
                relative.append(point)

    xs = [point[0] for point in relative]
    ys = [point[1] for point in relative]
    return ShapeGeometry(
        bounds=Bounds(min(xs), min(ys), max(xs), max(ys)),
        vertices=tuple(relative),
    )


def integer_candidate_coordinates(
    shape: dict,
    bay: Bay,
    resident_blocks: Iterable[Block] = (),
    *,
    limit: int = 256,
) -> tuple[tuple[int, int], ...]:
    """Return deterministic in-boundary coordinates, capped by ``limit``.

    Candidate families, in priority order, are bay anchors, bounding-box edge
    contacts, and integer-rounded vertex-alignment lines. Polygon contact is
    allowed because the official checker rejects only positive-area overlap.
    """

    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive Python int")

    geometry = shape_geometry(shape)
    bounds = geometry.bounds
    x_lower = math.ceil(-bounds.min_x)
    x_upper = math.floor(bay.width - bounds.max_x)
    y_lower = math.ceil(-bounds.min_y)
    y_upper = math.floor(bay.height - bounds.max_y)
    if x_lower > x_upper or y_lower > y_upper:
        return ()

    x_anchors = _axis_anchors(x_lower, x_upper)
    y_anchors = _axis_anchors(y_lower, y_upper)
    ranked: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}

    def add(x: int, y: int, *, family: int, support: int = 0) -> None:
        if type(x) is not int or type(y) is not int:
            raise TypeError("candidate coordinates must be Python ints")
        if not (x_lower <= x <= x_upper and y_lower <= y <= y_upper):
            return
        coordinate = (x, y)
        priority = (family, -support, x + y, y, x)
        previous = ranked.get(coordinate)
        if previous is None or priority < previous:
            ranked[coordinate] = priority

    for x in x_anchors:
        for y in y_anchors:
            add(x, y, family=0)

    # Candidate families have a strict rank order. Once an earlier family
    # fills the requested prefix, later families cannot change that prefix.
    if len(ranked) >= limit:
        return _ranked_prefix(ranked, limit)

    residents = tuple(sorted(resident_blocks, key=lambda block: block.block_id))
    resident_geometries = [_world_geometry(block) for block in residents]
    for resident in resident_geometries:
        x_touch = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_x - bounds.max_x,
                resident.bounds.max_x - bounds.min_x,
            )
            for value in _nearby_ints(raw)
        )
        x_align = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_x - bounds.min_x,
                resident.bounds.max_x - bounds.max_x,
            )
            for value in _nearby_ints(raw)
        )
        y_touch = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_y - bounds.max_y,
                resident.bounds.max_y - bounds.min_y,
            )
            for value in _nearby_ints(raw)
        )
        y_align = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_y - bounds.min_y,
                resident.bounds.max_y - bounds.max_y,
            )
            for value in _nearby_ints(raw)
        )

        for x in x_touch:
            for y in _deduplicate_ints((*y_align, *y_touch, *y_anchors)):
                add(x, y, family=1)
        for y in y_touch:
            for x in _deduplicate_ints((*x_align, *x_touch, *x_anchors)):
                add(x, y, family=1)

    if len(ranked) >= limit:
        return _ranked_prefix(ranked, limit)

    x_lines: Counter[int] = Counter()
    y_lines: Counter[int] = Counter()
    new_x = _representative_axis_values(point[0] for point in geometry.vertices)
    new_y = _representative_axis_values(point[1] for point in geometry.vertices)
    for resident in resident_geometries:
        resident_x = _representative_axis_values(
            point[0] for point in resident.vertices
        )
        resident_y = _representative_axis_values(
            point[1] for point in resident.vertices
        )
        for resident_value in resident_x:
            for new_value in new_x:
                for candidate in _nearby_ints(resident_value - new_value):
                    if x_lower <= candidate <= x_upper:
                        x_lines[candidate] += 1
        for resident_value in resident_y:
            for new_value in new_y:
                for candidate in _nearby_ints(resident_value - new_value):
                    if y_lower <= candidate <= y_upper:
                        y_lines[candidate] += 1

    strongest_x = _strongest_lines(x_lines, maximum=48)
    strongest_y = _strongest_lines(y_lines, maximum=48)
    for x, x_support in strongest_x:
        for y, y_support in strongest_y:
            add(x, y, family=2, support=x_support + y_support)
    for x, support in strongest_x:
        for y in y_anchors:
            add(x, y, family=2, support=support)
    for y, support in strongest_y:
        for x in x_anchors:
            add(x, y, family=2, support=support)

    return _ranked_prefix(ranked, limit)


def generate_candidate_fits(
    prob_info: dict,
    block_id: int,
    state: ReplayState,
    *,
    per_orientation_limit: int = 256,
    interleave_orientations: bool = False,
    least_overlap_first: bool = False,
) -> tuple[IndividualFit, ...]:
    """Generate boundary-valid fits for every bay and orientation list index."""

    return tuple(
        iter_candidate_fits(
            prob_info,
            block_id,
            state,
            per_orientation_limit=per_orientation_limit,
            interleave_orientations=interleave_orientations,
            least_overlap_first=least_overlap_first,
        )
    )


def iter_candidate_fits(
    prob_info: dict,
    block_id: int,
    state: ReplayState,
    *,
    per_orientation_limit: int = 256,
    interleave_orientations: bool = False,
    bay_order: tuple[int, ...] | None = None,
    least_overlap_first: bool = False,
) -> Iterator[IndividualFit]:
    """Yield fits lazily in the same deterministic order as full generation."""

    _validate_block_id(prob_info, block_id)
    if state.lifecycle(block_id) != "UNSEEN":
        raise ValueError(f"block {block_id} has already entered")

    block_data = prob_info["blocks"][block_id]
    n_bays = len(prob_info["bays"])
    if bay_order is None:
        ordered_bays = tuple(range(n_bays))
    else:
        if (
            len(bay_order) != n_bays
            or set(bay_order) != set(range(n_bays))
            or any(type(bay_id) is not int for bay_id in bay_order)
        ):
            raise ValueError("bay_order must be a permutation of bay list indices")
        ordered_bays = bay_order

    for bay_id in ordered_bays:
        bay_data = prob_info["bays"][bay_id]
        bay = Bay.from_dict(bay_data, bay_id)
        residents = _resident_blocks(prob_info, state, bay_id)

        if interleave_orientations:
            coordinates_by_orientation = [
                _ordered_coordinates(
                    shape,
                    integer_candidate_coordinates(
                        shape,
                        bay,
                        residents,
                        limit=per_orientation_limit,
                    ),
                    residents,
                    least_overlap_first=least_overlap_first,
                )
                for shape in block_data["shape"]
            ]
            maximum = max(
                (len(coordinates) for coordinates in coordinates_by_orientation),
                default=0,
            )
            for candidate_rank in range(maximum):
                for shape_idx, coordinates in enumerate(
                    coordinates_by_orientation
                ):
                    if candidate_rank < len(coordinates):
                        x, y = coordinates[candidate_rank]
                        yield IndividualFit(
                            block_id,
                            bay_id,
                            x,
                            y,
                            shape_idx,
                        )
        else:
            for shape_idx, shape in enumerate(block_data["shape"]):
                coordinates = integer_candidate_coordinates(
                    shape,
                    bay,
                    residents,
                    limit=per_orientation_limit,
                )
                coordinates = _ordered_coordinates(
                    shape,
                    coordinates,
                    residents,
                    least_overlap_first=least_overlap_first,
                )
                for x, y in coordinates:
                    yield IndividualFit(block_id, bay_id, x, y, shape_idx)


def _resident_blocks(
    prob_info: dict,
    state: ReplayState,
    bay_id: int,
) -> tuple[Block, ...]:
    blocks: list[Block] = []
    for block_id in state.present_ids(bay_id):
        assignment = state.assignment(block_id)
        if assignment is None or assignment.bay_id != bay_id:
            raise RuntimeError(f"inconsistent resident assignment for block {block_id}")
        blocks.append(_block_from_assignment(prob_info, assignment))
    return tuple(blocks)


def _block_from_assignment(prob_info: dict, assignment: ReplayAssignment) -> Block:
    return Block(
        block_id=assignment.block_id,
        block_data=prob_info["blocks"][assignment.block_id],
        x=assignment.x,
        y=assignment.y,
        orient_idx=assignment.shape_idx,
    )


def _world_geometry(block: Block) -> ShapeGeometry:
    layers = [layer for layer in block.layers_at_pos() if layer]
    if layers:
        vertices = _deduplicate_points(
            (float(vertex[0]), float(vertex[1]))
            for layer in layers
            for vertex in layer
        )
    else:
        min_x, min_y, max_x, max_y = block.bounding_rect()
        vertices = (
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
        )
    min_x, min_y, max_x, max_y = block.bounding_rect()
    return ShapeGeometry(Bounds(min_x, min_y, max_x, max_y), vertices)


def _ordered_coordinates(
    shape: dict,
    coordinates: tuple[tuple[int, int], ...],
    residents: tuple[Block, ...],
    *,
    least_overlap_first: bool,
) -> tuple[tuple[int, int], ...]:
    if not least_overlap_first or not residents or len(coordinates) < 2:
        return coordinates
    bounds = shape_geometry(shape).bounds
    resident_bounds = [resident.bounding_rect() for resident in residents]

    def key(item: tuple[int, tuple[int, int]]) -> tuple[int, float, int]:
        original_index, (x, y) = item
        target = (
            x + bounds.min_x,
            y + bounds.min_y,
            x + bounds.max_x,
            y + bounds.max_y,
        )
        overlap_areas = [
            _bbox_overlap_area(target, resident)
            for resident in resident_bounds
        ]
        positive = [area for area in overlap_areas if area > 0.0]
        return len(positive), sum(positive), original_index

    return tuple(
        coordinate
        for _, coordinate in sorted(enumerate(coordinates), key=key)
    )


def _bbox_overlap_area(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return width * height


def _axis_anchors(lower: int, upper: int) -> tuple[int, ...]:
    return _deduplicate_ints((lower, upper, (lower + upper) // 2))


def _nearby_ints(value: float) -> tuple[int, ...]:
    if not math.isfinite(value):
        return ()
    return _deduplicate_ints((math.floor(value), math.ceil(value)))


def _representative_axis_values(
    values: Iterable[float],
    *,
    maximum: int = 24,
) -> tuple[float, ...]:
    unique = sorted(set(float(value) for value in values))
    if len(unique) <= maximum:
        return tuple(unique)
    indices = {
        round(index * (len(unique) - 1) / (maximum - 1))
        for index in range(maximum)
    }
    return tuple(unique[index] for index in sorted(indices))


def _strongest_lines(
    counter: Counter[int],
    *,
    maximum: int,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:maximum]
    )


def _ranked_prefix(
    ranked: dict[tuple[int, int], tuple[int, int, int, int, int]],
    limit: int,
) -> tuple[tuple[int, int], ...]:
    ordered = sorted(ranked, key=ranked.__getitem__)
    return tuple(ordered[:limit])


def _deduplicate_ints(values: Iterable[int]) -> tuple[int, ...]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        if type(value) is not int:
            raise TypeError(f"expected Python int, got {type(value).__name__}")
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _deduplicate_points(
    values: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    result: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _validate_block_id(prob_info: dict, block_id: int) -> None:
    if type(block_id) is not int:
        raise TypeError("block_id must be a Python int")
    blocks = prob_info.get("blocks")
    if not isinstance(blocks, list) or not 0 <= block_id < len(blocks):
        raise IndexError(f"invalid block_id: {block_id}")
