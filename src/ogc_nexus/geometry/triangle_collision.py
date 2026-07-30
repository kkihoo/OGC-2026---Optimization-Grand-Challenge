"""Conservative compiled collision screens with exact-area fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import box as shapely_box

from ogc_nexus.native import nexus_collision_kernel as _compiled
from ogc_nexus.native import nexus_triangle_area_kernel as _area_kernel


EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class ComponentMeta:
    bounds: tuple[float, float, float, float]
    interior: tuple[float, float]
    edges: np.ndarray
    exact_rectangle: bool


@dataclass(frozen=True, slots=True)
class UnionMeta:
    geometry: object
    components: tuple[ComponentMeta, ...]


def _parts(geometry) -> tuple:
    if geometry.geom_type == "Polygon":
        return (geometry,)
    return tuple(
        part
        for part in getattr(geometry, "geoms", ())
        if part.geom_type == "Polygon" and not part.is_empty
    )


def _make_topology_meta(geometry) -> UnionMeta:
    components = []
    for polygon in _parts(geometry):
        coords = tuple(polygon.exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        edges = []
        for index, (ax, ay) in enumerate(coords):
            bx, by = coords[(index + 1) % len(coords)]
            edges.append((ax, ay, bx - ax, by - ay))
        point = polygon.representative_point()
        bounds = tuple(float(value) for value in polygon.bounds)
        exact_rectangle = (
            not polygon.interiors
            and polygon.equals(shapely_box(*bounds))
        )
        components.append(
            ComponentMeta(
                bounds=bounds,
                interior=(float(point.x), float(point.y)),
                edges=np.ascontiguousarray(
                    np.asarray(edges, dtype=np.float64)
                ),
                exact_rectangle=exact_rectangle,
            )
        )
    if not components:
        raise ValueError("polygonal geometry has no positive component")
    return UnionMeta(geometry=geometry, components=tuple(components))


def _classify_topology_area(
    moving: UnionMeta,
    x_offset: float,
    y_offset: float,
    fixed: UnionMeta,
    *,
    epsilon: float = EPSILON,
) -> int:
    """Return -1 definite <=EPS, 1 definite >EPS, or 0 ambiguous."""

    unresolved_upper_bound = 0.0
    for left in moving.components:
        left_min_x = left.bounds[0] + x_offset
        left_min_y = left.bounds[1] + y_offset
        left_max_x = left.bounds[2] + x_offset
        left_max_y = left.bounds[3] + y_offset
        for right in fixed.components:
            overlap_width = (
                min(left_max_x, right.bounds[2])
                - max(left_min_x, right.bounds[0])
            )
            if overlap_width <= 0.0:
                continue
            overlap_height = (
                min(left_max_y, right.bounds[3])
                - max(left_min_y, right.bounds[1])
            )
            if overlap_height <= 0.0:
                continue
            aabb_upper_bound = overlap_width * overlap_height
            if (
                left.exact_rectangle
                and right.exact_rectangle
                and aabb_upper_bound > epsilon
            ):
                return 1
            if aabb_upper_bound <= epsilon:
                unresolved_upper_bound += aabb_upper_bound
                continue
            code = _compiled.poly_overlap_offset_core(
                left.edges,
                right.edges,
                left.interior[0],
                left.interior[1],
                right.interior[0],
                right.interior[1],
                x_offset,
                y_offset,
            )
            if code != 0:
                return 0
    if unresolved_upper_bound <= epsilon:
        return -1
    return 0


FAST_POSITIVE_THRESHOLD = 1e-7


@dataclass(frozen=True, slots=True)
class TriangleUnionMeta:
    geometry: object
    topology: UnionMeta
    triangles: np.ndarray | None


def _triangles(geometry) -> np.ndarray | None:
    rows = []
    total_area = 0.0
    try:
        for polygon in _parts(geometry):
            collection = constrained_delaunay_triangles(polygon)
            for triangle in getattr(collection, "geoms", ()):
                if triangle.is_empty or triangle.area <= 0.0:
                    continue
                coords = tuple(triangle.exterior.coords)[:-1]
                if len(coords) != 3:
                    return None
                bounds = triangle.bounds
                rows.append(
                    (
                        float(coords[0][0]),
                        float(coords[0][1]),
                        float(coords[1][0]),
                        float(coords[1][1]),
                        float(coords[2][0]),
                        float(coords[2][1]),
                        float(bounds[0]),
                        float(bounds[1]),
                        float(bounds[2]),
                        float(bounds[3]),
                    )
                )
                total_area += float(triangle.area)
    except Exception:
        return None
    tolerance = max(1e-8, 1e-10 * max(1.0, float(geometry.area)))
    if not rows or abs(total_area - float(geometry.area)) > tolerance:
        return None
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float64))


def make_triangle_union_meta(geometry) -> TriangleUnionMeta:
    return TriangleUnionMeta(
        geometry=geometry,
        topology=_make_topology_meta(geometry),
        triangles=_triangles(geometry),
    )


def classify_area_threshold(
    moving: TriangleUnionMeta,
    x_offset: float,
    y_offset: float,
    fixed: TriangleUnionMeta,
    *,
    epsilon: float = 1e-9,
) -> int:
    topology = _classify_topology_area(
        moving.topology,
        x_offset,
        y_offset,
        fixed.topology,
        epsilon=epsilon,
    )
    if topology != 0:
        return topology
    if moving.triangles is None or fixed.triangles is None:
        return 0
    threshold = max(FAST_POSITIVE_THRESHOLD, 128.0 * epsilon)
    area = _area_kernel.intersection_area_until(
        moving.triangles,
        fixed.triangles,
        x_offset,
        y_offset,
        0.0,
        0.0,
        threshold,
    )
    return 1 if area > threshold else 0


__all__ = [
    "FAST_POSITIVE_THRESHOLD",
    "TriangleUnionMeta",
    "classify_area_threshold",
    "make_triangle_union_meta",
]
