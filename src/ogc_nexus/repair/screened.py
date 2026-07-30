"""Objective and geometry pre-screens for officially gated target repair."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

from ogc_nexus.domain.codec import solution_to_placements
from ogc_nexus.geometry.triangle_collision import (
    TriangleUnionMeta,
    classify_area_threshold,
    make_triangle_union_meta,
)
from ogc_nexus.repair.target import (
    check_entry as official_check_entry,
    repair_target_misplacements as run_target_repair,
)
from ogc_nexus.validation.official import (
    ValidationOutcome,
    validate_solution as official_validate_solution,
)
from utils import Bay, Block, _poly_from_verts


def objective_components_from_placements(
    prob_info: dict,
    placements: Mapping[int, object],
) -> dict[str, float]:
    """Reproduce all official objective fields without checking feasibility."""

    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    n_bays = len(bays)
    if set(placements) != set(range(len(blocks))):
        raise ValueError("objective screen requires every block exactly once")

    obj1 = 0.0
    bay_loads = [0.0] * n_bays
    obj3 = 0.0
    for block_id in sorted(placements):
        placement = placements[block_id]
        block = blocks[block_id]
        obj1 += max(0.0, placement.exit_time - block["due_date"])
        bay_loads[placement.bay_id] += block["workload"]
        obj3 += (
            max(block["bay_preferences"])
            - block["bay_preferences"][placement.bay_id]
        )

    bay_areas = [bay["width"] * bay["height"] for bay in bays]
    average_area = sum(bay_areas) / n_bays
    normalizers = [average_area / area for area in bay_areas]
    if n_bays >= 2:
        obj2 = math.floor(
            max(
                abs(
                    normalizers[left] * bay_loads[left]
                    - normalizers[right] * bay_loads[right]
                )
                for left in range(n_bays)
                for right in range(n_bays)
                if left != right
            )
        )
    else:
        obj2 = 0.0
    weights = prob_info.get("weights", {})
    objective = float(
        weights.get("w1", 1.0) * obj1
        + weights.get("w2", 1.0) * obj2
        + weights.get("w3", 1.0) * obj3
    )
    return {
        "obj1": float(obj1),
        "obj2": float(obj2),
        "obj3": float(obj3),
        "objective": objective,
    }


def objective_components_without_feasibility(
    prob_info: dict,
    solution: dict,
) -> dict[str, float]:
    """Decode a solution and reproduce every official objective component."""

    return objective_components_from_placements(
        prob_info,
        solution_to_placements(solution),
    )


def objective_without_feasibility(prob_info: dict, solution: dict) -> float:
    """Reproduce the official objective formula without asserting feasibility."""

    return objective_components_without_feasibility(prob_info, solution)[
        "objective"
    ]


@dataclass(frozen=True, slots=True)
class _LayerMeta:
    skip: bool
    triangle: TriangleUnionMeta | None


class RepairEntryScreen:
    """Cache shape metadata and screen boolean entry checks conservatively."""

    def __init__(
        self,
        exact_check_entry: Callable,
        *,
        audit: bool = False,
    ) -> None:
        self._exact = exact_check_entry
        self._audit = bool(audit)
        self._local_cache: dict[
            tuple[int, int], tuple[_LayerMeta, ...]
        ] = {}
        self._world_cache: dict[
            tuple[int, int, int, int], tuple[_LayerMeta, ...]
        ] = {}
        self.reset_telemetry(clear_geometry=False)

    def reset_telemetry(self, *, clear_geometry: bool = True) -> None:
        if clear_geometry:
            self._local_cache.clear()
            self._world_cache.clear()
        self.calls = 0
        self.layer_pairs = 0
        self.aabb_residents_skipped = 0
        self.definite_clear = 0
        self.definite_collision = 0
        self.exact_fallbacks = 0
        self.boundary_fallbacks = 0
        self.audit_checks = 0
        self.audit_mismatches = 0

    @staticmethod
    def _strict_aabb_overlap(
        left: tuple[float, float, float, float],
        right: tuple[float, float, float, float],
    ) -> bool:
        return (
            left[0] < right[2]
            and right[0] < left[2]
            and left[1] < right[3]
            and right[1] < left[3]
        )

    @staticmethod
    def _make_layers(block: Block) -> tuple[_LayerMeta, ...]:
        rows = []
        for vertices in block.layers_at_pos():
            polygon = _poly_from_verts(vertices)
            if polygon is None:
                rows.append(_LayerMeta(skip=True, triangle=None))
                continue
            try:
                triangle = make_triangle_union_meta(polygon)
            except Exception:
                triangle = None
            rows.append(_LayerMeta(skip=False, triangle=triangle))
        return tuple(rows)

    def _local_layers(self, block: Block) -> tuple[_LayerMeta, ...]:
        key = (id(block.block_data), int(block.orient_idx))
        cached = self._local_cache.get(key)
        if cached is None:
            origin = Block(
                block_id=block.block_id,
                block_data=block.block_data,
                x=0,
                y=0,
                orient_idx=block.orient_idx,
            )
            cached = self._make_layers(origin)
            self._local_cache[key] = cached
        return cached

    def _world_layers(self, block: Block) -> tuple[_LayerMeta, ...]:
        key = (
            id(block.block_data),
            int(block.orient_idx),
            int(block.x),
            int(block.y),
        )
        cached = self._world_cache.get(key)
        if cached is None:
            cached = self._make_layers(block)
            self._world_cache[key] = cached
        return cached

    def _classify(
        self,
        bay: Bay,
        residents: list[Block],
        new_block: Block,
    ) -> int:
        """Return -1 clear, 1 obstructed, or 0 exact predicate required."""

        if not bay.contains_block(new_block):
            self.boundary_fallbacks += 1
            return 0

        new_bbox = new_block.bounding_rect()
        new_layers = self._local_layers(new_block)
        for resident in residents:
            if not self._strict_aabb_overlap(
                new_bbox,
                resident.bounding_rect(),
            ):
                self.aabb_residents_skipped += 1
                continue

            resident_layers = self._world_layers(resident)
            for layer_index, moving in enumerate(new_layers):
                if moving.skip:
                    continue
                for existing_index in range(
                    layer_index,
                    len(resident_layers),
                ):
                    fixed = resident_layers[existing_index]
                    if fixed.skip:
                        continue
                    self.layer_pairs += 1
                    if moving.triangle is None or fixed.triangle is None:
                        return 0
                    try:
                        code = classify_area_threshold(
                            moving.triangle,
                            float(new_block.x),
                            float(new_block.y),
                            fixed.triangle,
                            epsilon=0.0,
                        )
                    except Exception:
                        return 0
                    if code > 0:
                        return 1
                    if code == 0:
                        return 0
        return -1

    def check_entry(
        self,
        bay: Bay,
        residents: list[Block],
        new_block: Block,
        fast: bool = False,
    ) -> list:
        """Drop-in truthiness-compatible ``check_entry`` for repair only."""

        self.calls += 1
        code = self._classify(bay, residents, new_block)
        if self._audit:
            exact = self._exact(bay, residents, new_block, fast=fast)
            self.audit_checks += 1
            if bool(exact) != (code > 0 if code else bool(exact)):
                self.audit_mismatches += 1
            return exact
        if code > 0:
            self.definite_collision += 1
            return [True]
        if code < 0:
            self.definite_clear += 1
            return []
        self.exact_fallbacks += 1
        return self._exact(bay, residents, new_block, fast=fast)

    def telemetry(self) -> dict[str, int | bool]:
        return {
            "audit": self._audit,
            "calls": self.calls,
            "layer_pairs": self.layer_pairs,
            "aabb_residents_skipped": self.aabb_residents_skipped,
            "definite_clear": self.definite_clear,
            "definite_collision": self.definite_collision,
            "exact_fallbacks": self.exact_fallbacks,
            "boundary_fallbacks": self.boundary_fallbacks,
            "audit_checks": self.audit_checks,
            "audit_mismatches": self.audit_mismatches,
            "local_geometry_entries": len(self._local_cache),
            "world_geometry_entries": len(self._world_cache),
        }

_LAST_REPORT: dict[str, object] = {}


def reset_screen_report() -> None:
    _LAST_REPORT.clear()


def last_screen_report() -> dict[str, object]:
    return dict(_LAST_REPORT)


def repair_target_misplacements(*args, **kwargs):
    """Run target repair with objective and entry screens explicitly injected."""

    reset_screen_report()
    best: list[float | None] = [None]
    calibrated = [False]
    disabled = [False]
    official_calls = [0]
    screened = [0]
    entry_screen = RepairEntryScreen(official_check_entry)

    def validate(prob_info: dict, solution: dict) -> ValidationOutcome:
        try:
            predicted = objective_without_feasibility(prob_info, solution)
        except Exception:
            predicted = None

        if (
            calibrated[0]
            and not disabled[0]
            and predicted is not None
            and best[0] is not None
            and predicted >= best[0]
        ):
            screened[0] += 1
            return ValidationOutcome(
                status="OBJECTIVE_SCREENED_NON_IMPROVEMENT",
                feasible=True,
                objective=predicted,
                stage=5,
                result={
                    "feasible": True,
                    "stage": 5,
                    "objective": predicted,
                },
            )

        outcome = official_validate_solution(prob_info, solution)
        official_calls[0] += 1
        if outcome.feasible and outcome.objective is not None:
            value = float(outcome.objective)
            if not calibrated[0]:
                calibrated[0] = True
                if predicted is None or predicted != value:
                    disabled[0] = True
            if best[0] is None or value < best[0]:
                best[0] = value
        return outcome

    kwargs["validate_fn"] = validate
    kwargs["check_entry_fn"] = entry_screen.check_entry
    try:
        return run_target_repair(*args, **kwargs)
    finally:
        _LAST_REPORT.update(
            calibrated=calibrated[0],
            disabled=disabled[0],
            official_calls=official_calls[0],
            screened_non_improvements=screened[0],
            entry_screen=entry_screen.telemetry(),
        )


__all__ = [
    "RepairEntryScreen",
    "last_screen_report",
    "objective_components_from_placements",
    "objective_components_without_feasibility",
    "objective_without_feasibility",
    "repair_target_misplacements",
    "reset_screen_report",
]
