"""Frozen configuration for the submitted OGC NEXUS V4 solver."""

from __future__ import annotations

from dataclasses import dataclass

from ogc_nexus.search.portfolio import DEFAULT_ARMS, WIDE_SEARCH_ARMS


MODEL_NAME = "OGC NEXUS Solver"
MODEL_VERSION = "V4"
SUBMISSION_SHA256 = (
    "d87f9fe1b4daf6c011d98924750c5c32cbfc1d31af20d7759f555c759170114f"
)
TIER_PROGRESSION = (13, 12, 9)

_WINNER_PRIORITY_LABELS = (
    "off",
    "search",
    "capacity",
    "balance@0.1",
    "balance@0.05",
    "off/mdd",
    "balance@0.5/spt",
    "balance@0.1/slack",
    "capacity/edd",
    "balance@0.5/edd",
    "balance@0.25/edd",
    "balance@0.15/edd",
    "balance@0.5/slack",
    "capacity/spt",
    "balance@0.05/spt",
    "balance@0.75/edd",
    "balance@0.25",
    "balance@0.35",
    "balance@0.75",
    "balance@0.5",
    "balance@0.25/slack",
    "capacity/slack",
    "pure/edd",
    "off/spt",
    "pure",
    "off/slack",
)

_BY_LABEL = {arm.label: arm for arm in WIDE_SEARCH_ARMS}
if len(_BY_LABEL) != len(WIDE_SEARCH_ARMS):
    raise RuntimeError("V4 arm labels must be unique")

_PRIORITY_ARMS = tuple(_BY_LABEL[label] for label in _WINNER_PRIORITY_LABELS)
_PRIORITY_SET = set(_PRIORITY_ARMS)
V4_ARMS = _PRIORITY_ARMS + tuple(
    arm for arm in WIDE_SEARCH_ARMS if arm not in _PRIORITY_SET
)
if len(V4_ARMS) != len(WIDE_SEARCH_ARMS) or set(V4_ARMS) != set(WIDE_SEARCH_ARMS):
    raise RuntimeError("V4 arms must be a full permutation of wide+search")

DEFAULT_ARM_LABELS = frozenset(arm.label for arm in DEFAULT_ARMS)


@dataclass(frozen=True, slots=True)
class V4Config:
    workers: int = 4
    target_seconds: float = 6.0
    assignment_time_floor: float = 1.25
    repair_candidates: int = 64
    downstream_reserve_fraction: float = 0.27
    downstream_reserve_cap_seconds: float = 15.0
    funnel_min_blocks: int = 150
    funnel_min_weighted_obj1_share: float = 0.75
    funnel_min_window_seconds: float = 28.0
    funnel_policy_budget_seconds: float = 600.0
    placement_lane_seconds: float = 120.0


V4_CONFIG = V4Config()


__all__ = [
    "DEFAULT_ARM_LABELS",
    "MODEL_NAME",
    "MODEL_VERSION",
    "SUBMISSION_SHA256",
    "TIER_PROGRESSION",
    "V4_ARMS",
    "V4_CONFIG",
    "V4Config",
]
