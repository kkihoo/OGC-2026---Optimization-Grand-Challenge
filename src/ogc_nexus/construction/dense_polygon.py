"""Production GB5 V2 static policy and single exact construction.

This flat runtime module reproduces the audited GB5 V1 profile mapping and V2
static regression guards.  The policy is selected entirely from immutable
input geometry, timing, weights, and the construction horizon before the
constructor runs.  It never inspects an incumbent, a score, or a completed
candidate to choose the policy.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from ogc_nexus.geometry.candidates import shape_geometry


GB5_V2_POLICY_SOURCE = "GB5_V2_STATIC_GUARDED_EXACT_ON"
POLYGON_PROBE_POLICY = "min_overlap"
POLYGON_VERTEX_CONTACTS = False
POLYGON_CANDIDATE_MODE = "fallback"
PLACEMENT_POLICY = "preference"
OBJECTIVE_AWARE_BAYS = True
ADAPTIVE_MIN_HORIZON_SECONDS = 55.0
FRIENDLY_THIRD_ASPECT = 1.75

SMALL_PROFILE = "SMALL_EDD_P128_O3_FULL"
MEDIUM_FRIENDLY_PROFILE = "MEDIUM_FRIENDLY_EDD_P64_O3_SELECTIVE"
SMALL_PROCESSING_THRESHOLD = 10.0
SMALL_PREFERENCE_WEIGHT_THRESHOLD = 300.0
SMALL_AABB_TIME_LOAD_THRESHOLD = 0.55
MEDIUM_PROCESSING_THRESHOLD = 14.0
MEDIUM_BAY_HEIGHT_THRESHOLD = 20.0


def select_polygon_probe_depth(
    construction_budget_seconds: float,
    n_blocks: int,
) -> int:
    """Map time and instance size to the submitted exact-polygon depth."""

    if type(n_blocks) is not int or n_blocks <= 0:
        return 0
    try:
        budget = float(construction_budget_seconds)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(budget) or budget <= 0.0:
        return 0
    normalized_budget = budget * (250.0 / max(50, n_blocks)) ** 2
    if normalized_budget >= 122.0:
        return 32
    if normalized_budget >= 84.0:
        return 16
    if normalized_budget >= 51.0:
        return 8
    if normalized_budget >= 32.0:
        return 4
    return 0


@dataclass(frozen=True, slots=True)
class GB5Policy:
    """Complete immutable constructor configuration."""

    profile: str
    adaptive_active: bool
    selection_reason: str
    n_blocks: int
    third_orientation_blocks: int
    median_third_aabb_aspect: float | None
    aspect_friendly: bool
    order_policy: str
    placement_policy: str
    objective_aware_bays: bool
    polygon_overflow_probes: int
    polygon_probe_policy: str
    polygon_orientation_limit: int
    polygon_vertex_contacts: bool
    polygon_candidate_mode: str
    third_orientation_max_aspect: float | None
    interior_predicate: bool
    candidate_breadth_probes: int | None


@dataclass(frozen=True, slots=True)
class GB5V2StaticFeatures:
    """Deterministic input-only features used by the V2 guards."""

    n_blocks: int
    n_bays: int
    mean_processing_time: float | None
    median_bay_height: float | None
    preference_weight_w3: float | None
    static_load_computed: bool
    min_aabb_blocks: int
    bay_capacity: float | None
    time_horizon: float | None
    aabb_processing_demand: float | None
    static_aabb_time_load: float | None
    invalid_reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.invalid_reasons


@dataclass(frozen=True, slots=True)
class GB5V2Decision:
    """Complete pre-construction explanation of one V2 policy decision."""

    v1_profile: str
    v1_adaptive_active: bool
    v1_selection_reason: str
    selected_profile: str
    selected_adaptive_active: bool
    guard_applied: bool
    guard_name: str | None
    fail_open: bool
    decision_reason: str


@dataclass(frozen=True, slots=True)
class GB5V2Selection:
    """Immutable policy plus feature and decision audit telemetry."""

    policy: GB5Policy
    features: GB5V2StaticFeatures
    decision: GB5V2Decision


def _third_sorted_aabb_aspects(prob_info: dict) -> tuple[float, ...]:
    """Measure the third orientation after Dense's exact AABB sort key."""

    aspects: list[float] = []
    for block in prob_info.get("blocks", []):
        ranked: list[tuple[float, float, int, float]] = []
        if not isinstance(block, dict):
            continue
        for shape_idx, shape in enumerate(block.get("shape", [])):
            try:
                bounds = shape_geometry(shape).bounds
                width = float(bounds.max_x - bounds.min_x)
                height = float(bounds.max_y - bounds.min_y)
            except (TypeError, ValueError, KeyError, IndexError):
                continue
            if (
                not math.isfinite(width)
                or not math.isfinite(height)
                or width <= 0.0
                or height <= 0.0
            ):
                continue
            longer = max(width, height)
            ranked.append(
                (width * height, longer, shape_idx, longer / min(width, height))
            )
        ranked.sort(key=lambda item: item[:3])
        if len(ranked) >= 3:
            aspects.append(ranked[2][3])
    return tuple(aspects)


def _profile_geometry(
    prob_info: dict,
) -> tuple[int, int, float | None, bool]:
    blocks = prob_info.get("blocks", [])
    n_blocks = len(blocks) if isinstance(blocks, (list, tuple)) else 0
    aspects = _third_sorted_aabb_aspects(prob_info)
    median_aspect = (
        None if not aspects else float(statistics.median(aspects))
    )
    friendly = (
        median_aspect is not None
        and median_aspect <= FRIENDLY_THIRD_ASPECT
    )
    return n_blocks, len(aspects), median_aspect, friendly


def _policy(
    *,
    profile: str,
    adaptive_active: bool,
    selection_reason: str,
    geometry: tuple[int, int, float | None, bool],
    order_policy: str,
    polygon_overflow_probes: int,
    polygon_orientation_limit: int,
    third_orientation_max_aspect: float | None = None,
) -> GB5Policy:
    n_blocks, third_count, median_aspect, friendly = geometry
    return GB5Policy(
        profile=profile,
        adaptive_active=adaptive_active,
        selection_reason=selection_reason,
        n_blocks=n_blocks,
        third_orientation_blocks=third_count,
        median_third_aabb_aspect=median_aspect,
        aspect_friendly=friendly,
        order_policy=order_policy,
        placement_policy=PLACEMENT_POLICY,
        objective_aware_bays=OBJECTIVE_AWARE_BAYS,
        polygon_overflow_probes=polygon_overflow_probes,
        polygon_probe_policy=POLYGON_PROBE_POLICY,
        polygon_orientation_limit=polygon_orientation_limit,
        polygon_vertex_contacts=POLYGON_VERTEX_CONTACTS,
        polygon_candidate_mode=POLYGON_CANDIDATE_MODE,
        third_orientation_max_aspect=third_orientation_max_aspect,
        interior_predicate=False,
        candidate_breadth_probes=None,
    )


def _adopted_gb2_policy(
    prob_info: dict,
    construction_budget_seconds: float,
    *,
    geometry: tuple[int, int, float | None, bool] | None = None,
    reason: str = "ADOPTED_GB2_ARM",
) -> GB5Policy:
    measured = _profile_geometry(prob_info) if geometry is None else geometry
    n_blocks = measured[0]
    return _policy(
        profile="ADOPTED_GB2_ATC_PREFERENCE_O2",
        adaptive_active=False,
        selection_reason=reason,
        geometry=measured,
        order_policy="atc",
        polygon_overflow_probes=select_polygon_probe_depth(
            construction_budget_seconds,
            n_blocks,
        ),
        polygon_orientation_limit=2,
    )


def _select_gb5_v1_policy(
    prob_info: dict,
    construction_budget_seconds: float,
) -> GB5Policy:
    """Reproduce the audited V1 geometry-only profile mapping."""

    try:
        horizon = float(construction_budget_seconds)
    except (TypeError, ValueError):
        horizon = 0.0
    if not math.isfinite(horizon):
        horizon = 0.0
    geometry = _profile_geometry(prob_info)
    n_blocks, _, _, friendly = geometry
    if horizon < ADAPTIVE_MIN_HORIZON_SECONDS:
        return _adopted_gb2_policy(
            prob_info,
            horizon,
            geometry=geometry,
            reason="HORIZON_BELOW_55_SECONDS",
        )
    if n_blocks <= 0 or n_blocks > 250:
        return _adopted_gb2_policy(
            prob_info,
            horizon,
            geometry=geometry,
            reason="BLOCK_COUNT_OUTSIDE_ADAPTIVE_RANGE",
        )
    if n_blocks <= 150:
        return _policy(
            profile=SMALL_PROFILE,
            adaptive_active=True,
            selection_reason="N_BLOCKS_AT_MOST_150",
            geometry=geometry,
            order_policy="edd",
            polygon_overflow_probes=128,
            polygon_orientation_limit=3,
        )
    if n_blocks <= 200:
        if friendly:
            return _policy(
                profile=MEDIUM_FRIENDLY_PROFILE,
                adaptive_active=True,
                selection_reason=(
                    "MEDIAN_THIRD_AABB_ASPECT_AT_MOST_1_75"
                ),
                geometry=geometry,
                order_policy="edd",
                polygon_overflow_probes=64,
                polygon_orientation_limit=3,
                third_orientation_max_aspect=FRIENDLY_THIRD_ASPECT,
            )
        return _policy(
            profile="MEDIUM_NONFRIENDLY_EDD_P128_O2",
            adaptive_active=True,
            selection_reason="MEDIAN_THIRD_AABB_ASPECT_ABOVE_1_75",
            geometry=geometry,
            order_policy="edd",
            polygon_overflow_probes=128,
            polygon_orientation_limit=2,
        )
    if friendly:
        return _policy(
            profile="LARGE_FRIENDLY_ATC_P48_O3_SELECTIVE",
            adaptive_active=True,
            selection_reason="MEDIAN_THIRD_AABB_ASPECT_AT_MOST_1_75",
            geometry=geometry,
            order_policy="atc",
            polygon_overflow_probes=48,
            polygon_orientation_limit=3,
            third_orientation_max_aspect=FRIENDLY_THIRD_ASPECT,
        )
    return _policy(
        profile="LARGE_NONFRIENDLY_ATC_P33_O2",
        adaptive_active=True,
        selection_reason="MEDIAN_THIRD_AABB_ASPECT_ABOVE_1_75",
        geometry=geometry,
        order_policy="atc",
        polygon_overflow_probes=33,
        polygon_orientation_limit=2,
    )


def _finite_number(
    value: object,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if positive and number <= 0.0:
        return None
    if nonnegative and number < 0.0:
        return None
    return number


def _extract_static_features(
    prob_info: dict,
    *,
    compute_static_load: bool,
) -> GB5V2StaticFeatures:
    """Compute the frozen V2 feature vector with fail-open invalidation."""

    reasons: list[str] = []

    def invalid(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    raw_blocks = prob_info.get("blocks", ())
    if isinstance(raw_blocks, (list, tuple)):
        blocks = tuple(raw_blocks)
    else:
        blocks = ()
        invalid("BLOCKS_NOT_SEQUENCE")
    n_blocks = len(blocks)
    if not blocks:
        invalid("EMPTY_BLOCKS")

    raw_bays = prob_info.get("bays", ())
    if isinstance(raw_bays, (list, tuple)):
        bays = tuple(raw_bays)
    else:
        bays = ()
        invalid("BAYS_NOT_SEQUENCE")
    n_bays = len(bays)
    if not bays:
        invalid("EMPTY_BAYS")

    processing: list[float] = []
    releases: list[float] = []
    dues: list[float] = []
    block_mappings_valid = True
    processing_valid = True
    timing_valid = True
    for block in blocks:
        if not isinstance(block, dict):
            block_mappings_valid = False
            processing_valid = False
            timing_valid = False
            continue
        process = _finite_number(block.get("processing_time"), positive=True)
        release = _finite_number(block.get("release_time"))
        due = _finite_number(block.get("due_date"))
        if process is None:
            processing_valid = False
        else:
            processing.append(process)
        if release is None or due is None or due <= release:
            timing_valid = False
        else:
            releases.append(release)
            dues.append(due)
    if not block_mappings_valid:
        invalid("BLOCK_NOT_MAPPING")
    if not processing_valid or len(processing) != n_blocks:
        invalid("PROCESSING_TIME_INVALID")
    if not timing_valid or len(releases) != n_blocks:
        invalid("BLOCK_TIMING_INVALID")
    mean_processing = (
        math.fsum(processing) / n_blocks
        if processing_valid and n_blocks > 0 and len(processing) == n_blocks
        else None
    )

    heights: list[float] = []
    bay_areas: list[float] = []
    bays_valid = True
    for bay in bays:
        if not isinstance(bay, dict):
            bays_valid = False
            continue
        width = _finite_number(bay.get("width"), positive=True)
        height = _finite_number(bay.get("height"), positive=True)
        if width is None or height is None:
            bays_valid = False
            continue
        heights.append(height)
        bay_areas.append(width * height)
    if not bays_valid or len(bay_areas) != n_bays:
        invalid("BAY_DIMENSION_INVALID")
    median_bay_height = (
        float(statistics.median(heights))
        if bays_valid and heights and len(heights) == n_bays
        else None
    )
    bay_capacity = (
        math.fsum(bay_areas)
        if bays_valid and bay_areas and len(bay_areas) == n_bays
        else None
    )
    if bay_capacity is not None and (
        not math.isfinite(bay_capacity) or bay_capacity <= 0.0
    ):
        bay_capacity = None
        invalid("BAY_CAPACITY_INVALID")

    horizon = None
    if timing_valid and releases and len(releases) == n_blocks:
        candidate_horizon = max(dues) - min(releases)
        if math.isfinite(candidate_horizon) and candidate_horizon > 0.0:
            horizon = candidate_horizon
        else:
            invalid("TIME_HORIZON_INVALID")

    weights = prob_info.get("weights", {})
    w3 = None
    if isinstance(weights, dict):
        w3 = _finite_number(weights.get("w3"), nonnegative=True)
    if w3 is None:
        invalid("PREFERENCE_WEIGHT_W3_INVALID")

    min_areas: list[float] = []
    orientations_valid = block_mappings_valid
    if compute_static_load and orientations_valid:
        for block in blocks:
            shapes = block.get("shape", ())
            if not isinstance(shapes, (list, tuple)) or not shapes:
                orientations_valid = False
                break
            ranked: list[tuple[float, float, int]] = []
            for shape_idx, shape in enumerate(shapes):
                if not isinstance(shape, dict):
                    orientations_valid = False
                    break
                try:
                    bounds = shape_geometry(shape).bounds
                    width = float(bounds.max_x - bounds.min_x)
                    height = float(bounds.max_y - bounds.min_y)
                except (
                    TypeError,
                    ValueError,
                    KeyError,
                    IndexError,
                    OverflowError,
                ):
                    orientations_valid = False
                    break
                area = width * height
                if (
                    not math.isfinite(width)
                    or not math.isfinite(height)
                    or not math.isfinite(area)
                    or width <= 0.0
                    or height <= 0.0
                    or area <= 0.0
                ):
                    orientations_valid = False
                    break
                ranked.append((area, max(width, height), shape_idx))
            if not orientations_valid or not ranked:
                orientations_valid = False
                break
            ranked.sort()
            min_areas.append(ranked[0][0])
    if compute_static_load and (
        not orientations_valid or len(min_areas) != n_blocks
    ):
        invalid("ORIENTATION_GEOMETRY_INVALID")

    demand = None
    static_load = None
    if (
        compute_static_load
        and orientations_valid
        and processing_valid
        and len(min_areas) == n_blocks
        and len(processing) == n_blocks
    ):
        demand = math.fsum(
            area * process for area, process in zip(min_areas, processing)
        )
        if not math.isfinite(demand) or demand < 0.0:
            demand = None
            invalid("AABB_PROCESSING_DEMAND_INVALID")
    if demand is not None and bay_capacity is not None and horizon is not None:
        denominator = bay_capacity * horizon
        if math.isfinite(denominator) and denominator > 0.0:
            candidate_load = demand / denominator
            if math.isfinite(candidate_load) and candidate_load >= 0.0:
                static_load = candidate_load
            else:
                invalid("STATIC_AABB_TIME_LOAD_INVALID")
        else:
            invalid("STATIC_AABB_TIME_LOAD_DENOMINATOR_INVALID")

    return GB5V2StaticFeatures(
        n_blocks=n_blocks,
        n_bays=n_bays,
        mean_processing_time=mean_processing,
        median_bay_height=median_bay_height,
        preference_weight_w3=w3,
        static_load_computed=compute_static_load,
        min_aabb_blocks=len(min_areas),
        bay_capacity=bay_capacity,
        time_horizon=horizon,
        aabb_processing_demand=demand,
        static_aabb_time_load=static_load,
        invalid_reasons=tuple(reasons),
    )


def _normalized_horizon(construction_budget_seconds: float) -> float:
    horizon = _finite_number(construction_budget_seconds, nonnegative=True)
    return 0.0 if horizon is None else horizon


def _decision(
    base: GB5Policy,
    selected: GB5Policy,
    *,
    guard_name: str | None,
    fail_open: bool,
    reason: str,
) -> GB5V2Decision:
    return GB5V2Decision(
        v1_profile=base.profile,
        v1_adaptive_active=base.adaptive_active,
        v1_selection_reason=base.selection_reason,
        selected_profile=selected.profile,
        selected_adaptive_active=selected.adaptive_active,
        guard_applied=guard_name is not None,
        guard_name=guard_name,
        fail_open=fail_open,
        decision_reason=reason,
    )


def _adopted_from_v1(
    prob_info: dict,
    horizon: float,
    base: GB5Policy,
    *,
    reason: str,
) -> GB5Policy:
    geometry = (
        base.n_blocks,
        base.third_orientation_blocks,
        base.median_third_aabb_aspect,
        base.aspect_friendly,
    )
    return _adopted_gb2_policy(
        prob_info,
        horizon,
        geometry=geometry,
        reason=reason,
    )


def select_gb5_v2_selection(
    prob_info: dict,
    construction_budget_seconds: float,
) -> GB5V2Selection:
    """Select the frozen V2 policy before construction."""

    horizon = _normalized_horizon(construction_budget_seconds)
    base = _select_gb5_v1_policy(prob_info, horizon)
    features = _extract_static_features(
        prob_info,
        compute_static_load=(
            base.adaptive_active and base.profile == SMALL_PROFILE
        ),
    )
    if not base.adaptive_active:
        return GB5V2Selection(
            policy=base,
            features=features,
            decision=_decision(
                base,
                base,
                guard_name=None,
                fail_open=False,
                reason="V1_POLICY_ALREADY_ADOPTED",
            ),
        )
    if base.profile not in {SMALL_PROFILE, MEDIUM_FRIENDLY_PROFILE}:
        return GB5V2Selection(
            policy=base,
            features=features,
            decision=_decision(
                base,
                base,
                guard_name=None,
                fail_open=False,
                reason="V1_ADAPTIVE_POLICY_PRESERVED",
            ),
        )
    if not features.valid:
        return GB5V2Selection(
            policy=base,
            features=features,
            decision=_decision(
                base,
                base,
                guard_name=None,
                fail_open=True,
                reason="STATIC_FEATURE_INVALID_FAIL_OPEN_TO_V1",
            ),
        )

    if base.profile == SMALL_PROFILE:
        mean_processing = features.mean_processing_time
        static_load = features.static_aabb_time_load
        w3 = features.preference_weight_w3
        assert mean_processing is not None
        assert static_load is not None
        assert w3 is not None
        if (
            features.n_bays == 3
            and mean_processing < SMALL_PROCESSING_THRESHOLD
        ):
            guard = "SMALL_THREE_BAY_SHORT_PROCESSING"
            selected = _adopted_from_v1(
                prob_info,
                horizon,
                base,
                reason=f"GB5_V2_{guard}",
            )
            return GB5V2Selection(
                policy=selected,
                features=features,
                decision=_decision(
                    base,
                    selected,
                    guard_name=guard,
                    fail_open=False,
                    reason="STATIC_SMALL_REGRESSION_GUARD",
                ),
            )
        if (
            w3 >= SMALL_PREFERENCE_WEIGHT_THRESHOLD
            and static_load < SMALL_AABB_TIME_LOAD_THRESHOLD
        ):
            guard = "SMALL_HIGH_PREFERENCE_LOW_AABB_TIME_LOAD"
            selected = _adopted_from_v1(
                prob_info,
                horizon,
                base,
                reason=f"GB5_V2_{guard}",
            )
            return GB5V2Selection(
                policy=selected,
                features=features,
                decision=_decision(
                    base,
                    selected,
                    guard_name=guard,
                    fail_open=False,
                    reason="STATIC_SMALL_REGRESSION_GUARD",
                ),
            )

    if base.profile == MEDIUM_FRIENDLY_PROFILE:
        mean_processing = features.mean_processing_time
        median_height = features.median_bay_height
        assert mean_processing is not None
        assert median_height is not None
        keep_v1 = (
            mean_processing >= MEDIUM_PROCESSING_THRESHOLD
            or (
                features.n_bays == 3
                and median_height >= MEDIUM_BAY_HEIGHT_THRESHOLD
            )
        )
        if not keep_v1:
            guard = "MEDIUM_FRIENDLY_LOW_PROCESSING_SHORT_BAYS"
            selected = _adopted_from_v1(
                prob_info,
                horizon,
                base,
                reason=f"GB5_V2_{guard}",
            )
            return GB5V2Selection(
                policy=selected,
                features=features,
                decision=_decision(
                    base,
                    selected,
                    guard_name=guard,
                    fail_open=False,
                    reason="STATIC_MEDIUM_FRIENDLY_REGRESSION_GUARD",
                ),
            )

    return GB5V2Selection(
        policy=base,
        features=features,
        decision=_decision(
            base,
            base,
            guard_name=None,
            fail_open=False,
            reason="V1_ADAPTIVE_POLICY_PRESERVED",
        ),
    )


__all__ = [
    "GB5Policy",
    "GB5V2Decision",
    "GB5V2Selection",
    "GB5V2StaticFeatures",
    "GB5_V2_POLICY_SOURCE",
    "select_gb5_v2_selection",
]
