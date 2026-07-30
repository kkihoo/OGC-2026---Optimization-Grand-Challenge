"""Officially verified small-CP floor before portfolio/repair spending."""

from __future__ import annotations

import time
from dataclasses import replace

from ogc_nexus.optimization.small_cp import GlobalCpConfig, refine_incumbent, small_cp_profile
from ogc_nexus.validation.official import validate_solution

from ogc_nexus.search.prefix_race import build_obj1_prefix_floor


EARLY_CP_SECONDS_CAP = 12.0
_CONFIG = GlobalCpConfig(workers=4)
_LAST_REPORT: dict[str, object] = {}


def reset_early_cp_report() -> None:
    _LAST_REPORT.clear()


def last_early_cp_report() -> dict[str, object]:
    return dict(_LAST_REPORT)


def build_obj1_prefix_cp_floor(
    problem: dict,
    *,
    deadline: float,
    construction_budget_seconds: float,
):
    """Strengthen the existing floor; any uncertainty returns it unchanged."""

    started = time.monotonic()
    base = build_obj1_prefix_floor(
        problem,
        deadline=deadline,
        construction_budget_seconds=construction_budget_seconds,
    )
    _LAST_REPORT.update(
        {
            "applies": False,
            "base_objective": base.objective,
            "promoted": False,
        }
    )
    if (
        small_cp_profile(problem) is None
        or base.solution is None
        or base.objective is None
    ):
        _LAST_REPORT["reason"] = "PROFILE_OR_FLOOR_SKIP"
        return base

    remaining = float(deadline) - time.monotonic()
    lease = min(EARLY_CP_SECONDS_CAP, max(0.0, remaining))
    if lease < _CONFIG.minimum_seconds:
        _LAST_REPORT["reason"] = "NO_TIME"
        return base

    try:
        refined, cp_report = refine_incumbent(
            problem,
            base.solution,
            deadline=min(float(deadline), time.monotonic() + lease),
            config=_CONFIG,
        )
        outcome = validate_solution(problem, refined)
    except Exception as exc:
        _LAST_REPORT.update(
            reason="ERROR_FAIL_OPEN",
            error=f"{type(exc).__name__}: {exc}",
        )
        return base

    value = (
        float(outcome.objective)
        if outcome.feasible and outcome.objective is not None
        else None
    )
    _LAST_REPORT.update(
        {
            "applies": True,
            "lease": lease,
            "cp": cp_report,
            "candidate_objective": value,
            "proven_optimal": bool(cp_report.get("proven_optimal", False)),
            "elapsed": time.monotonic() - started,
        }
    )
    if value is None or value >= float(base.objective):
        _LAST_REPORT["reason"] = "NOT_STRICTLY_BETTER"
        return base

    _LAST_REPORT.update(promoted=True, reason="OFFICIAL_STRICT_IMPROVEMENT")
    return replace(
        base,
        source="NEXUS_EARLY_SMALL_CP_FLOOR",
        solution=refined,
        objective=value,
        winner_label="early_small_cp",
        elapsed=time.monotonic() - started,
    )


__all__ = [
    "build_obj1_prefix_cp_floor",
    "last_early_cp_report",
    "reset_early_cp_report",
]
