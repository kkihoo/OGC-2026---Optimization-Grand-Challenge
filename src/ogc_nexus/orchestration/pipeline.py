"""Checker-gated V4 pipeline: floor, portfolio, repair, then small CP.

Every stage is deadline-bounded. A candidate can replace the incumbent only
after the organizer checker confirms feasibility and a strict improvement.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from ogc_nexus.optimization.small_cp import GlobalCpConfig, refine_incumbent, small_cp_profile
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.construction.fallback import build_safe_fallback

from ogc_nexus.construction.ladder import build_with_insurance
from ogc_nexus.search.portfolio import (
    ArmSpec,
    DEFAULT_ARMS,
    PortfolioResult,
    SERVER_CORE_CAP,
    build_p3_arm_portfolio_candidate,
)
from ogc_nexus.repair.target import repair_target_misplacements


MIN_ADAPTIVE_QUANTUM_SECONDS = 0.25


@dataclass(frozen=True, slots=True)
class GB5V2Budget:
    started: float
    total_seconds: float
    official_latency_seconds: float
    return_guard_seconds: float
    verify_reserve_seconds: float
    horizon_seconds: float
    g0_seconds: float
    adaptive_seconds: float
    heavy_deadline: float
    hard_deadline: float

    def adaptive_deadline(self, *, now: float | None = None) -> float:
        current = time.monotonic() if now is None else float(now)
        return min(self.heavy_deadline, current + self.adaptive_seconds)

    def adaptive_enabled(self, *, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return (
            self.adaptive_seconds >= MIN_ADAPTIVE_QUANTUM_SECONDS
            and current < self.heavy_deadline
        )


def make_gb5_v2_budget(
    timelimit: float,
    *,
    started: float | None = None,
    official_latency_seconds: float = 0.1,
) -> GB5V2Budget:
    """Return the audited single-lane GB5 V2 time partition."""

    try:
        total = float(timelimit)
    except (TypeError, ValueError):
        total = 0.1
    if not math.isfinite(total) or total <= 0.0:
        total = 0.1
    try:
        official_latency = float(official_latency_seconds)
    except (TypeError, ValueError):
        official_latency = 0.1
    if not math.isfinite(official_latency) or official_latency < 0.0:
        official_latency = 0.1

    origin = time.monotonic() if started is None else float(started)
    if not math.isfinite(origin):
        raise ValueError("started must be a finite monotonic timestamp")

    return_guard = min(2.0, max(0.06, 0.035 * total))
    verify_reserve = min(
        0.15 * total,
        max(0.05, 0.02 * total, 2.5 * official_latency),
    )
    horizon = max(0.0, total - return_guard - verify_reserve)
    g0_seconds = min(1.0, max(0.08, 0.04 * horizon))
    adaptive_raw = min(
        6.0,
        0.10 * horizon * (1.0 - math.exp(-horizon / 8.0)),
    )
    adaptive_seconds = (
        0.0
        if adaptive_raw < MIN_ADAPTIVE_QUANTUM_SECONDS
        else adaptive_raw
    )
    hard_deadline = origin + total
    heavy_deadline = min(hard_deadline, origin + horizon)
    return GB5V2Budget(
        started=origin,
        total_seconds=total,
        official_latency_seconds=official_latency,
        return_guard_seconds=return_guard,
        verify_reserve_seconds=verify_reserve,
        horizon_seconds=horizon,
        g0_seconds=g0_seconds,
        adaptive_seconds=adaptive_seconds,
        heavy_deadline=heavy_deadline,
        hard_deadline=hard_deadline,
    )


_SMALL_CP_CONFIG = GlobalCpConfig(workers=4)
_SMALL_CP_SECONDS_CAP = 12.0

# Share of the post-portfolio window reserved for CP rather than repair.
#
# On the five instances CP applies to it is the stage that produces almost all
# of the quality: prob_4 goes portfolio 207,027 -> repair 160,718 (-22%) ->
# CP 15,946 (-90%).  When CP does not finish its proof the same instance ends at
# 37,864 instead, which is a 137% swing driven purely by how much CP time it got
# -- measured 4/5 proven on a loaded box.  A single constant governs both the
# reserve and the lease so the split can be measured instead of guessed.
#
# Measured, and the starvation reading was wrong: raising this to 0.55 with a 30s
# cap changed nothing on any of the five (prob_3 stayed 0/3 proven at an
# identical 88,670; prob_1/2/4/8 stayed proven and identical).  CP is not short
# of time.  The 137% prob_4 swing is a rare load-dependent proof failure -- one
# run in eight observed -- not a budget split.  Left at 0.30; do not re-tune it
# without a new mechanism.
_SMALL_CP_FRACTION = 0.30

# The repair needs a few seconds to be worth starting at all: one exhaustive
# scan plus one official checker call is on the order of a second.
_REPAIR_MINIMUM_SECONDS = 3.0

_LAST_RUN_SOURCE = "NOT_RUN"
_LAST_REPORT: dict[str, object] = {}


def last_run_source() -> str:
    """Return non-authoritative stage telemetry."""

    return _LAST_RUN_SOURCE


def last_report() -> dict[str, object]:
    """Expose per-stage telemetry for evidence rows."""

    return dict(_LAST_REPORT)


def run_pipeline(
    prob_info: dict,
    timelimit: float = 60,
    *,
    arms: tuple[ArmSpec, ...] = DEFAULT_ARMS,
    workers: int = SERVER_CORE_CAP,
    target_seconds: float = 6.0,
    assignment_time_floor: float = 0.0,
    repair: bool = True,
    repair_candidates: int = 8,
    floor_builder: Callable[..., Any] | None = None,
    portfolio_builder: Callable[..., PortfolioResult] = (
        build_p3_arm_portfolio_candidate
    ),
    repair_builder: Callable[..., Any] = repair_target_misplacements,
    guided_selector: Callable[[PortfolioResult, int], tuple] | None = None,
) -> dict:
    """Return the best verified solution across portfolio, repair and CP."""

    global _LAST_RUN_SOURCE, _LAST_REPORT
    _LAST_REPORT = {}
    started = time.monotonic()
    budget = make_gb5_v2_budget(timelimit, started=started)

    fallback = build_safe_fallback(prob_info)
    fallback_outcome = validate_solution(prob_info, fallback)
    if not fallback_outcome.feasible or fallback_outcome.objective is None:
        _LAST_RUN_SOURCE = "FALLBACK_BUILD_FAILED"
        raise RuntimeError(
            "unable to construct the official-verified safety fallback: "
            f"{fallback_outcome.status} {fallback_outcome.error}"
        )

    if time.monotonic() >= budget.heavy_deadline:
        _LAST_RUN_SOURCE = "PBSS_GLOBAL_SERIAL_SAFETY"
        return fallback

    # Budget allocation, not competition.
    #
    # Five separate attempts today failed the same way: every stage took
    # "whatever time is left", so the stage that ran last got nothing -- and the
    # stage that ran last was the safety net.  Production measured 5/5 PBSS
    # returns on prob_40 at 60s (456,023,208 versus a normal 2,335,528) and
    # prob_38 also fell to 8,838,863,368, because one build can consume the whole
    # horizon and there is then no time to build anything cheaper.
    #
    # So the floor is reserved and built FIRST.  A depth-0 build costs about 2.5s
    # on 250 blocks and scores 3,380,609 on prob_40 -- 135x better than PBSS --
    # so holding it before anything else spends is cheap insurance.  The cost is
    # honest: prob_40's full build needs 55-56s of a 56.8s horizon, so giving up
    # 5s means it will fail and we return the depth-0 answer.  That trade is
    # correct because the 2,335,528 it protects currently occurs 0 times in 15
    # runs, while the 456,023,208 occurs 15 times.
    # Insurance runs *concurrently*, not on a reserved slice.
    #
    # A serial reserve cannot win here.  prob_38 and prob_40 need 35-56s of a
    # ~57s horizon for one production build, so:
    #   - a 5s reserve is too small to finish the depth-0 build, leaves no floor,
    #     and the run falls to PBSS (8,838,863,368 / 456,023,208);
    #   - a 15s reserve does finish it but starves the real build, so the floor
    #     itself is returned (51,518,977 / 3,380,609);
    #   - no reserve at all restores the real build but keeps the PBSS risk,
    #     because that build sits on a knife edge and any load tips it over.
    # All three measured from the extracted archive at 60s against v1's
    # 42,522,002 and 2,335,528.
    #
    # ``build_with_insurance`` forks a niced child that builds depth-0 while the
    # profile build keeps the whole horizon, so neither pays for the other.
    floor_solution: dict | None = None
    floor_objective: float | None = None
    floor_source: str | None = None
    floor_winner_label: str | None = None
    floor_legacy_reason: str | None = None
    try:
        selected_floor_builder = (
            build_with_insurance if floor_builder is None else floor_builder
        )
        insured = selected_floor_builder(
            prob_info,
            deadline=budget.heavy_deadline,
            construction_budget_seconds=budget.horizon_seconds,
        )
        if insured.solution is not None and insured.objective is not None:
            floor_solution = insured.solution
            floor_objective = float(insured.objective)
        floor_source = getattr(insured, "source", None)
        floor_winner_label = getattr(insured, "winner_label", None)
        floor_legacy_reason = getattr(insured, "legacy_reason", None)
    except Exception:
        floor_solution = None
    _LAST_REPORT.update(
        {
            "floor_objective": floor_objective,
            "floor_builder": (
                "legacy_insurance"
                if floor_builder is None
                else getattr(floor_builder, "__name__", type(floor_builder).__name__)
            ),
            "floor_source": floor_source,
            "floor_winner_label": floor_winner_label,
            "floor_legacy_reason": floor_legacy_reason,
        }
    )

    try:
        portfolio = portfolio_builder(
            prob_info,
            deadline=budget.heavy_deadline,
            construction_budget_seconds=budget.horizon_seconds,
            arms=arms,
            workers=workers,
            target_seconds=target_seconds,
            assignment_time_floor=assignment_time_floor,
        )
    except Exception:
        if floor_solution is not None:
            _LAST_RUN_SOURCE = "P3_DEPTH0_FLOOR"
            return floor_solution
        _LAST_RUN_SOURCE = "PBSS_GLOBAL_SERIAL_SAFETY"
        return fallback

    candidate = portfolio.solution
    if candidate is None:
        if floor_solution is not None:
            _LAST_RUN_SOURCE = "P3_DEPTH0_FLOOR"
            return floor_solution
        _LAST_RUN_SOURCE = "PBSS_GLOBAL_SERIAL_SAFETY"
        return fallback
    # ``incumbent`` is the objective of whatever ``candidate`` currently holds.
    # It has to be tracked explicitly: three separate bugs lived in this block
    # because the floor and the portfolio were compared once and then forgotten.
    #
    #   - the floor source was set and immediately overwritten by the portfolio
    #     source on the next line, so a floor answer reported as a portfolio one;
    #   - ``_LAST_REPORT`` was rebuilt from scratch, discarding the
    #     ``floor_objective`` recorded above;
    #   - and repair compared against ``portfolio.best_objective`` rather than
    #     against the incumbent, so with floor 10, portfolio 20 and repair 15 it
    #     returned 15 -- worse than the answer it already had.  Keep-best is the
    #     one invariant this entry cannot break.
    incumbent = portfolio.best_objective
    _LAST_RUN_SOURCE = portfolio.source
    if (
        floor_objective is not None
        and floor_solution is not None
        and (incumbent is None or floor_objective < incumbent)
    ):
        candidate = floor_solution
        incumbent = floor_objective
        _LAST_RUN_SOURCE = "P3_DEPTH0_FLOOR"
    _LAST_REPORT.update(
        {
            "portfolio_label": portfolio.best_label,
            "portfolio_objective": portfolio.best_objective,
            "guided_label": portfolio.guided_label,
            "guided_objective": portfolio.guided_objective,
            "portfolio_seconds": portfolio.elapsed,
            "incumbent_objective": incumbent,
            "incumbent_source": _LAST_RUN_SOURCE,
            "arms_executed": sum(
                1 for arm in portfolio.arms if arm.objective is not None
            ),
            "arms_total": len(portfolio.arms),
        }
    )

    # Reserve the small CP lease before the repair may spend anything.
    cp_applies = small_cp_profile(prob_info) is not None
    cp_reserve = 0.0
    if cp_applies:
        remaining_for_cp = budget.heavy_deadline - time.monotonic()
        cp_reserve = min(
            _SMALL_CP_SECONDS_CAP,
            max(0.0, _SMALL_CP_FRACTION * remaining_for_cp),
        )

    # Repair several *guided* candidates, not just the best arm.
    #
    # Two measured inversions force this.  The best arm is not always guided at
    # all: on prob_11 the unguided off/spt arm wins at 135,037 and admits no
    # repair, while the guided balance@0.25 arm starts worse at 136,514 and
    # repairs to 121,975.  And a better guided arm can be *less* repairable: on
    # prob_16 the wide arm set found 104,210 pre-repair versus 110,506 yet ended
    # worse (87,845 versus 84,984), because the stronger construction already
    # consumed the easy target recoveries.  Post-repair quality is the objective,
    # so candidates are repaired in order while time allows and the best final
    # answer wins.
    # Repair candidates until the budget runs out, not a fixed count.
    #
    # Every selection rule tried so far won on some instances and lost on
    # others: ranking by objective missed prob_16, adding the optimistic upside
    # ranking fixed prob_17 and not prob_16, enforcing target-family diversity
    # fixed prob_16 and cost prob_17 2,470.  The pattern held at every level of
    # this chain -- do not choose, try several and keep the best -- and there is
    # room to: prob_17 used 24 of 57 seconds.  So the loop walks the diversified
    # order while the deadline allows, and refuses to start an attempt that the
    # slowest attempt so far suggests cannot finish.
    repair_deadline = budget.heavy_deadline - cp_reserve
    best_final = incumbent
    # Kept so CP can be tried from the un-repaired incumbent as well; a
    # better-objective candidate is not always the better CP start.
    pre_repair_solution = candidate
    attempts: list[dict[str, object]] = []
    slowest_attempt = 0.0
    if repair:
        guided_candidates = (
            portfolio.top_guided(repair_candidates)
            if guided_selector is None
            else guided_selector(portfolio, repair_candidates)
        )
        for objective, label, solution, assignment in guided_candidates:
            del objective
            remaining = repair_deadline - time.monotonic()
            if remaining < max(_REPAIR_MINIMUM_SECONDS, slowest_attempt):
                break
            targets = {index: bay for index, bay in enumerate(assignment)}
            try:
                repaired = repair_builder(
                    prob_info,
                    solution,
                    targets,
                    deadline=repair_deadline,
                )
            except Exception:
                continue
            slowest_attempt = max(slowest_attempt, repaired.elapsed)
            attempts.append(
                {
                    "label": label,
                    "objective": repaired.objective,
                    "moves": len(repaired.moves),
                    "misplaced_before": repaired.misplaced_before,
                    "misplaced_after": repaired.misplaced_after,
                    "checker_calls": repaired.checker_calls,
                    "seconds": repaired.elapsed,
                    "stopped_by": repaired.stopped_by,
                }
            )
            if (
                repaired.objective is not None
                and best_final is not None
                and repaired.objective < best_final
            ):
                candidate = repaired.solution
                best_final = repaired.objective
                _LAST_RUN_SOURCE = repaired.source
    if attempts:
        _LAST_REPORT["repair_attempts"] = attempts
        _LAST_REPORT["repair_objective"] = best_final
        _LAST_REPORT["repair_moves"] = sum(
            int(row["moves"] or 0) for row in attempts
        )
        _LAST_REPORT["repair_seconds"] = sum(
            float(row["seconds"] or 0.0) for row in attempts
        )

    if not cp_applies:
        return candidate
    now = time.monotonic()
    remaining = budget.heavy_deadline - now
    if remaining < _SMALL_CP_CONFIG.minimum_seconds:
        return candidate
    lease = min(_SMALL_CP_SECONDS_CAP, _SMALL_CP_FRACTION * remaining)
    if lease < _SMALL_CP_CONFIG.minimum_seconds:
        return candidate
    # CP runs on more than one starting point, and only a checker-verified
    # improvement is ever accepted.
    #
    # On the five profiles CP applies to it produces almost all of the quality
    # (prob_4: portfolio 207,027 -> repair 160,718 -> CP 15,946), and its
    # subproblem is defined by the incumbent it is handed.  A *better* incumbent
    # can be a worse starting point -- the same inversion the repair loop above
    # already documents for prob_16.  Measured: prob_4 at 60s gave CP a 6s lease
    # from a lightly repaired candidate and it proved optimality at 15,946; at
    # 180s repair ran 115.9s, CP got a 12s lease from the more heavily repaired
    # candidate, failed to finish the proof, and the run ended at 37,864 -- a
    # 137% regression bought with three times the budget.  So the pipeline was
    # not monotone in budget, which for a grader whose per-instance limits are
    # unknown is the worst possible shape.
    #
    # ``refined`` was also returned without ever being compared: refine_incumbent
    # differing from its input was treated as proof it was better.
    starts: list[tuple[str, dict]] = [("repaired", candidate)]
    if pre_repair_solution is not None and pre_repair_solution is not candidate:
        starts.append(("pre_repair", pre_repair_solution))

    cp_rows: list[dict[str, object]] = []
    proven = False
    for label, start in starts:
        now = time.monotonic()
        remaining = budget.heavy_deadline - now
        if remaining < _SMALL_CP_CONFIG.minimum_seconds:
            break
        lease = min(_SMALL_CP_SECONDS_CAP, _SMALL_CP_FRACTION * remaining)
        if lease < _SMALL_CP_CONFIG.minimum_seconds:
            break
        try:
            refined, cp_report = refine_incumbent(
                prob_info,
                start,
                deadline=min(budget.heavy_deadline, now + lease),
                config=_SMALL_CP_CONFIG,
            )
        except Exception:
            cp_rows.append({"start": label, "status": "ERROR"})
            continue
        optimal = bool(cp_report.get("proven_optimal", False))
        proven = proven or optimal
        outcome = validate_solution(prob_info, refined)
        value = (
            float(outcome.objective)
            if outcome.feasible and outcome.objective is not None
            else None
        )
        cp_rows.append(
            {"start": label, "objective": value, "proven_optimal": optimal}
        )
        if value is not None and (best_final is None or value < best_final):
            candidate = refined
            best_final = value
            _LAST_RUN_SOURCE = (
                "P3_REPAIR_BB_CP_OPTIMAL" if optimal else "P3_REPAIR_BB_CP_IMPROVED"
            )
        elif optimal and label == "repaired":
            _LAST_RUN_SOURCE = "P3_REPAIR_BB_CP_CERTIFIED_INCUMBENT"
        # A finished proof on the incumbent leaves nothing for a second start.
        if optimal:
            break

    _LAST_REPORT["cp_proven_optimal"] = proven
    _LAST_REPORT["cp_starts"] = cp_rows
    _LAST_REPORT["final_objective"] = best_final
    return candidate


__all__ = ["last_report", "last_run_source", "run_pipeline"]
