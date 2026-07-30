"""Squeaky-wheel optimization over the dispatch-order rank vector.

Tardy blocks receive higher priority, each order is decoded from scratch, and
full-depth finalists compete only after organizer-checker validation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.geometry.polygon import build_fast_dense_bitset_schedule
from ogc_nexus.construction.dense_polygon import select_gb5_v2_selection
from ogc_nexus.repair.screened import (
    objective_components_from_placements,
)
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements


P3_PRIORITY_SEARCH_SOURCE = "NEXUS_V4_PRIORITY_SEARCH"


@dataclass(frozen=True, slots=True)
class PrioritySearchFinalist:
    """One officially verified order build retained for downstream search.

    ``depth`` is the polygon depth at which ``solution`` was actually built.
    A shallow finalist is never relabelled as a deep one merely because its
    ranks were shortlisted for a later rebuild.
    """

    iteration: int
    depth: int
    objective: float
    obj1: float
    ranks: dict[int, int]
    solution: dict


@dataclass(frozen=True, slots=True)
class PrioritySearchResult:
    source: str
    solution: dict | None
    objective: float | None
    obj1: float | None
    baseline_objective: float | None
    baseline_obj1: float | None
    iterations: int
    improvements: int
    best_iteration: int
    search_depth: int
    final_depth: int
    checker_calls: int
    build_failures: int
    elapsed: float
    stopped_by: str
    best_ranks: dict[int, int] | None = None
    deep_objective: float | None = None
    deep_obj1: float | None = None
    # Kept separate from ``solution``: a depth-0 build can score *better* than a
    # deep one (prob_1: d0 12,529 vs d128 46,755), so the overall keep-best and
    # the deep rebuild are not interchangeable.  Callers that need the deep one
    # must take this field, not ``solution``.
    deep_solution: dict | None = None
    deep_iteration: int | None = None
    deep_ranks: dict[int, int] | None = None
    # All entries passed the official checker at their recorded depth.  When a
    # separate deep rebuild was requested this contains only completed deep
    # rebuilds; otherwise it contains the retained search-depth top-K.
    finalists: tuple[PrioritySearchFinalist, ...] = ()
    candidate_validation: str = "official"
    objective_screen_enabled: bool = False
    screened_candidates: int = 0

    @property
    def gain(self) -> float:
        if self.objective is None or self.baseline_objective is None:
            return 0.0
        return self.baseline_objective - self.objective


def _bay_weights(prob_info: dict) -> list[float]:
    """utils.py's u_j = (mean bay area) / (W_j * H_j)."""
    areas = [float(b["width"]) * float(b["height"]) for b in prob_info["bays"]]
    mean_area = sum(areas) / len(areas)
    return [mean_area / a for a in areas]


def _objective_blame(
    prob_info: dict,
    placements: dict,
    result: dict,
    *,
    scale: float,
) -> dict[int, float]:
    """Split the priority push across obj1/obj2/obj3 by weighted share.

    The dispatch order does not only decide *when* a block enters -- the
    constructor picks its bay in that same pass, so the order also decides the
    assignment, and therefore obj2 and obj3 outright.  A credit rule that only
    reacts to tardiness is blind on any instance whose obj1 is already 0, and
    actively harmful when chasing the last unit of obj1 costs more obj2/obj3
    than it saves (prob_20: obj1 2 -> 0 but the objective got worse).

    Returns a delta per block; negative dispatches earlier.
    """

    blocks = prob_info["blocks"]
    weights = prob_info["weights"]
    obj1 = float(result.get("obj1", 0.0))
    obj2 = float(result.get("obj2", 0.0))
    obj3 = float(result.get("obj3", 0.0))
    c1 = float(weights["w1"]) * obj1
    c2 = float(weights["w2"]) * obj2
    c3 = float(weights["w3"]) * obj3
    total = c1 + c2 + c3
    delta: dict[int, float] = {bid: 0.0 for bid in placements}
    if total <= 0.0:
        return delta

    # obj1: late blocks earlier, blocks with slack that were in their way later.
    if c1 > 0.0:
        strength = scale * c1 / total
        late_by_block = {}
        for bid, placement in placements.items():
            late = placement.exit_time - int(blocks[bid]["due_date"])
            if late > 0:
                late_by_block[bid] = late
        worst = max(late_by_block.values(), default=0)
        if worst > 0:
            by_bay: dict[int, list[int]] = {}
            for bid, placement in placements.items():
                by_bay.setdefault(placement.bay_id, []).append(bid)
            for bid, late in late_by_block.items():
                share = strength * late / worst
                delta[bid] -= share
                placement = placements[bid]
                release = int(blocks[bid]["release_time"])
                if placement.entry_time <= release:
                    continue
                occupiers = [
                    other
                    for other in by_bay.get(placement.bay_id, ())
                    if other != bid
                    and placements[other].entry_time < placement.entry_time
                    and placements[other].exit_time > release
                    and placements[other].exit_time <= int(blocks[other]["due_date"])
                ]
                if occupiers:
                    each = share / len(occupiers)
                    for other in occupiers:
                        delta[other] += each

    # obj3: a block in a bay it did not prefer needs to pick earlier.
    if c3 > 0.0:
        strength = scale * c3 / total
        losses = {}
        for bid, placement in placements.items():
            prefs = blocks[bid]["bay_preferences"]
            loss = max(prefs) - prefs[placement.bay_id]
            if loss > 0:
                losses[bid] = float(loss)
        worst = max(losses.values(), default=0.0)
        if worst > 0.0:
            for bid, loss in losses.items():
                delta[bid] -= strength * loss / worst

    # obj2: obj2 is the worst *pairwise* area-weighted workload gap, so only the
    # two extreme bays matter.  Push the heavy bay's blocks later; they get
    # re-picked once the lighter bay is the cheaper option.
    if c2 > 0.0 and len(prob_info["bays"]) > 1:
        u = _bay_weights(prob_info)
        loads = [0.0] * len(u)
        for bid, placement in placements.items():
            loads[placement.bay_id] += float(blocks[bid]["workload"])
        weighted = [u[j] * loads[j] for j in range(len(u))]
        heavy = max(range(len(u)), key=lambda j: weighted[j])
        light = min(range(len(u)), key=lambda j: weighted[j])
        if heavy != light:
            strength = scale * c2 / total
            for bid, placement in placements.items():
                if placement.bay_id == heavy:
                    delta[bid] += strength
                elif placement.bay_id == light:
                    delta[bid] -= strength

    return delta


def _build(
    prob_info: dict,
    policy: Any,
    *,
    deadline: float,
    ranks: dict[int, int] | None,
    probes: int,
    orientation_limit: int,
    target_bay_ids: dict[int, int] | None = None,
    builder: Any = None,
) -> dict | None:
    build = build_fast_dense_bitset_schedule if builder is None else builder
    kwargs: dict[str, Any] = {}
    if ranks is not None:
        kwargs["target_start_times"] = ranks
        kwargs["target_order_weight"] = 1.0
    placement_policy = policy.placement_policy
    if target_bay_ids is not None:
        # Development-only composition: search the dispatch order *inside* a
        # fixed global assignment basin.  Existing callers omit this argument,
        # so the production search arm retains its exact placement policy.
        kwargs["target_bay_ids"] = target_bay_ids
        placement_policy = "target_bay"
    schedule = build(
        prob_info,
        deadline=deadline,
        empty_state_lookahead=0,
        order_policy=policy.order_policy,
        placement_policy=placement_policy,
        objective_aware_bays=policy.objective_aware_bays,
        polygon_overflow_probes=probes,
        polygon_probe_policy=policy.polygon_probe_policy,
        polygon_orientation_limit=orientation_limit,
        polygon_vertex_contacts=policy.polygon_vertex_contacts,
        polygon_candidate_mode=policy.polygon_candidate_mode,
        interior_predicate=policy.interior_predicate,
        candidate_breadth_probes=policy.candidate_breadth_probes,
        third_orientation_max_aspect=(
            None
            if orientation_limit != policy.polygon_orientation_limit
            else policy.third_orientation_max_aspect
        ),
        **kwargs,
    )
    return placements_to_solution(schedule.placements)


def search_priority_order(
    prob_info: dict,
    *,
    deadline: float,
    search_probes: int = 0,
    final_probes: int | None = None,
    orientation_limit: int = 4,
    bump: float = 1.0,
    decay: float = 0.02,
    max_iterations: int = 400,
    final_reserve_seconds: float = 0.0,
    final_orientation_limit: int | None = None,
    credit_mode: str = "squeaky",
    final_candidates: int = 1,
    policy: Any = None,
    seed: int | None = None,
    initial_jitter: float = 0.0,
    jitter_order: str = "priority",
    initial_ranks: dict[int, int] | None = None,
    fix_prefix_fraction: float = 0.0,
    target_bay_ids: dict[int, int] | None = None,
    builder: Any = None,
    candidate_validation: str = "official",
) -> PrioritySearchResult:
    """Search the dispatch order; rebuild the winner at full depth.

    ``final_reserve_seconds`` is carved out before the search starts.  The first
    run proved why: the search consumed all 180s, the deep rebuild never ran, and
    the order gain (-19%) could not be combined with the depth gain, so the
    result stayed above production even though the order itself was better.
    Budget is allocated, never competed for.
    """

    if candidate_validation not in {"official", "objective_screen"}:
        raise ValueError(
            "candidate_validation must be official or objective_screen"
        )
    started = time.monotonic()
    # Objective-screen mode verifies only retained finalists, so reserve one
    # short checker window even when the caller did not request a deep rebuild.
    verification_reserve = (
        1.0 if candidate_validation == "objective_screen" else 0.0
    )
    search_deadline = deadline - max(
        verification_reserve,
        max(0.0, float(final_reserve_seconds)),
    )
    # ``policy`` must be injectable.  Re-selecting it here from the *remaining*
    # budget silently changed two things the caller had already fixed: a child
    # given the parent's EDD/orientation-3 policy re-derived ATC/orientation-2
    # from its shorter window, so the arm was measuring an order-policy and
    # orientation change as well as a dispatch-order change.  Only the depth
    # survived, because the caller passes ``final_probes`` explicitly.
    if policy is None:
        policy = select_gb5_v2_selection(
            prob_info, max(1.0, deadline - started)
        ).policy
    blocks = prob_info["blocks"]
    n = len(blocks)
    normalized_initial_ranks: dict[int, int] | None = None
    if initial_ranks is not None:
        if type(initial_ranks) is not dict or any(
            type(block_id) is not int
            or type(rank) is not int
            for block_id, rank in initial_ranks.items()
        ):
            raise TypeError("initial_ranks must be a dict[int, int] or None")
        if set(initial_ranks) != set(range(n)) or set(initial_ranks.values()) != set(
            range(n)
        ):
            raise ValueError("initial_ranks must be a complete rank permutation")
        normalized_initial_ranks = dict(initial_ranks)
    checker_calls = 0
    build_failures = 0
    screened_candidates = 0

    # Baseline: the production order at search depth, so comparisons during the
    # search are like-for-like.
    try:
        base_solution = _build(
            prob_info,
            policy,
            deadline=search_deadline,
            ranks=normalized_initial_ranks,
            probes=search_probes,
            orientation_limit=orientation_limit,
            target_bay_ids=target_bay_ids,
            builder=builder,
        )
    except Exception:
        base_solution = None
    if base_solution is None:
        return PrioritySearchResult(
            source=P3_PRIORITY_SEARCH_SOURCE,
            solution=None,
            objective=None,
            obj1=None,
            baseline_objective=None,
            baseline_obj1=None,
            iterations=0,
            improvements=0,
            best_iteration=-1,
            search_depth=search_probes,
            final_depth=final_probes if final_probes is not None else -1,
            checker_calls=checker_calls,
            build_failures=1,
            elapsed=time.monotonic() - started,
            stopped_by="BASE_BUILD_FAILED",
        )
    base_outcome = validate_solution(prob_info, base_solution)
    checker_calls += 1
    if not base_outcome.feasible or base_outcome.objective is None:
        return PrioritySearchResult(
            source=P3_PRIORITY_SEARCH_SOURCE,
            solution=None,
            objective=None,
            obj1=None,
            baseline_objective=None,
            baseline_obj1=None,
            iterations=0,
            improvements=0,
            best_iteration=-1,
            search_depth=search_probes,
            final_depth=final_probes if final_probes is not None else -1,
            checker_calls=checker_calls,
            build_failures=build_failures,
            elapsed=time.monotonic() - started,
            stopped_by="BASE_INFEASIBLE",
        )

    # Priority vector: lower value dispatches earlier.  Seeded from the order the
    # production policy itself produced, so iteration 0 reproduces it.
    placements = solution_to_placements(base_solution)
    objective_screen_enabled = candidate_validation == "objective_screen"
    if objective_screen_enabled:
        try:
            predicted_base = objective_components_from_placements(
                prob_info,
                placements,
            )
            if predicted_base["objective"] != float(base_outcome.objective):
                objective_screen_enabled = False
        except Exception:
            objective_screen_enabled = False
    order = sorted(placements, key=lambda bid: (placements[bid].entry_time, bid))
    priority = (
        {bid: float(rank) for rank, bid in enumerate(order)}
        if normalized_initial_ranks is None
        else {
            block_id: float(rank)
            for block_id, rank in normalized_initial_ranks.items()
        }
    )
    # Multi-start: the squeaky trajectory is deterministic given its seed vector,
    # so a single run explores exactly one basin.  prob_26 at production depth
    # reached obj1 640 by iteration 16 and then spent 96 more iterations to gain
    # 2 -- iteration count is not the constraint, so the open question is whether
    # a *different* starting vector lands lower.  Jitter is expressed in rank
    # units so it is comparable across instance sizes.
    if jitter_order not in {"priority", "block_id", "lexical_block_id"}:
        raise ValueError(
            "jitter_order must be priority, block_id, or lexical_block_id"
        )
    if initial_jitter > 0.0:
        import random as _random

        rng = _random.Random(seed)
        span = initial_jitter * max(1, n)
        # A dict's insertion order is not part of a rank vector's mathematical
        # value.  Before this option existed, serialising the same ranks with
        # sorted JSON keys silently assigned the same seeded random draws to
        # different blocks.  Keep the legacy priority order as the default, but
        # make every alternative explicit and reproducible across process and
        # file boundaries.
        if jitter_order == "block_id":
            jitter_blocks = sorted(priority)
        elif jitter_order == "lexical_block_id":
            jitter_blocks = sorted(priority, key=lambda block_id: str(block_id))
        else:
            jitter_blocks = list(priority)
        for bid in jitter_blocks:
            priority[bid] += rng.uniform(-span, span)

    # 접미 재유도: 앞 k 개의 순서를 고정하고 그 뒤만 섭동한다.
    #
    # 열 개의 연산자가 완성된 레이아웃을 수정하려다 실패했고(마지막은 sparrow 식
    # 샘플링 분리 -- 늦은 블록의 진입 시점에 이동 가능한 거주 블록이 0~5개뿐),
    # 남은 것은 레이아웃을 다시 유도하는 것뿐이다.  전체 재유도는 이미 작동하지만
    # 궤적 하나에 갇히고, 무작위 재시작은 좋은 접두사를 잃어 7궤적 중 6개가 더
    # 나빴다.  접두사를 고정하면 그 부분의 배치는 생성자가 결정론적으로 재현하므로
    # 잃지 않고, 섭동이 지각이 몰려 있는 접미로만 향한다(prob_38 의 최대 지각
    # 블록들은 entry 94~109 인데 release 는 8~20).
    frozen: set[int] = set()
    if fix_prefix_fraction > 0.0:
        cut = int(len(order) * min(1.0, fix_prefix_fraction))
        frozen = set(order[:cut])

    best_solution = base_solution
    best_objective = float(base_outcome.objective)
    best_obj1 = float((base_outcome.result or {}).get("obj1", 0.0))
    best_iteration = 0
    best_ranks: dict[int, int] | None = (
        None
        if normalized_initial_ranks is None
        else dict(normalized_initial_ranks)
    )
    shortlist: list[
        tuple[float, int, dict[int, int], dict, float]
    ] = []
    current = base_solution
    current_placements = placements
    current_result = dict(base_outcome.result or {})
    search_best_objective = best_objective
    improvements = 0
    iterations = 0
    stopped_by = "EXHAUSTED"

    while iterations < max_iterations:
        if time.monotonic() >= search_deadline:
            stopped_by = "SEARCH_BUDGET"
            break
        iterations += 1

        # Squeaky wheel: late blocks demand to be served earlier.  Everyone else
        # relaxes slightly so the vector does not saturate.
        #
        # ``blame`` additionally pushes the *occupiers* later.  The sweep
        # decomposition showed 0/120 tardy blocks could enter at release
        # anywhere, so pulling a late block forward alone cannot help -- the bay
        # is full.  Something with slack has to move out of the way, and that is
        # the 3-6 block coordinated move the gap histograms called for.
        if credit_mode == "objective":
            deltas = _objective_blame(
                prob_info,
                current_placements,
                current_result,
                scale=bump * n * 0.5,
            )
            if not any(deltas.values()):
                stopped_by = "NO_SIGNAL"
                break
            for bid, d in deltas.items():
                priority[bid] += d
            ranks = {
                bid: rank
                for rank, bid in enumerate(
                    sorted(priority, key=lambda b: (priority[b], b))
                )
            }
        else:
            ranks = None

        any_late = credit_mode == "objective"
        late_by_block: dict[int, int] = {}
        for bid, placement in (
            () if credit_mode == "objective" else current_placements.items()
        ):
            due = int(blocks[bid]["due_date"])
            late = max(0, placement.exit_time - due)
            if bid in frozen:
                continue
            if late > 0:
                priority[bid] -= bump * late
                late_by_block[bid] = late
                any_late = True
            else:
                priority[bid] += decay

        if credit_mode == "blame" and late_by_block:
            by_bay: dict[int, list[int]] = {}
            for bid, placement in current_placements.items():
                by_bay.setdefault(placement.bay_id, []).append(bid)
            for bid, late in late_by_block.items():
                placement = current_placements[bid]
                release = int(blocks[bid]["release_time"])
                if placement.entry_time <= release:
                    continue  # not waiting for space; nobody to blame
                occupiers = [
                    other
                    for other in by_bay.get(placement.bay_id, ())
                    if other != bid
                    and current_placements[other].entry_time < placement.entry_time
                    and current_placements[other].exit_time > release
                    and current_placements[other].exit_time
                    <= int(blocks[other]["due_date"])
                ]
                if not occupiers:
                    continue
                share = bump * late / len(occupiers)
                for other in occupiers:
                    if other not in frozen:
                        priority[other] += share
        if not any_late:
            stopped_by = "NO_TARDINESS"
            break

        ranks = {
            bid: rank
            for rank, bid in enumerate(sorted(priority, key=lambda b: (priority[b], b)))
        }
        try:
            candidate = _build(
                prob_info,
                policy,
                deadline=search_deadline,
                ranks=ranks,
                probes=search_probes,
                orientation_limit=orientation_limit,
                target_bay_ids=target_bay_ids,
                builder=builder,
            )
        except Exception:
            build_failures += 1
            continue
        if candidate is None:
            build_failures += 1
            continue
        candidate_placements = solution_to_placements(candidate)
        if objective_screen_enabled:
            try:
                candidate_result = objective_components_from_placements(
                    prob_info,
                    candidate_placements,
                )
                candidate_objective = float(candidate_result["objective"])
                candidate_obj1 = float(candidate_result["obj1"])
                screened_candidates += 1
            except Exception:
                build_failures += 1
                continue
        else:
            outcome = validate_solution(prob_info, candidate)
            checker_calls += 1
            if not outcome.feasible or outcome.objective is None:
                build_failures += 1
                continue
            candidate_result = dict(outcome.result or {})
            candidate_objective = float(outcome.objective)
            candidate_obj1 = float(candidate_result.get("obj1", 0.0))
        current = candidate
        current_placements = candidate_placements
        current_result = candidate_result
        # Keep the top-K orders, not just the best one.  A deep rebuild costs
        # ~17s against ~0.8s for a search iteration, so several fit in the
        # reserve -- and the depth-0 winner is not always the depth-N winner
        # (prob_26 attenuated from -19% at depth 0 to -2% at depth 128).
        shortlist.append(
            (
                candidate_objective,
                iterations,
                dict(ranks),
                candidate,
                candidate_obj1,
            )
        )
        shortlist.sort(key=lambda row: row[0])
        del shortlist[max(1, final_candidates) :]
        if candidate_objective < search_best_objective:
            search_best_objective = candidate_objective
            improvements += 1
            if not objective_screen_enabled:
                best_solution = candidate
                best_objective = candidate_objective
                best_obj1 = candidate_obj1
                best_iteration = iterations
                best_ranks = ranks

    # Rebuild the winning order at full depth, if a deeper depth was asked for.
    # This is the step the first measurement never reached: the order gain is
    # only worth anything if it survives production polygon depth.
    final_depth = search_probes
    deep_objective: float | None = None
    deep_obj1: float | None = None
    deep_solution: dict | None = None
    deep_iteration: int | None = None
    deep_ranks: dict[int, int] | None = None
    verified_finalists: list[PrioritySearchFinalist] = []
    if final_probes is not None and final_probes != search_probes and shortlist:
        deep_olim = (
            policy.polygon_orientation_limit
            if final_orientation_limit is None
            else final_orientation_limit
        )
        # Cost the first rebuild, then only start another if one more fits.
        for _, cand_iteration, cand_ranks, _, _ in shortlist:
            now = time.monotonic()
            if now >= deadline:
                break
            try:
                deep = _build(
                    prob_info,
                    policy,
                    deadline=deadline,
                    ranks=cand_ranks,
                    probes=final_probes,
                    orientation_limit=deep_olim,
                    target_bay_ids=target_bay_ids,
                    builder=builder,
                )
            except Exception:
                build_failures += 1
                continue
            spent = time.monotonic() - now
            if deep is None:
                build_failures += 1
                continue
            deep_outcome = validate_solution(prob_info, deep)
            checker_calls += 1
            if not deep_outcome.feasible or deep_outcome.objective is None:
                build_failures += 1
                continue
            final_depth = final_probes
            value = float(deep_outcome.objective)
            verified_finalists.append(
                PrioritySearchFinalist(
                    iteration=cand_iteration,
                    depth=final_probes,
                    objective=value,
                    obj1=float((deep_outcome.result or {}).get("obj1", 0.0)),
                    ranks=dict(cand_ranks),
                    solution=deep,
                )
            )
            if deep_objective is None or value < deep_objective:
                deep_objective = value
                deep_obj1 = float((deep_outcome.result or {}).get("obj1", 0.0))
                deep_solution = deep
                deep_iteration = cand_iteration
                deep_ranks = dict(cand_ranks)
            if value < best_objective:
                best_solution = deep
                best_objective = value
                best_obj1 = float((deep_outcome.result or {}).get("obj1", 0.0))
                best_iteration = cand_iteration
                best_ranks = dict(cand_ranks)
            if time.monotonic() + spent >= deadline:
                break
    elif objective_screen_enabled:
        # Exploration used the exact objective formula only.  Promotion still
        # belongs exclusively to the unchanged official checker.  Candidates
        # are already sorted, so the first feasible one is the only one that can
        # improve the safe baseline; later rows are retained as breeding elites
        # only while the reserved checker window remains.
        for value, cand_iteration, cand_ranks, candidate, obj1 in shortlist:
            if time.monotonic() >= deadline:
                break
            outcome = validate_solution(prob_info, candidate)
            checker_calls += 1
            if not outcome.feasible or outcome.objective is None:
                build_failures += 1
                continue
            official_value = float(outcome.objective)
            official_obj1 = float((outcome.result or {}).get("obj1", 0.0))
            verified_finalists.append(
                PrioritySearchFinalist(
                    iteration=cand_iteration,
                    depth=search_probes,
                    objective=official_value,
                    obj1=official_obj1,
                    ranks=dict(cand_ranks),
                    solution=candidate,
                )
            )
            if official_value < best_objective:
                best_solution = candidate
                best_objective = official_value
                best_obj1 = official_obj1
                best_iteration = cand_iteration
                best_ranks = dict(cand_ranks)
    else:
        verified_finalists.extend(
            PrioritySearchFinalist(
                iteration=cand_iteration,
                depth=search_probes,
                objective=value,
                obj1=obj1,
                ranks=dict(cand_ranks),
                solution=candidate,
            )
            for value, cand_iteration, cand_ranks, candidate, obj1 in shortlist
        )

    verified_finalists.sort(
        key=lambda candidate: (
            candidate.objective,
            candidate.obj1,
            candidate.iteration,
        )
    )

    return PrioritySearchResult(
        source=P3_PRIORITY_SEARCH_SOURCE,
        solution=best_solution,
        objective=best_objective,
        obj1=best_obj1,
        baseline_objective=float(base_outcome.objective),
        baseline_obj1=float((base_outcome.result or {}).get("obj1", 0.0)),
        iterations=iterations,
        improvements=improvements,
        best_iteration=best_iteration,
        search_depth=search_probes,
        final_depth=final_depth,
        checker_calls=checker_calls,
        build_failures=build_failures,
        elapsed=time.monotonic() - started,
        stopped_by=stopped_by,
        best_ranks=best_ranks,
        deep_objective=deep_objective,
        deep_obj1=deep_obj1,
        deep_solution=deep_solution,
        deep_iteration=deep_iteration,
        deep_ranks=deep_ranks,
        finalists=tuple(verified_finalists),
        candidate_validation=candidate_validation,
        objective_screen_enabled=objective_screen_enabled,
        screened_candidates=screened_candidates,
    )


__all__ = [
    "P3_PRIORITY_SEARCH_SOURCE",
    "PrioritySearchFinalist",
    "PrioritySearchResult",
    "search_priority_order",
]
