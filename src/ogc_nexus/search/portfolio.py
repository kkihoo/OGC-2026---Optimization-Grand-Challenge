"""Four-core portfolio over assignment targets and dispatch-order policies.

The parent builds and validates the baseline arm. Worker failures are isolated,
and only officially verified strict improvements can replace the incumbent.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.geometry.polygon import build_fast_dense_bitset_schedule
from ogc_nexus.construction.dense_polygon import select_gb5_v2_selection
from ogc_nexus.validation.official import validate_solution
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements

from ogc_nexus.geometry.kernel_polygon import (
    dense_builder,
    resolve_dense_builder,
)
from ogc_nexus.optimization.assignment import solve_assignment_target
from ogc_nexus.search.priority import search_priority_order
from ogc_nexus.repair.target import misplaced_blocks


P3_ARM_PORTFOLIO_SOURCE = "NEXUS_V4_ARM_PORTFOLIO"

# The evaluation sandbox allows four cores; never exceed it.
SERVER_CORE_CAP = 4

# Sentinel target for the dispatch-order search arm.  It is not an
# assignment target, so it never goes through ``solve_assignment_target``.
SEARCH_ARM_TARGET = "search"


_kernel_builder = resolve_dense_builder

# Fraction of the remaining window one arm may need before the lane declines to
# start the pool at all.
POOL_HEADROOM = 1.6


@dataclass(frozen=True, slots=True)
class ArmSpec:
    """One immutable assignment-target and dispatch-order arm."""

    target: str  # "off", "search", or an assignment target label
    order_policy: str | None = None  # None keeps the selected base policy

    @property
    def label(self) -> str:
        suffix = "" if self.order_policy is None else f"/{self.order_policy}"
        return f"{self.target}{suffix}"


def _parse_target(key: str) -> tuple[str, float | None]:
    if "@" not in key:
        return key, None
    mode, _, raw = key.partition("@")
    return mode, float(raw)


# Breadth over both axes.  Order-policy arms exist because ATC ordering is a
# tardiness heuristic and this family reaches obj1 = 0, where it carries no
# information; the alternatives were never tried inside one flow.
DEFAULT_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("off"),
    ArmSpec("balance@0.25"),
    ArmSpec("balance@0.1"),
    ArmSpec("capacity"),
    ArmSpec("balance@0.5"),
    ArmSpec("balance@0.05"),
    ArmSpec("balance@0.15"),
    ArmSpec("balance@0.35"),
    ArmSpec("balance@0.75"),
    ArmSpec("balance@1.0"),
    ArmSpec("pure"),
    ArmSpec("balance@0.25", "edd"),
    ArmSpec("balance@0.25", "slack"),
    ArmSpec("balance@0.1", "edd"),
    ArmSpec("balance@0.1", "slack"),
    ArmSpec("capacity", "edd"),
    ArmSpec("off", "edd"),
    ArmSpec("off", "slack"),
    ArmSpec("off", "mdd"),
    ArmSpec("off", "spt"),
)


def build_arm_grid(
    targets: tuple[str, ...],
    orders: tuple[str | None, ...],
) -> tuple[ArmSpec, ...]:
    """Cross assignment targets with order policies, production arm first.

    The first smoke run showed the two axes compose: on prob_16 the winner was
    ``balance@0.25`` combined with ``edd`` (110,506) rather than either the same
    target under the production ``atc`` order (117,688) or the unguided build
    (159,327).  A full cross is affordable because one arm costs about 0.8
    seconds and four cores are available.

    **Order matters as much as membership.**  On an instance where only a few
    arm slots fit, the emission order decides which arms ever run.  Nesting
    orders inside targets put all five ``off`` variants first, so prob_31 --
    which affords nine arms -- spent five slots on unguided order policies and
    never reached ``balance@0.05``, the arm that produces 9,718,853.  The total
    regressed 1,070,267 on that instance alone, with the same arm count, the
    same wall clock and no repair involved.

    So the grid is emitted order-major: every target under the production order
    first, then every target under the next order.  The first ``len(targets)``
    arms therefore cover distinct targets, which is the structural axis.
    """

    specs: list[ArmSpec] = [ArmSpec("off")]
    for order in orders:
        for target in targets:
            spec = ArmSpec(target, order)
            if spec not in specs:
                specs.append(spec)
    return tuple(specs)


WIDE_TARGETS: tuple[str, ...] = (
    "off",
    "capacity",
    "pure",
    "balance@0.05",
    "balance@0.1",
    "balance@0.15",
    "balance@0.25",
    "balance@0.35",
    "balance@0.5",
    "balance@0.75",
    "balance@1.0",
)

WIDE_ORDERS: tuple[str | None, ...] = (None, "edd", "slack", "mdd", "spt")

WIDE_ARMS: tuple[ArmSpec, ...] = build_arm_grid(WIDE_TARGETS, WIDE_ORDERS)

# The dispatch-order search must start with the first pooled slot because it
# consumes the whole search window. Remaining V4 arms vary assignment targets
# and order policies; unused orientation/depth experiments were removed.
SEARCH_ARMS: tuple[ArmSpec, ...] = (ArmSpec(SEARCH_ARM_TARGET),)

WIDE_SEARCH_ARMS: tuple[ArmSpec, ...] = (
    WIDE_ARMS[:1] + SEARCH_ARMS + WIDE_ARMS[1:]
)


@dataclass(frozen=True, slots=True)
class PortfolioArmOutcome:
    """One executed, skipped, or failed arm."""

    label: str
    status: str
    objective: float | None
    obj1: float | None
    obj2: float | None
    obj3: float | None
    seconds: float


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    """Best official-verified solution over the executed arms."""

    source: str
    solution: dict | None
    best_label: str | None
    best_objective: float | None
    best_assignment: tuple[int, ...] | None
    guided_solution: dict | None
    guided_objective: float | None
    guided_label: str | None
    guided_assignment: tuple[int, ...] | None
    guided_candidates: tuple[tuple[float, str, dict, tuple[int, ...]], ...]
    recoverable: dict[str, float]
    arms: tuple[PortfolioArmOutcome, ...]
    targets: dict[str, dict[str, Any]]
    workers: int
    elapsed: float

    def best_target_bay_ids(self) -> dict[int, int] | None:
        """Target map behind the winning arm, or None when it was unguided."""

        if self.best_assignment is None:
            return None
        return {index: bay for index, bay in enumerate(self.best_assignment)}

    def top_guided(
        self, count: int
    ) -> tuple[tuple[float, str, dict, tuple[int, ...]], ...]:
        """Guided candidates worth repairing, most promising first.

        Ranking by pre-repair objective is the wrong signal, twice measured.  A
        better construction can be *less* repairable, because it already consumed
        the easy target recoveries: prob_16's wide run found 104,210 versus
        110,506 pre-repair and still finished worse after repair (87,845 versus
        84,984).  Widening to three candidates fixed prob_10 but not prob_16,
        because the arm that repairs best (110,506) does not even rank top-3 by
        objective among 55 arms.

        So the list interleaves two rankings: pre-repair objective, and the
        optimistic post-repair objective ``objective - weighted misplaced loss``.
        The second is computable without any geometry -- it compares the realized
        bays against the target -- and it is deliberately optimistic, assuming
        every misplaced block returns.  Neither ranking is correct alone; taking
        both covers the inversions each one causes.
        """

        limit = max(0, int(count))
        if not limit:
            return ()
        by_objective = list(self.guided_candidates)
        by_upside = sorted(
            self.guided_candidates,
            key=lambda row: row[0] - self.recoverable.get(row[1], 0.0),
        )
        merged: list[tuple[float, str, dict, tuple[int, ...]]] = []
        seen: set[str] = set()
        families: set[str] = set()
        # One candidate per target family.  Measured on prob_16: the three
        # candidates offered were balance@0.35/edd, /slack and /spt -- the same
        # assignment target under three order policies, so repairing all three
        # tested nearly the same layout three times.  The structural axis is the
        # target, not the order.
        for allow_repeat_family in (False, True):
            for index in range(len(self.guided_candidates)):
                for source in (by_objective, by_upside):
                    if index >= len(source):
                        continue
                    row = source[index]
                    if row[1] in seen:
                        continue
                    family = row[1].split("/", 1)[0]
                    if not allow_repeat_family and family in families:
                        continue
                    seen.add(row[1])
                    families.add(family)
                    merged.append(row)
                    if len(merged) >= limit:
                        return tuple(merged)
        return tuple(merged)

    def guided_target_bay_ids(self) -> dict[int, int] | None:
        """Target map behind the best *guided* arm.

        The best pre-repair arm is not the best post-repair arm.  On prob_11 the
        unguided ``off/spt`` arm wins at 135,037 and admits no repair, while the
        guided ``balance@0.25`` arm is worse at 136,514 and repairs to 121,975.
        Phase C therefore needs the best guided candidate, not merely the best
        one, and the caller keeps whichever ends up lower.
        """

        if self.guided_assignment is None:
            return None
        return {index: bay for index, bay in enumerate(self.guided_assignment)}


# Fork payload.  Set in the parent immediately before the pool is created so
# children inherit it by copy-on-write instead of unpickling per task.
_FORK: dict[str, Any] = {}


def _search_one(
    row: dict[str, Any],
    prob_info: dict,
    policy: Any,
    deadline: float,
    started: float,
) -> dict[str, Any]:
    """Arm body for the dispatch-order search.

    Every other arm is one build; this one is a loop of builds, so it holds its
    pool slot for the whole window.  That is the point -- on prob_27/31/39 the
    serial lane gave the search 0 iterations because the depth ladder spent the
    budget first, while the same search at 240s was worth -2.01% to -6.99%.

    The reserve is a fraction rather than a measured cost because the child has
    no cheap way to price a deep rebuild before doing one; 35% covered the
    observed ratio (prob_31 at 60s: ~17s rebuild against a ~55s window).
    """

    # A return margin, because an arm that finishes *at* the deadline is an arm
    # whose result is thrown away.  Every other arm is one build and returns
    # well before the collection deadline; this one runs until told to stop, so
    # on prob_38 -- where a single build costs ~35s and the pool is deadline
    # bound anyway -- it ran to the deadline, the parent terminated the pool,
    # and the arm came back ABSENT with nothing collected at all.
    window = deadline - time.monotonic()
    return_by = deadline - max(2.0, window * 0.08)

    # Search at PRODUCTION depth when the Cython kernel can pay for it.
    #
    # ``search_probes=0`` was never a choice about search quality -- it was a
    # price. At shapely prices one production-depth build costs 15-50s on the
    # obj1-dominated profiles, so a deep lane bought 5 iterations and the arm had
    # to rank orders on a depth-0 proxy instead. Measured cost of that proxy on
    # prob_26 (window 350s, single process, official checker, reproduced 3x):
    #
    #   depth-0 search, top-1 deep rebuild   11,060,204  obj1 767  400 iters
    #   depth-0 search, top-4+ deep rebuild  10,037,573  obj1 685  228 iters
    #   PRODUCTION-depth search (kernel)      9,322,276  obj1 638   91 iters
    #
    # and on prob_31: 9,714,163 / obj1 493 -> 8,931,233 / obj1 425 (-8.06%).
    # The kernel is byte-identical to the shapely path -- 40/40 instances return
    # the same solution SHA-256 -- at 4.2-6.9x on every profile whose build
    # exceeds 5s, so this changes the arm's *fidelity*, not its semantics.
    #
    # When the search depth already equals ``final_probes`` there is no separate
    # deep rebuild to do (``search_priority_order`` skips it), and none is
    # needed: ``keep_best`` is itself a production-depth, checker-validated
    # build. The depth-0 path keeps ``final_candidates=4`` because the proxy
    # ranking is a weak predictor of the deep objective and top-1 is a lottery;
    # 4/8/16/32 all measured identically, so 4 is the knee.
    kernel_build = _kernel_builder()
    deep_search = kernel_build is not None

    def run(mode: str) -> Any:
        window = return_by - time.monotonic()
        if window <= 0.0:
            return None
        return search_priority_order(
            prob_info,
            deadline=return_by,
            search_probes=(
                policy.polygon_overflow_probes if deep_search else 0
            ),
            final_probes=policy.polygon_overflow_probes,
            # A limit of 4 silently disables ``third_orientation_max_aspect``
            # (see ``_build``), which is part of the production profile, so the
            # deep lane must use the policy's own limit to stay like-for-like.
            orientation_limit=(
                policy.polygon_orientation_limit if deep_search else 4
            ),
            final_reserve_seconds=(
                2.0 if deep_search else max(2.0, window * 0.35)
            ),
            final_candidates=1 if deep_search else 4,
            credit_mode=mode,
            # The parent's policy, not one the child re-derives from its own
            # shorter window: otherwise this arm quietly varies order policy and
            # orientation too, and stops being a dispatch-order experiment.
            policy=policy,
            builder=kernel_build,
        )

    if return_by - time.monotonic() <= 0.0:
        row["status"] = "SKIPPED_DEADLINE"
        return row
    try:
        # Squeaky only.  Handing the rest of the window to the objective credit
        # rule when squeaky exits on NO_TARDINESS was measured on all sixteen
        # public instances that stop that way: 0 wins, 78,546,344 unchanged.
        # The slot stays idle on those rather than pretending otherwise.
        result = run("squeaky")
    except Exception as exc:
        row["status"] = f"ERROR {type(exc).__name__}"
        row["seconds"] = time.monotonic() - started
        return row
    if result is None:
        row["status"] = "SKIPPED_DEADLINE"
        row["seconds"] = time.monotonic() - started
        return row

    row["seconds"] = time.monotonic() - started
    # Which field is comparable to the other arms depends on the search depth.
    #
    # On the depth-0 path the search's own keep-best may be a depth-0 build, which
    # is a different animal (prob_1: d0 12,529 vs d128 46,755), so only the deep
    # rebuild may be returned. But when the search already ran AT production depth
    # there is no separate rebuild to do -- ``search_priority_order`` skips it when
    # ``search_probes == final_probes`` -- and ``objective``/``solution`` are
    # themselves production-depth, officially validated builds.
    #
    # Reading only ``deep_objective`` in that case silently discarded the whole
    # arm: measured on the wired entry, prob_26 and prob_39 came back with the
    # unguided arm winning and zero gain even though the same search standalone
    # reached 9,322,276 / obj1 638 on prob_26.
    if deep_search:
        objective, obj1, solution = (
            result.objective,
            result.obj1,
            result.solution,
        )
    else:
        objective, obj1, solution = (
            result.deep_objective,
            result.deep_obj1,
            result.deep_solution,
        )
    if objective is None or solution is None:
        row["status"] = f"SEARCH_{result.stopped_by}"
        return row
    row["status"] = "OK"
    row["objective"] = float(objective)
    row["obj1"] = obj1
    row["solution"] = solution
    row["iterations"] = result.iterations
    row["improvements"] = result.improvements
    return row


def _build_one(spec_index: int) -> dict[str, Any]:
    """Child entry: build one arm and validate it officially."""

    started = time.monotonic()
    spec: ArmSpec = _FORK["specs"][spec_index]
    prob_info: dict = _FORK["prob_info"]
    policy = _FORK["policy"]
    deadline: float = _FORK["deadline"]
    targets: dict[str, tuple[int, ...] | None] = _FORK["targets"]

    row: dict[str, Any] = {
        "index": spec_index,
        "label": spec.label,
        "status": "UNKNOWN",
        "objective": None,
        "obj1": None,
        "obj2": None,
        "obj3": None,
        "solution": None,
        "seconds": 0.0,
    }
    if time.monotonic() >= deadline:
        row["status"] = "SKIPPED_DEADLINE"
        return row

    if spec.target == SEARCH_ARM_TARGET:
        return _search_one(
            row,
            prob_info,
            policy,
            _FORK.get("search_deadline", deadline),
            started,
        )

    kwargs: dict[str, Any] = {}
    placement_policy = policy.placement_policy
    if spec.target != "off":
        assignment = targets.get(spec.target)
        if assignment is None:
            row["status"] = "NO_TARGET"
            row["seconds"] = time.monotonic() - started
            return row
        kwargs["target_bay_ids"] = {i: bay for i, bay in enumerate(assignment)}
        placement_policy = "target_bay"

    try:
        # Kernel prices, audited byte-identical (40/40 identical solution
        # SHA-256 on the public set).  Pooled arms and arm zero both paid shapely
        # prices until now, which is why prob_38 completed 1 arm of 1 at a 180s
        # limit and why orientation-8 arms had to be skipped below 180s
        # (prob_33: 38s -> 102s at shapely prices, ~16s at kernel prices).
        schedule = dense_builder()(
            prob_info,
            deadline=deadline,
            empty_state_lookahead=0,
            order_policy=spec.order_policy or policy.order_policy,
            placement_policy=placement_policy,
            objective_aware_bays=policy.objective_aware_bays,
            polygon_overflow_probes=policy.polygon_overflow_probes,
            polygon_probe_policy=policy.polygon_probe_policy,
            polygon_orientation_limit=policy.polygon_orientation_limit,
            polygon_vertex_contacts=policy.polygon_vertex_contacts,
            polygon_candidate_mode=policy.polygon_candidate_mode,
            interior_predicate=policy.interior_predicate,
            candidate_breadth_probes=policy.candidate_breadth_probes,
            third_orientation_max_aspect=policy.third_orientation_max_aspect,
            **kwargs,
        )
        solution = placements_to_solution(schedule.placements)
    except Exception as exc:
        row["status"] = f"ERROR {type(exc).__name__}"
        row["seconds"] = time.monotonic() - started
        return row

    outcome = validate_solution(prob_info, solution)
    components = outcome.result or {}
    row["status"] = outcome.status
    row["seconds"] = time.monotonic() - started
    if outcome.feasible and outcome.objective is not None:
        row["objective"] = float(outcome.objective)
        row["obj1"] = components.get("obj1")
        row["obj2"] = components.get("obj2")
        row["obj3"] = components.get("obj3")
        row["solution"] = solution
    return row


def build_p3_arm_portfolio_candidate(
    prob_info: dict[str, Any],
    *,
    deadline: float,
    construction_budget_seconds: float,
    arms: tuple[ArmSpec, ...] = DEFAULT_ARMS,
    workers: int = SERVER_CORE_CAP,
    target_seconds: float = 6.0,
    assignment_time_floor: float = 0.0,
    concurrent_arm_zero: bool = False,
    concurrent_minimum_seconds: float = 5.0,
    guided_keep: int = 3,
    search_reserve_seconds: float | None = None,
) -> PortfolioResult:
    """Return the officially best build across the affordable arms.

    ``concurrent_arm_zero`` solves the assignment targets first and launches the
    pooled arms *before* the parent builds the production arm.  On prob_38 that
    turned 1 executed arm into 4 and produced the first improvement on that
    profile.  It is nevertheless **off by default**, because the public-40 run
    showed what it costs: on prob_40 the production build needs about 56 of the
    54-second horizon, the three pooled workers slowed it down, arm zero died
    with ``DenseBitsetTimeout`` at 53.3s, no pooled arm had finished either, and
    the entry fell back to the serial safety schedule -- 2,335,528 became
    456,023,208.

    A marginal build must never be made more marginal.  With the flag off the
    parent completes arm zero first and the pool only spends what is left, so a
    profile whose single build fills the horizon simply keeps the production
    result.  Re-enabling this needs a per-profile guard proven on the full 40,
    not on a cohort: prob_40 was in no cohort and only the full sweep caught it.

    The serial order is also forced whenever the remaining window is below
    ``concurrent_minimum_seconds``: at a one-second limit, spending time on a
    target before any complete solution exists is the wrong trade.

    ``search_reserve_seconds`` sets the dispatch-order search arm's deadline to
    ``deadline - reserve`` instead of the ``arm0_seconds * rounds`` estimate.
    Pass what the stages after this lane actually need (CP lease plus repair
    minimum); ``None`` keeps the historical estimate.  See ``start_pool`` for the
    measurement that motivates it.
    """

    if not arms or arms[0] != ArmSpec("off"):
        raise ValueError("arm zero must be the unguided production policy")
    workers = max(1, min(int(workers), SERVER_CORE_CAP))

    started = time.monotonic()
    policy = select_gb5_v2_selection(prob_info, construction_budget_seconds).policy

    outcomes: list[PortfolioArmOutcome] = []
    best_solution: dict | None = None
    best_objective: float | None = None
    best_label: str | None = None
    best_assignment: tuple[int, ...] | None = None
    guided_solution: dict | None = None
    guided_objective: float | None = None
    guided_label: str | None = None
    guided_assignment: tuple[int, ...] | None = None
    guided_pool: list[tuple[float, str, dict, tuple[int, ...]]] = []
    pool: Any = None
    pool_iterator: Any = None
    target_report: dict[str, dict[str, Any]] = {}

    def solve_targets(lease_fraction: float) -> dict[str, tuple[int, ...] | None]:
        """Solve each distinct assignment target once, inside a shared lease."""

        wanted = {
            spec.target
            for spec in arms[1:]
            if spec.target not in ("off", SEARCH_ARM_TARGET)
        }
        budget = min(
            target_seconds, max(0.0, (deadline - time.monotonic()) * lease_fraction)
        )
        per_target = budget / max(1, len(wanted))
        solved: dict[str, tuple[int, ...] | None] = {}
        for key in sorted(wanted):
            if time.monotonic() >= deadline:
                break
            mode, epsilon = _parse_target(key)
            target = solve_assignment_target(
                prob_info,
                mode=mode,
                time_limit=max(assignment_time_floor, 0.05, per_target),
                epsilon=0.25 if epsilon is None else epsilon,
            )
            solved[key] = target.assignment
            target_report[key] = {
                "status": target.status,
                "proven_optimal": target.proven_optimal,
                "weighted_23": target.weighted_23,
                "obj2": target.obj2,
                "obj3": target.obj3,
                "wall_seconds": target.wall_seconds,
            }
        return solved

    arm0_seconds = 0.0

    def start_pool(targets: dict[str, tuple[int, ...] | None], slots: int):
        """Launch the pooled arms; returns (pool, iterator) or (None, None)."""

        pending = [
            index
            for index, spec in enumerate(arms)
            if index > 0
            and (
                spec.target in ("off", SEARCH_ARM_TARGET)
                or targets.get(spec.target) is not None
            )
        ]
        if not pending or slots < 1:
            return None, None
        # The search arm gets its own, earlier deadline: the moment the pool
        # would have finished without it.
        #
        # Measured cause of every loss this arm produced.  It holds its slot for
        # the whole window, so on an instance whose other arms finish early the
        # pool stays alive to the deadline and the downstream stages starve:
        # prob_4 pool 5.8s -> 21.3s (CP fell from proven-optimal 15,946 to
        # improved-only 37,864), prob_13 16.9s -> 39.0s, prob_24 29.5s -> 39.7s.
        # Every instance the arm *won* on had a pool already at the deadline, so
        # the delta was 0.0s -- capping costs those wins nothing.
        #
        # arm zero is a real build of this instance, so its duration prices one
        # arm; the pool needs ceil(pending / slots) rounds of that.  When the
        # estimate exceeds the window it clamps to the deadline, which is exactly
        # the saturated case where the arm should get everything.
        # ``concurrent_arm_zero`` starts the pool *before* arm zero exists, so
        # there is no price for one arm yet; fall back to the full window rather
        # than to zero.
        #
        # ``search_reserve_seconds`` replaces that estimate with what downstream
        # actually needs, because the estimate is denominated in the wrong thing.
        # Measured on prob_26: a production build is ~5s, so with 55 pending arms
        # in 3 slots the cap is ``5 * ceil(55/3) = 95s`` -- **the same 95s whether
        # the caller's budget is 180s or 600s**.  The dispatch-order search needs
        # about 150s of continuous window to reach its 16-iteration optimum, so the
        # cap sat just below the lever at every budget: v2 measured 11,287,273 at
        # both 60s and 180s (identical solution SHA) and only 11,060,204 at 600s,
        # against 9,410,310 for the same search run standalone at 150s.
        #
        # Downstream need is computable -- the CP lease plus the repair minimum --
        # so the caller passes it and the arm gets the rest.  The cases that
        # motivated the old cap survive: prob_4's CP proof cannot be starved
        # because prob_4 is a small-CP profile and therefore never carries a
        # search arm, and prob_13/24's repair time is exactly what the reserve
        # protects.
        if search_reserve_seconds is not None:
            natural_end = max(
                time.monotonic(), deadline - max(0.0, search_reserve_seconds)
            )
        elif arm0_seconds > 0.0:
            rounds = -(-len(pending) // max(1, slots))
            natural_end = time.monotonic() + max(
                arm0_seconds * rounds, arm0_seconds * POOL_HEADROOM
            )
        else:
            natural_end = deadline
        _FORK.clear()
        _FORK.update(
            prob_info=prob_info,
            policy=policy,
            deadline=deadline,
            search_deadline=min(deadline, natural_end),
            specs=arms,
            targets=targets,
        )
        context = mp.get_context("fork")
        started_pool = context.Pool(processes=slots)
        return started_pool, started_pool.imap_unordered(_build_one, pending)

    use_concurrent = (
        concurrent_arm_zero
        and workers > 1
        and (deadline - time.monotonic()) >= concurrent_minimum_seconds
    )
    solved_targets: dict[str, tuple[int, ...] | None] = {}
    if use_concurrent:
        solved_targets = solve_targets(0.15)
        pool, pool_iterator = start_pool(solved_targets, workers - 1)

    # 1. Production arm in the parent: the non-regression floor.
    arm0_started = time.monotonic()
    try:
        # Kernel prices, audited byte-identical (40/40 identical solution
        # SHA-256 on the public set).  Pooled arms and arm zero both paid shapely
        # prices until now, which is why prob_38 completed 1 arm of 1 at a 180s
        # limit and why orientation-8 arms had to be skipped below 180s
        # (prob_33: 38s -> 102s at shapely prices, ~16s at kernel prices).
        schedule = dense_builder()(
            prob_info,
            deadline=deadline,
            empty_state_lookahead=0,
            order_policy=policy.order_policy,
            placement_policy=policy.placement_policy,
            objective_aware_bays=policy.objective_aware_bays,
            polygon_overflow_probes=policy.polygon_overflow_probes,
            polygon_probe_policy=policy.polygon_probe_policy,
            polygon_orientation_limit=policy.polygon_orientation_limit,
            polygon_vertex_contacts=policy.polygon_vertex_contacts,
            polygon_candidate_mode=policy.polygon_candidate_mode,
            interior_predicate=policy.interior_predicate,
            candidate_breadth_probes=policy.candidate_breadth_probes,
            third_orientation_max_aspect=policy.third_orientation_max_aspect,
        )
        candidate = placements_to_solution(schedule.placements)
        outcome = validate_solution(prob_info, candidate)
        components = outcome.result or {}
        arm0_seconds = time.monotonic() - arm0_started
        if outcome.feasible and outcome.objective is not None:
            best_solution = candidate
            best_objective = float(outcome.objective)
            best_label = "off"
            best_assignment = None
        outcomes.append(
            PortfolioArmOutcome(
                label="off",
                status=outcome.status,
                objective=best_objective,
                obj1=components.get("obj1"),
                obj2=components.get("obj2"),
                obj3=components.get("obj3"),
                seconds=arm0_seconds,
            )
        )
    except Exception as exc:
        arm0_seconds = time.monotonic() - arm0_started
        outcomes.append(
            PortfolioArmOutcome(
                label="off",
                status=f"ERROR {type(exc).__name__}",
                objective=None,
                obj1=None,
                obj2=None,
                obj3=None,
                seconds=arm0_seconds,
            )
        )

    def finish() -> PortfolioResult:
        # Rank over every guided candidate.  Truncating by objective first hid
        # the arm that repairs best: on prob_16 the wide run only ever offered
        # balance@0.35 variants, while balance@0.25/edd -- which repairs to
        # 84,984 from 110,506 -- never entered the pool at all.
        guided_ranked = tuple(sorted(guided_pool, key=lambda row: row[0]))
        guided_recoverable: dict[str, float] = {}
        for _, label, solution, assignment in guided_ranked:
            try:
                placements = solution_to_placements(solution)
                guided_recoverable[label] = float(
                    sum(
                        loss
                        for loss, _ in misplaced_blocks(
                            prob_info,
                            placements,
                            {i: bay for i, bay in enumerate(assignment)},
                        )
                    )
                )
            except Exception:
                guided_recoverable[label] = 0.0
        return PortfolioResult(
            source=P3_ARM_PORTFOLIO_SOURCE,
            solution=best_solution,
            best_label=best_label,
            best_objective=best_objective,
            best_assignment=best_assignment,
            guided_solution=guided_solution,
            guided_objective=guided_objective,
            guided_label=guided_label,
            guided_assignment=guided_assignment,
            guided_candidates=guided_ranked,
            recoverable=guided_recoverable,
            arms=tuple(outcomes),
            targets=target_report,
            workers=workers,
            elapsed=time.monotonic() - started,
        )

    # 2. Serial fallback path: only start a pool if one more build can finish.
    if pool_iterator is None:
        remaining = deadline - time.monotonic()
        if remaining <= arm0_seconds * POOL_HEADROOM:
            # Large profiles under the serial order land here and keep exactly
            # the production result.
            return finish()
        solved_targets = solve_targets(0.3)
        pool, pool_iterator = start_pool(solved_targets, workers)
        if pool_iterator is None or (
            deadline - time.monotonic() <= arm0_seconds * POOL_HEADROOM
        ):
            if pool is not None:
                pool.terminate()
                pool.join()
                _FORK.clear()
            return finish()

    # 3. Collect pooled arms, hard-bounded by the same absolute deadline.
    # ``next(timeout=...)`` rather than plain iteration: a child that overshoots
    # its own deadline check must not be able to block the parent past it.
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                row = pool_iterator.next(timeout=remaining)
            except mp.TimeoutError:
                break
            except StopIteration:
                break
            solution = row.pop("solution", None)
            objective = row.get("objective")
            row.setdefault("index", 0)
            outcomes.append(
                PortfolioArmOutcome(
                    label=row["label"],
                    status=row["status"],
                    objective=objective,
                    obj1=row.get("obj1"),
                    obj2=row.get("obj2"),
                    obj3=row.get("obj3"),
                    seconds=float(row.get("seconds", 0.0)),
                )
            )
            if solution is not None and objective is not None:
                spec = arms[row["index"]]
                assignment = (
                    None
                    if spec.target == "off"
                    else solved_targets.get(spec.target)
                )
                if best_objective is None or objective < best_objective:
                    best_solution = solution
                    best_objective = float(objective)
                    best_label = row["label"]
                    best_assignment = assignment
                if assignment is not None:
                    guided_pool.append(
                        (float(objective), row["label"], solution, assignment)
                    )
                    if guided_objective is None or objective < guided_objective:
                        guided_solution = solution
                        guided_objective = float(objective)
                        guided_label = row["label"]
                        guided_assignment = assignment
    except Exception as exc:
        # A pool failure must never cost the parent's verified incumbent, but it
        # must never be invisible either: the first version of this block raised
        # NameError, the bare except hid it, and the collection loop silently
        # stopped at the first winning arm (prob_16 110,506 -> 140,124).
        outcomes.append(
            PortfolioArmOutcome(
                label="POOL_COLLECTION",
                status=f"ERROR {type(exc).__name__}: {exc}"[:200],
                objective=None,
                obj1=None,
                obj2=None,
                obj3=None,
                seconds=0.0,
            )
        )
    finally:
        pool.terminate()
        pool.join()
        _FORK.clear()

    return finish()


__all__ = [
    "ArmSpec",
    "SEARCH_ARM_TARGET",
    "SEARCH_ARMS",
    "WIDE_SEARCH_ARMS",
    "DEFAULT_ARMS",
    "WIDE_ARMS",
    "WIDE_ORDERS",
    "WIDE_TARGETS",
    "build_arm_grid",
    "POOL_HEADROOM",
    "P3_ARM_PORTFOLIO_SOURCE",
    "PortfolioArmOutcome",
    "PortfolioResult",
    "SERVER_CORE_CAP",
    "build_p3_arm_portfolio_candidate",
]
