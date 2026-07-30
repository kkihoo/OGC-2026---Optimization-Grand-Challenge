"""Evolutionary SWO over officially checked dispatch-rank lineages.

The existing kernel multi-start engine is deliberately left intact.  This
module first gives that engine its normal generation-1 and restart budgets,
then spends only an additional, explicitly reserved window on rank-space
recombination.  Placement, timing, and access-path decisions are never crossed
over: every child rank permutation is decoded from scratch by the normal
kernel constructor and must pass the official checker before promotion.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from ogc_nexus.search.multistart import (
    RankTrajectoryElite,
    RankTrajectoryOutcome,
    RankTrajectorySpec,
    officially_recheck_elites,
)
RankVector = dict[int, int]


def validate_rank_vectors(parents: Iterable[Mapping[int, int]]) -> tuple[RankVector, ...]:
    normalized = tuple(dict(parent) for parent in parents)
    if not normalized:
        raise ValueError("at least one parent rank vector is required")
    block_ids = set(normalized[0])
    expected_ranks = set(range(len(block_ids)))
    if block_ids != set(range(len(block_ids))):
        raise ValueError("rank vectors must cover dense block ids 0..n-1")
    for parent in normalized:
        if set(parent) != block_ids or set(parent.values()) != expected_ranks:
            raise ValueError("every parent must be the same complete rank permutation")
        if any(type(block_id) is not int or type(rank) is not int for block_id, rank in parent.items()):
            raise TypeError("rank vectors must contain exact int keys and values")
    return normalized


def blend_rank_vectors(
    parents: Sequence[Mapping[int, int]],
    weights: Sequence[float],
    *,
    seed: int = 0,
    jitter: float = 0.0,
) -> RankVector:
    """Return a dense permutation from weighted parent random keys.

    ``jitter`` is a fraction of the block count.  Random draws are assigned in
    numeric block-id order, making the result independent of dict insertion and
    JSON key order.
    """

    normalized = validate_rank_vectors(parents)
    if len(weights) != len(normalized):
        raise ValueError("weights must match the number of parents")
    numeric_weights = tuple(float(weight) for weight in weights)
    if any(weight < 0.0 for weight in numeric_weights) or not any(numeric_weights):
        raise ValueError("weights must be nonnegative with positive total")
    if jitter < 0.0:
        raise ValueError("jitter must be nonnegative")

    total = sum(numeric_weights)
    n = len(normalized[0])
    rng = random.Random(seed)
    span = float(jitter) * max(1, n)
    keys: dict[int, float] = {}
    for block_id in range(n):
        consensus = sum(
            weight * parent[block_id]
            for weight, parent in zip(numeric_weights, normalized, strict=True)
        ) / total
        keys[block_id] = consensus + (rng.uniform(-span, span) if span else 0.0)
    order = sorted(keys, key=lambda block_id: (keys[block_id], block_id))
    return {block_id: rank for rank, block_id in enumerate(order)}


def order_crossover_rank_vectors(
    first: Mapping[int, int],
    second: Mapping[int, int],
    *,
    start_fraction: float = 1.0 / 3.0,
    end_fraction: float = 2.0 / 3.0,
) -> RankVector:
    """Permutation order crossover (OX) with a segment inherited from first."""

    parent_a, parent_b = validate_rank_vectors((first, second))
    if not 0.0 <= start_fraction <= end_fraction <= 1.0:
        raise ValueError("fractions must satisfy 0 <= start <= end <= 1")
    n = len(parent_a)
    order_a = sorted(parent_a, key=lambda block_id: (parent_a[block_id], block_id))
    order_b = sorted(parent_b, key=lambda block_id: (parent_b[block_id], block_id))
    start = int(n * start_fraction)
    end = int(n * end_fraction)
    inherited = order_a[start:end]
    inherited_set = set(inherited)
    fill = iter(block_id for block_id in order_b if block_id not in inherited_set)
    child: list[int | None] = [None] * n
    child[start:end] = inherited
    for index in list(range(0, start)) + list(range(end, n)):
        child[index] = next(fill)
    if any(block_id is None for block_id in child):
        raise RuntimeError("order crossover failed to fill a complete permutation")
    return {
        int(block_id): rank
        for rank, block_id in enumerate(child)
    }



@dataclass(frozen=True, slots=True)
class RankBreedingPair:
    """Two complete rank parents selected for one recombination family."""

    name: str
    first: RankTrajectoryElite
    second: RankTrajectoryElite
    orientation_limit: int


def _rank_signature(elite: RankTrajectoryElite) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(elite.ranks.items()))


def select_rank_breeding_pairs(
    trajectories: Iterable[RankTrajectoryOutcome],
    *,
    limit: int = 2,
) -> tuple[RankBreedingPair, ...]:
    """Select complementary cross-lineage and within-lineage parent pairs.

    Parent objective is not treated as offspring potential.  We retain two
    structurally different pair families:

    * ``cross`` combines the best finalists of two different trajectories at
      the same orientation depth;
    * ``lineage`` combines the top two distinct finalists from one trajectory.

    Scores choose which pair of each family can be afforded, but both families
    survive to the child portfolio and the official checker chooses the child.
    """

    valid = sorted(
        (
            trajectory
            for trajectory in trajectories
            if trajectory.official_rechecked
            and trajectory.objective is not None
            and trajectory.elites
        ),
        key=lambda item: (float(item.objective), item.generation, item.name),
    )
    if not valid or limit <= 0:
        return ()

    cross_candidates: list[
        tuple[tuple[float, float, int, str, str], RankBreedingPair]
    ] = []
    for index, first_trajectory in enumerate(valid):
        first = first_trajectory.elites[0]
        for second_trajectory in valid[index + 1 :]:
            second = second_trajectory.elites[0]
            if first.orientation_limit != second.orientation_limit:
                continue
            if _rank_signature(first) == _rank_signature(second):
                continue
            score = (
                max(float(first.objective), float(second.objective)),
                float(first.objective) + float(second.objective),
                first.orientation_limit,
                first_trajectory.name,
                second_trajectory.name,
            )
            cross_candidates.append(
                (
                    score,
                    RankBreedingPair(
                        name=(
                            f"cross_{first_trajectory.name}__"
                            f"{second_trajectory.name}"
                        ),
                        first=first,
                        second=second,
                        orientation_limit=first.orientation_limit,
                    ),
                )
            )

    lineage_candidates: list[
        tuple[tuple[float, float, int, str], RankBreedingPair]
    ] = []
    for trajectory in valid:
        distinct: list[RankTrajectoryElite] = []
        seen: set[tuple[tuple[int, int], ...]] = set()
        for elite in trajectory.elites:
            signature = _rank_signature(elite)
            if signature in seen:
                continue
            seen.add(signature)
            distinct.append(elite)
            if len(distinct) == 2:
                break
        if len(distinct) < 2:
            continue
        first, second = distinct
        score = (
            max(float(first.objective), float(second.objective)),
            float(first.objective) + float(second.objective),
            first.orientation_limit,
            trajectory.name,
        )
        lineage_candidates.append(
            (
                score,
                RankBreedingPair(
                    name=f"lineage_{trajectory.name}",
                    first=first,
                    second=second,
                    orientation_limit=first.orientation_limit,
                ),
            )
        )

    selected: list[RankBreedingPair] = []
    if cross_candidates:
        selected.append(min(cross_candidates, key=lambda item: item[0])[1])
    if lineage_candidates and len(selected) < limit:
        selected.append(min(lineage_candidates, key=lambda item: item[0])[1])
    return tuple(selected[:limit])


def officially_recheck_breeding_pairs(
    prob_info: dict,
    pairs: Iterable[RankBreedingPair],
    *,
    validator: Callable[[dict, dict], Any] | None = None,
) -> tuple[RankBreedingPair, ...]:
    """Fail closed unless both exact parent schedules pass the parent checker."""

    checked_pairs: list[RankBreedingPair] = []
    for pair in pairs:
        checked = officially_recheck_elites(
            prob_info,
            (pair.first, pair.second),
            validator=validator,
        )
        if len(checked) != 2:
            continue
        if _rank_signature(checked[0]) == _rank_signature(checked[1]):
            continue
        checked_pairs.append(
            RankBreedingPair(
                name=pair.name,
                first=checked[0],
                second=checked[1],
                orientation_limit=pair.orientation_limit,
            )
        )
    return tuple(checked_pairs)


def rank_breeding_specs(
    pairs: Iterable[RankBreedingPair],
    *,
    generation: int = 3,
    limit: int = 4,
) -> tuple[RankTrajectorySpec, ...]:
    """Create up to four unique deterministic rank children.

    The measured winners require both 50:50 (P33) and 75:25 (P26), so those
    weights are generated for both pair families before OX/reverse-weight
    fillers are considered.
    """

    pairs = tuple(pairs)
    if not pairs or limit <= 0:
        return ()
    candidates: list[tuple[str, RankBreedingPair, dict[int, int]]] = []
    for pair in pairs:
        candidates.extend(
            (
                (
                    f"{pair.name}_blend50",
                    pair,
                    blend_rank_vectors(
                        (pair.first.ranks, pair.second.ranks),
                        (0.50, 0.50),
                    ),
                ),
                (
                    f"{pair.name}_blend75",
                    pair,
                    blend_rank_vectors(
                        (pair.first.ranks, pair.second.ranks),
                        (0.75, 0.25),
                    ),
                ),
            )
        )
    for pair in pairs:
        candidates.extend(
            (
                (
                    f"{pair.name}_blend25",
                    pair,
                    blend_rank_vectors(
                        (pair.first.ranks, pair.second.ranks),
                        (0.25, 0.75),
                    ),
                ),
                (
                    f"{pair.name}_ox",
                    pair,
                    order_crossover_rank_vectors(
                        pair.first.ranks,
                        pair.second.ranks,
                    ),
                ),
            )
        )

    specs: list[RankTrajectorySpec] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for name, pair, ranks in candidates:
        signature = tuple(sorted(ranks.items()))
        if signature in seen:
            continue
        seen.add(signature)
        specs.append(
            RankTrajectorySpec(
                name=f"g{generation}_{name}",
                generation=generation,
                seed=0,
                initial_jitter=0.0,
                initial_ranks=ranks,
                jitter_order="lexical_block_id",
                orientation_limit=pair.orientation_limit,
            )
        )
        if len(specs) >= limit:
            break
    return tuple(specs)


__all__ = [
    "RankBreedingPair",
    "officially_recheck_breeding_pairs",
    "rank_breeding_specs",
    "select_rank_breeding_pairs",
]
