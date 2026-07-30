"""Sparse random keys for the placement-choice genotype.

Dispatch ranks decide which block is placed next; these keys select among free
rows while preserving the submitted decoder and checker-gated keep-best rule.
"""

from __future__ import annotations

import math
import random
from typing import Any

import ogc_nexus.construction.dense_bitset as _dense


_KEYS: dict[int, float] | None = None
_CURRENT_KEY: float = 0.0
_ORIGINAL_CHOOSE = None
_ORIGINAL_FIRST_FREE = None

def sparse_placement_keys(
    n_blocks: int,
    *,
    mutation_rate: float,
    seed: int,
) -> dict[int, float]:
    """Create one deterministic sparse random-key placement genotype.

    Missing blocks retain production's lowest-leftmost row.  Keeping zeros
    implicit makes the genotype cheap to pickle between trajectory workers and
    makes the unmutated decoder exactly identical to production.
    """

    n_blocks = int(n_blocks)
    mutation_rate = float(mutation_rate)
    if n_blocks < 0:
        raise ValueError("n_blocks must be nonnegative")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0, 1]")
    rng = random.Random(int(seed))
    keys: dict[int, float] = {}
    for block_id in range(n_blocks):
        if rng.random() < mutation_rate:
            keys[block_id] = rng.random()
    return keys


def _keyed_choose_placement(prob_info, block_id, *args, **kwargs):
    """Publish the current block's key, then defer to the production chooser."""

    global _CURRENT_KEY
    keys = _KEYS
    _CURRENT_KEY = 0.0 if keys is None else float(keys.get(block_id, 0.0))
    return _ORIGINAL_CHOOSE(prob_info, block_id, *args, **kwargs)


def _keyed_first_free_anchor(
    box,
    bay_width: float,
    bay_height: float,
    residents,
    *,
    polygon_overflow_probes: int,
    polygon_probe_policy: str,
    polygon_vertex_contacts: bool,
    overflow_only: bool = False,
):
    """Return the key-selected free anchor instead of the lowest-leftmost one.

    ``overflow_only`` is delegated unchanged so the polygon-overflow path keeps
    whatever accelerator is installed.  With a key of 0.0 this returns exactly
    what production returns, so an unkeyed build is byte-identical.
    """

    if overflow_only or _CURRENT_KEY <= 0.0:
        return _ORIGINAL_FIRST_FREE(
            box,
            bay_width,
            bay_height,
            residents,
            polygon_overflow_probes=polygon_overflow_probes,
            polygon_probe_policy=polygon_probe_policy,
            polygon_vertex_contacts=polygon_vertex_contacts,
            overflow_only=overflow_only,
        )

    domain = _dense._anchor_domain(box, bay_width, bay_height)
    if domain is None:
        return None
    x_lower, x_upper, y_lower, y_upper = domain
    row_count = y_upper - y_lower + 1
    column_count = x_upper - x_lower + 1
    full_mask = (1 << column_count) - 1
    forbidden = [0] * row_count

    # Identical mask construction to dense_bitset._first_free_anchor.
    for resident in residents:
        x_first = max(
            x_lower,
            math.floor(resident.bounds.left - box.max_x + _dense._EPSILON) + 1,
        )
        x_last = min(
            x_upper,
            math.ceil(resident.bounds.right - box.min_x - _dense._EPSILON) - 1,
        )
        y_first = max(
            y_lower,
            math.floor(resident.bounds.bottom - box.max_y + _dense._EPSILON) + 1,
        )
        y_last = min(
            y_upper,
            math.ceil(resident.bounds.top - box.min_y - _dense._EPSILON) - 1,
        )
        if x_first > x_last or y_first > y_last:
            continue
        width = x_last - x_first + 1
        mask = ((1 << width) - 1) << (x_first - x_lower)
        for y_value in range(y_first, y_last + 1):
            forbidden[y_value - y_lower] |= mask

    # One representative anchor per free row, bottom-up, keeping production's
    # leftmost-in-row rule.  Rows are the meaningful axis: two free columns in
    # the same row give near-identical layouts, whereas a different row is a
    # different vertical profile for everything that arrives later.
    rows: list[tuple[int, int]] = []
    for row_index, row_mask in enumerate(forbidden):
        available = full_mask & ~row_mask
        if not available:
            continue
        first_bit = available & -available
        rows.append((x_lower + first_bit.bit_length() - 1, y_lower + row_index))
    if not rows:
        return None

    index = int(_CURRENT_KEY * len(rows))
    if index >= len(rows):
        index = len(rows) - 1
    x_value, y_value = rows[index]
    return x_value, y_value, None, False


def build_with_placement_keys(
    prob_info: dict,
    *,
    placement_keys: dict[int, float] | None,
    builder: Any,
    **kwargs: Any,
):
    """Run one construction under a placement-key vector; always restore."""

    global _KEYS, _CURRENT_KEY, _ORIGINAL_CHOOSE, _ORIGINAL_FIRST_FREE
    if not placement_keys:
        return builder(prob_info, **kwargs)

    previous_keys = _KEYS
    previous_choose = _ORIGINAL_CHOOSE
    previous_first_free = _ORIGINAL_FIRST_FREE
    saved_choose = _dense._choose_placement
    saved_first_free = _dense._first_free_anchor

    _KEYS = dict(placement_keys)
    _CURRENT_KEY = 0.0
    _ORIGINAL_CHOOSE = saved_choose
    _ORIGINAL_FIRST_FREE = saved_first_free
    _dense._choose_placement = _keyed_choose_placement
    _dense._first_free_anchor = _keyed_first_free_anchor
    try:
        return builder(prob_info, **kwargs)
    finally:
        _dense._choose_placement = saved_choose
        _dense._first_free_anchor = saved_first_free
        _KEYS = previous_keys
        _ORIGINAL_CHOOSE = previous_choose
        _ORIGINAL_FIRST_FREE = previous_first_free
        _CURRENT_KEY = 0.0


__all__ = [
    "build_with_placement_keys",
    "sparse_placement_keys",
]
