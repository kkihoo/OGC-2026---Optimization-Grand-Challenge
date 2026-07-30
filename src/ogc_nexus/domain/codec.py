"""Canonical conversion between internal events and the official solution API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ogc_nexus.domain.types import Event, Placement


def placements_to_events(placements: Iterable[Placement]) -> list[Event]:
    """Create ENTRY/EXIT events while preserving placement order within each type."""

    events: list[Event] = []
    for placement in placements:
        events.append(
            Event(
                time=placement.entry_time,
                kind="ENTRY",
                block_id=placement.block_id,
                bay_id=placement.bay_id,
                x=placement.x,
                y=placement.y,
                shape_idx=placement.shape_idx,
            )
        )
        events.append(
            Event(
                time=placement.exit_time,
                kind="EXIT",
                block_id=placement.block_id,
                bay_id=placement.bay_id,
            )
        )
    return events


def events_to_solution(events: Iterable[Event]) -> dict:
    """Serialize ordered events into canonical integer-day buckets.

    Input order is retained within the EXIT group and within the ENTRY group of
    a day.  The only reordering performed is the official requirement that all
    EXIT operations precede all ENTRY operations on that day.
    """

    buckets: dict[int, list[tuple[int, Event]]] = {}
    seen_events: set[tuple[str, int]] = set()

    for sequence, event in enumerate(events):
        identity = (event.kind, event.block_id)
        if identity in seen_events:
            raise ValueError(
                f"block {event.block_id} has more than one {event.kind} event"
            )
        seen_events.add(identity)
        buckets.setdefault(event.time, []).append((sequence, event))

    operations: dict[str, list[dict]] = {}
    for time_value in sorted(buckets):
        ordered = sorted(
            buckets[time_value],
            key=lambda item: (0 if item[1].kind == "EXIT" else 1, item[0]),
        )
        public_ops: list[dict] = []
        for _, event in ordered:
            op = {
                "type": event.kind,
                "block_id": event.block_id,
                "bay_id": event.bay_id,
            }
            if event.kind == "ENTRY":
                op.update(
                    x=event.x,
                    y=event.y,
                    orient_idx=event.shape_idx,
                )
            public_ops.append(op)
        operations[str(time_value)] = public_ops

    solution = {"operations": operations}
    assert_canonical_solution(solution)
    return solution


def placements_to_solution(placements: Iterable[Placement]) -> dict:
    return events_to_solution(placements_to_events(placements))


def solution_to_placements(solution: Mapping) -> dict[int, Placement]:
    """Decode one canonical solution into immutable non-empty placements."""

    assert_canonical_solution(solution)
    entries: dict[int, tuple[int, Mapping]] = {}
    exits: dict[int, tuple[int, Mapping]] = {}
    for day, operations in solution["operations"].items():
        time_value = int(day)
        for operation in operations:
            target = entries if operation["type"] == "ENTRY" else exits
            target[operation["block_id"]] = (time_value, operation)
    if set(entries) != set(exits):
        raise ValueError("ENTRY and EXIT block sets differ")

    placements: dict[int, Placement] = {}
    for block_id, (entry_time, entry) in entries.items():
        exit_time, exit_operation = exits[block_id]
        if entry["bay_id"] != exit_operation["bay_id"]:
            raise ValueError(f"block {block_id} changes bay at EXIT")
        placements[block_id] = Placement(
            block_id=block_id,
            bay_id=entry["bay_id"],
            x=entry["x"],
            y=entry["y"],
            shape_idx=entry["orient_idx"],
            entry_time=entry_time,
            exit_time=exit_time,
        )
    return placements


def assert_canonical_solution(solution: Mapping) -> None:
    """Reject output that relies on permissive or order-dependent checker quirks."""

    if not isinstance(solution, Mapping):
        raise TypeError("solution must be a mapping")
    operations = solution.get("operations")
    if not isinstance(operations, Mapping):
        raise TypeError("solution['operations'] must be a mapping")

    keys = list(operations)
    for key in keys:
        if type(key) is not str or key != str(int(key)):
            raise ValueError(f"non-canonical operation day key: {key!r}")
    if keys != [str(value) for value in sorted(int(key) for key in keys)]:
        raise ValueError("operation day keys must be inserted in numeric order")

    entry_count: dict[int, int] = {}
    exit_count: dict[int, int] = {}
    for key, ops in operations.items():
        if not isinstance(ops, list):
            raise TypeError(f"operations[{key!r}] must be a list")
        seen_entry = False
        for op in ops:
            if not isinstance(op, Mapping):
                raise TypeError("each operation must be a mapping")
            kind = op.get("type")
            if kind not in ("ENTRY", "EXIT"):
                raise ValueError(f"unsupported operation kind: {kind!r}")
            if kind == "ENTRY":
                seen_entry = True
            elif seen_entry:
                raise ValueError(f"EXIT after ENTRY on day {key}")

            for name in ("block_id", "bay_id"):
                if type(op.get(name)) is not int:
                    raise TypeError(f"operation {name} must be a Python int")
            block_id = op["block_id"]

            if kind == "ENTRY":
                for name in ("x", "y", "orient_idx"):
                    if type(op.get(name)) is not int:
                        raise TypeError(f"ENTRY {name} must be a Python int")
                entry_count[block_id] = entry_count.get(block_id, 0) + 1
            else:
                forbidden = {"x", "y", "orient_idx"}.intersection(op)
                if forbidden:
                    raise ValueError(
                        f"EXIT block {block_id} carries placement fields: {forbidden}"
                    )
                exit_count[block_id] = exit_count.get(block_id, 0) + 1

    duplicates = {
        (kind, block_id): count
        for kind, counts in (("ENTRY", entry_count), ("EXIT", exit_count))
        for block_id, count in counts.items()
        if count != 1
    }
    if duplicates:
        raise ValueError(f"duplicate operations: {duplicates}")
