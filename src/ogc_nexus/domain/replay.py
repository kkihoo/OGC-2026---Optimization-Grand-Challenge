"""Transactional replay of the official chronological operation semantics.

This module deliberately calls the organizer geometry predicates. Its job is
state transition correctness, not geometry acceleration. A failed day never
partially mutates the live state, which lets constructive search probe a batch
of same-day operations safely.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from ogc_nexus.domain.types import Event
from utils import Bay, Block, check_entry, check_exit


Lifecycle = Literal["UNSEEN", "PRESENT", "EXITED"]


@dataclass(frozen=True, slots=True)
class ReplayAssignment:
    """Placement fixed by a successful ENTRY operation."""

    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int
    entry_time: int


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    """Result of one atomic day transition."""

    accepted: bool
    time: int
    processed_events: int
    code: str
    message: str


class ReplayState:
    """Replay ENTRY/EXIT events in the same order used by official Stage 5.

    Calls to :meth:`apply_day` must use strictly increasing integer dates. All
    events in a call are simulated on private copies; the live state is updated
    only if the complete list succeeds.
    """

    def __init__(self, prob_info: dict) -> None:
        if not isinstance(prob_info, dict):
            raise TypeError("prob_info must be a dict")
        blocks = prob_info.get("blocks")
        bays = prob_info.get("bays")
        if not isinstance(blocks, list):
            raise TypeError("prob_info['blocks'] must be a list")
        if not isinstance(bays, list) or not bays:
            raise ValueError("prob_info['bays'] must be a non-empty list")

        self._blocks_data = blocks
        self._bays = tuple(
            Bay.from_dict(data, bay_id) for bay_id, data in enumerate(bays)
        )
        self._present: list[set[int]] = [set() for _ in self._bays]
        self._assignments: dict[int, ReplayAssignment] = {}
        self._exited: set[int] = set()
        self._last_time: int | None = None

    @property
    def last_time(self) -> int | None:
        return self._last_time

    def present_ids(self, bay_id: int) -> tuple[int, ...]:
        self._require_bay_id(bay_id)
        return tuple(sorted(self._present[bay_id]))

    def assignment(self, block_id: int) -> ReplayAssignment | None:
        self._require_block_id(block_id)
        return self._assignments.get(block_id)

    def lifecycle(self, block_id: int) -> Lifecycle:
        self._require_block_id(block_id)
        if block_id in self._exited:
            return "EXITED"
        assignment = self._assignments.get(block_id)
        if assignment is None:
            return "UNSEEN"
        if block_id in self._present[assignment.bay_id]:
            return "PRESENT"
        raise RuntimeError(f"inconsistent lifecycle for block {block_id}")

    def fork(self) -> ReplayState:
        """Return an independent state snapshot sharing only immutable inputs."""

        clone = object.__new__(type(self))
        clone._blocks_data = self._blocks_data
        clone._bays = self._bays
        clone._present = [set(ids) for ids in self._present]
        clone._assignments = dict(self._assignments)
        clone._exited = set(self._exited)
        clone._last_time = self._last_time
        return clone

    def apply_day(self, time: int, events: Iterable[Event]) -> ReplayOutcome:
        """Atomically apply one already-ordered operation bucket."""

        if type(time) is not int:
            raise TypeError("replay time must be a Python int")
        if self._last_time is not None and time <= self._last_time:
            return self._reject(
                time,
                0,
                "NON_MONOTONE_TIME",
                f"time {time} must be greater than previous time {self._last_time}",
            )

        day_events = tuple(events)
        for index, event in enumerate(day_events):
            if not isinstance(event, Event):
                return self._reject(
                    time,
                    index,
                    "INVALID_EVENT",
                    f"event {index} is not an Event",
                )
            if event.time != time:
                return self._reject(
                    time,
                    index,
                    "EVENT_TIME_MISMATCH",
                    f"event {index} has time {event.time}, expected {time}",
                )

        seen_entry = False
        for index, event in enumerate(day_events):
            if event.kind == "EXIT" and seen_entry:
                return self._reject(
                    time,
                    index,
                    "EXIT_AFTER_ENTRY",
                    "all EXIT events must precede all ENTRY events on a day",
                )
            if event.kind == "ENTRY":
                seen_entry = True

        present = [set(ids) for ids in self._present]
        assignments = dict(self._assignments)
        exited = set(self._exited)

        for index, event in enumerate(day_events):
            failure = self._apply_event(
                event,
                present=present,
                assignments=assignments,
                exited=exited,
            )
            if failure is not None:
                code, message = failure
                return self._reject(time, index, code, message)

        self._present = present
        self._assignments = assignments
        self._exited = exited
        self._last_time = time
        return ReplayOutcome(
            accepted=True,
            time=time,
            processed_events=len(day_events),
            code="OK",
            message="day committed",
        )

    def _apply_event(
        self,
        event: Event,
        *,
        present: list[set[int]],
        assignments: dict[int, ReplayAssignment],
        exited: set[int],
    ) -> tuple[str, str] | None:
        if not 0 <= event.block_id < len(self._blocks_data):
            return "INVALID_BLOCK", f"block_id {event.block_id} is out of range"
        if not 0 <= event.bay_id < len(self._bays):
            return "INVALID_BAY", f"bay_id {event.bay_id} is out of range"

        if event.kind == "ENTRY":
            return self._apply_entry(
                event,
                present=present,
                assignments=assignments,
                exited=exited,
            )
        return self._apply_exit(
            event,
            present=present,
            assignments=assignments,
            exited=exited,
        )

    def _apply_entry(
        self,
        event: Event,
        *,
        present: list[set[int]],
        assignments: dict[int, ReplayAssignment],
        exited: set[int],
    ) -> tuple[str, str] | None:
        block_id = event.block_id
        if block_id in assignments or block_id in exited:
            return "DUPLICATE_ENTRY", f"block {block_id} has already entered"

        block_data = self._blocks_data[block_id]
        release_time = block_data["release_time"]
        if event.time < release_time - 1e-6:
            return (
                "BEFORE_RELEASE",
                f"block {block_id} enters at {event.time} before release {release_time}",
            )
        if event.shape_idx is None or not 0 <= event.shape_idx < len(block_data["shape"]):
            return (
                "INVALID_ORIENTATION",
                f"shape_idx {event.shape_idx} is invalid for block {block_id}",
            )

        assignment = ReplayAssignment(
            block_id=block_id,
            bay_id=event.bay_id,
            x=event.x,
            y=event.y,
            shape_idx=event.shape_idx,
            entry_time=event.time,
        )
        try:
            target = self._make_block(assignment)
            resident_blocks = self._resident_blocks(
                event.bay_id,
                present=present,
                assignments=assignments,
            )
            obstructions = check_entry(
                self._bays[event.bay_id],
                resident_blocks,
                target,
            )
        except Exception as exc:
            return "GEOMETRY_ERROR", f"{type(exc).__name__}: {exc}"
        if obstructions:
            blockers = sorted(
                {obstruction.existing_block.block_id for obstruction in obstructions}
            )
            return (
                "ENTRY_OBSTRUCTED",
                f"block {block_id} ENTRY is obstructed by {blockers}",
            )

        assignments[block_id] = assignment
        present[event.bay_id].add(block_id)
        return None

    def _apply_exit(
        self,
        event: Event,
        *,
        present: list[set[int]],
        assignments: dict[int, ReplayAssignment],
        exited: set[int],
    ) -> tuple[str, str] | None:
        block_id = event.block_id
        assignment = assignments.get(block_id)
        if assignment is None:
            return "EXIT_BEFORE_ENTRY", f"block {block_id} has not entered"
        if assignment.bay_id != event.bay_id:
            return (
                "BAY_MISMATCH",
                f"block {block_id} is assigned to bay {assignment.bay_id}, not {event.bay_id}",
            )
        if block_id in exited or block_id not in present[event.bay_id]:
            return "DUPLICATE_EXIT", f"block {block_id} is not currently present"

        elapsed = event.time - assignment.entry_time
        processing_time = self._blocks_data[block_id]["processing_time"]
        if elapsed <= 0:
            return (
                "EMPTY_OCCUPANCY",
                f"block {block_id} would occupy an empty [ENTRY, EXIT) interval",
            )
        if elapsed < processing_time - 1e-6:
            return (
                "PROCESSING_TIME",
                f"block {block_id} elapsed {elapsed} < processing {processing_time}",
            )

        try:
            target = self._make_block(assignment)
            resident_blocks = self._resident_blocks(
                event.bay_id,
                present=present,
                assignments=assignments,
            )
            obstructions = check_exit(
                self._bays[event.bay_id],
                resident_blocks,
                target,
            )
        except Exception as exc:
            return "GEOMETRY_ERROR", f"{type(exc).__name__}: {exc}"
        if obstructions:
            blockers = sorted(
                {obstruction.existing_block.block_id for obstruction in obstructions}
            )
            return (
                "EXIT_OBSTRUCTED",
                f"block {block_id} EXIT is obstructed by {blockers}",
            )

        present[event.bay_id].remove(block_id)
        exited.add(block_id)
        return None

    def _resident_blocks(
        self,
        bay_id: int,
        *,
        present: list[set[int]],
        assignments: dict[int, ReplayAssignment],
    ) -> list[Block]:
        return [
            self._make_block(assignments[block_id])
            for block_id in sorted(present[bay_id])
        ]

    def _make_block(self, assignment: ReplayAssignment) -> Block:
        return Block(
            block_id=assignment.block_id,
            block_data=self._blocks_data[assignment.block_id],
            x=assignment.x,
            y=assignment.y,
            orient_idx=assignment.shape_idx,
        )

    def _require_block_id(self, block_id: int) -> None:
        if type(block_id) is not int or not 0 <= block_id < len(self._blocks_data):
            raise IndexError(f"invalid block_id: {block_id!r}")

    def _require_bay_id(self, bay_id: int) -> None:
        if type(bay_id) is not int or not 0 <= bay_id < len(self._bays):
            raise IndexError(f"invalid bay_id: {bay_id!r}")

    @staticmethod
    def _reject(time: int, processed: int, code: str, message: str) -> ReplayOutcome:
        return ReplayOutcome(
            accepted=False,
            time=time,
            processed_events=processed,
            code=code,
            message=message,
        )
