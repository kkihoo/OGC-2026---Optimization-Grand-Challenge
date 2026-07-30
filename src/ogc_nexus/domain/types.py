"""Internal immutable data structures for the OGC solver.

The public submission format remains a plain ``dict``.  These types exist only
inside the solver so invalid coordinates, orientation labels, or zero-length
occupancy intervals cannot leak into serialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a Python int, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class IndividualFit:
    """One checker-confirmed placement of a block in an otherwise empty bay."""

    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int

    def __post_init__(self) -> None:
        for name in ("block_id", "bay_id", "x", "y", "shape_idx"):
            _require_int(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class Placement:
    """A complete block assignment with a non-empty occupancy interval."""

    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int
    entry_time: int
    exit_time: int

    def __post_init__(self) -> None:
        for name in (
            "block_id",
            "bay_id",
            "x",
            "y",
            "shape_idx",
            "entry_time",
            "exit_time",
        ):
            _require_int(name, getattr(self, name))
        if self.exit_time <= self.entry_time:
            raise ValueError(
                "internal occupancy intervals must be non-empty: "
                f"[{self.entry_time}, {self.exit_time})"
            )


@dataclass(frozen=True, slots=True)
class Event:
    """One ordered operation before conversion to the public dictionary schema."""

    time: int
    kind: Literal["ENTRY", "EXIT"]
    block_id: int
    bay_id: int
    x: int | None = None
    y: int | None = None
    shape_idx: int | None = None

    def __post_init__(self) -> None:
        for name in ("time", "block_id", "bay_id"):
            _require_int(name, getattr(self, name))
        if self.kind not in ("ENTRY", "EXIT"):
            raise ValueError(f"unsupported event kind: {self.kind!r}")
        if self.kind == "ENTRY":
            for name in ("x", "y", "shape_idx"):
                _require_int(name, getattr(self, name))
        elif any(value is not None for value in (self.x, self.y, self.shape_idx)):
            raise ValueError("EXIT events must not carry placement fields")
