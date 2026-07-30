"""Narrow, exception-safe adapter around the organizer-owned ``utils.py``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from utils import Bay, Block, check_entry, check_feasibility

from ogc_nexus.domain.types import IndividualFit


@dataclass(frozen=True, slots=True)
class ValidationOutcome:
    status: str
    feasible: bool
    objective: float | None
    stage: int | None
    result: dict[str, Any] | None
    error: str | None = None


def validate_solution(prob_info: dict, solution: dict) -> ValidationOutcome:
    """Call the official checker without allowing an exception to mutate state."""

    try:
        result = check_feasibility(prob_info, solution)
    except Exception as exc:  # official checker is the boundary of trust
        return ValidationOutcome(
            status="ERROR",
            feasible=False,
            objective=None,
            stage=None,
            result=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    feasible = result.get("feasible") is True
    objective = result.get("objective") if feasible else None
    return ValidationOutcome(
        status="VERIFIED" if feasible else "INFEASIBLE",
        feasible=feasible,
        objective=objective,
        stage=result.get("stage"),
        result=result,
    )


def individually_fits(prob_info: dict, fit: IndividualFit) -> bool:
    """Confirm a placement using the official empty-bay ENTRY predicate."""

    try:
        bay = Bay.from_dict(prob_info["bays"][fit.bay_id], fit.bay_id)
        block = Block(
            block_id=fit.block_id,
            block_data=prob_info["blocks"][fit.block_id],
            x=fit.x,
            y=fit.y,
            orient_idx=fit.shape_idx,
        )
        return not check_entry(bay, [], block, fast=True)
    except Exception:
        return False
