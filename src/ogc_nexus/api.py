"""Public entry point for the cleaned OGC NEXUS V4 implementation."""

from __future__ import annotations

# Install the submitted compiled geometry backend before importing construction
# or portfolio modules that bind the builder function.
from ogc_nexus.geometry import polygon as _polygon
from ogc_nexus.geometry.kernel_polygon import (
    build_kernel_dense_bitset_schedule,
    kernel_available,
    kernel_telemetry,
    reset_kernel_telemetry,
)

_polygon.build_fast_dense_bitset_schedule = (
    build_kernel_dense_bitset_schedule
)

from ogc_nexus.config import (  # noqa: E402
    MODEL_NAME,
    MODEL_VERSION,
    V4_ARMS,
    V4_CONFIG,
)
from ogc_nexus.optimization.early_floor import (  # noqa: E402
    last_early_cp_report,
    reset_early_cp_report,
)
from ogc_nexus.orchestration.pipeline import (  # noqa: E402
    last_report as pipeline_report,
    last_run_source as pipeline_source,
    run_pipeline,
)
from ogc_nexus.orchestration.v4 import (  # noqa: E402
    V4Runtime,
    select_repair_candidates,
)
from ogc_nexus.repair.screened import (  # noqa: E402
    last_screen_report,
    repair_target_misplacements,
    reset_screen_report,
)


_LAST_RUNTIME: V4Runtime | None = None


def algorithm(prob_info: dict, timelimit: float = 60) -> dict:
    """Return the best officially verified solution produced by NEXUS V4."""

    global _LAST_RUNTIME
    reset_kernel_telemetry()
    reset_early_cp_report()
    reset_screen_report()
    runtime = V4Runtime(V4_CONFIG)
    _LAST_RUNTIME = runtime
    return run_pipeline(
        prob_info,
        timelimit,
        arms=V4_ARMS,
        workers=V4_CONFIG.workers,
        target_seconds=V4_CONFIG.target_seconds,
        assignment_time_floor=V4_CONFIG.assignment_time_floor,
        repair=True,
        repair_candidates=V4_CONFIG.repair_candidates,
        floor_builder=runtime.build_floor,
        portfolio_builder=runtime.build_portfolio,
        repair_builder=repair_target_misplacements,
        guided_selector=select_repair_candidates,
    )


def last_run_source() -> str:
    """Return non-authoritative telemetry describing the winning stage."""

    return pipeline_source()


def last_report() -> dict[str, object]:
    """Return structured per-stage telemetry from the most recent run."""

    report = pipeline_report()
    report.update(
        model=MODEL_NAME,
        version=MODEL_VERSION,
        kernel_available=kernel_available(),
        kernel_telemetry=kernel_telemetry(),
        early_cp_floor=last_early_cp_report(),
        screened_repair=last_screen_report(),
    )
    if _LAST_RUNTIME is not None:
        report["v4"] = _LAST_RUNTIME.report()
    return report


__all__ = ["algorithm", "last_report", "last_run_source"]
