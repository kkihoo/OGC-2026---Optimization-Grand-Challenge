#!/usr/bin/env python3
"""Run one solver module on one instance and emit a reproducible JSON row."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("instance", type=Path)
    parser.add_argument("--module", default="ogc_nexus")
    parser.add_argument("--timelimit", type=float, default=60.0)
    parser.add_argument("--include-report", action="store_true")
    args = parser.parse_args()

    solver = importlib.import_module(args.module)
    checker = importlib.import_module("utils")
    problem = json.loads(args.instance.read_text(encoding="utf-8"))
    started = time.monotonic()
    solution = solver.algorithm(problem, args.timelimit)
    elapsed = time.monotonic() - started
    result = checker.check_feasibility(problem, solution)
    serialized = json.dumps(
        solution,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    row = {
        "module": args.module,
        "instance": args.instance.name,
        "timelimit": args.timelimit,
        "elapsed": elapsed,
        "result": result,
        "solution_sha256": hashlib.sha256(serialized).hexdigest(),
        "source": getattr(solver, "last_run_source", lambda: None)(),
    }
    if args.include_report and hasattr(solver, "last_report"):
        row["report"] = solver.last_report()
    print(json.dumps(row, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
