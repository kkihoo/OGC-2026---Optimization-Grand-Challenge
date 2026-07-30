# OGC NEXUS V4

**Tier 9 · OGC 2026 Optimization Grand Challenge**

OGC NEXUS V4 is a deadline-aware hybrid solver for space-time block
scheduling. It jointly optimizes entry and exit timing, bay assignment,
orientation, and integer placement while satisfying crane-path and collision
constraints.

The objective combines tardiness, bay-load balance, and bay-preference loss.

## Solver

```mermaid
flowchart LR
    A["Verified feasible seed"] --> B["Profile routing"]
    B --> C["4-core search portfolio"]
    B --> D["Evolutionary funnel"]
    C --> E["Targeted repair"]
    D --> E
    E --> F["Small-profile CP-SAT"]
    F --> G["Official-checker keep-best"]
```

- geometry-aware dense construction with native candidate kernels;
- CP-SAT targets for bay preference and load balance;
- parallel dispatch and placement search using at most four workers;
- dual-genotype evolutionary search for large tardiness-heavy instances;
- targeted relocation repair and whole-instance CP refinement;
- verified fallback, strict wall-clock guards, and checker-gated promotion.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the execution flow.

## Structure

```text
.
├── myalgorithm.py              # competition entry point
├── src/ogc_nexus/
│   ├── orchestration/          # V4 pipeline and budget control
│   ├── construction/           # feasible seed and dense placement
│   ├── geometry/               # polygon logic and native kernels
│   ├── optimization/           # assignment and CP-SAT refinement
│   ├── search/                 # portfolio and evolutionary search
│   ├── repair/                 # targeted relocation
│   └── validation/             # official-checker adapter
└── scripts/run_instance.py
```

## Run

The native extensions target Linux x86-64 and CPython 3.12.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

The organizer-provided `utils.py` is required for local validation and is not
redistributed in this repository.

```bash
PYTHONPATH=/path/to/official-checker \
python scripts/run_instance.py /path/to/problem.json --timelimit 60
```

Competition API:

```python
from ogc_nexus import algorithm

solution = algorithm(prob_info, timelimit=60)
```
