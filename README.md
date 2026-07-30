# OGC NEXUS V4

Final submitted solver for the **OGC 2026 Optimization Grand Challenge**, reorganized as a portfolio-quality codebase.

> **Final result: Tier 9**
>
> Team progression: **Tier 13 → Tier 12 → Tier 9**

이 저장소에는 마지막 제출 모델인 **V4만** 남겼습니다. 제출 ZIP에 누적되어 있던 실험용 진입점과 중복 wrapper를 제거하고, 실제 실행 흐름을 기능별 패키지로 다시 구성했습니다.

## What changed

The submitted V4 archive contained **51 files**: 47 Python files and four compiled geometry kernels. Its final entry point reached the solver through 11 stacked `myalgorithm_*_lab.py` wrappers. This edition keeps the submitted decisions and removes the historical scaffolding:

- 11 wrapper layers → one explicit `V4Runtime`
- duplicate fallback, repair-screen, polygon-adapter, and collision modules merged
- unused standalone experiment runners and dormant arm families removed
- 29 responsibility-based logic modules remain, plus four submitted native kernels
- about 2,000 lines of wrapper/dead code removed from the audited Python runtime
- `utils.py`, training instances, earlier submissions, and benchmark scratch files are not redistributed

The original archive identity and every member hash remain recorded in [`artifacts/`](artifacts/).

## Result and problem

The solver jointly decides block entry/exit timing, bay assignment, orientation, and integer placement under crane-path and collision constraints. The objective combines:

1. tardiness,
2. normalized bay-load imbalance,
3. bay-preference loss.

V4 was the team's final submitted model and reached **Tier 9**, after earlier leaderboard snapshots at Tier 13 and Tier 12. The competition does not expose an exact rank within a tier, so this repository reports only the verified tier progression.

## Architecture

```mermaid
flowchart LR
    A["algorithm(prob_info, timelimit)"] --> B["Verified serial fallback"]
    A --> C["Prefix / CP floor"]
    C --> D{"Large tardiness profile?"}
    D -- No --> E["4-core target + order portfolio"]
    D -- Yes --> F["Dual-genotype evolutionary funnel"]
    E --> G["Targeted relocation repair"]
    F --> G
    G --> H["Small-profile whole-instance CP"]
    B --> I["Official-checker keep-best"]
    C --> I
    E --> I
    F --> I
    G --> I
    H --> I
```

Core techniques:

- guaranteed feasible fallback built before expensive search;
- geometry-aware dense construction with four CPython 3.12 native kernels;
- CP-SAT assignment targets for preference and load balance;
- four-core, failure-isolated portfolio search;
- squeaky-wheel optimization over dispatch ranks;
- a second sparse random-key genotype over placement rows;
- checker-gated repair and whole-instance CP refinement;
- strict wall-clock reserves and keep-best promotion at every stage.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full execution flow and [`docs/REFACTORING.md`](docs/REFACTORING.md) for the 51-file consolidation audit.

## Repository layout

```text
.
├── myalgorithm.py              # competition-compatible adapter
├── src/ogc_nexus/
│   ├── api.py                  # public API
│   ├── config.py               # frozen V4 policy
│   ├── orchestration/          # explicit V4 flow and keep-best pipeline
│   ├── construction/           # dense constructor and safety floor
│   ├── geometry/               # polygon logic and compiled acceleration
│   ├── optimization/           # assignment and whole-instance CP-SAT
│   ├── search/                 # portfolio, SWO, funnel, placement keys
│   ├── repair/                 # checker-screened relocation
│   └── validation/             # organizer checker adapter
├── scripts/run_instance.py     # reproducible single-instance runner
├── artifacts/                  # archive manifest, source map, regression rows
└── docs/                       # architecture and refactoring notes
```

## Environment

The submitted native extensions target:

- Linux x86-64
- CPython 3.12
- the organizer environment (`numpy`, `shapely`, `ortools`)

Create an environment and install the package:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

The organizer's official `utils.py` is intentionally not included. Put its directory on `PYTHONPATH` when running locally:

```bash
PYTHONPATH=/path/to/official-checker \
python scripts/run_instance.py /path/to/prob_1.json --timelimit 60
```

The competition-facing API is unchanged:

```python
from ogc_nexus import algorithm

solution = algorithm(prob_info, timelimit=60)
```

## Regression evidence

All rows below passed the official checker through Stage 5 and matched the extracted V4 archive by exact solution SHA-256 under the same test conditions.

| Instance | Limit | Objective | SHA-256 prefix |
|---|---:|---:|---|
| `prob_1` | 3 s | 1,499 | `dbe54649d10a` |
| `prob_26` | 10 s | 20,073,549 | `30269328cc78` |
| `prob_38` | 10 s | 51,518,977 | `8236273e80a4` |
| `prob_40` | 10 s | 3,380,609 | `e2f21bdee133` |
| `prob_26` | 45 s | 9,432,700 | `2fd852bfa7f2` |

The 45-second row exercises the long-window dual-genotype funnel; the 10-second rows exercise the normal portfolio and large-instance safety floor. Full hashes are in [`artifacts/regression-baseline.json`](artifacts/regression-baseline.json).

## Provenance

- Final submitted archive: `submission_OGC_NEXUS_V4.zip`
- SHA-256: `d87f9fe1b4daf6c011d98924750c5c32cbfc1d31af20d7759f555c759170114f`
- Original contents: 51 files
- Public source map: [`artifacts/source-map.json`](artifacts/source-map.json)

Organizer code, checker code, datasets, and problem-statement assets remain subject to their original terms and are not copied into this repository.
