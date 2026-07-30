# Refactoring and provenance

## Starting point

The final submitted V4 ZIP contained 51 files:

- 47 Python files;
- four CPython 3.12 Linux x86-64 native kernels;
- 11 stacked `myalgorithm_*_lab.py` wrappers between the public entry point and the solver pipeline.

Archive SHA-256:

```text
d87f9fe1b4daf6c011d98924750c5c32cbfc1d31af20d7759f555c759170114f
```

The complete member list and hashes are preserved in `artifacts/submission_OGC_NEXUS_V4.manifest.json`.

## Consolidation

| Original concern | Portfolio location |
|---|---|
| 11 entry-point wrappers | `api.py`, `config.py`, `orchestration/v4.py` |
| `fallback_pbss.py` + `safe_fallback.py` | `construction/fallback.py` |
| three polygon-kernel adapter generations | `geometry/anchor_backend.py`, `geometry/kernel_polygon.py` |
| topology + triangle collision screens | `geometry/triangle_collision.py` |
| three repair-screen layers | `repair/screened.py` |
| budget helper | merged into `orchestration/pipeline.py` |
| kernel builder resolver | merged into `geometry/kernel_polygon.py` |
| rank breeding operators | merged into `search/evolutionary.py` |
| one-flow helper used by V4 | merged into `construction/dense_polygon.py` |

The cleaned package contains 29 logic modules. Empty `__init__.py` files remain only to make package boundaries explicit.

## Removed code

The cleanup removed code that was reachable only as an abandoned experiment API, including:

- the unused sequential construction ladder (V4 uses concurrent insurance);
- standalone evolutionary and multi-start runners not called by the final funnel;
- dormant orientation/depth portfolio families absent from the final V4 arm set;
- unused candidate filters, objective helpers, rewrite utilities, and telemetry-only counters;
- Python caches, a failed local virtual environment, benchmark scratch outputs, and old wrapper files.

No organizer `utils.py`, public instances, earlier submission ZIPs, or private leaderboard artifacts were copied into the portfolio repository.

## Behavioral preservation

The refactor was validated from the extracted final ZIP and the reorganized package against the same organizer checker. Representative paths include:

- short safety floor (`prob_1`, 3 seconds);
- regular portfolio on 150–250 block cases (`prob_26`, `prob_38`, `prob_40`, 10 seconds);
- long-window dual-genotype funnel (`prob_26`, 45 seconds).

All five rows reached Stage 5 and produced identical objective values and exact solution hashes. The machine-readable baseline is `artifacts/regression-baseline.json`.

## Source map

`artifacts/source-map.json` maps every original Python and native member to its new location. Multiple original paths may map to one clean module because their behavior was folded into one explicit implementation. The map is intended for code review and provenance; it is not imported at runtime.
