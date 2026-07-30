# Architecture

## Design goal

V4 is a deadline-aware portfolio, not one monolithic heuristic. Its central invariant is simple: **only an organizer-checker-verified strict improvement may replace the incumbent**. A verified safety schedule exists before any expensive worker starts.

## Execution flow

### 1. Budget and fallback

`orchestration.pipeline.run_pipeline` partitions the wall clock into heavy-search, verification, and return margins. `construction.fallback` creates a globally serial schedule and validates it immediately, so worker failure cannot produce an empty or partially scheduled answer.

### 2. Prefix floor

`search.prefix_race` runs four input-only construction lanes around the first meaningful release epoch:

- unchanged base order;
- one deterministic workload-prefix action;
- one CP-SAT assignment-guided action;
- a low-priority depth-zero insurance build.

`optimization.early_floor` optionally strengthens that result with the small-profile whole-instance CP model. The winning floor is captured before the main portfolio runs.

### 3. Profile routing

`orchestration.v4.V4Runtime` computes only input/floor-derived features:

- block count ≥ 150;
- weighted tardiness share ≥ 0.75;
- usable portfolio window ≥ 28 seconds.

If all three hold and no small-CP tail needs protection, the long-window funnel reclaims the otherwise idle downstream reserve. Other profiles use the regular arm portfolio.

### 4A. Regular portfolio

`search.portfolio` evaluates 56 frozen V4 arms over:

- assignment target (`off`, capacity, pure preference, and balance epsilons);
- dispatch policy (base, EDD, slack, MDD, SPT);
- one full-window priority-search arm.

The parent owns the baseline build. A fork pool uses at most four cores, worker failures are isolated, and each returned solution is rechecked by the parent.

### 4B. Dual-genotype funnel

`search.funnel` searches two complementary representations:

- a complete permutation of dispatch ranks;
- sparse random keys selecting a free placement row.

It performs shallow multi-start search, deterministic rank breeding, selected deep decodes at production polygon depth, and a parallel legacy/placement-key lane. The parent rechecks all promotable trajectories.

### 5. Repair

`repair.target` relocates blocks that missed their selected bay while preserving every other block and the moved block's occupancy duration. `repair.screened` uses conservative geometry screens to avoid checker calls that cannot improve the objective. The official checker remains the final gate.

### 6. Whole-instance CP

For guarded small profiles, `optimization.small_cp` runs one conservative bounding-box space-time CP-SAT model seeded by the best verified incumbent. It may return a certified optimum; timeout or rejection returns the incumbent unchanged.

## Geometry stack

- `construction.dense_bitset`: integer-grid occupancy and crane-aware construction
- `geometry.polygon`: exact-polygon overflow candidates
- `geometry.anchor_backend`: submitted compiled anchor kernel adapter
- `geometry.kernel_polygon`: final compiled candidate ranking and builder selection
- `geometry.triangle_collision`: conservative topology/triangle collision screens
- `geometry.candidates`: bounded contact and integer-coordinate candidates

The four `.so` files are the exact binaries from V4, relocated under `ogc_nexus.native`. If the compiled builder is disabled or unavailable, the code fails open to the Python/Shapely builder.

## Concurrency and safety

- maximum four worker processes, matching the competition CPU allowance;
- child trajectories are single-threaded;
- absolute monotonic deadlines, not accumulated relative sleeps;
- parent-side checker revalidation;
- same-day EXIT-before-ENTRY serialization;
- verified fallback retained across exceptions and timeouts.

## Public API

`ogc_nexus.api.algorithm(prob_info, timelimit)` is the single real entry point. Root-level `myalgorithm.py` is only a competition-compatible adapter. `last_report()` exposes diagnostics but never participates in routing or scoring.
