# Card predicate reads during layer evaluation

**Plan zero implementation slices. Keep the engine at `d520ba22df`.** Preparing a matcher once per single-zone count reduced the share of full Search-64 CPU samples in `LayerValueEnv::objects` from 2.89% to 1.96%. At 16 graveyard cards, Fiend Artisan's cold characteristics read fell from 4.28 to 3.43 µs. Neither that probe nor the general matcher hoist delivered a repeatable improvement on the two full curated workloads.

## Same-machine decision

Each comparison used its own paired base runs. The table reports median elapsed time. The last column is the median of each run's slowest reply.

| Comparison | Runs per arm | 512 games, base → probe | Full Search-64, base → probe | Worst reply, base → probe |
| --- | ---: | ---: | ---: | ---: |
| Prepare matchers for all public-zone clauses | 2 | 6.292 → 6.878 s (+9.3%) | 143.184 → 152.479 s (+6.5%) | 3.106 → 3.322 s |
| Direct count for an unrestricted single-zone selector | 3 | 6.503 → 7.170 s (+10.3%) | 145.424 → 148.779 s (+2.3%) | 3.131 → 3.328 s |

The direct probe in `measure/count.patch` reuses `as_each_zone_card`. It builds one matcher, iterates only the named owners' graveyards or exile zones, and excludes arrivals and their meld partners with `input.departed_zone`. Each match reads the individual card's characteristics, CDA power, mana value and arrival history as needed. Every other selector uses the original visitor.

Full search times in run order were 180.065, 141.309 and 148.779 s for direct counting, paired with 145.424, 147.135 and 142.525 s on base. The third pair followed the first two disagreeing in direction. A separate short sequence favored direct counting on steps (6.204 and 6.201 s versus 6.698 and 6.674 s). The timed full workloads used 99% CPU and recorded zero cgroup throttles. The short and full runs disagree on the direction of the elapsed-time change. The remaining four read queries under this stack occupied 60 of 22,377 samples (0.27%) on the direct build. These results do not justify extending the cache lifetime into the mutable predicate or game state.

## Where release time went

Both probes start independently from `d520ba22df`. The base Search-64 CPU profile attributes 6,789 of 22,591 samples (30.1%) to priority action generation and 3,776 (16.7%) to board evaluation. Ordinary steps have a different shape. Of 1,651 samples, 515 (31.2%) entered observation construction, 338 (20.5%) entered priority action generation and 172 (10.4%) entered board evaluation.

| Full Search-64 inclusive stack | Base | General scan probe | Direct count probe |
| --- | ---: | ---: | ---: |
| All CPU samples | 22,591 | 23,467 | 22,377 |
| `Eval::instruction_range` | 4.53% | 4.32% | 3.67% |
| ↳ `read_bound_value` | 3.00% | 2.66% | 2.02% |
| ↳ `LayerValueEnv::objects` | 2.89% | 2.52% | 1.96% |
| ↳ any of the four `CardPredicate::reads_*` queries | 0.63% | 0.31% | 0.27% |

Each row counts a stack once. The rows overlap. The general scan built the first matcher inline and collected any alternatives once per occupied zone and owner. Its patch is `measure/candidate.patch`.

The narrower probe recognizes unrestricted counts of cards in one public zone, the selection used for First-Time Flyer's Lesson check and Dragonfly Swarm's power. It removes per-card clause selection and matcher setup on that path. Remaining subtype, printing and source checks still run where required. MTG-664's earlier Search-64 profile had 876 object-count samples among 24,317, including 201 in the four read queries. The table above uses fresh samples at the current base.

## Constructed boards and equivalence

Cold priority characteristics, in microseconds. Each cell is the median from two pinned processes per build, each reporting the harness median of three operations.

| Board | Size | Base | Direct count |
| --- | ---: | ---: | ---: |
| Fiend Artisan, creature cards in graveyard | 4 | 2.34 | 2.12 |
| | 8 | 3.07 | 2.48 |
| | 16 | 4.28 | 3.43 |
| Diverse statics, battlefield control | 4 | 3.29 | 3.02 |
| | 8 | 5.68 | 5.37 |
| | 16 | 14.27 | 16.13 |

Fiend Artisan's measured cost grew 1.83× on base and 1.62× with direct counting as size quadrupled. The battlefield control grew faster than size on both builds (4.34× and 5.35×). Its size-16 direct-count samples were 14.47 and 17.79 µs. The two full-sweep runs at the same checkpoint gave 14.19 and 14.42 µs.

Every arm completed 512 games and 113,735 steps with zero caps and digest `4384023519714133525`. All 120 search decisions, 22,016 simulations, action-count vectors and full BLAKE3 score digests matched. The three budget digests were `5846306511490100383`, `6849724801651806960`, and `874563612510166907`. All 231 `bench_states` rows had identical non-timing work and outputs, with aggregate digest `4532f5f4bb740c893d3ca01e9aa3a201764505cd572d4bb62c2ce900fe07a6c6`. The nested mana value, CDA power and arrival debug test passed on both probes. All 56 CR 613 tests passed with direct counting.

## Reproduce the measurements

The dedicated RunPod rental used AMD EPYC 7443P and rustc 1.100.1. The two default workload binaries were compiled together with locked release workspace defaults and the normal allocator. Timings used a single pinned CPU and no profiler. Separate gperftools samples used those same binaries. Only `bench_states` enabled `--features benchmark`. Hardware `perf stat -e instructions` was denied. Cachegrind guest-instruction counts on 512 games were 36.004 billion (base), 35.734 billion (general scan), and 35.691 billion (direct count). On the separate eight-reply `bench_search --layers` fixture they were 10.268, 10.238 and 10.229 billion. The full search profile and elapsed measurements cover seeds 1–3.

Run `uv run --no-project python .lf/scratch/measure/verify.py` to compare the receipts with each other and `managym/perf/baseline.json`. Raw profiles, per-seed score digests, timing samples and constructed-board work are under `measure/results/`. `measure/summarize-profile.py` accepts a collapsed `*.stacks.gz` profile. The scripts and both independent source patches are alongside the receipts. Both probes lived on the rental. Scratch is local and untracked.

The receipts were verified locally before releasing the rental. The provider then returned no pod for its ID.

The repository workflow validator failed against lf 0.16.1. Its schema requires an `interactive` field and does not accept the emitted `breakpoint` step. The validator and graphs match the checkout base. Details are in `measure/workflows.log`.
