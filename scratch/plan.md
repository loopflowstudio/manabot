# MTG-619 Card coverage skills

Card cohorts should improve engine clarity, simplicity, elegance and
performance alongside rules coverage. This includes MTG-485's comparative
prior-art work and builds on MTG-623 (PR #688) and MTG-586 (`cbcfcdc92`).

## Completed slices

1. `1e0829d42` made vocabulary splits, shared-rule precedents and justified deferrals explicit.
2. `2d1efef21` required one cited precedent per changed mechanism, further research for open questions, and measurements for speedup claims.
3. `e06699e94` kept mechanism notes through review and gave concept review the citation check.
4. `09fafe666` kept card-only stress shapes through measurement, with recovery from the slice commit.
5. `2641f88fe` gave each large-board workload one entry under `## Stress shapes`, linked from any affected mechanism.

Concept review at `2641f88fe` found no remaining mismatch or deferred
findings. The workflow validator compiled all six graphs and resolved their
skills. This branch changes skills and review notes only. It adds no cards or
large-board workloads to exercise with `bench_states`.

## Card performance check

Base `8857f06e5` and candidate `3710e21c2` share the same `managym` Git tree
(`1194104c36f5`). Both measurements used the same uninstrumented, locked
Cargo release build. Each default workload ran once per revision on the same
arm64 Mac, with retired instructions counted by `/usr/bin/time -l`.

| Workload | Base instructions | Candidate instructions | Change | Matching behavior digest |
| --- | ---: | ---: | ---: | --- |
| `bench_steps`, 512 games, 119,453 steps | 36,914,946,904 | 36,903,692,242 | −0.030% | `9897414478134187774` |
| `bench_search`, 40 decisions per seed | 632,447,698,135 | 632,387,169,026 | −0.010% | Seeds 1–3 in order: `16432375288198849020`, `12945150739141146268`, `200128212830785895` |

Route `clean`. Both instruction deltas fall within the 2% budget and every
behavior digest matched, including the full BLAKE3 search digest for each seed.
