# MTG-664 — continuous-effect generator indexing

**Plan zero implementation slices. Keep the layer evaluator at 6dab22226b.** Rebuilding a `StaticSourceIndex` sent only 14.2% of live slot visits through node collection on the curated steps workload. Classifying candidates still visited every live slot. Neither ordinary steps nor full Search-64 demonstrated a net speedup. Some dense-board measurements improved, with overlapping timing ranges. The disposable probe and raw measurements are in `measure/`.

## Same-host release comparison

One dedicated RunPod rental, Intel Xeon Gold 6133, rustc 1.100.1. Both builds used the same locked Cargo workspace default members, normal allocator, release optimizations and native trivial skipping. Clean timings used executables built without the benchmark feature. Runs were serial, in base/index/index/base order. All eight timing processes received 99% CPU and recorded zero cgroup throttles.

| Duration | Base | Indexed | Change in median |
| --- | ---: | ---: | ---: |
| 512 curated games | 10.989 s | 11.439 s | +4.10% |
| Full Search-64, 120 decisions | 239.842 s | 242.364 s | +1.05% |
| Worst Search-64 reply per run | 5.285 s | 6.083 s | +15.11% |

The primary timing ranges overlapped. In search, seed 1 improved from 95.18 to 90.59 s, seed 2 went from 86.41 to 91.52 s, and seed 3 from 58.24 to 60.25 s. Four further measurements per arm pinned to one CPU gave **10.732 vs 10.772 s** on ordinary steps (+0.37%) and **2.805 vs 2.952 s** on eight layer-rich Search-64 decisions (+5.22%).

The rental denied the hardware retired-instruction event. Cachegrind counted **36,773,657,844 vs 36,418,279,766 guest instructions** on the identical release step executables (−0.97%). This is a software count. The fixed-core runs checked whether the instruction saving translated to elapsed time.

## Where the engine spends time

The current base profile recorded 24,317 CPU samples during full Search-64. Priority action generation accounted for 7,328 (30.1%) and board evaluation for 4,207 (17.3%). Within board evaluation, 1,338 samples reached `instruction_range` (5.50% of the whole workload), 243 reached `take_slot`, 214 reached `build_seed`, 103 reached resolved-record lookup `effects_on` (0.42%), and 12 reached battlefield static-source reordering. These are inclusive stacks. On ordinary steps, observation construction accounted for 1,018/3,075 samples (33.1%), priority action generation for 541 (17.6%), and board evaluation for 314 (10.2%).

The ffa91c experiment had already shown that bypassing Storied saved zero board rebuilds. Its layer and static evaluator sources match this base. Here the probe narrowed discovery *within* a rebuild. It collected condition-independent generators while initializing slots, indexed resolved-record hosts, and published statics from printed sources plus hosts that acquired statics. Counter effects, command-zone sources, entry projections and the layer-6 grant fixpoint kept their usual ordering. The debug oracle visited all live slots. Scratch storage belonged to the evaluation thread, so forks and revision invalidation kept their existing representation.

Across 216,437 evaluations in a separate counter-enabled step run, 449,586 of 3,159,395 live slot visits became generator candidates, and 170,500 slots were candidates for publishing statics. Boards with any continuous record previously checked 1,627,604 slots for records. Only 98,409 were live record hosts. The prior evaluator already reads `SourceSeed.nodes` while initializing each required characteristics slot and publishes a sparse downstream `LayerBoard.static_sources`. The new index must classify and revisit sources on each rebuild. Recipients still need characteristics and still participate when a source's effect applies to them.

In the separate layer-rich search profiles, both builds spent 64 samples in `instruction_range` and 168 in board evaluation (852 base samples, 807 candidate). In the ordinary steps profiles, board evaluation appeared in 314/3,075 vs 270/2,984 samples. These samples identify costs but give limited precision for small differences between builds.

## Large-board scaling

The full `bench_states` sweep covered all layers and checkpoints at sizes 4, 8 and 16 in the three requested states. The table shows cold priority characteristics and the damage step. Each cell is **base / indexed**, in milliseconds, from eight fixed-core process medians per arm. Each process reported the harness median of three samples.

| State and operation | Size 4 | Size 8 | Size 16 |
| --- | ---: | ---: | ---: |
| Diverse statics, cold characteristics | .00935 / .00589 | .01719 / .01210 | .05207 / .03142 |
| Diverse statics, damage | .216 / .147 | .272 / .213 | .633 / .404 |
| Duplicate creatures, cold characteristics | .00365 / .00364 | .00552 / .00389 | .00701 / .00574 |
| Duplicate creatures, damage | .284 / .190 | .380 / .250 | .518 / .541 |
| Duplicate tokens, cold characteristics | .00335 / .00451 | .00412 / .00499 | .00613 / .00603 |
| Duplicate tokens, damage | .189 / .268 | .314 / .352 | .490 / .393 |

Diverse-statics damage had the clearest median improvement. At size 16 its sample ranges were .396–.795 ms on base and .390–.622 ms indexed. The cold characteristics median on that state grew by 5.6× on base and 5.3× indexed as size grew 4×. Generator discovery leaves source-to-recipient evaluation in place. Damage rebuilt one board at each size for diverse statics, six for duplicate creatures and seven for duplicate tokens in both builds. Allocation counts matched in all 18 table cells. Diverse-statics damage made 280, 502 and 910 allocations respectively. The dense-board median gain and mixed duplicate-board results did not carry through to the primary release workloads.

## Verification and receipts

- Steps matched at 113,735 decisions, no caps, digest `4384023519714133525`. All search action counts, all three ordered BLAKE3 score digests, 22,016 simulations and zero caps matched across 120 decisions.
- All 351 constructed checkpoint/layer rows had identical work and outputs. Their aggregate BLAKE3 was `6dd0437fa73771d52c473b8b31e28d979e4a3eb6a7ab02e14e711ff7a5592684`. The fixed-core scaling and allocation runs also matched their own aggregate digest.
- All 22 debug statics cache tests and 56 CR 613 tests passed on the probe. They cover prospective entry, grants and losses, control and phasing in forks, command-zone conditions, and copy/attachment timestamps. The existing compile-time Game size ceilings held.
- Recheck the local receipts with `uv run --no-project python .lf/scratch/measure/verify.py`. The exact disposable diff is `measure/candidate.patch`. Build and run commands are in `prepare.sh`, `compare.sh`, `diagnostics.sh` and `scaling.sh` under `measure/`. Release binaries were saved separately before switching Cargo features.
- Both rental IDs were released and verified absent from the provider inventory. The first allocation failed to mount its volume and ran no workload. The tracked tree is clean. The repository workflow validator still rejects the installed lf 0.16.1 breakpoint schema and missing `interactive` field, as it did on ffa91c. See `measure/workflows.log`.
