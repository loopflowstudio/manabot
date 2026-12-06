# Where Managym spends a decision

On an M1 mini, building and returning an Env observation accounted for much of the gap between a full training step and the same game played through the native rules interface. The two interfaces played the same 512 seeded UR Lessons versus GW Allies games with native trivial skipping. Both published the same folded choices, took 113,735 decisions, finished every game and produced digest `4384023519714133525`.

| Interface at `e0edc033d` | Instructions per decision | Total elapsed time, two runs |
| --- | ---: | ---: |
| `Env::step` | 326,803 | 3.943 s, 3.521 s |
| `Game::step` with observation events drained | 179,923 | 2.450 s, 1.983 s |

The 44.9% difference includes the returned observation, info, provenance and destruction of those values. Full games took 6.88–7.70 ms. Comparing that figure with reported Vintage games per core would require matching decks, policies, decision boundaries and hardware.

## Where the work goes

Inclusive main-thread samples on the release binaries at `e0edc033d` counted each matching stack once per row. Rows overlap. Sampling intervals were 2 ms for steps and 10 ms for search.

| Frame or group | Env steps, 1,329 samples | Rules only, 718 | Search, 6,988 |
| --- | ---: | ---: | ---: |
| Game step | 56.5% | 98.6% | 98.7% |
| Observation construction | 38.1% | 0% | 0% |
| Priority actions | 17.3% | 29.2% | 30.0% |
| Evaluate layer board | 8.6% | 15.9% | 15.5% |
| Drain pending trigger events | 6.5% | 12.7% | 12.4% |
| Publish action space | 1.3% | 2.4% | 1.6% |
| Allocator or vector growth | 7.4% | 7.5% | 7.8% |
| Game or Env clone | 0% | 0% | 0.17% |

- **Handler masks.** The trigger index already tests the union of event kinds before visiting individual sources. In search, named replacement and prohibition routines accounted for 0.11% and 0.17% respectively. A first read of a dirty layer board accounts for much of event draining. A broader mask would need to include delayed and off-battlefield candidates and preserve before-move snapshots.
- **Demand-driven history.** Only one search sample resolved to a named turn or damage history writer. Inlined updates have no independent sample count. Observations and cards that arrive later can read earlier events, so the cards currently on the board cannot determine which counters to keep.
- **Rollouts.** Search spent 98.3% of its samples in `Game::random_playout`, with zero in observation construction. The rules-only diagnostic measures a real cost at the training boundary. Search already takes the native path.
- **Layer invalidation.** A probe retained layer revisions when initializing combat declaration queues. All 141 constructed checkpoints, sizes and layers retained their counters and digests. Steps used 0.71% fewer instructions on average against 0.96% variation among controls. Search overlapped the control range. The probe was discarded.

## Reusing a payment decision

The initial profile found two callers solving a tap a second time. In Env steps, 28 samples reached the payment solver through an action description and 17 through execution. Search had 90 execution samples. The candidate retained the alternatives already computed for each permanent in an announced payment. A detached snapshot or a coupled mana model still uses the solver. A debug assertion compares each reused answer with a fresh solve.

The implementation comparison pairs `d57f74e4e9` with the payment change in `9b740d6157`. Both binaries used the same native release profile, Cargo lockfile, workspace default members, fixtures and mimalloc on the same Apple M1 running macOS 15.5. The counter is whole-process instructions retired from `/usr/bin/time -l`. The steps and search workloads ran serially. Only the constructed-board harness enabled the `benchmark` feature.

| Workload | Control, billions of instructions | Retained alternatives, billions | Reduction in mean instructions |
| --- | --- | --- | ---: |
| 512 Env games | 37.195, 37.584, 37.819, 37.789 | 36.680, 36.915, 36.912, 36.807 | 2.04% |
| Three Search-64 seeds | 823.402, 822.619, 824.561 | 816.685, 818.794, 813.288 | 0.88% |

The step comparison used two blocks in opposite orders. Search used candidate/control/control/candidate followed by control/candidate. Every candidate used fewer instructions than every corresponding control. Within each unchanged binary the largest spreads were 1.68% for steps and 0.68% for search. Elapsed times overlapped on the shared host. The step control ranged from 4.52 to 6.75 seconds and the candidate from 6.09 to 6.91 seconds. Search ranged from 110.98 to 131.34 and 101.91 to 134.40 seconds respectively. The elapsed-time ranges leave wall-time throughput unresolved.

In separate profiling runs at these revisions, the fraction of step samples containing `help_tap_options` fell from 26/908 (2.86%) to 3/1,913 (0.16%). In search it fell from 131/11,226 (1.17%) to 26/12,807 (0.20%). The profiled runs also reproduced the workload digests.

Both builds reproduced the step digest, all 120 search decision widths, 22,016 simulations, zero caps and each seed's ordered scores. On `kuruk-waterbend` and `convoke-diverse` at sizes 4, 8 and 16, all 39 measured cells had identical counters and digest inputs. The aggregate digest was `fcc080b0cf5ad150bec9b3df1b771ef472d4d86591824e9216cd8e44aa1c6ff9`. The checkpoint observations, continuations and decision captures produced identical bytes (SHA-256 `eb599a38945c57e08b1592d8dc01a045a6a3a07c7cc326b19fb3dd86c9e055ae`).

The diverse convoke cast-choice observation still built 0, 16 and 19 supply indexes as size increased. Each size ran zero exact plans in that observation. In a separate multicolor cast fixture, the retained alternatives were absent after cast execution, before the staged actions were published. Debug publication's fresh check recomputed them. A fixture with an additional waterbend cost exercises publication without staging and verifies exact labels for all five alternatives, both viewers' observations after restore, a reserved source and the next decision after tapping.

### Staged casts

A follow-up probe preserved the tap table across two operations after a cast. Clearing the pass loop changed only priority bookkeeping, and reconciling unchanged library tops had requested mutable state without changing the visibility mask. With both writes narrowed, a multicolor convoke/improvise cast retained its four tap alternatives before publication. A restored game offered the same labels, observations to both viewers, and next decision.

On the diverse convoke boards at sizes 4, 8 and 16, the probe reduced supply-index builds during cast-choice observation from 0/16/19 to 0/0/0. The size-8 and size-16 cast and choice steps also saved 16 and 19 builds respectively. All 39 cells kept the same outputs and payment-witness digests. The recipe bytes matched.

The control included the pass-1 change on the synced revision `db6f53b5b5`. Each release workload ran on the M1 mini in control/probe/probe/control order. Every run reproduced the step or search identities above.

| Workload | Control, billions of instructions | Probe, billions of instructions | Change in mean | Control spread |
| --- | ---: | ---: | ---: | ---: |
| 512 Env games | 36.354, 36.534 | 36.509, 36.525 | +0.20% | 0.50% |
| Three Search-64 seeds | 815.335, 806.354 | 810.617, 805.882 | −0.32% | 1.11% |

Both differences fell within repeat variation, and the elapsed-time ranges overlapped on both workloads. The staging optimization was discarded. Commit `5427f38dd7` keeps the verification fix. The debug check still recomputes every staged action and leaves a missing tap table empty, so debug and release exercise the same reconstruction path.

A release run of the retained revision reproduced the 113,735 steps, all three search score digests, every control work counter in the 39 constructed cells, and the recipe bytes. It used 36.523 billion instructions for steps and 812.874 billion for search, both within the synced control ranges.

## Viewer history during Monte Carlo search

Search-64 builds its possible worlds with full viewer knowledge. Once it picks an action, each random playout returns only the outcome and whether it hit the step cap. In the post-payment search profile, 270 of 12,807 samples included the opponent-deck evidence scan and 112 included policy history. These costs occur even though the simulation never requests an observation.

The candidate skips updates to the deck-evidence ledger, policy history and observation-event buffer on that private fork, starting with the scored action. It still delivers pending events to triggers, records committed events and updates hand and library knowledge. A caller that advances a live game with `random_playout` can still request its observations afterward.

The paired binaries used the synced source at `c2c40417a9` on the same M1 mini. Each workload ran in control/candidate/candidate/control order. Only the constructed-state binary enabled the benchmark feature.

| Workload | Control, billions of instructions | Candidate, billions | Change in mean |
| --- | ---: | ---: | ---: |
| 512 Env games | 36.335, 36.365 | 36.308, 36.354 | −0.05% |
| Three Search-64 seeds | 806.895, 810.446 | 785.402, 786.064 | −2.84% |

Both search runs retired fewer instructions than either control, whose spread was 0.44%. Search elapsed times overlapped on the shared host (86.76–98.38 s control, 96.95–99.69 s candidate). The step instruction ranges also overlapped. The measured gain is in search CPU work.

Every run reproduced the historical 113,735-step digest or all 120 search decision widths, ordered scores, 22,016 simulations and zero caps. The debug comparison checks each starting action against an ordinary observed playout at its terminal step and one step earlier. Both seats retained identical observation JSON, including policy history, and deck knowledge after search.

All 39 Kuruk and convoke cells matched on counters and outputs. At the synced revision both builds produced state digest `f72fc3277af754b06a110b17be27c6a978ad78772acd3e13b800f66bc4f43ce9` and recipe SHA-256 `147986b88a66ef7d0430d438ded6afa4b4455270666fbe25955496a136b4dd23`. Both hashes had already changed in the synced control.

## Static names in observation tokens

Continuation frames encode labels such as `paid spell` and Serde paths such as `EffectValue::TurnHistory` as BLAKE3-derived integers. The writer now computes each static path's value once per thread. Field names and execution labels with the same spelling share a value and retain their distinct token kinds. Runtime strings and definition references still use the current value and content pack. Debug builds check each reused value against the hash of its spelling.

At synced control `2fe2776e8c`, the change reduced mean retired instructions for 512 Env games by 1.84% on the M1 mini. The runs used two serial blocks in opposite orders. All four candidate counts (36.184, 36.320, 36.208, 36.311 billion) fell below all four controls (37.021, 36.787, 36.961, 36.970 billion). Control spread was 0.64%. Elapsed times overlapped at 4.13–4.96 seconds for control and 3.96–4.56 seconds for the candidate. All eight runs reproduced the 113,735 decisions, zero caps and step digest.

In separate step profiles, 14 of 1,702 control samples included BLAKE3 compression under effect execution, compared with 1 of 2,153 candidate samples. Search-64 instruction counts overlapped (817.498 and 810.275 billion control, 815.202 and 814.140 billion candidate). The +0.10% difference in search means was within the 0.89% control spread. Both builds reproduced all 120 decision widths, ordered score digests, 22,016 simulations and zero caps.

All 39 Kuruk and convoke work records matched, including their outputs and aggregate digest. The recipe diagnostic included each seat's canonical observation JSON and independently serialized continuation frames. Its SHA-256 matched across the two builds. Thirteen additional checkpoints covering modal choices, discard and face-down cards gave byte-identical output for both seats, including two acting-seat views with nonempty execution tokens.
