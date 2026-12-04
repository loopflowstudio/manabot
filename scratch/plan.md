# MTG-697: Optimize Scene L4 training throughput and run an equal-time comparison against v11

## Outcome

- **Matched L4 throughput (met, `01c7b73f35`):** one L4, serial and alternating, warm median active ms per collected row at the 16-stream TLA recipe: pre-R14 Scene **4.431**, post-R14 eager Scene **3.202**, v11 **3.824** (**0.837×**; 0.809/0.860 by block order). Receipts in `experiments/reports/tla_scene_throughput.md`. This is the starting measurement for optimization.
- **Playing-strength readout (met, sealed):** three admitted equal-time scores (55.5%, 52.0%, 51.6%), seed 60904 equal-update, all 19 `native-v4` points; seed 60903 lacks a u400 time partner and one equal-update leg (two causes recorded). Frozen; not rerun.
- **Scene runtime optimization (reopened 2026-12-04, open):** make Scene training as fast as we can on one L4 at **w64l2 and w160l8**, across **16-row and 64/128-row execution chunks**, with numerical parity and checkpoint compatibility, measured as before-vs-after warm ms/row against current eager Scene on the same L4 host. Keep the equal-time report intact.

## Direction (2026-12-04, Jack Heart, Task steer)

"Do not stop at matching v11 (0.84x) — push Scene training throughput on L4 as fast as we can make it (both w64l2 and w160l8, across 16-row and 64/128-row execution chunks) while keeping numerical parity and checkpoint compatibility." Named targets: host preparation in `manabot/scene/input.py`, `torch.compile` on Scene/SceneBlock/message passing, cuDNN GRU backward and `multiplicity_keys` SDPA head padding (16→24), other collection/learner hot spots. Budget: USD 2.36 of USD 18 spent.

This reverses the headless realign `8b9e7e81f` that retired runtime work. The earlier "Drop" findings for the preparer, recurrence, compile and padding are back in scope.

## Headless choices (for `ship-review`)

- **Control is current eager Scene, not v11.** Each candidate is timed against eager on the same host in six cells (w64l2/w160l8 × 16 rows original windows / 64 rows logical 256 / 128 rows logical 256). Compare implementations within a column; the 16-row and wide columns change the Adam schedule.
- **First candidate: chunk-wide numeric projection in Python** (review recommendation). Laptop profile of 30 warmed learner preparations on the reordered Opt/Unsummon fixture: 1,440 `read_numeric` calls = 41 of 94 ms. *Passed over:* moving packing, vocabulary and readings into Rust now — duplicates the model's reading contract; a native packing trial comes only if Python assembly still dominates after this.
- **Adoption per regime.** Report all six cells; adopt a candidate where it wins repeatably, limited to the measured regime when selection is simple and compatible. A block-order reversal means another paired block or "inconclusive". *Passed over:* adopting on the 16-row cell alone.
- **Compile adoption needs break-even.** Report cold compile cost and break-even in updates against intended run length before making compile a default.
- Equal-time study choices (64 deck-disjoint deals, 16-stream strength arm, v11-anchored windows, exploratory framing) stand. Report opener stays frozen; optimization results are a new dated section.

## Review targets (next pass)

1. `experiments/tla_scene_timing.py` labels each arm with its implementation and groups summaries by (size, execution rows, logical minibatch, implementation). A w160l8 16-row arm no longer pools into the w64l2 summary (today `tla_scene_timing.py:486`); a test fails if it does. Receipts record real rows, exposures, forward counts, Adam steps, peak allocation, GPU UUID; compile startup separate from warm medians; per-block ratios kept. Fresh Etude run address.
2. Preparation time is instrumented on real learner chunks (`damped_policy.py:350`) and collection separately, over the collected-row denominator, nested phases not summed into totals. The nested damped-policy timer contract (`Minibatches/Forward and loss/Preparation and transfer` → `time/learning/minibatches/forward_and_loss/preparation_and_transfer`) is documented in `docs/experiment-metrics.md`.
3. Chunk-wide numeric projection: gather raw values across the selected rows, transform each present kind once with its existing readings, emit the same `PreparedScene` (order and absent-kind matrices preserved, one owner for coordinate rebasing). `read_numeric` runs once per present kind per chunk. `tests/model/test_scene_vector.py` repeated/reordered scry rows give identical prepared arrays, individual scores, gradients and native slots versus the row-local path.
4. Parity harness for any candidate vs eager on fixed rows and weights: every legal log probability and value ≤1e-6 CPU float32 and ≤2e-3 L4 BF16, before and after fused Adam; zero nonfinite steps; batch/individual gradients; multiplicity equivalence; a frozen raw checkpoint reopens under the candidate and a candidate save under the eager reader with unchanged parameter keys and architecture receipt.
5. One L4 rental times eager vs chunk-wide projection in all six cells (alternate, then reverse), plus w160l8 dispatch/head widths captured. Spend recorded in the report.

## Passes

Done:
- **1a** `8b57f7bb9` froze deals, milestone jobs, equal-time admission, CPU scoring. **1b** `4d58d6616` same-host timing harness. **1c** `01c7b73f3`/`7c1d3b447` L4 timing; target met.
- **2** `25f1c26f5` strength training (4 runs) and admission rows. **3** `e4dad1580` scoring from the sealed tournament. **4** `3233bb233`/`54e1b46fd` SDPA widths, complete-deal tables. **5** `8ea8f1844` binds scores and replays to the cited `TournamentRun`; tables reproduce byte for byte from R2.

Remaining (each one paired L4 timing block against eager):
- **6 — workload-paired harness + host preparation.** Targets 1–5 above. Teaches what share of a whole update preparation is at each size and chunk, and whether removing repeated projection moves warm ms/row.
- **7 — GPU candidates.** (a) `torch.compile` where training actually calls the model: `SceneBlock.forward` (or its message/MLP region if jagged SDPA breaks the graph), reached from `score_batch` (`scene_policy.py:384`); compiling `ScenePolicy.forward` alone leaves both timed paths eager. Check dispatch, graph breaks/recompiles with changing game shapes, cold and warm at both sizes; physical-token bound from `live_tokens.py:66`. (b) 64-step chunked recurrence through the shared `packed_gru` keeping every step output (Scene pools spans, `scene_policy.py:298`), live-prefix hidden state and gradients across boundaries. (c) fused/cheaper additive log-multiplicity bias at `scene_policy.py:68` vs the flash path, fractional counts and expanded gradients. Each must pass target 4's parity; a slower or numerically different trial leaves eager.
- **8 — promote and report.** Turn winners on by default for their measured regimes, delete the replaced paths, report section with six-cell before/after tables, spend, and native packing trial only if preparation still dominates.

### Incomplete strength point accepted (headless, for `ship-review`)

Seed 60903 equal-update stays 63/64 deals (deal 39 leg 2: two timeouts, release retry hit 113 opponent permanents vs v11 capacity 96). *Passed over:* raising observation capacity — changes a saved input contract; separate outcome.

## Behaviour a faster implementation must keep

Identical native rows, features, slots, rejections and visibility; identical weights, head widths, trunk depth, parameter keys and vocabulary binding; learning rule unchanged (filtering, logical denominators, clip, Adam steps, 1% unreadable allowance reported). Observed hazard: selecting scry, its preceding priority, then scry again can cross native buffers and repeat a row; rebasing against contiguous source order gives valid-looking logits for the wrong Command. Keep temporary arrays chunk-scoped and detached printing vectors owned by the collection scope.

## Equal-time comparison design (`experiments/tla_scene_throughput.py`)

- **Training:** `frontier.train_input_comparison` for both arms (BF16 CUDA, live-token v11, current-self play, both seats, complete games, common schedule, open decklists) on `tla_frontier.corpus()`. **2 fresh Scene + 2 fresh v11 seeds**, same commit, same L4 class, **unchanged 16-stream recipe** (`streams=16`, 16-row chunks, `learning.minibatch_rows=None`). Raw milestone exports dense (start every 5 updates; size from the smoke). Scene trains through `u400` and whatever extra time equal-time pairing needs, within cap.
  - *Passed over:* promoting a matched wider setting (`streams=64`, `minibatch_rows=64`) for both arms. It changes games per iteration, selection groups and the Adam schedule — a different learning question outside the behavior-preserving scope. Wider settings stay throughput probes.
- **Equal time:** anchors are v11 `u200`/`u400` cumulative `Counts.training_seconds`; the Scene partner is the latest raw checkpoint with `0.95 × budget ≤ seconds ≤ budget`; a missing partner is reported missing. (A 25-update grid can leave 8% unused even at near-equal speed, hence the dense export; `tla_control.comparable_time`'s 15% and `checkpoint_hours`' wall timestamps are not used.) If Scene turns out faster, the anchors still stay on v11.
- **Evaluation:** 64 frozen deck-disjoint held-out deals — `held_out_deal(i)` for `i in 0..73` minus `{5, 6, 8, 15, 26, 27, 30, 35, 38, 49}` (128 distinct main decks, 0 exact main-deck overlaps with the training roster; the first 64 indices had 11 overlaps across 10 deals). Corpus digest prefix `fcf307a50640`, `corpus_input()` staged with the eval job. Closed decklists, Torch CPU float32 pinned for every matchup, Command-replayed, 256 crossed games per matchup.
  1. Equal-time H2H at v11 `u200`/`u400` anchors, per seed pair.
  2. Equal-update H2H: Scene `u400` vs v11 `u400`, per seed pair.
  3. `native-v4` curve at `u100/u200/u300/u400` and the equal-time partners, seed-specific seatings, same deals.
- **Reporting:** attempted/valid/replayed/cutoff games per matchup; whole-deal bootstrap (64 deals) per seed pair with both seed outcomes shown — the interval is conditional on the trained pairs, not across training seeds. Raw checkpoint digests recorded.
- *Passed over:* reusing R11 v11 controls (50-update grid, other hosts) and the plain first-64 split (training-deck overlap).

## Budget

Whole Task `≤ USD 18`; USD 2.36 spent (Etude estimate). Optimization rentals count compile startup against the launcher cap; each timing block under `--max-usd`.

## Done when

1–5 (met): matched L4 timings with receipts; Scene ≤1.15× v11 (0.837×); BF16 parity; sealed strength scores with replays; public API, boundaries and spend.
6. Before/after warm ms/row vs eager Scene on one L4 in all six cells (w64l2/w160l8 × 16 / 64 / 128 rows), alternating blocks, with each adopted candidate's parity (target 4) and checkpoint round-trip passing.
7. Every adopted candidate is the default in its measured regime with the replaced path deleted; rejected candidates are reported with their numbers.
8. Equal-time report unchanged except a dated optimization section; public API and package boundaries green.

## Deferred findings

- **Drop** — further retries or a replacement for deal 39: cannot answer the frozen question (review `63361beb5`).
- **Drop** — a new playing-strength cohort or larger v11 permanent capacity: changes the frozen question (review `ca8678feb`). MTG-699 owns training scale and can consume w160l8 wins.
