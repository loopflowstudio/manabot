# MTG-697: Optimize Scene L4 training throughput and run an equal-time comparison against v11

## Outcome

- **Matched L4 throughput (met, `01c7b73f35`):** one L4, serial and alternating, warm median active ms per collected row at the 16-stream TLA recipe: pre-R14 Scene **4.431**, post-R14 eager Scene **3.202**, v11 **3.824** (**0.837×**; 0.809/0.860 by block order). Receipts in `experiments/reports/tla_scene_throughput.md`. This is the starting measurement for optimization.
- **Playing-strength readout (met, sealed):** three admitted equal-time scores (55.5%, 52.0%, 51.6%), seed 60904 equal-update, all 19 `native-v4` points; seed 60903 lacks a u400 time partner and one equal-update leg (two causes recorded). Frozen; not rerun.
- **Scene runtime optimization (`79eadadf9`, parity open):** chunk-wide readings are the default for packed Scene rows. L4 collection preparation fell 23–27% across six workloads. Active time fell in both blocks in five cells, with w160l8 at 64 rows inconclusive. The frozen checkpoint round-trip and original w64l2 RunPod L4 BF16 gate passed. A Colab L4 follow-up exceeded the value bound at both widths before Adam. A packed printing GRU repair passed w64l2 and left a w160l8 residual. Compilation, recurrence chunking, and attention packing stopped at their own parity gates.

## Direction (2026-12-04, Jack Heart, Task steer)

"Do not stop at matching v11 (0.84x) — push Scene training throughput on L4 as fast as we can make it (both w64l2 and w160l8, across 16-row and 64/128-row execution chunks) while keeping numerical parity and checkpoint compatibility." Named targets: host preparation in `manabot/scene/input.py`, `torch.compile` on Scene/SceneBlock/message passing, cuDNN GRU backward and `multiplicity_keys` SDPA head padding (16→24), other collection/learner hot spots. Budget: USD 2.36 of USD 18 spent.

This reverses the headless realign `8b9e7e81f` that retired runtime work. The earlier "Drop" findings for the preparer, recurrence, compile and padding are back in scope.

The December 4 placement steer moves Pass 7a and later GPU benches to RunPod `bench-rp-pro6000`, with `bench-rp-l40s` as fallback. The short compile probe can use one solo slot. Multi-hour training on either GPU requires 4–8 concurrent runs. Size the cap from the full Etude quote, including startup, within the USD 18 study limit.

The December 4 compile follow-up keeps CPU float32 parity at `1e-6` and CUDA BF16 forward parity at `0.002`. Use `rtol=2e-2, atol=1e-2` for compiled-vs-eager CUDA BF16 gradients so one-ULP rounding does not end the timing trial.

## Headless choices (for `ship-review`)

- **Control is current eager Scene, not v11.** Each candidate is timed against eager on the same host in six cells (w64l2/w160l8 × 16 rows original windows / 64 rows logical 256 / 128 rows logical 256). Compare implementations within a column; the 16-row and wide columns change the Adam schedule.
- **First candidate: chunk-wide numeric projection in Python** (review recommendation). Laptop profile of 30 warmed learner preparations on the reordered Opt/Unsummon fixture: 1,440 `read_numeric` calls = 41 of 94 ms. *Passed over:* moving packing, vocabulary and readings into Rust now — duplicates the model's reading contract; a native packing trial comes only if Python assembly still dominates after this.
- **One packed preparer across the grid.** The w160l8 64-row active-time result remains inconclusive. Both preparation phases improved there, so it uses the same chunk-wide readings as the five active-time winners. The preparation phase totals do not isolate packing cost, so defer moving packing into Rust.
- **Compile adoption needs break-even.** Report cold compile cost and break-even in updates against intended run length before making compile a default.
- Equal-time study choices (64 deck-disjoint deals, 16-stream strength arm, v11-anchored windows, exploratory framing) stand. Report opener stays frozen; optimization results are a new dated section.

## Parity and timing acceptance

- Compare fixed rows and weights against eager before and after fused Adam. Every legal log-probability and value must agree to 1e-6 in CPU float32 and 2e-3 in CUDA BF16, with zero nonfinite steps. Check batch and individual gradients, multiplicity equivalence, and checkpoint reopening in both directions with identical parameter keys and architecture metadata.
- The six workloads keep separate summaries by size, execution rows, logical minibatch and implementation. Keep each block ratio, actual rows, exposures, forward counts, Adam steps, peak allocation and GPU UUID. Keep compile startup separate from warm medians. Time collection preparation separately from the nested learner preparation and transfer phase, both per collected row. See `docs/experiment-metrics.md`.

## Passes

Done:
- **1a** `8b57f7bb9` froze deals, milestone jobs, equal-time admission, CPU scoring. **1b** `4d58d6616` same-host timing harness. **1c** `01c7b73f3`/`7c1d3b447` L4 timing; target met.
- **2** `25f1c26f5` strength training (4 runs) and admission rows. **3** `e4dad1580` scoring from the sealed tournament. **4** `3233bb233`/`54e1b46fd` SDPA widths, complete-deal tables. **5** `8ea8f1844` binds scores and replays to the cited `TournamentRun`; tables reproduce byte for byte from R2.
- **6a** `48b246d48` chunk-wide numeric projection, learner preparation timer, six-cell paired Etude job, CPU parity, smoke and frozen checkpoint round-trip.
- **6b** `a53e03777` ran both L4 blocks with w64l2 BF16 parity and confirmed rental deletion. Chunk-wide preparation won both orders in five cells. w160l8 with 64 rows was inconclusive. Its diagnostic used 20-wide learned heads and 24-wide flash SDPA. Two cuDNN recurrent backward calls used 3.045 ms of exclusive GPU time across 64 retained rows.
- **7a** `a8b03c564`/`24c2f7f4e` passed CPU parity and replayed both smoke games. Blackwell BF16 gradient error reached `0.00390625` at both widths against `0.002`; the setup gate stopped all six workloads. Keep the Scene block eager. Spend and deletion are recorded in the report. The scoped code verifier remains deferred to CI.
- **7b** `d60ee4099f3f` implemented 64-step chunked learner recurrence and passed local CPU parity and replays. Blackwell exceeded the BF16 gradient bound at w64l2 and collection-to-learner value bound at w160l8 before timing. Keep eager recurrence. The frozen trial, spend and cleanup are in the report.
- **7c** `40ac8dbaa` missed CPU float32 policy gradient parity with explicit log-count bias. `78f3c3cdcc75` passed CPU parity and replays with direct packing but missed w160l8 Blackwell BF16 collection-to-learner value parity after Adam (`0.015625` vs `0.002`). The gate stopped before timing. Keep eager FlashAttention packing. The report records spend and rental deletion.

- **8** `79eadadf9` made chunk-wide preparation the shared default, removed the per-row trial path for packed inputs, and recorded the promotion in the report and ledger.

- **9** `977a0bec7` retired the compiler, corrected first-chunk learner traces and made missing timer readings unavailable. The Colab L4 follow-up failed before Adam at both widths (`53ea816a820c`).

- **10** `54409a2f9`/`4c2a1c1f5` attributed the first L4 difference to cuDNN TF32 in the warmed printing GRU. IEEE precision passed w64l2 before and after Adam. w160l8 still missed the bound with fixed printings. The report retains both probes and the incomplete candidate was removed.

- **11** `0c3031952aed` located the first fixed-printing difference at the program pool's CUDA `index_add` (1.19e-7 on identical inputs). Deterministic CUDA removed all captured drift. Both settings agreed at the readout, so this run did not isolate the cause of the full value gap. The ordinary gate still exceeded 0.002 at both widths before Adam.

### Pass 12 (next) Rerun the Blackwell compile grid

Recover the frozen `timing-compile` candidate from `24c2f7f4e281` and apply
the CUDA BF16 gradient criterion above. Keep the frozen CPU and CUDA
forward criteria, the independent on-policy gate, and the warmup and
paired block order. Run the focused CPU parity and checkpoint replay,
then measure warm active ms/row, graph counts, recompiles, and break-even
at both widths and all three execution-row settings on `bench-rp-pro6000`.
Use the launcher quote and remaining study cap before admitting the
attempt. Record any gate that still prevents measuring the grid.

### L4 parity follow-up

Isolate program pooling with a reduction that keeps token order and
gradients, paired with the frozen IEEE printing-GRU candidate. Compare
the ordinary collection and learner forwards before and after fused Adam
at both widths and repeat each forward so one coincidentally matching
value does not certify the reduction. Run the same-host timing recheck
on an idle L4 only after the 0.002 forward gate passes.

## Review targets

- Both widths pass the ordinary collection-vs-learner gate on CUDA L4 BF16
  at 0.002 for legal log-probabilities and values, before and after fused Adam,
  with zero nonfinite steps; the report and ledger record the revision, GPU and
  per-position errors.
- The report names the operation that produced the pre-fix critic difference
  (printing cache vs joint encoding, or a downstream block/critic op), with the
  fixed-vector and grad-on/off control numbers.
- After `sync` with main, `manabot/eval/tla_control.py` keeps main's per-control
  target selection (`76532034d`) and latest-delivery behavior alongside this
  branch's named-`TournamentRun` lookup; endpoint and superseding-delivery
  tests pass.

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

Whole Task `≤ USD 18`. Use Etude's recorded commitment before quoting each timing block. The report records the launcher estimates for strength training, preparation and compilation. Count startup against the launcher cap.

## Done when

1–5 (met): matched L4 timings with receipts; Scene ≤1.15× v11 (0.837×); BF16 parity; sealed strength scores with replays; public API, boundaries and spend.
6. Before/after warm ms/row vs eager Scene on the same GPU in all six cells (w64l2/w160l8 × 16 / 64 / 128 rows), alternating blocks, with each adopted candidate's parity and checkpoint round-trip passing.
7. Every adopted candidate is the default in its measured regime with the replaced path deleted; rejected candidates are reported with their numbers.
8. Equal-time report unchanged except a dated optimization section; public API and package boundaries green.

## Deferred findings

- **Drop** — further retries or a replacement for deal 39: cannot answer the frozen question (review `63361beb5`).
- **Drop** — attributing the 7c Blackwell w160l8 value mismatch (eager collection at the trial's post-step weights): only needed before retrying a kernel; no retry planned (review `d8e101f6a`).
- **File Task (if wanted)** — native Rust packing: needs a profile isolating packing from vocabulary binding, readings and transfer first (review `d8e101f6a`).
- **Drop** — a fresh timing sweep, another cohort or a looser bound as a response to the L4 critic gap: none attributes it (review `b8d0046ad`).
- **Drop** — a new playing-strength cohort or larger v11 permanent capacity: changes the frozen question (review `ca8678feb`). MTG-699 owns training scale and can consume w160l8 wins.
