# MTG-697: Optimize Scene L4 training throughput and run an equal-time comparison against v11

## Outcome

- **Matched L4 throughput (met, `01c7b73f35`):** on one L4, serial and alternating, warm median active ms per collected row at the 16-stream TLA recipe: pre-R14 Scene **4.431**, post-R14 eager Scene **3.202**, v11 **3.824** (ratio **0.837×**; 0.809/0.860 by block order). The `≤ 1.15×` target is met by the scorer inherited from main. The old `2.18×`/`1.84×` rental figures are historical, cross-host. Wide probes (64/128/256 execution rows, logical minibatch 256) are throughput-only. Receipts: `timing.json`, three CUDA traces, L4 fused-Adam parity (max value error `0.001953125`), launcher spend ≈ USD 0.20, all in `experiments/reports/tla_scene_throughput.md`.
- **Playing-strength readout:** on the frozen 64-deal schedule, all three admitted time anchors, seed 60904 at equal updates, and all 19 `native-v4` points have full scores and whole-deal intervals. Seed 60903 lacks a u400 time partner and its equal-update panel lacks one valid leg. The report records the two distinct causes, checkpoints, and replay receipts.
- **No compatibility or API regressions:** no runtime, representation, checkpoint or update-rule change ships. Public API and package-boundary checks stay green.

## Direction recorded for review (headless choices)

- **Runtime optimization retired from this Task** (review at `99edbc42a`, recommended "Fix here"). Eager post-R14 Scene already clears the target, so the native preparer, shared chunked GRU, embedding gathers, printing bank, compiled scorer and transfer-layout change are dropped. *Alternative passed over:* building them anyway for the wider-batch regime; that needs its own evidence that preparation or recurrence limits a workload, and MTG-699 owns scaling. This narrows the Task title's "optimize" to "measured, target met"; `ship-review` should surface it.
- Earlier reversible choices stay (from review `7ab41bf4e`): 64 deck-disjoint deals for every panel; the 16-stream recipe as the only strength arm; equal time anchored on v11 `u200`/`u400` with the one-sided 5% window even if Scene is faster; strength framed as exploratory.
- **Report opener stays frozen.** It predicted "optimized Scene"; the result is that the unoptimized post-R14 scorer meets the prediction. Record this as a dated line in the report, not a new protocol.

## Review targets

From the concept review of `6bfb9d7c8` (`scratch/concept-review.html`; targets 1–3 and 5 of the previous review met). Pass 4 must make each checkably true:

1. **One strength answer from the sealed run.** `report()` in `experiments/tla_scene_throughput.py:431` derives every scientific strength point (equal time, equal updates, `native-v4`) from complete four-leg deals: `read_endpoint_deals` means in frozen deal order, 64 required with replay evidence, then `bootstrap_mean_interval` once (seed 6510, 2,000 resamples, reproducing the 23 published pairs). An incomplete point renders "incomplete (63/64 deals)" with no score; a missing partner renders its admission row. The generic available-leg chart, if kept, is labelled diagnostic. The checkout-local `.runs/` reduction is replaced by this reproducible path and the report names the command.
2. **Renderer test covers completeness.** `tests/eval/test_tla_scene_throughput.py` (beside `:220`) checks a complete pair, an absent partner, and a delivered deal with one invalid but replayed leg through the rendered view; the last must show no score (today the chart shows the available-leg average, 45.9%). No GPU.
3. **Head widths in new receipts.** `experiments/tla_scene_timing.py:249` writes the learned head width and the SDPA input width captured from the diagnostic forward (Scene 16/24, v11 16/16 on a CPU receipt). Delivered L4 receipt bytes and digests unchanged.
4. **Report consistent.** `experiments/reports/tla_scene_throughput.md` tables match the rendered view; the incomplete 60903 equal-update point is stated as a limit of the frozen study.

## Passes

- **1a** `8b57f7bb9` froze the 64 deck-disjoint deals (indices `0..73` minus `{5,6,8,15,26,27,30,35,38,49}`, corpus digest prefix `fcf307a50640`), raw milestone jobs, equal-time admission and Torch CPU scoring; local smoke reopened raw u1 and replayed all four legs of one deal.
- **1b** `4d58d6616` same-host timing harness (single-L4 job, paired retained-row traces, wide probes).
- **1c** `01c7b73f3`/`7c1d3b447` L4 timing on `tla_scene_throughput/timing@60901` (launch `a39391a7dee2`); target met; rental gone.
- **Realign** `8b9e7e81f`: retired runtime passes; corrected `manabot/backends/README.md` and the report's head-width sentence.
- **2** `25f1c26f5` fixes the Scene ceiling at u500, shares identical matches across fixed-seating curves, and writes every equal-time anchor's admission row. The synced L4 smoke and all four strength runs delivered, and RunPod confirmed rental deletion. The two u200 anchors and seed 60904's u400 anchor admitted partners. Seed 60903's u400 anchor is missing a partner because Scene u500 reached 93.5% of its budget. Training receipts and active clocks are in the report.
- **3** `e4dad1580` records scoring. Etude sealed 1,536 deals in `tla-scene-throughput-agents-v1-72817fda9529`. The report gives 6,143 valid outcomes and 6,144 Command replays, three admitted time scores, one complete equal-update score, and all 19 `native-v4` scores. Review `63361beb5` found the generated chart averages available legs (60903 equal-update shows 45.9%, 40.4–51.2%) while the Markdown says incomplete, and the written table came from an untracked `.runs/` script.
- **4 (next, ~40 min, local CPU, USD 0):** review targets 1–4. Teaches whether `report()` over the sealed records reproduces all 23 published points. No new training or scoring.

### Incomplete point accepted (headless, for `ship-review`)

Seed 60903's equal-update point stays incomplete (63/64 deals): deal 39 leg 2 timed out twice and a release-build retry hit 113 opponent permanent rows against v11 capacity 96. Took the review's recommendation to accept it as a limit of the frozen study and keep both recovery receipts. *Passed over:* raising observation capacity — it changes a saved input contract and needs compatible checkpoints or fresh training plus a new evaluation cohort; a separate outcome.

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

Whole Task `≤ USD 18`. The launcher estimate for timing and training is in the report. Evaluation and both retries ran locally on Torch CPU float32.

## Done when

1. Matched single-L4 timings for pre-R14 Scene, post-R14 Scene and v11 plus wide probes, with CUDA receipts — **met** (`01c7b73f35`).
2. Scene `≤ 1.15×` v11 warm median ms/row at 16 streams on the same L4 — **met** (0.837×).
3. Parity: CUDA BF16 collection-vs-learner `≤ 2e-3` before and after fused Adam, zero nonfinite steps — **met**; no runtime change, so checkpoints are unchanged.
4. Score the frozen 64-deal comparisons with complete valid Command replays and per-seed whole-deal 95% intervals — **met in the written report for 23 points**; seed 60903 has an explicit missing time anchor and an accepted incomplete equal-update point. Pass 4 makes the generated view give the same answer.
5. Public API, package boundaries and focused Scene checks pass, and spend is recorded in the report within USD 18 — **met**. The L4 smoke supplies the CUDA parity check.

## Deferred findings

- **Drop** — further retries or a replacement for deal 39: cannot answer the frozen question (review `63361beb5`).

- **Drop** — native Scene preparer, transfer layouts naming per-layout extras, shared 64-step chunked recurrence, `lookup` gathers for Scene, contiguous printing bank, compiled scoring (old targets 6–8). Reason: target met without them; would need a measured end-to-end win on a workload they limit (collection prep 0.389 ms/row and 1.295 ms recurrent backward per 16-row trace are costs, not recoverable time). MTG-699 owns scaling, MTG-698 printed features.
- **Drop** — width-20/24 flash dispatch trace for the larger Scene model, host-side degree weights, collection printing-cache behaviour: unmeasured, not needed for the matched claim.
