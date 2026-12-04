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

From the concept review at `99edbc42a` (`scratch/concept-review.html`). The next pass must make each checkably true:

1. **Scene training ceiling separate from the equal-update endpoint.** `ENDPOINT = 400` names the equal-update checkpoint only. A separate Scene ceiling (sized from the 10-update L4 smoke and v11's pace, rounded to the 5-update export cadence, with measured headroom inside the USD 10 training cap; planning example u500 → u475 at 5,391 s for a 5,420 s anchor) is fixed in `experiments/tla_scene_throughput.py` before the four runs launch. The 5% window is not widened after training.
2. **Curves select fixed seatings, not tags.** One naming function names each fixed deal seating; each per-seed curve selects those names so `Seating(seeds="one")` applies. Partner-vs-`native-v4` uses a stable anchor-based name. One evaluation serves a checkpoint pair that two panels share. A renderer test with both seeds at u400, one scored panel and one genuinely missing partner shows the scored panel's value (not "1 of 2 seeds, gap") and the missing row distinctly — no GPU.
3. **Missing partners stay visible.** An anchor with no admissible Scene partner keeps a written row (anchor seconds, last Scene clock, reason); it is filtered only from playable matches. Admitted points publish both raw digests and clocks, valid/replayed/attempted counts, cutoffs, unreadables, and a per-seed whole-deal (64 four-leg deals) 95% bootstrap interval.
4. **Head widths labelled.** Done in realign: the report distinguishes 16 learned features from 24-wide SDPA inputs (`multiplicity_keys`). Future receipts from `experiments/tla_scene_timing.py:256` label both widths; delivered bytes untouched.
5. **One frozen source revision.** Sync onto current `origin/main` (was `8e31d35e7`, card-value refactor touching Scene source-power and token renames) first, then check checkpoint admission, the heuristic and the smoke on that revision; run both seed pairs and scoring from one revision. The throughput receipt stays attributed to `01c7b73f35`.
6. **Runs and scores exist.** Smoke, then four strength runs on L4; rental deletion verified; launcher cost recorded once; scoring on local Torch CPU float32 (or ≤ USD 2 `cpu32`); report filled with equal-time, equal-update and `native-v4` panels.

## Passes

- **1a** `8b57f7bb9` froze the 64 deck-disjoint deals (indices `0..73` minus `{5,6,8,15,26,27,30,35,38,49}`, corpus digest prefix `fcf307a50640`), raw milestone jobs, equal-time admission and Torch CPU scoring; local smoke reopened raw u1 and replayed all four legs of one deal.
- **1b** `4d58d6616` same-host timing harness (single-L4 job, paired retained-row traces, wide probes).
- **1c** `01c7b73f3`/`7c1d3b447` L4 timing on `tla_scene_throughput/timing@60901` (launch `a39391a7dee2`); target met; rental gone.
- **Realign (this step):** retired runtime passes; corrected `manabot/backends/README.md` (no shared chunked GRU or Scene `lookup` claims) and the report's head-width sentence.

- **2** `25f1c26f5` fixes the Scene ceiling at u500, shares identical matches across fixed-seating curves, and writes every equal-time anchor's admission row. The synced L4 smoke and all four strength runs delivered, and RunPod confirmed rental deletion. The two u200 anchors and seed 60904's u400 anchor admitted partners. Seed 60903's u400 anchor is missing a partner because Scene u500 reached 93.5% of its budget. Training receipts and active clocks are in the report.

- **3** `e4dad1580` records scoring. Etude sealed 1,536 deals in `tla-scene-throughput-agents-v1-72817fda9529`. The report gives 6,143 valid outcomes and 6,144 Command replays, three admitted time scores, one complete equal-update score, and all 19 `native-v4` scores.

### Review decision

The 64-deal requirement for seed 60903's equal-update point conflicts with the
frozen v11 observation contract. Deal 39 leg 2 hit the 120-second deadline
in the original run and in isolated recovery. A second recovery on the same
source with a release build reached 113 opponent permanent rows against
capacity 96. The report keeps all 64 deals in the denominator, records 63
complete deals and the three other valid legs, and leaves the panel score
and interval unavailable. Review can accept the partial comparison or scope
an observation-capacity change with new evaluation evidence. No additional
scoring pass on the frozen settings is planned.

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
4. Score the frozen 64-deal comparisons with complete valid Command replays and per-seed whole-deal 95% intervals — **partially met**. The 23 complete points meet the requirement. Seed 60903 has an explicit missing time anchor and an incomplete equal-update point due to v11 observation capacity.
5. Public API, package boundaries and focused Scene checks pass, and spend is recorded in the report within USD 18 — **met**. The L4 smoke supplies the CUDA parity check.

## Deferred findings

- **Drop** — native Scene preparer, transfer layouts naming per-layout extras, shared 64-step chunked recurrence, `lookup` gathers for Scene, contiguous printing bank, compiled scoring (old targets 6–8). Reason: target met without them; would need a measured end-to-end win on a workload they limit (collection prep 0.389 ms/row and 1.295 ms recurrent backward per 16-row trace are costs, not recoverable time). MTG-699 owns scaling, MTG-698 printed features.
- **Drop** — width-20/24 flash dispatch trace for the larger Scene model, host-side degree weights, collection printing-cache behaviour: unmeasured, not needed for the matched claim.
