# MTG-699 open questions

## MTG-699 kickoff assumptions & choices (2026-12-03, headless)

1. **Corpus & v11 controls:** Chose the standing 7,859-pool TLA trophy corpus
   (`manabot/recipes/tla_trophy_pools.py`, `pools-v2/corpus.json`) and 873-pool
   held-out split (`held_out_deal(0..63)` at endpoints, `0..31` at milestones)
   over `tla_frontier`'s 134-deck training-population split. Gives 50+ held-out
   deals directly and free pinned `tla-v2` (`w160l8`) controls on R2. Reversible
   before Pass 1 launch; marked for review.
2. **Keep `SceneConfig` / `SceneBlock` untouched:** Did not add
   `feedforward_dim` to decouple `SceneBlock.mlp` (`heads * width`). At
   `w160l8 h5` (5.05M) and `w384l8 h6` (29.11M), parameter counts already track
   `v11 w160l8` (6.87M) and `v11 w384l8` (25.35M) while keeping zero checkpoint
   churn and zero merge conflicts with sibling MTG-697 and MTG-698 branches.
   Pass 1's L4 bench will verify `w384l8` VRAM fits within the 11 GiB/slot cap.
3. **Shared `epochs=1` across Scene arms:** Matches `tla-v3` (`w384l8`) and
   `tla_aligned_bf16/screen-ep1` (`w160l8`), avoiding double learner cost from
   re-encoding the card bank in a second epoch while still comparing against
   both `screen-ep1` (equal-update 1-epoch control) and `tla-v2` `screen-ep2`
   (standing equal-time bar). Reversible after Pass 1's phase timing bench.
4. **BF16 nuance flagged for Pass 1:** Local MPS BF16 probe showed `transformer`
   (`nn.TransformerEncoderLayer`) runs inside BF16 autocast and hits PyTorch's
   prototype nested-tensor fast path under `no_grad()`, producing a 1-ULP
   (`1.56e-2` at `|v|≈2.5`) value difference vs learner (`max_lp = 1.26e-5`),
   whereas `packed_gru` disables autocast. Pass 1's L4 CUDA parity gate will
   check whether `transformer` needs `autocast(enabled=False)` on CUDA BF16.
5. **Etude CLI version note:** `pyproject.toml` pins `etude-sdk==0.5.1`, while
   `~/.etude/launcher.sqlite` requires `etude >= 0.5.3`
   (`ondemand_startup_allowance`). Remote launches/status use
   `/Users/jack/.local/bin/etude`; offline fixtures use isolated `ETUDE_HOME`.

## MTG-699 realign after concept review (2026-12-03, headless)

1. **Is a win against the archived v11 recipes sufficient, or must the
   representation be isolated with a fresh matched v11 run?** Took the former
   (no paid v11 run; claims name whole recipes). Alternative filed as a
   deferred Task in the plan.
2. **Encoder switch bar:** default switches to `transformer` only at
   equal-time score ≥ 55% with 95% deal-bootstrap lower bound > 50%; otherwise
   GRU carries into the wide run. Reversible until Pass 2 scores exist; marked
   for review.

## Sync with main

Kept the MTG-699 plan, review source and compiled review. Carried forward
the MTG-699 questions and accepted main's removal of the inherited MTG-609
scratch notes. The MTG-609 notes remain in Git history.

## MTG-699 local implementation (2026-12-03)

Stage A uses 64 physical rows for both encoders. Stage B compares 64 and 256
on wide GRU while holding the other arm settings fixed. The benchmark can
revise both choices when the L4 timings and memory readings are available.

Both bench stages allow 48 minutes per arm. The two-slot RunPod L4 template
adds 15 minutes for startup. At its USD 0.70 hourly ceiling, one shared
window fits the pair's existing USD 0.75 limit. The eight-update target and
256-stream workload stay fixed.

## Stage A parity retest

Use fresh `fp32-critic` bench addresses in `tla_scene_scale` for the changed
forward. Etude had already settled the original addresses, and the existing
USD 3 bench ceiling covers both attempts. After Colab refused the paired
allocation, use the same two-slot RunPod template as the first attempt.
RunPod timings can price the within-Scene comparison. Eligibility for the
archived Colab equal-time comparison still depends on training placement.

Etude quoted Stage B with about USD 0.34 committed of USD 3.00 and USD 2.25
in job caps for all six arms. Its first wave pairs `w160l4` and `w256l8`.
Put the two wide GRU row limits in the same wave to compare chunking under
one shared load. The SSH launcher on `mini-heart.local` needs the RunPod
and R2 grant credentials in the request process environment. The Stage A
launch and wait supplied them from Doppler over SSH standard input for those
commands.

## Stage B and the encoder row-size check

Start Stage B with the two wide GRU row limits on the same RunPod L4. The
first two updates at 256 physical rows put peak reserved VRAM below 4 GiB and
showed enough speedup to measure the `w160l8` pair at that limit. Try a
two-slot Colab L4 for the encoder pair to price the archive-compatible
placement directly. Use the paired RunPod template if Colab refuses.

Chose `w160l4` as the depth contrast because it holds width fixed against
`w160l8` and passed parity. The tested GRU settings put the provisional
Pass 3 pair at 64 physical rows for `w160l4` and 256 for `w384l8`. The
timings come from separate colocations. The wide Transformer stopped
progressing in native collection, so cancelled its rental after the
watchdog evidence reached R2.

## Realign after Stage B (2026-12-04, headless)

1. **Pass 2 endpoint:** chose u300 (two seeds, both encoders, USD 12 kept)
   over u400 with USD 3.22 moved from Pass 3 (≈ USD 23.0 of 24, < USD 1
   margin). Reversible until launch.
2. **`w384l4`:** diagnosed and excluded satisfies the bench's all-candidate
   requirement. Alternative: must clear the gate and finish eight updates.
3. **Depth contrast:** `w160l4` and `w160l8` at the same 256-row limit.

## Pass 1e implementation

Made the u300 recipes the default Etude jobs so local training can select
them by name. The earlier bench jobs retain their names under explicit
stages. The 8.3-hour cap per arm covers the slower measured active pace plus
the separate RunPod startup allowance at the prior hourly ceiling.

Equal-time admission uses each run's started Etude writer and retained
launcher placement. It ends at the first durable u300 save on that machine,
which excludes its partner's solo tail. Each u0 save must fall inside the
shared window. The analysis lists absent evidence and withholds the pooled
estimate until all four pairs have fully replayed deals. This uses the
standing 15% comparison tolerance.

## Pass 2 placement and scoring

The all-seed quote paired the two GRU jobs on the first L4. Submit each seed
separately. Use the existing `rp-l4-s2` template for seed 40901 and an exact
copy, `mtg699-rp-l4-s2`, for seed 40902 so the launches can overlap without
backfilling the first pair's solo tail. Each job retains its USD 3 cap. The
shared Etude experiment ceiling is USD 13 for the settled bench and the
USD 12 training allocation together.

The live launcher database needs SDK 0.5.3. Use it as a local scoring
override and import the experiment before invoking its JSON readout so Etude
can identify its training callback by module. The training dependency lock
stays on the frozen revision.

## Realign after review 2 (2026-12-04, before any score)

1. **Pass 3 encoder when pooled equal time is unavailable:** chose to carry
   the incumbent GRU into a separately priced Pass 3 if all four u300 runs
   pass guards and deliver a replay-complete grid, labelled "incumbent
   retained, equal-time endpoint unavailable". Passed over: withholding
   Pass 3 (prior handoff rule) and relaxing the u0 admission rule. Frozen
   switch bar unchanged. For ship-review.
2. **New synchronized two-seed comparison** for an equal-time strength
   claim: not in this allocation; a separate budget question.

## Seed 40902 failures

Both encoders stopped on routed spell offers and exhausted their attempts.
Treated this as a counterexample to the planned Pass 2c grid. Kept the
40901 launches under their existing caps and handed the failed grid back
to review and realignment before any recovery launch.

The live Etude writers omit the provider pod ID. Matched their attempt IDs
to distinct launcher attempts on the same two-slot L4 allocation. A recorded
pod-ID disagreement still invalidates equal time. The u0 boundary is fixed.

## Realign after review 3 (2026-12-04, headless)

All four frozen u300 runs stopped on unreadable Scene decisions (21
flashback offers, 5 Force of Negation exile-from-hand payments). Chose to
close the frozen trial as a negative feasibility result, repair both reads
on CPU, then launch a fresh synchronized two-seed encoder pair on the
corrected revision within the existing USD 12 pair cap (study total ≈USD
22.5 of 24). Passed over: stopping with throughput only, resuming/substituting
seeds, raising the 1% threshold. For ship-review (review question 2).

## Pass 2d CPU verification

Captured the next-state digest on the pre-repair extension. The replay
checker verifies all native action slots, plus direct cast and card-selection
Commands. Scene keeps the shared observation settings used by retained
training records. Its history admission now comes from SceneSpace.

- Start `fa26a851d9abe15a2899cb4a0e3822b7a3d9f62e`. The diff verifier passed in
  648.937 s, including the TLA and MH1 card roots,
  conformance, rules, vector tests and the dev extension with Python checks.
- Directed Scene Rust tests passed in 0.06 s (88 s with the debug build).
  The first dev extension rebuilt in 105.70 s. The remote-ledger replay
  passed in 83.39 s with download, or 26.31 s from local ledgers.
- Both encoders passed retained-row CPU parity and exact checkpoint reopen
  in 14.34 s. Five focused parity, checkpoint and resume tests passed in
  10.86 s. Etude training, replay and report smokes took 81.64 s for both arms.
- The public API comparison passed. Package boundary tests had 51 passes
  and one skip in 44.80 s. The standing v11 settings and run-record checks
  passed in 8.29 s. Etude validated the four u300 declarations offline.

## Pass 2e writer startup

Use new Etude job names within the existing study so the settled trial
keeps its run addresses and the scorer reads the fresh cohort. After the
CUDA gates, wait for both writers in the directory shared by the worker's
slots. Cap the wait at two minutes to catch an absent peer before training.

Started at `bfd7b9407dd2bf1f93ec2636a28ee1abe849cf14`. The diff verifier
passed in 129.297 s (238 passed, eight CUDA cases skipped locally). The
public API matched and the package boundary checks passed (51 passed, one
skipped in 13.51 s). Etude validated all four fresh job declarations.

## Pass 2e packing

Use the same seven-hour window and USD 5 per-run cap for either GPU. This
covers Blackwell at the template ceiling with startup and keeps the work
comparable if the launcher needs L40S. Keep the tested 256-stream
training settings and the L4-derived per-process memory guards. The packing
bench's throughput is for v11 and does not predict a guaranteed Scene finish.
The remaining study budget for Pass 3 is the lower of USD 9 and the original
USD 24 study ceiling less settled spend.

## Pass 2e verification

Started at `ee5189bdbda70e3b4f870af5c9a4bebd9409c451`. The scoped verifier
ran 238 passing tests and eight CUDA skips in 1083.79 seconds. It declined
the receipt because the commit changed during the run. The rerun at
`64af06f80` timed out reading source bytes during the CPU smoke. The stable
scoped receipt is deferred to CI. The standalone rendezvous test passed in
9.68 seconds. The public API matched, package boundaries passed
(51 passed, one skipped in 254.50 seconds), and Etude's offline check
validated all four capped jobs.

## Realign after Review 4 (2026-12-04)

- Assumed headless: another full cohort waits for a localized, corrected
  CUDA critic forward that passes 0.002 on both encoders pre/post Adam under
  four-writer packing; probe rentals capped near USD 2. If that fails, close
  the study as an L4 throughput + Blackwell feasibility result (review
  question 2). Alternative passed over: relaxing the tolerance or scoring
  only the passing seed, which changes the declared comparison.

## Pass 2f probe placement

The shared Etude launcher timed out over both Tailscale and the LAN. An isolated
Etude launcher quoted one four-slot Blackwell at USD 2.69/hour and USD 0.8967
for the probe, within the USD 1.00 first-probe cap. It uses the same GPU class
and seed labels, with its own probe ledger and the study's R2 store.

The corrected probe used its own Etude experiment address to preserve the
original trace and retain both seed labels.

## Realign after Review 5 (2026-12-04)

- Assumed headless: fresh u300 job names inside `tla_scene_scale` (not a new
  experiment address, which would split the spending ledger).
- Assumed headless: show the equal-time encoder statistic immediately; release
  the wide run only after the u300 grid completes.

## Pass 2g launch and release choices

- Set the four jobs to 4.1 hours and USD 3.00 each. With the 15-minute
  startup allowance, the Blackwell template's hourly ceiling fits USD 12.
  The window requires about 49 active seconds per update to reach u300.
- The wide release includes the four 32-deal u2000 anchor comparisons in
  the required archive deliveries. The GRU fallback takes effect after
  delivery, when launcher evidence establishes equal-time ineligibility.

## Realign after Review 6 (2026-12-04)

- Assumed headless: repair warm-printing critic parity with a per-printing
  differentiable reference, keeping packed execution only where it matches
  (review Q1 recommendation).
- Assumed headless: size the next window from the slower corrected arm's
  measured four-writer pace inside the USD 20 encoder-comparison cap; record
  the endpoint unaffordable if it doesn't fit (review Q2). Passed over: the
  USD 12 staging quote.

## Pass 2h implementation

- Retained the per-printing forward as the shared execution path. The model
  caches only immutable inputs per device. Collection scopes cache vectors
  across fixed-weight calls, and the learner recomputes them with gradients.
- Used the existing `rp-pro6000-s4` template for a four-writer measurement
  with fixed occupancy. The single rental was capped at USD 1.80. The
  frozen grouped path's standalone trace quote could not see the provider
  key in the SSH request process and acquired no machine. The corrected
  probe supplied provider and storage credentials from Doppler and traces
  both encoders through the original numerical threshold.

## Realign after Review 7 (2026-12-04)

- Assumed headless: equal-update strength is the primary encoder endpoint;
  equal time is secondary and eligible only when recorded occupancy is exactly
  the four writers. Reason: the Wave's GPU direction packs jobs onto shared
  multi-slot templates. Passed over: reserving a four-writer machine for strict
  equal time (review Q1 recommendation). Reversible before any score is read.
- Assumed headless: one bounded encoder-pace probe gates CUDA post-Adam parity
  and then measures pace (review Q2). A second CUDA parity failure blocks for
  a person.

## Pass 2i measurement choices

- The overlap reader treats the last u0 save as a conservative training start
  and the first final update row as the finish. It prices complete post-warm-up
  update intervals using wall seconds, including between-update work.
- The layout timing uses the printings in both main decks from held-out deal 0.
  It warms both layouts, alternates their order, and synchronizes the GPU at
  each boundary. One writer runs both tests while the other three retain their
  slots and wait. The timing covers the printing forward on prepared layouts.
- Set the endpoint window to seven hours from the slower 82.811 s/update
  mean. The 6.90-hour projection leaves roughly six minutes for setup and
  variation. Shared occupancy can change pace. The quoted USD 19.50
  window fits the USD 20 comparison cap on the wave's eight-slot template.

## Realign after Review 8 (2026-12-04)

- Assumed headless: a completed deal with incomplete or mismatched execution
  evidence keeps its raw result and waits for CPU replay before counting
  (review Q1, recommended). Passed over: counting it with a warning.
- Assumed headless: the wide comparison keeps the u300 cohort's 2,000-step
  schedule and 50-update cadence after main moves to 4,000 / 100 (review Q2,
  recommended). Passed over: adopting main's schedule, which asks a
  different scaling question.
- The SDK's local eval CLI reads the local launcher by default. The scoring
  command supplies the shared launcher's standings explicitly so it can score
  the equal-time grid when eligible without migrating the local launcher.
- Resumed the 42 missing encoder deals before the control grid. The single
  worker peaked at 0.88 GiB RSS. The control run used three local CPU workers
  with an 8 GiB combined estimate against 47 GiB free. Mini-r2 already had
  an active evaluation and another queued.
- Stopped the three-worker pass when the laptop's free memory fell below
  the reserve. Resumed only the final native-v4 pairing at one worker
  after memory recovered. Etude rejected the stopped tournament's existing
  run definition, so the recovery used a fresh tournament name with the same
  schedule, match keys and environment.

## Realign after Review 9 (2026-12-05)

- Assumed headless: the frozen encoder result is read and resumed at scoring
  revision `e7b6dc71b` with strict identity (review Q1). Passed over:
  loosening `training_roots` for main's `card_frames` field, or rescoring on main.
- Assumed headless, for `ship-review`: paid scaling closes at the failed
  11 GiB guard; `w384l8` and the contrast arm stay unrun; GRU stays default
  (review Q2). This answers Done-when 4 with a guard failure, not a run.
  Passed over: raising the memory limit after the result.

## Realign after Review 11 (2026-12-05)

- Publish with Done-when 3 incomplete? Nine Scene-vs-archived-v11 panels lack
  deals (~15 CPU worker-hours on the verified runtime). Recommended: publish
  the completed u300 endpoint and name the nine panels unfinished. Alternative:
  rent a CPU host first. Decided at `ship-review`.
