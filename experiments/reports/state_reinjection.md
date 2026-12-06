# State re-injection from a shared TLA/FDN learner

Can targeted state restarts make the critic more accurate on contested boards
and improve full-game play? We predict that at least one restart arm scores
at least 55% against **each** fresh-only control, pooled over matched +100,
+150, and +200 checkpoints. At +200 we predict a Value Lens GapMSE decrease
of at least 19% of the same-seed control's GapMSE on `contested late (T6+)`
for late restarts and on `contested midgame (T2-7)` for midgame restarts.
For late restarts we also predict a decrease of at least 10% on
`contested before late (T2-5)`, before any late restart starts. Each policy
supplies its own continuation outcomes on the same roots. Scores at or
below 50% against either control refute that arm's strength prediction.
A GapMSE difference within two combined standard errors is unresolved,
even if the point estimate meets the prediction. A resolved increase runs
against the value prediction. The total paid-compute cap is **$6.50**
($1.50 for the parent and $1.25 per fork). Lens and held-out evaluation use
owned compute.

## Design

Train one from-scratch `w384l8` parent to u400 on closed decklists. Each
seat independently chooses TLA or FDN with equal probability, then a
playable deck from that training split. Start each +200-update fork from
the same stored learner milestone with raw weights, EMA and Adam intact.
The fork update clocks restart, so pin LR and damping to the parent's u401
rates. Score raw weights and use fork seed 78811 for the two restart arms
and control A, 78812 for control B. The two controls estimate the variation
between fresh-only runs. Neither restart arm is dropped because the
parent's pooled late-game Brier is already low.

Both restart arms reserve 80% of episode starts for fresh games and target
up to 20% restarts once the bank has eligible roots. Sample uniformly from
the bank and play one continuation per drawn root, with independently
shuffled libraries and no artificial horizon. Capture only fresh decisions
with at least three legal actions. Late restarts use full turn 6 onward
and a life difference at most 10. Midgame restarts use full turns 2–7, a
life difference at most 10, and at least 6 life on both sides. At most
32 roots per update enter the capture path, at 5% probability per eligible
decision. Record the realized starts, eligible rows, retained actor rows and
critic rows rather than treating the 20% episode budget as a row share.

The arms change three things together. They change where games start, keep
all positive-weight restart rows in critic loss, and use terminal outcome
targets on those rows. Fresh games keep their existing actor and critic
filter and value trace. This screen cannot isolate re-injection from the
critic-filter question (MTG-566), or identify an optimal allocation.

## Readout

1. **Parent Value Lens before the forks.** Capture 128 held-out self-play
   roots with 16 pilot and 16 + 16 scoring continuations per root. Publish
   GapMSE, its root-level standard error, and correlation by progress
   decile and for contested midgame (full turns 2–7), contested before late
   (full turns 2–5), and contested late (full turn 6 onward). Pilot win
   probabilities of 15–85% define the contested slices. The noise floor
   is conditional on the dealt hidden hand, which remains fixed during
   library shuffles.
2. **Primary held-out full games.** At each fork endpoint, play 64 TLA
   and 64 FDN held-out deals, each with four crossed deck and starting-seat
   legs, against the control checkpoints at the same update. Count complete
   deals and report their denominator by set and opponent. For pooled
   intervals, resample deals within set, keeping all legs and checkpoints
   for a deal together. +100, +150, and +200 are checkpoints of one training
   seed per arm, not three replications. Confirm a promising arm on another
   training seed before promoting it. Read active training time alongside
   matched-update scores. The secondary native-v4 comparison plays 32 deals
   per set per checkpoint (256 games).
3. **Critic readout.** Re-score all forks on the cached parent roots to
   measure agreement with the parent's play. For arm-specific calibration
   use `score --self-rollouts`, which keeps the same roots and pilot
   membership but scores outcomes under each arm's policy. Subtract the
   same-seed control's signed GapMSE from the arm's. Read the difference
   against twice `sqrt(SE_arm² + SE_control²)`. This is a screening rule
   using the two marginal root-level errors, not a paired confidence
   interval or an estimate of variation across training seeds. If either
   error is unavailable, the difference is unresolved. A nonpositive
   control estimate cannot establish a relative reduction. A decrease
   before turn 6 with improved late calibration supports the bootstrapping
   hypothesis without isolating the mechanism.

   Keep collection-time fresh Brier as a secondary online diagnostic.
   Summarize available progress deciles as early 0–2, mid 3–6, and late
   7–9. Mid-progress Brier overlaps full turns 6 and later, so it cannot
   distinguish a gain before the restart region. The Etude report shows
   the contributing decile series and snapshot accounting before the
   module norms.

The [Etude declaration](../state_reinjection.py) releases the four forks
only after the finished parent exposes `out/policies/00000400-learner.safetensors`.
For Step 0, take the parent's `00000400-raw.safetensors` and use the
[Value Lens capture command](../../docs/evaluation.md#real-game-value-lens)
with `--games 128 --roots 128`.
Review the GPU launch quote against the paid cap and use the owned
`mini-r2` pool for evaluation. No production runs have been scored yet.

## Operational log

- **2026-12-05:** Adjusted packing settings without changing the scientific
  question, model, learning rates, or `$6.50` cap: set `workers=1, threads=1`
  for 8-slot `colab-g4-s8` packing, `max_hours=5` on `parent-u400` with
  `max_attempts=3` (fits G4 #1's remaining lease window and resumes cleanly on
  renewal), and split `eval_jobs` to one checkpoint per `EvalJob` for `mini-r2`
  memory headroom.
- **2026-12-06:** `parent-u400@78801` reached `u332` cleanly (`exit 75` at the
  deadline, `~5.45 CU / ~$0.55`, 3/3 attempts used); raised `max_attempts=6` to
  resume the same run ID in place for the final 68 updates to `u400`.

## Local handoff smoke

Etude's local trainer uses a config override for a smoke. The standalone
entry point below runs the same recipe without a production parent or corpus.
The fixture uses 16-card Gray Ogre mirrors, a width-16 model, six CPU
streams, and a capture probability of 1 to exercise a restart in two updates.
It does not test warm-Adam performance or the production capture rate.

```sh
mkdir -p .runs
smoke_dir=$(mktemp -d .runs/state-reinjection-smoke-XXXXXX)
printf '%s\n' 'from experiments.state_reinjection import train' > "$smoke_dir/recipe.py"
ETUDE_TRACK_DIR="$smoke_dir/track" uv run --extra artifacts etude train \
  "$smoke_dir/recipe.py" --experiment state_reinjection_smoke \
  --config '{"arm":"midgame-restarts","fixture":true,"device":"cpu","updates":2,"checkpoint_every":2,"streams":6,"rows":64,"workers":1,"threads":1}'
ckpt="$smoke_dir/track/state_reinjection_smoke/out/policies/00000002-raw.safetensors"
uv run python scripts/run_value_lens.py capture --checkpoint "$ckpt" \
  --match gray-ogre --games 4 --roots 4 --pilot 2 --half 2 --streams 4 \
  --out-dir "$smoke_dir/lens"
uv run python scripts/run_value_lens.py score --cache "$smoke_dir/lens" --checkpoint "$ckpt"
```

The smoke captured 32 roots at each update. At u2 it completed one restart,
with 51 snapshot rows reaching critic loss and 13 retained for the actor.
Fresh Brier was present at both updates (0.2515 and 0.2507). The raw u2
checkpoint supplied 4/4 lens roots and all 24 continuations, and cache
re-scoring reproduced the table. No roots met the contested pilot interval.
Peak process RSS was 460 MiB for training and 382 MiB for lens capture.
These are integration checks, not evidence of better calibration or play.
