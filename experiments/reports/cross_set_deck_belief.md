# Cross-set deck belief (E0)

Can a deck's inferred colors and curve improve card prediction in a Limited
set the model never trained on? The primary fold is FDN + VOW + FRA → TLA.
The test is paired IWAE nats per draw and per remaining nonbasic, at
`K ∈ {0, 4, 8, 12, 16, 20, 28}`, on the 873 frozen TLA held-out pools.
Pool-bootstrap intervals describe variation across drafts, not across seeds.

## Why bridge the readout?

The original bundled `cross_set_deck_belief/e0-tla@0` attempt timed out after
about 4.5 fits of its planned 36. Its partial TLA **dev** readings favored
the member-aware `format` control over pooled `flat` (4.506 vs 4.783
nats/draw). Color and factored readouts predicted TLA pips, but nonbasic loss
still regressed by 0.18–0.195 nats and off-color cards received 39–44% of the
nonbasic mass. Applying a post-hoc color bridge to the step-2000 color fit
reduced nonbasic CE by 0.315–0.412 nats at K=8, 16, and 28. The 4000-step
fits also worsened unseen nonbasic dev scores relative to 2000 steps.
These exploratory readings motivated the new arms and checkpoint selection.
They are not held-out results or an independent validation of the bridge.

## Arms

All union arms learn on the three non-target sets, balance members in replay,
and share the same four-set card axis. Their dropout hides per-member
copy counts and card ID residuals with probability 0.2 during training, so
unseen sets use the same semantic-only path. The target-native reference
fits on the target training split, excluding dev, and has no member dropout.

| Arm | Configuration |
|---|---|
| `format` | Member priors and semantic format vector, no archetype readout |
| `color` | Five-color pip readout with trunk feedback |
| `color-bridge` | `color` plus expected log pip compatibility in the card logits |
| `b1` | Unconstrained 16-prototype simplex |
| `b1-slot` | `b1` plus a learned 109-way slot distribution in the card logits |
| `b2` | Five-color readout and eight macro prototypes |
| `b2-slot` | Factored six-color × spell type and mana value distribution from color logits and eight macro prototypes |
| `b2-slot-md50` | `b2-slot` with member dropout of 0.5 |
| `target-native` | Single-format fit trained on target decks |

The spell slots cross WUBRG plus colorless with creature, instant/sorcery,
or other, and mana values ≤1, 2, 3, 4, 5, or ≥6. Multicolor spells split
their mass by pip fraction. Nonbasic lands occupy a separate slot, and
basics participate in neither slot supervision nor logit adjustment. The
slot loss is KL against the full deck's count-weighted nonbasic slots, in
addition to the original auxiliary loss. B2-slot can transfer both color and
spell composition. B1-slot tests whether the factorization beats learning
their joint distribution directly.

The first two TLA seeds at `8c85d9909f` used a mean-centered bonus and a
single learned scale. Their held-out results cover 873 pools and showed that
B2-slot improved nonbasic NLL relative to the color bridge (5.6311 vs. 5.6507)
but worsened basic NLL (1.9940 vs. 1.8877). Mean-centering a logit bonus does
not preserve the probability of the cards it reweights.

For fresh fits, each bridge preserves the total probability of its eligible
cards by subtracting the change in their log partition. The color bridge
only reweights legal nonbasics with pips, while slot bridges reweight all
legal nonbasics. B2-slot learns separate positive scales for color and
type/mana value, both starting at 0.5. The slot KL still uses the unweighted
joint distribution. This conserves basic mass at the logit bridge, not
across independently trained models. The earlier results do not measure
the new bridge.

## Selection and final scoring

- Use the frozen `mtg-282-held-out-v1` trophy corpora for all four sets.
  The dev reservation is a fixed 10% of each source train split and 900
  unused target train pools for TLA. In rotation, the target-native reference
  reserves its own 10% validation slice. Neither model fitting nor selection
  opens a held-out split.
- Fit for 3,000 steps at batch size 128 with two prefixes per row and cosine
  learning-rate decay. Save at steps 1000, 2000, and 3000. Score those
  checkpoints with four orders on deterministic panels of at most 200 pools
  per source and 300 for TLA when it is the target. Select the lowest pooled
  IWAE nats/draw on TLA dev, or pooled source validation for rotation union
  arms. The native reference selects on its own dev. Ties favor the earlier
  step.
- Reload only the selected checkpoint for the full target held-out split
  with eight sampled orders. Rotation tests `format`, `color-bridge`,
  `b1-slot`, `b2-slot`, and `target-native` on each of FDN, VOW, and FRA.
  Uniform and the target-trained EM (64) remain TLA references. Source dev
  supplies seen-set likelihood and revealed-only diagnostics, not final held-out
  likelihood.
- Compare each bridge to `format` and to its unbridged arm when present.
  Expect a nonbasic gain if the readout's information transfers. Compare
  `b2-slot` with `b1-slot` for the effect of factorization and with
  `color-bridge` to test transfer beyond color alone. Compare
  `b2-slot-md50` with `b2-slot` for the effect of member dropout. Read
  these alongside the gap to native. Offline uniform reveals from trophy
  decks do not model the information revealed by live game decisions.

## Running

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

The smoke uses 48 synthetic train and 16 held-out decks per set, checkpoints
at steps 10 and 20, and two sampled orders. It checks the workflow, not
model quality or GPU runtime. To reuse results locally, pass `--out PATH`
and rerun with the same config. A complete final-step checkpoint skips the
fit. An interrupted arm replays training from its seed to rebuild optimizer
and scheduler state, keeping existing milestone files unchanged and registering
only new ones. Saved dev matrices are reused, and a missing dev matrix is
rescored from its checkpoint. Use a fresh output directory for the
mass-conserving bridge. To reproduce the original fits or load their
single-scale B2-slot checkpoints, use their source revision.

On 2026-12-06, the `cross_set_deck_belief_v3` runs from `4e08440369`
motivated new job limits. `e0-rotate-s0@0` finished FDN but timed out
while fitting VOW, then failed on retry when it overwrote a registered
milestone. `e0-tla-s0@0` and `e0-tla-s1@0` each finished seven of nine arms
under the old 1.8-hour limit, before full held-out scoring.

Etude now declares four `e0-tla-s0` through `e0-tla-s3` jobs with 2.5 hours
each and two jobs per rotation set (`e0-{fdn,vow,fra}-s0` and `-s1`) with
1.5 hours each. Every job has one target, one optimizer seed, a USD 0.75
limit, and up to three attempts. Keep `workers=1`, `threads=1`,
`OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`. Quote the checked-in revision
for slots on an already packed `colab-g4-s8` host with sufficient lease
time. Single-attempt completion with the new limits still needs a GPU run.
The ten job caps total USD 7.50. Etude stores the experiment spending
ceiling separately from these job limits.

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/{mtg540,vow,fra}/pools-v1/corpus.json \
  experiments/data/mtg409/pools-v2/corpus.json
uv run etude launch experiments/cross_set_deck_belief.py --revision <COMMIT> \
  --rent colab-g4-s8 --source r2://manabot/jobs --quote
```

Etude retains milestone checkpoints, dev matrices under
`out/<target>/dev/step-<step>/`, and paired held-out matrices under
`out/<target>/held-out/`. The `eval/checkpoint_selection` table names the
selected step, its dev panels and the candidate scores. The
`eval/score_rows`, `eval/paired_deltas`, and `eval/archetype_diagnostics`
tables retain final readouts by fold and optimizer seed.
