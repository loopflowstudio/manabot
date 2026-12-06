# Cross-set format × archetype deck belief (`E0`)

Does an archetype readout improve deck prediction on an unseen Limited set
over the per-set-prior `format` control, and can factored color × macro
(`b2`) match unconstrained prototypes (`b1`)? The primary fold is
FDN + VOW + FRA → TLA. On the 873 final TLA pools, at
`K ∈ {0, 4, 8, 12, 16, 20, 28}`, compare paired IWAE nats per draw
(eight sampled orders) and per remaining nonbasic, with pool-bootstrap
intervals and separate deltas for four optimizer seeds. Expect B1 and B2 to
improve by around 0.01 nats per nonbasic versus `format` when pooled over
reveals, with B2 minus B1 near 0.00. No improvement over `format`, or a gain
confined to basics, would weigh against cross-set archetype transfer. The main
confounds are that the per-set prior and format vector change together in
`format` versus `flat`, and the offline inputs are uniform reveals of trophy
decks rather than decisions from live closed-decklist games. The bundled
1-slot `colab-g4-s8` jobs are capped at **USD 3.00** total
(`e0-tla` USD 1.50 / 2.0 hours, `e0-rotate` USD 1.50 / 2.5 hours).

> **Status:** Pre-run protocol committed before frozen-corpus scoring. Remote `e0-tla` and
> `e0-rotate` GPU runs are pending; tables and the `experiments/ledger.tsv`
> entry will be filled in once those runs complete.

## Arms and references

All union arms share the four-set `Limited.of_boosters(["fdn", "vow", "fra", "tla"])`
card axis (`1,180` unique cards, `0` missing catalog programs) and train on the
three non-target sets with matched hyperparameters (four seeds `0, 1, 2, 3`,
`steps=4000`, `batch_size=128`, `prefixes_per_row=2`, `trajectory_fraction=0.0`,
`balance_members=True`, `CosineAnnealingLR(lr=1e-3 → 1e-4)`,
`card_dropout=0.15`). All format-conditioned arms also use
`member_dropout=0.2` at train time to practice the same semantic-only
prediction path used on unseen sets. The pooled and native references do not
have a member to drop.

| Arm | Display name | Role | Configuration |
|---|---|---|---|
| `flat` | Pooled prior | Reference | Single-format model (`members=()`, `archetypes=None`) on the 4-set union axis with member-legal capacities |
| `format` | Per-set prior | **Control** | 4-member union (`members=(fdn, vow, fra, tla)`), per-member priors + `format_vec`, `archetypes=None` |
| `color` | Color profile | Treatment | `format` + `ArchetypeSettings(color=True)` |
| `b1` | Prototypes | Treatment | `format` + `ArchetypeSettings(prototypes=16)` |
| `b2` | Color × macro | Treatment | `format` + `ArchetypeSettings(color=True, prototypes=8)` |
| `aux-only` | Linear profile readout | Control | Same auxiliary targets, without archetype codes or feedback |
| `b1-residual`, `b2-residual` | Residual only | Control | Same architecture with both auxiliary weights zero |
| `b1-feedback-off`, `b2-feedback-off` | Feedback off | Control | Score the original fitted weights with the readout residual disabled |
| `Uniform` | Uniform | Floor | Format-uniform legal deck completion on target set |
| `EM (64)` | Full-Corpus EM (64) | Reference | 64-component mixture fitted on the target set's train split |
| `target-native` | Target native | Reference | Single-set `OpponentDeckHypothesizer` fit on target training pools, excluding TLA dev in the TLA fold |

`flat` is a reference rather than the control: its pooled prior
`(seen_copies + α·sem_freq_p) / (seen_total + α)` spreads an unseen set's cards
over `≈ α / 1.19M` of the total mass behind basics seen across three training
sets, so its unseen-set `K = 0` loss reflects prior normalization rather than
archetype structure. Every archetype arm is compared directly against `format`;
`format` vs `flat` is reported once to measure the pooled-prior penalty.

## Frozen corpora

All four 90/10 trophy-deck corpora (`SPLIT_RULE = "mtg-282-held-out-v1"`) fit
their respective `Limited.of_boosters([set])` formats with `0` off-booster decks
and `0` format issues (`41,720` decks total):

| Set | Corpus path | Train decks | Held-out pools | Set cards |
|---|---|---:|---:|---:|
| `FDN` | `experiments/data/mtg540/pools-v1/corpus.json` | 14,899 | 1,655 | 286 |
| `VOW` | `experiments/data/vow/pools-v1/corpus.json` | 9,633 | 1,070 | 272 |
| `FRA` | `experiments/data/fra/pools-v1/corpus.json` | 5,158 | 573 | 295 |
| `TLA` | `experiments/data/mtg409/pools-v2/corpus.json` | 7,859 | 873 | 347 |

## Scoring protocol

- Reserve 10% of each source set's original train split by the shared
  deterministic validation rule. For TLA development, reserve a fixed 900
  unused TLA train pools by salted pool ID. The TLA native fit also excludes
  that development slice. Save every fit at step 2000 and score it on source
  validation where its card file permits. For the TLA fold, also score the
  target development slice. Keep all original held-out deck rows out of
  training, centering, and midpoint scoring.
- Once all fits in a fold reach step 4000, reload their final checkpoints and
  score target and in-distribution held-out splits on identical reveals and
  sampled orders. The TLA fold alone compares `flat` and adds Uniform and a
  full target-train EM (64) reference. Each other fold retains fixed
  `format`, `b1`, `b2`, and `target-native`.
- The learned IWAE score decomposes into basic and nonbasic contributions
  under the likelihood-weighted orders plus the KL of those weights to
  uniform. Only the three contributions together recover the aggregate.
  First-draw CE uses the actual remaining deck size and weights each possible
  first copy by its residual frequency. The exact-density references report
  aggregate ordered loss only.
- Read B2 minus color by true guild (the top two positive pips, with WUBRG
  ties) on the TLA fold. For B1 and B2 report set-NMI beside equally sized
  k-means codes on true profiles, usage and per-row entropy, and source versus
  target prototype-summary correlation. Compare revealed-only pip and macro
  R² against prefix profiles shrunk with eight source-mean pseudo-reveals.
  Read the per-seed paired deltas alongside pool intervals, which do not
  capture seed variance. Report the share of the gap from `format` to native
  closed when that gap is positive.

## Running

Local CPU smoke uses 48 original train and 16 held-out synthetic decks per
set, with steps 10 and 20 in place of 2000 and 4000. It exercises the
comparison and checkpoint paths. It does not measure archetype quality or
predict whether the full jobs fit their rental windows.

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

The two Etude jobs run their optimizer seeds serially inside one allocation
each (`workers=1`, `threads=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
The post-merge launch uses a 1-slot tuck-in on an already packed
`colab-g4-s8` host. Fetch the four corpora, set the experiment's ceiling and
quote first. Launch only if the quote assigns a slot on a running host with
enough lease time for the job. With no free slot, `--rent` can rent a new
eight-slot machine for `e0-tla` alone and queue `e0-rotate`. The full fits and
scoring have not been timed on a G4.

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/{mtg540,vow,fra}/pools-v1/corpus.json \
  experiments/data/mtg409/pools-v2/corpus.json
uv run etude limit set cross_set_deck_belief --max-usd 3
uv run etude launch experiments/cross_set_deck_belief.py --revision <COMMIT> \
  --rent colab-g4-s8 --source r2://manabot/jobs --quote
uv run etude launch experiments/cross_set_deck_belief.py --revision <COMMIT> \
  --rent colab-g4-s8 --source r2://manabot/jobs
```

R2 credentials are in Doppler `manabot/prd`. A launcher database written by a
newer Etude refuses the locked client; run those commands with
`uv run --with 'etude-sdk[s3,eval]==<VERSION>' --extra artifacts etude`, at the
version the refusal names.

Etude retains each milestone checkpoint and writes paired per-pool matrices
under `out/<target>/{dev,held-out}/`. The `eval/score_rows`,
`eval/paired_deltas`, and `eval/archetype_diagnostics` tables retain the
readouts by fold and seed. Publish completed evidence through
`uv run --extra artifacts python -m manabot.data publish` and record the
launcher cost once the bounded jobs finish.
