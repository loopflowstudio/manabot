# Cross-set format × archetype deck belief (`E0`)

Does adding a cross-set archetype readout (`color` profile, unconstrained
`prototypes`, or factored `color × macro`) to a multi-member
`OpponentDeckHypothesizer` improve zero-shot held-out deck prediction on an
unseen Limited set (`FDN + VOW + FRA → TLA`, plus the three leave-one-set-out
rotations) over a per-set-prior multi-member control (`format`), and can
factored `color × macro` (`b2`) match unconstrained `prototypes` (`b1`) while
separating color from macro-strategy? Each arm is scored by conservative
multi-permutation IWAE `nats/draw` (`perms=8`, `seed=0`) at reveal counts
`K ∈ {0, 4, 8, 12, 16, 20, 28}` on sequestered held-out pools of the unseen
target set (`TLA`: 873 pools; rotated targets `FDN` 1,655, `VOW` 1,070, `FRA`
573) and on in-distribution held-out splits, reporting paired pool-bootstrap
95% CIs of each archetype arm against `format`, the share of the
`format → target-native` gap closed, and partial-deck archetype diagnostics
(set-NMI, effective prototype count `exp(H)`, cross-set summary correlation,
and color/macro $R^2$ by `K`), alongside `flat` (pooled prior), `Uniform`,
`Full-Corpus EM (64)`, and `target-native` references on identical reveal
shuffles. We expect `format` to remove `flat`'s pooled-prior collapse on unseen
sets, expect `b1` and `b2` to improve on `format` at partial-deck reveals
without hurting in-distribution NLL, and hope `b2` matches `b1` closely enough
to supply clean color × macro coordinates for downstream curriculum cells; flat
or worse held-out NLL versus `format`, or prototypes collapsing onto set
identity, would weigh against the readout in this offline regime (with no
preset pass/fail threshold—the decision is made from the completed tables).
The strongest confounds are that `format` introduces per-member priors and the
self-describing format vector together (confounding prior normalization with
format conditioning in `format` vs `flat`), `E0` trains offline on 17Lands
trophy decks (`trajectory_fraction=0.0`) without live closed-decklist gameplay
context, and `DeckStats` summarizes pips, card types, and mana curve while
omitting card-role categories (removal, tricks, card draw, ramp) and
set-specific mechanics. The declared cost cap is **USD 3.00** total across two
bundled 1-slot `--rent colab-g4-s8` Etude jobs (`e0-tla` `max_usd=$1.50` /
`max_hours=2.0`, `e0-rotate` `max_usd=$1.50` / `max_hours=2.5`, `workers=1`,
`threads=1`).

> **Status:** Pre-run protocol committed before scoring. Remote `e0-tla` and
> `e0-rotate` GPU runs are pending; tables and the `experiments/ledger.tsv`
> entry will be filled in once those runs complete.

## Arms and references

All union arms share the four-set `Limited.of_boosters(["fdn", "vow", "fra", "tla"])`
card axis (`1,180` unique cards, `0` missing catalog programs) and train on the
three non-target sets with matched hyperparameters (`2` seeds `0, 1`,
`steps=4000`, `batch_size=128`, `prefixes_per_row=2`, `trajectory_fraction=0.0`,
`balance_members=True`, `CosineAnnealingLR(lr=1e-3 → 1e-4)`,
`card_dropout=0.15`). All format-conditioned arms also use
`member_dropout=0.2` at train time to practice the same semantic-only
prediction path used on unseen sets.

| Arm | Display name | Role | Configuration |
|---|---|---|---|
| `flat` | Pooled prior | Reference | Single-format model (`members=()`, `archetypes=None`) on the 4-set union axis with member-legal capacities |
| `format` | Per-set prior | **Control** | 4-member union (`members=(fdn, vow, fra, tla)`), per-member priors + `format_vec`, `archetypes=None` |
| `color` | Color profile | Treatment | `format` + `ArchetypeSettings(color=True)` |
| `b1` | Prototypes | Treatment | `format` + `ArchetypeSettings(prototypes=16)` |
| `b2` | Color × macro | Treatment | `format` + `ArchetypeSettings(color=True, prototypes=8)` |
| `Uniform` | Uniform | Floor | Format-uniform legal deck completion on target set |
| `EM (64)` | Full-Corpus EM (64) | Reference | 64-component mixture fitted on the target set's train split |
| `target-native` | Target native | Ceiling | Single-set `OpponentDeckHypothesizer` trained on the target set's train split |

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

## Running

Local CPU smoke run (64 decks/set deterministic fixture, 20 steps, 16 held-out
decks; expected `< 60 s`, `~0.6–1.0 GiB` peak RSS):

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

Example smoke output layout:

```text
Held-out TLA IWAE nats/draw (K = 0, 4, 8, 12, 16, 20, 28; pooled)
Arm              K=0     K=4     K=8    K=12    K=16    K=20    K=28  Pooled  Delta vs format [95% CI]
Uniform          ...     ...     ...     ...     ...     ...     ...     ...
EM (64)          ...     ...     ...     ...     ...     ...     ...     ...
target-native    ...     ...     ...     ...     ...     ...     ...     ...
flat             ...     ...     ...     ...     ...     ...     ...     ...
format           ...     ...     ...     ...     ...     ...     ...     ...
color            ...     ...     ...     ...     ...     ...     ...     ...  ... [..., ...]
b1               ...     ...     ...     ...     ...     ...     ...     ...  ... [..., ...]
b2               ...     ...     ...     ...     ...     ...     ...     ...  ... [..., ...]

Archetype readout diagnostics (held-out TLA, partial-deck R^2 by K, set-NMI, exp(H), cross-set r)
...
```

Remote Etude execution (post-merge, 1-slot tuck-in on a packed `colab-g4-s8`
host; `threads=1`, `workers=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):

```sh
uv run etude launch experiments/cross_set_deck_belief.py --revision <COMMIT> \
  --rent colab-g4-s8 --max-usd 3.00
```

- `e0-tla`: runs `flat`, `format`, `color`, `b1`, `b2`, and `tla-native` across
  seeds `0, 1` (`max_hours=2.0`, `max_usd=$1.50`).
- `e0-rotate`: runs the three remaining leave-one-set-out targets (`fdn`, `vow`,
  `fra`) for `flat`, the top two arms, and each target's native ceiling across
  seeds `0, 1` (`max_hours=2.5`, `max_usd=$1.50`).

Raw score tables will be published under `experiments/data/cross_set_deck_belief/`
via `uv run --extra artifacts python -m manabot.data publish` and summarized
here once `e0-tla` and `e0-rotate` finish.
