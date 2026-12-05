# MTG-787 plan review: cross-set deck belief (`E0`) and deck-schedule screens (`E1`–`E3`)

Read-only review, 2026-12-05. Sources: this checkout's `plan.md` and
`questions.md`, `manabot.b3846c-add-native-weighted/.lf/scratch/plan.md`,
`manabot/backends/torch/deck_hypothesis.py`, plus the in-progress
`deck_hypothesis_fit.py`, `deck_stats.py` and `DeckHypothesisBuffer.sample_batch`.
Nothing was run. Items marked **(unverified)** are inferences I did not check
in code.

## Bottom line

1. **`E0` as planned will most likely show all archetype arms within noise of
   `format` on NLL, and B2 ahead of B1 on stats R² by construction.** That
   confirms the hope without testing it. The readout is not a bottleneck, the
   card logits never touch the archetype except through a path `block2`
   already has, and the R² metric is one B2's parameterization fits exactly.
2. **Two design bugs are worth fixing before the first run:** `e0-rotate`
   drops the control arm, and B2 gets tuned on the TLA held-out split that
   scores it.
3. **`E1` cannot separate curriculum from exposure, recency and the LR anneal.**
   `E2` is cleaner because both treatment arms end on the flat distribution;
   `E1` should copy that shape.

## 1. Archetype factoring: B1 vs B2

### The residual lets `block2` ignore the readout, and that is the expected outcome

`h1 = block1(h)`, `a = softmax(proj(h1))`, `h1 += to_trunk(a)`, `block2(h1)`.
The added term is a rank-≤16 function of a vector `block2` already receives
at width 512. It adds no information and almost no capacity. The plan says so
itself ("auxiliary readout with feedback, not an information bottleneck").
Consequences:

- Any NLL change comes from the **auxiliary loss shaping `block1`**
  (multi-task regularization), not from prototypes, color simplexes or the
  residual. A plain 13-column regression head on `h1` would get the same
  effect. No arm tests this.
- The zero init is fine. `to_trunk.weight` gets gradient at step 0 (`a` is
  nonzero); it is not a saddle. It just has nothing to say that `h1` did not.
- The Pass 3 gradient-isolation test (color loss gives `None` grad to macro
  heads) passes trivially, because both losses still share `block1` and
  `input_proj`. It proves the heads are separate, not the representations.

### Where a cross-set archetype representation would actually come from

The format-invariant table `deck_stats_table [C, 13]` is known for every card
of an unseen set, and it is used **only as a loss target**. Nothing lets the
archetype bias card logits through it. For zero-shot TLA the model must
relearn "this deck is 55% red pips, so raise red cards" through
`sem_to_out` on ~850 training cards.

The change most likely to make B2 beat `format` zero-shot:

```
logits[c] += a · B · stats_table[c]        # B: [A, 13] or [5+M, 13], zero-init
```

A few hundred parameters, zero-shot by construction, and it makes the
archetype causally upstream of the card distribution instead of a side
readout. Defer it until the first table shows whether `format → native` is
wide enough at `K ≥ 4` to be worth closing.

### Color × macro interaction

- B2 adds `color_to_trunk(c) + macro_to_trunk(m)`. One `_ResBlock`
  (`fc → GELU → fc`) can form products from a sum, so the trunk is not blocked
  from color-conditioned strategy. But nothing *asks* for it: the macro head
  reads only `m` and is trained on color-marginal targets, so `m` is trained
  to be color-agnostic.
- The 13 stats columns contain **no joint statistic**. "UR spells" vs
  "GW go-wide" is separable as (color, macro). "Which color carries the
  creatures" and "red is the splash for removal" are invisible. Two UR decks
  with the same curve and type counts are the same point.
- Cheapest fix with zero new catalog data: a 5×8 pip-weighted contingency
  target (`Σ_cards pips_c · macro_j`, normalized) predicted as
  `c[:, None] * (m @ P)` with `P [M, 5, 8]`: color-conditioned macro profiles
  per prototype. Detach `c` in that term to keep the color loss isolated.
  FiLM (`macro_proj` conditioned on `c`) is the alternative; the contingency
  target is more direct because it supervises the interaction.

### Why B2 might trail or beat B1 as planned

- **Beat, by construction, on stats R².** B2's color head is a softmax fit by
  KL to a pip simplex: zero approximation error. B1 must express the same
  simplex as a convex mix of 16 rows, and with 10 guilds plus splashes it
  spends nearly all 16 prototypes on color. So B1 ≈ "guild id", B2 ≈ exact
  color + 8 macro clusters. R² will favor B2 and says nothing about
  usefulness.
- **Tie on NLL**, both ≈ `format`, for the residual reason above.
- **`land` wastes macro capacity.** Land fraction takes ~3 values (16/17/18
  of 40) with std 0.012; `MACRO_SCALES` inflates it to unit variance, so 1/8
  of the macro loss and probably 2–3 of 8 prototypes go to predicting land
  count, which a partial deck barely identifies. Drop `land` from the macro
  target or weight it ~0.
- **Soft codes are not prototypes.** With no temperature or straight-through,
  `softmax` weights go distributed. Argmax-based set-NMI and `exp(H)` then
  measure little. Report per-row entropy (sharpness) beside marginal entropy
  (usage); they answer different questions.
- `balance_weight=0.01` is too small to matter either way. Fine; do not read
  the balance loss as evidence.

## 2. `E0` design and confounds

### Design bugs

1. **`e0-rotate` runs "`flat` + top 2 arms + native" and omits `format`.**
   Every rotation delta is defined against `format`. Keep `format`, drop
   `flat` (its handicap is already explained once on TLA).
2. **B2 is tuned on the test set, and only B2.** "Iterating B2 with
   `prototypes=12–16` or higher `card_dropout` if it trails B1" on the 873
   held-out TLA pools is a forking path with asymmetric effort. The TLA
   **train** split (7,859 pools) is unused by every zero-shot arm: use a fixed
   ~900-pool sample of it as the dev set, and read held-out once.
3. **Two seeds, and the bootstrap resamples pools only.** The CI excludes
   init and batch-order variance, which is plausibly the same size as the
   expected deltas (~0.01 nats). Run 4–5 seeds on `format`/`b1`/`b2` (cents)
   and report the between-seed spread beside each delta.

### Missing controls

- **Aux-only**: `format` + a linear 13-column head on `h1`, no codes, no
  residual. Without it "archetype factoring helps" is not separable from
  "an auxiliary loss helps".
- **Residual-only**: `b1`/`b2` at `stats_weight=0`. Zero new code. If this
  equals `format`, the structure alone does nothing.
- **Prefix-summary baseline for R²**: `summarize(revealed)` shrunk toward the
  set mean. Reveals are uniform draws, so this is an unbiased estimator and
  will be strong at `K ≥ 12`. Model R² means nothing without it.
- **Set-NMI floor**: NMI of k-means on true `summarize` vectors against set.
  Sets have different guild mixes, so nonzero NMI is not leakage; and the
  format vector enters before `block1`, so the readout *can* read set identity
  directly. Only the comparison to the floor is interpretable.

### Zero-shot train/test mismatch (matched across arms, but it caps everything)

- **`card_dropout=0.15` trains "15% of cards are semantic-only". The unseen
  member is 100% semantic-only with an empty count prior.** No training batch
  looks like that. Add member-level dropout: with p≈0.2 treat a batch's
  member as unseen (zero its id residuals and `seen_*`). Matched across arms;
  one ablation arm shows its size. Pass 2 is writing the multi-member
  `card_tables` now, so this is the cheap moment.
- **Untrained token embeddings (unverified).** TLA-only mechanic tokens never
  receive gradient from FDN/VOW/FRA and stay at init scale (AdamW decay over
  4000 steps is ~2%). They inject noise into exactly TLA's signature cards.
  Report the count of TLA program tokens absent from training-member
  programs; if nontrivial, token dropout to a shared unknown row.
- **Rarity (unverified).** I found no rarity in the belief code. Trophy-deck
  card frequency is dominated by rarity; if the semantic programs do not
  carry it, most of the `K = 0` `format → native` gap is rarity and no
  archetype arm can close it. Read the gap at `K = 0` vs `K = 16` first: a
  gap that is already there at `K = 0` is a prior problem, and a
  booster-slot-frequency prior for unseen members is the fix, not archetypes.

### Metric notes

- **Split nats/draw into basics and nonbasics.** ~42% of draws are basics,
  which share trained ids across all sets. A color arm can win the headline
  by predicting Mountain vs Island while learning nothing transferable about
  TLA cards. Nonbasic-only NLL is the archetype-transfer number.
- **"Share of gap closed" is unstable** when the numerator is ~0.01 nats.
  Lead with absolute deltas.
- **`native` gets ~3.8× more passes per deck** (7,859 decks vs 29,690 at the
  same step count). As a ceiling reference that is fine; say so.
- **Aux arms at equal steps may just be slower.** Log held-out NLL at step
  2000 as well as 4000 so "worse" can be told from "not converged".
- `trajectory_fraction=0.0` means uniform reveals; real reveals skew to cheap
  cards and lands. Already implied by "offline"; it belongs in the limits.
- No leak found in the arms themselves: stats targets are catalog-derived,
  `EM (64)` and `native` are labeled references. Add one assertion that
  `seen_total_copies[tla] == 0` in zero-shot arms after ingest.
- Open question 7 (`member=None → 0`): raise on multi-member models. A loss
  would go `-inf` loudly, but `infer_archetype` would return a confident
  wrong label silently, and `E3` consumes exactly that.

## 3. `E1` / `E2` / `E3` and `b3846c`

### `E1` (4-set expansion)

Per-set exposure at `u600`, 4 × 150 stages (updates-equivalent):

| arm | FDN | VOW | FRA | TLA |
|---|---|---|---|---|
| `joint-4set` | 150 | 150 | 150 | 150 |
| `uniform-expanding` | 312 | 162 | 88 | 38 |
| `asymmetric-75-25` | 219 | 144 | 125 | 112 |

Highest-probability failure modes, in order:

1. **Recency and exposure decide the endpoint table.** Expanding arms are
   evaluated right after the last switch: best on the set they just saw,
   worst on the one at 8%. `asymmetric` will look good on TLA and bad on FDN;
   `uniform-expanding` the reverse. Neither is a curriculum effect. Fix: every
   arm ends with the same consolidation stage at 25/25/25/25 (as `E2` already
   does), and the comparison is at matched total updates.
2. **One LR/tau anneal spans the run.** Late sets arrive at low learning rate
   and low exploration; the flat arm sees every set at high LR. This biases
   against expansion on the late sets and reads as "curriculum does not help".
   Front-load the stages (curriculum in the first third, joint afterward).
3. **`u400` ambiguity.** If the first screen is the `u400` checkpoint of a
   `u600` run, the expanding arms have seen TLA for zero updates (it enters at
   `u450`). The screen must be its own run with stages scaled to 4 × 100.
   Also `checkpoint_every=100` does not land on 150-update stage edges; use
   stage lengths that are multiples of the checkpoint interval.
4. **No noise floor.** Two seeds, three arms, and prior screens (MTG-122,
   MTG-175) found no curriculum beating uniform. Add same-arm cross-seed H2H;
   it is the only way to call a 52–48 result. Evals are 0 CU on `mini-r2`.
5. **Warm Adam and value shock at stage edges.** Second moments are tuned to
   the old sets; new-set value targets spike. A 10-update blend is short, and
   realized mix lags by a game length. Promote the deferred
   `deck_schedule/started/<group>` metric into this PR: the result does hinge
   on it. Log value loss per group if the row has it.
6. **Reference arm changes two things.** `uniform-4set@40902` differs from
   `joint-4set` in pairing (cross-set games) *and* weighting (deck-proportional,
   FDN ≈ 40%), one seed. It cannot settle open thread 1.

### `E2` (TLA nested pools and color-pair ramp)

Structurally sound: both treatments end on the flat distribution for 200
updates. Remaining issues:

- **Nested pools confound size with power and with duplicates.** Ordering by
  `-main_freq` puts the best commons in `S_90` and every rare and bomb in
  `full`, all arriving at `u400` under the annealed LR. Projection onto 90
  cards produces decks with 3–4 copies of cards, a count structure Limited
  never has, which the policy then has to unlearn. The docstring names
  "coherence"; the sharper statement is "pool size, card power and copy
  counts move together".
- **Clean control that needs no synthetic decks:** nest by *deck count*
  (e.g. 90 → 900 → all real human builds). It tests "less diversity early"
  alone. If it must be one arm, I would run this instead of projection.
- **12-slot cycle** gives multicolor and colorless 1/12 each regardless of
  TLA's real proportions. Minor; record realized color shares per stage.
- **Color ramp stage 1 (`GW`, `BU`) contains no red.** A third of training
  never sees a red card, so the arm measures color deprivation as much as
  ramping. Three guilds covering five colors (e.g. `GW`, `BU`, `BR`) fix it.
  One guild choice is also one sample of "which guilds first".
- **Stage timing:** 200/200/200 leaves the full distribution only the low-LR
  tail. 100/100/400 is closer to what the hypothesis predicts (faster early
  learning) and gives the endpoint a fair read. Evaluate the `u200`/`u300`
  checkpoints on full TLA: an early lead that fades is still a finding.

### `E3`

`plan.md` says cells for decks we build come from `summarize`, not the model.
Then the archetype axis is already `color_pair_cells` from `E2`, and `E3`
needs `infer_archetype` only for learned macro prototypes. `E0` should not
gate `E3`; define cells from `summarize` (+ k-means on macro if wanted) and
keep the two keystones independent.

## 4. Ranked recommendations

### Steer now

1. **MTG-787, experiment file:** keep `format` in `e0-rotate`; tune on a
   TLA-train dev sample and read held-out once; 4–5 seeds; nonbasic-only NLL;
   prefix-summary R² baseline; residual-only arms (`stats_weight=0`). All of
   it is experiment code, none touches the model.
2. **MTG-787, model (Pass 2/3, before checkpoint headers are published):**
   aux-only control arm; member-level dropout; drop or zero-weight `land` in
   the macro target; `member=None` raises on multi-member models.
3. **`b3846c` `E1`:** end every arm on a shared 25/25/25/25 consolidation
   stage; front-load expansion; make `u400` its own scaled run with
   checkpoints on stage edges; add `deck_schedule/started/<group>`.
4. **`b3846c` evals:** same-arm cross-seed H2H as the noise floor for `E1`
   and `E2`.
5. **`b3846c` `E2`:** 100/100/400 stages with early-checkpoint evals; three
   five-color-covering guilds in stage 1; consider deck-count nesting in
   place of projection.

### Defer until the `E0` table lands

- Stats-bilinear card path (`a · B · stats_table[c]`): build it if
  `format → native` is wide at `K ≥ 4`.
- Color × macro contingency target or FiLM: build it if B2's macro R² beats
  the prefix baseline but nonbasic NLL does not move.
- Rarity / booster-frequency prior for unseen members: build it if the gap is
  already present at `K = 0`.
- Card-role columns (open thread 3), a hard bottleneck variant, token dropout
  (after the unseen-token count is known).

## What I would write in the report's expectation line

Archetype arms within between-seed spread of `format` on nonbasic NLL; B2
above B1 on R² for structural reasons; the informative rows are aux-only vs
`b2`, and the `K = 0` vs `K = 16` gap to `native`.
