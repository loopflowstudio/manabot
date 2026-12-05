# MTG-787 Design: Cross-Set Format × Archetype Deck Belief, and the Curriculum Ladder

**Wave:** `self-play`. **Exploration record:** [explore.page.html](explore.page.html) (Vision B chosen).
**Shape:** additive series. This Task's PR is **Keystone A**: a deck predictor
that works across card files and labels decks by archetype, plus the offline
experiment `E0` that measures it. **Keystone B** (weighted/paired `RootRoster`,
`DeckSchedule`, `E1`/`E2` declarations) is child Task `b3846c`, already running
in its own checkout; nothing here duplicates it.

## Direction (quoted)

- Target Vision B; *"build both [B1 and B2], with the hope of getting b2 to work
  as well as b1"*.
- *"first invest in getting the archetype factoring really strong (probably
  using the closed decklist predictor system, either offline or from RL) and try
  to use a relatively simple schedule as a first experiment before jumping all
  the way into some sort of automated learning progress."*

## Observations

- `OpponentDeckHypothesizer` (`manabot/backends/torch/deck_hypothesis.py`) is
  built on one `Format`: one card axis, one frequency prior (`seen_copies [C]`),
  keyed residuals, and a trunk that reads only counts. Legality already arrives
  per row as `capacities`, so cross-set legality needs no new mechanism.
- The pooled prior is the part that breaks across sets. On a set with no seen
  decks, shared basics carry every other set's counts while its own cards carry
  only `α · sem_freq`, so the prior puts ~all mass on basics.
- The trunk never sees which card file it is in. At `K = 0` it emits the same
  query for every set.
- The model is autoregressive and already a full joint over decks. An archetype
  latent adds no density by necessity; it earns its place as (a) a cross-set
  bottleneck that helps zero-shot, and (b) a deck label for curriculum cells.
- Color pair is computable from a decklist with no model. `E2`'s color-pair
  ramp needs nothing from this Task; only the macro-strategy axis (`E3`) does.
- `#794` (`experiments/reports/fra_vow_curriculum.md`): zero-shot `TLA` from
  `FRA+VOW` sat at `16.9%` and reached `36.1%` after 25 effective `TLA` updates.
  Its three confounds (uniform independent group draws, restarted `lr`/`tau`,
  no simultaneous control) are owned by `b3846c` and by the running
  `fra_vow_curriculum/uniform-4set@40902` (`u400`, independent draws).
- Corpora on hand: 37,549 train trophy decks (`FDN` 14,899, `VOW` 9,633, `TLA`
  7,859, `FRA` 5,158) in `experiments/data.manifest.json`; `TLA` has 873
  sequestered held-out pools and a native reference of `3.6705` nats/draw
  (`experiments/reports/deck_belief.md`).

## What to build (Keystone A)

One model, generalized in place. A hypothesizer with no member formats is
today's model, byte for byte.

### Data structures

```python
# manabot/belief/deck_hypothesis.py
class MemberFormat(StrictModel):
    """One card file inside a multi-format hypothesizer's union axis."""
    name: str                     # "tla"
    format_identity: str
    keys: tuple[str, ...]         # subset of the union axis keys

class ArchetypeSettings(StrictModel):
    kind: Literal["prototypes", "color_macro"]   # B1, B2
    prototypes: int = Field(ge=1)                # K for B1, M for B2 (M=1 is color-only)
    stats_weight: float = 1.0
    balance_weight: float = 0.01

# OpponentDeckHypothesizerMetadata gains
#   members: tuple[MemberFormat, ...]   (omitted when empty)
#   archetypes: ArchetypeSettings | None (omitted when None)

# manabot/belief/deck_stats.py  (new, NumPy only)
@dataclass(frozen=True, slots=True)
class DeckStats:
    """Format-invariant card features `[C, S]` and the deck summary they induce."""
    names: tuple[str, ...]        # S columns: pips W U B R G, land, creature,
    table: np.ndarray             # spell (instant/sorcery), MV buckets 1 2 3 4 5+
def deck_stats(cards: FormatCards) -> DeckStats
def summarize(stats: DeckStats, decks: np.ndarray) -> np.ndarray  # [N, S] shares

# manabot/backends/torch/deck_hypothesis.py
@dataclass(frozen=True, slots=True)
class ArchetypeLabels:
    color: np.ndarray | None      # [N, 5], B2 only
    weights: np.ndarray           # [N, K] or [N, M]
```

### Model changes (`OpponentDeckHypothesizer`)

- `__init__(fmt, *, members: Sequence[Format] = (), archetypes: ArchetypeSettings | None = None, ...)`.
  `fmt` is the union (`Limited.of_boosters([...])`) and owns the axis, keys and
  basics exactly as today. Each member must be a subset of it.
- Buffers `member_mask [F, C]`; frequency statistics are `[F, C]` / `[F]` in
  memory with `F = max(1, len(members))`. A single-format model serializes them
  squeezed, which is the historical layout: existing checkpoints, `identity`
  digests and `DeckBeliefTraining` resume saves stay byte-identical with no
  compatibility reader.
- Every row-taking entry (`forward_logits`, `next_card`, `sample`,
  `order_bound_losses`, `record_decks`) gains keyword-only `member` (index per
  row, default `None` = member 0). `DeckHypothesisModel` and `LearnedDeckBelief`
  are untouched; `belief-and-search` callers keep working.
- **Per-member prior:** `prior_F = (seen_copies[F] + α · sem_freq_F) / (seen_total[F] + α)`
  with `sem_freq_F` the semantic frequency softmax restricted to `member_mask[F]`.
  An unseen member falls back to semantics alone.
- **Format vector:** `format_vec[F] = mean over member cards of sem_to_in(sem)`
  (no keyed residual, so it exists for an unseen set), added to the trunk
  through zero-initialized `format_to_trunk`. The card file describes itself.
- **Archetype head** (when `archetypes` is set): a deterministic soft
  bottleneck on the trunk, not a marginalized latent, so the Rao-Blackwell loss
  and IWAE bound keep their meaning and cost.
  - B1 `prototypes`: `a = softmax(W h) ∈ Δ^K`; `h += E_arch a` (zero-init).
    A linear head on `E_arch a` predicts the complete deck's `summarize` vector.
  - B2 `color_macro`: `c = softmax(W_c h) ∈ Δ^5`, `m = softmax(W_m h) ∈ Δ^M`;
    `h += E_c c + E_m m`. `c` is trained directly against the deck's pip shares
    (KL; it is the prediction, no head). A head on `E_m m` alone predicts the
    non-color columns, so strategy cannot hide in color or color in strategy.
  - Targets come from the complete deck (`known + residual`) at every prefix,
    so the code describes the deck, not the reveal. A batch-usage entropy term
    (`balance_weight`) keeps prototypes from collapsing.
- `infer_archetype(model, decks, member) -> ArchetypeLabels`: the head evaluated
  with the whole deck revealed. This is the label Keystone B's `DeckCell`
  consumes for `E3`.

### Training and experiment

- `deck_hypothesis_fit.rao_blackwell_loss` and `train_steps` pass `member`
  through and add the archetype terms. `GameTrajectory` gains `member: int = 0`
  so `DeckHypothesisBuffer` can hold decks from several card files; offline
  fitting fills the buffer with corpus decks (no roots, `trajectory_fraction=0`).
- `experiments/cross_set_deck_belief.py` (`E0`), in the `train()/eval()/report()`
  shape: fit on the train splits of the named sets, score the held-out set.

## E0: what it asks

**Question.** Trained on `FDN + VOW + FRA` decks only (29,690), how well does a
deck predictor complete held-out `TLA` decks, and does archetype factoring
close the gap to a `TLA`-trained model?

**Arms** (2 seeds each, same steps, same union axis):

| Arm | What it adds |
|---|---|
| `flat` | today's model on the union axis, member-legal capacities, pooled prior (control) |
| `format` | per-member prior + format vector |
| `color` | `format` + B2 with `M = 1` (color profile only) |
| `b1` | `format` + `K = 16` prototypes |
| `b2` | `format` + color × `M = 8` macro prototypes |

**Measures.** IWAE nats/draw on the 873 held-out `TLA` pools at uniform reveals
`K ∈ {0, 4, 8, 12, 16, 20, 28}` (`M = 8` permutations), paired per-deck deltas
with bootstrap CIs through `manabot/belief/deck_eval.py`. References scored on
the same rows: uniform-over-legal, Full-Corpus EM (64), and the `TLA`-native
hypothesizer. Reported as the share of the `flat`→native gap each arm closes.
Also: in-distribution nats/draw on `FDN`/`VOW`/`FRA` test splits (does sharing
cost anything at home), and for `b1`/`b2` the label quality: normalized mutual
information between dominant prototype and set (lower is better), and
within-set variance of deck summaries explained by the prototype, with the
per-prototype summary profile compared across sets including unseen `TLA`.

**Confounds.** One held-out set is one draw: after the `TLA` pass, rotate the
held-out set for `flat` and the two best arms. Trophy decks are winners' decks,
not the self-play deck distribution. `flat` and `format` differ in two things
(prior, format vector); split them only if `format` moves.

**Cost cap.** USD 3 on one rented L4 through Etude for the full table and the
rotation. Nothing at this size runs on the laptop; locally only the test
fixtures and `--smoke` (a few hundred decks, ~1 GiB peak expected) run.

The call on B1 versus B2, and on whether either earns Slice 6, is made from the
table. B2 iteration levers if it trails B1: `M` 12–16, card-role columns in
`DeckStats` (removal, tricks, card draw, ramp) once the catalog exposes them,
higher `card_dropout` on cross-set arms.

## Constraints

- **Patch-clean `main`:** everything is internal; no published module changes.
  `uv run python scripts/public_api.py check` stays clean.
- **Frozen evidence:** existing hypothesizer checkpoints load unchanged and
  keep their `identity`; `experiments/deck_belief.py` and its report are not
  edited.
- **RL decoupling:** `DeckBeliefTraining` keeps its private optimizer and forked
  RNG; this PR does not make live co-training multi-format (Slice 6).
- **No flat unmasked union:** multi-set rows always carry member-legal
  capacities; no arm proposes a card outside its row's card file.
- **Docs:** when the code lands, `docs/belief-and-memory.md` gains a short
  cross-set section. No new guide file.

## Delete — do not maintain

- The idea of a marginalized `K`-way latent with per-component forward passes:
  the bottleneck replaces it. Do not build both.
- `manabot/belief/deck_mixture.py` (EM) stays as an eval-only reference; do not
  extend it across sets.
- Job-chained stages with clamped `lr`/`tau` (`experiments/fra_vow_curriculum.py`)
  stay frozen as evidence; new curriculum experiments use one continuous run
  (`b3846c`).

## Verify

- `uv run python -m pytest tests/belief/test_deck_hypothesis.py tests/belief/test_cross_set_decks.py -q`
  - a no-member model reproduces a pinned `identity` digest and pinned logits
    recorded from `main` before the change, and round-trips its checkpoint
    bytes;
  - with members, probability outside the row's member is exactly zero and an
    unseen member's logits are finite and unchanged by perturbing keyed
    residuals of other members;
  - `infer_archetype` on a mono-red fixture deck puts its color mass on red;
    B2's non-color head receives no gradient from the color loss.
- `uv run python scripts/public_api.py check` → clean.
- `uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke`
  → prints the arm × `K` table on a tiny fixture in under a minute.
- Measurement: the `E0` table above; before = `flat`, the number that exists
  after Slice 1 with no model change.

## Slices (riskiest first)

1. **`flat` end to end.** Union format, member-legal capacities, offline buffer
   of corpus decks, `TLA` zero-shot table with references. No model change.
   First checks here: `Limited.of_boosters` over four sets yields a valid union
   axis with catalog programs for every card, and `managym.card_definitions_json()`
   exposes pips, types and mana value by definition key for `DeckStats`.
2. **Member axis:** `[F, C]` statistics, per-member prior, format vector,
   metadata, parity tests.
3. **Archetype head:** `DeckStats`, B1, B2, loss terms, `infer_archetype`.
4. **Run `E0`** on a rented L4, publish `experiments/reports/cross_set_deck_belief.md`
   and its data through `manabot.data publish`; iterate B2; rotation pass.
5. **Docs section.**

## Ladder after this PR (intent level)

| Step | Asks | Needs | Rough cost |
|---|---|---|---|
| `E1` | Does expanding `FDN → +VOW → +FRA → +TLA` with 75/25 new/retained beat uniform expansion and flat 4-set at matched updates (`u800`, matched-format games)? | `b3846c` | USD 8–10 |
| `E2` | On `TLA`, do nested pools (`90 → 180 → full`) or a color-pair ramp (`2 → 5 → 10`) beat flat (`u600`)? | `b3846c` | USD 6–8 |
| `E3` | Set axis, archetype axis, or both (`u800`, 4 sets)? | `b3846c` + this PR's labels | USD 8–12 |
| Slice 6 | Competency-gated expansion and multi-format live `DeckBeliefTraining` (`format_id` per game in the buffer, per-cell readiness from lagged-anchor win rate, critic calibration and per-cell deck NLL slope) | whichever of `E1–E3` beat flat | open |

Automated gating stays unbuilt until a fixed schedule beats flat. Zero-shot
deck synthesis for partial sets (`FIN`, `HOB`) and belief-conditioned policy
inputs are later extensions, not part of this series.
