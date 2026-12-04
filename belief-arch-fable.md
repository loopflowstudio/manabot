# Learned closed-decklist belief: architecture proposal for redoing PR #657 (MTG-525)

Draft, written headless. Nothing here is decided. Code references to the merged
MTG-524 belief (`manabot/belief/deck_belief.py`, `deck_mixture.py`,
`sim/search/deck_worlds.py`) are read from `origin/main` (`cef3a3206`); this
checkout is behind it.

## What was asked

Jack Heart, MTG-525 ship review:

> "I think getting the best possible baseline that sort of doesn't involve using
> actual real live training data is not super important. I think the EM model is
> likely good enough as something that we can use. I don't really want to super
> optimize that but what I do want to do is build a good architecture that can
> be trained from actual gameplay (as we do real training) and use that same
> training data to train the closed decklist predictor model in addition to the
> gameplay model"

> "I simultaneously think we should definitely be willing to expose rarity on the
> card. I think this is something where we may need to start having more nuance
> in the way that we represent cards, as we have multiple different printings of
> cards (because different printings can have different rarities)."

Bar: at least as good as EM (64), at least as powerful as RyanSaxe/jace,
trainable from self-play alone, coherent full decks for
`Env.hypothesize_decklist`, optional joint hand.

## What to build

One sentence: **a conditional archetype mixture — EM (64) with a zero-initialized
neural residual that reads the known cards and the policy's own state and memory
features — trained inside `self_play.step` from the decks, hands and evidence of
the games the run already plays, sampled and scored exactly by the merged
`sample_decks` machinery.**

## What I observed

1. **Why v1 lost (3.841 vs 3.733 at K = 12).** `DeckCompleter` scores a card as
   `card_query(context) @ embedding.T`, where every card vector comes from the
   semantic program encoder alone. It has no per-card parameter, so how often a
   card is played (rarity, pick rate) has to be inferred from rules text. The
   frozen-encoder arm shows the cost: 4.88 nats, a nat worse than EM. The kickoff
   probe (a 347→512→347 MLP on raw counts, one bias per card, random draw
   orders) reached 3.63 in 15 s. The difference between the two is identity
   parameters and order augmentation, not capacity.
2. **v1 paid for exactness with its sorted order.** One canonical sequence per
   deck gives 7,073 training sequences and an awkward target ("the smallest
   sorted card left"). Random-order training sees a new prefix every epoch.
3. **The merged API already has a mixture shape.**
   `sample_decks(fmt, evidence, probabilities=[Z, C], log_posterior=[Z], …)`
   draws format-masked decks, handles Foretell hidden slots by updating the
   component posterior, and `MixtureDeckBelief.log_probability` is an exact
   multiset likelihood. `DeckBelief.log_probability` requires an exact multiset
   mass; an order-dependent autoregressive decoder cannot give one.
4. **Jace's belief is two marginal vectors.** `BeliefState(deck_copies,
   hand_probs)` holds expected copies per card. `_build_proposed_main` then
   draws each library card independently in proportion to those means, so a
   50/50 posterior over two archetypes yields half of each deck. Its deck prior
   is `fit_format_prior(catalog.train_decks)`, frozen on human decks ("zero
   builder-deck drift"). Its gameplay evidence is 16 hand-written scalars plus
   an event buffer. Its stream trainer re-reads `games/train.jsonl` and replays
   every game through a second `managym.Env`.
5. **Real evidence is thin and early.** MTG-525 measured a median of 9 known
   cards over distinct evidence states, 25% below 4, and a viewer's evidence
   changing about 11 times in a 248-decision game. Most decisions happen where
   the prior and behavior matter more than the revealed cards.
6. **Labels are already in reach.** `VectorEnv.hand_snapshots(players)` exists.
   The collector knows both decks of every game at reset. `known_decklist` is
   scalar-`Env` only (1.2 ms on the debug engine).

## Proposed mechanism

### 1. Model

**Deck factor.** For evidence `x` (known main counts `k`, sizes) and viewer
context `h`:

```
p(residual r | x, h) = Σ_z q(z | x, h) · p_B(b | z, x, h) · Mult(r_basic; θᴮ_z) · Mult(r_nonbasic; θᴺ_z(· | x, h))
```

`b` is the number of basics in the residual. `Z = 256` components.

- **Archetype weights, Bayes-anchored.**
  `log q(z | x, h) = log π_z + Σ_c k_c · log θ⁰_z(c) + g_z(x, h)`, renormalized.
  The first two terms are EM's exact posterior under the base table `θ⁰`. `g_z`
  is a zero-initialized head. Read `g_z` as a learned log-likelihood ratio of
  "this viewer history under archetype z": it is where behavioral tells enter,
  and where the played-cards-are-not-a-uniform-sample bias gets corrected.
- **Component cards.**
  `logit_{z,c} = β_c + T_{z,c} + ⟨u_z + A·[s(x); h], P·e_c⟩`, softmax within the
  basic and nonbasic classes. `T` is a free `[Z, C]` table bound by definition
  key (EM's parameter class). `P` is zero-initialized, so the low-rank term
  starts at nothing. `s(x)` is a permutation-invariant attention pool over
  known-card vectors and counts. This term is what the counts-MLP had and EM
  lacks: components that move with the specific cards seen.
- **Basic-land total.** `p_B(b | z, ·)` is a categorical over `0..R`, initialized
  to the binomial the multinomial implies, plus a zero-initialized residual. It
  fixes EM's land-count spread (std 3.1 against 1.5 true) inside the exact
  family.
- **Start equals the incumbent.** With `T = log θ_EM − β`, `π = π_EM` (each of
  the 64 components copied four times at a quarter of its weight) and every
  residual zero, the model *is* `MixtureDeckBelief`. A test asserts equal
  held-out likelihood to float tolerance. Model selection on validation includes
  step 0. "At least as good as EM (64)" then holds by construction, and what is
  measured is how much the residual adds.

Roughly 0.3 M parameters at width 128. One forward yields NumPy tables; sampling
and scoring are Torch-free.

**Card vector, frequency and fallback.** `e_c = sem_c + drop(id_c) + fmt_c`.

- `sem_c`: a projection of a card-program table. In a training run this is the
  policy's own definition table (`ActorCritic.semantic_cards.definitions`,
  already computed once per update and cached at inference). Offline it is a
  standalone `SemanticCardEncoder` (121 k parameters, 138 ms per pass).
- `id_c`: a zero-initialized embedding **bound by definition key**, with weight
  decay and whole-card dropout (0.15) so the semantic path stays predictive.
- `β_c`: implicit rarity, held as a statistic and not as a weight.
  `CardFrequency` keeps exponentially decayed copy counts `n_c` over decks seen
  in play. `β_c = log((n_c + α·p̂_c) / (N + α))`, with `p̂_c` from a small head on
  `sem_c + fmt_c` trained to predict the frequency of id-dropped cards. A card
  never seen takes the semantic guess; fifty sightings later the count dominates.
  The decay tracks a drifting deck source.
- `fmt_c`: optional format-level printing features. `Format` gains an optional
  `printing_features() -> Mapping[str, np.ndarray]` (for example `rarity`
  categories per card of that format, 0 for unknown). The belief embeds them and
  records the names it was trained with. They live on `Format`, which only the
  belief reads. No `Observation` field, policy column or learning token changes.

**Viewer context `h`.** A two-layer cross-attention readout with four learned
queries over the policy trunk's post-attention object tokens and decision-memory
summaries `[B, S, D]`. Those are learned state and memory, covering everything
Jace's 16 scalars name (open mana, turn, phase, life, attacks, passes) and what
they cannot (which permanents, what was held up when). Context dropout (0.2)
replaces `h` by a learned null vector, so the same weights give a calibrated
no-tells belief. That is the mode for an opponent who is not our self-play
policy.

**Hand factor.** Given a deck `D`, the unseen pool is `U = D − visible`. The
hand of size `H` follows a Fisher noncentral hypergeometric:

```
p(hand s | U, h) ∝ Π_c C(U_c, s_c) · exp(ω_c · s_c),   Σ_c s_c = H,   ω_c = ⟨W·h, e_c⟩ + w(U_c)
```

The normalizer is a log-space dynamic program over the pool's distinct cards
(about 25 × H ≤ 10 cells), so likelihood and sampling are both exact. `ω = 0` is
the physical deal, which is the zero-initialized start. Training conditions on
the true deck; inference conditions on the sampled one. Compare Jace, which
constrains only the means (`Σ hand_probs = hand size`, `hand_probs ≤
deck_copies`) and then samples cards independently.

**Marginals are derived.** Expected copies and in-hand probabilities for display
are computed from the joint (exactly for the deck: `Σ_z q_z · R · θ_z(c)`). They
are never the model.

### 2. Training inside the self-play loop

```
step(): collect → learn (policy, unchanged) → belief_step (new) → metric row
```

- **Target extraction at collection.** For every learner row the collector
  records the opponent's true main deck (by game), the opponent's true hand
  (`hand_snapshots`) and the viewer's proven counts. The last needs one engine
  addition: `VectorEnv.known_deck_counts(viewers) -> np.ndarray [N, catalog]
  uint8`, exposed through `managym.recording._VECTOR_READS` and flattened in
  `ShardedVectorEnv`. `RolloutBatch` gains optional `belief_targets`, sparse
  `(row, card, count)` arrays plus a per-game deck table.
- **Two data paths, mixed 1:1** (the mix arm led the learned arms in the
  MTG-525 report):
  - *Deck path.* A ring of deck sightings (default 65,536) feeds uniform
    reveals, `K ~ U(0..N)`, with no trunk. It trains `T`, `u`, `id`, `s(x)` and
    updates `CardFrequency`. This is the probe's 15-second regime.
  - *Trajectory path.* Rows with trunk features train `g_z`, `A` and the hand
    head. Deck loss is weighted `1 / rows per game-seat`, so a long game does not
    count 125 times for one deck.
- **Decoupled by default.** `belief_step` computes features under `no_grad` for a
  sample of the batch (about one row per evidence state), appends
  `(features float16, labels)` to a replay window of the last 32 updates, and
  takes a few Adam steps with its own optimizer and RNG stream. The policy's
  weights are bit-identical with the belief on or off, which a test asserts.
- **Joint as an arm.** `aux_weight > 0` adds the same loss to the policy update's
  minibatch so gradients reach the memory encoder (Jace's `PolicyBeliefAuxHead`
  idea). It is an experiment to run after the decoupled form works, never the
  default.
- **Cold start.** Until 2,000 deck sightings the belief is unigram frequency. It
  then fits EM (64) once on the ring (0.5 s) as the initialization above and
  trains by gradient from there. No external corpus is read at any point.
- **Without privileged labels.** Multinomial components marginalize unseen cards
  in closed form, so the same loss trains on "cards revealed by game end given
  cards known now". That is the route for games where we own one seat.
  Intent-level follow-up; reveal bias is its known confound.
- **Saved state.** Belief weights, optimizer and `CardFrequency` join the
  continuation. The replay window refills on resume. Each published policy gets
  a sibling `beliefs/<update>.safetensors` recording the trunk's SHA-256, and a
  belief refuses features from any other trunk.

### 3. API boundaries

Torch-free, `manabot/belief/deck_components.py`:

```python
@dataclass(frozen=True, slots=True)
class DeckComponents:
    """Per-evidence mixture tables in format column order."""
    log_weights: np.ndarray          # [Z]
    log_cards: np.ndarray            # [Z, C], normalized within each class
    basics: np.ndarray               # [C] bool; all False for a single multinomial
    log_basic_total: np.ndarray | None   # [Z, R + 1]

class ComponentModel(Protocol):
    identity: str
    def components(self, evidence: DeckEvidence) -> DeckComponents: ...

class ComponentDeckBelief:           # satisfies DeckBelief
    def __init__(self, model: ComponentModel, fmt: Format, *, kind: str) -> None: ...

def log_probability(tables: DeckComponents, counts: np.ndarray) -> float: ...
def sample_decks(fmt, evidence, *, identity, count, seed, tables: DeckComponents, check) -> DeckBatch: ...
```

- `MixtureDeckBelief` becomes `ComponentDeckBelief` over a constant-table model.
  One sampler and one likelihood serve EM and the learned belief.
- `DeckEvidence` gains `context: BeliefContext | None = None`
  (`features: np.ndarray [D]`, `trunk: str`), included in `digest` by content
  hash. `deck_evidence(engine, history, fmt, *, context=None)`. Static beliefs
  ignore it; `None` selects the null vector.
- `DeckSample(deck, weight)` and `DeckBatch` are unchanged, so
  `hypothesized_worlds` and `closed_flat_mc_scores` need no edit. Direct draws
  keep `weight = 1.0`.
- `manabot/belief/protocol.py` adds the backend capability, resolved like
  `belief_sampling`:

```python
class DeckBeliefLearning(Protocol):
    def create(self, settings: BeliefLearning, fmt: Format, start: ArchetypeMixture) -> DeckBeliefLearner: ...
    def features(self, policy: BackendPolicy, rows: Prepared[np.ndarray]) -> np.ndarray: ...   # [B, D]
    def update(self, learner: DeckBeliefLearner, rows: BeliefRows) -> dict[str, float]: ...
    def model(self, learner: DeckBeliefLearner) -> ComponentModel: ...
```

- Torch, `manabot/backends/torch/deck_belief.py`: `DeckBeliefNet(nn.Module)` with
  `forward(known [B, C], context [B, D] | None) -> DeckComponents` tensors and
  `hand_log_probability(pool, hand, context)`. `ActorCritic` gains
  `encode_viewer(obs: Prepared[Tensor]) -> Tensor [B, S + 1, D]`, split out of
  `forward_distribution` (which calls it), differentiable.
- Loop: `BeliefLearning` config record on `SelfPlay` (default `None`, omitted
  from serialized settings when absent), and
  `belief_step(settings, belief, replay, batch, policy, rng) -> dict[str, float]`
  in `manabot/training/updates/deck_belief.py`.
- Interactive overrides (follow-up): `apply_override(tables, override, evidence)
  -> DeckComponents`. A pin is added evidence. An exclusion multiplies `q_z` by
  `(1 − θ_z(c))^R` and masks the column. A multiplier tilts and renormalizes.
  Hand pins are lower bounds in the hand recursion. Each is exact conditioning
  inside the family, where Jace projects onto a marginal simplex.

### 4. Comparison

| | RyanSaxe/jace | MTG-525 v1 `DeckCompleter` | Proposed |
|---|---|---|---|
| Deck output | expected copies per card | exact sorted-order sequence | exact conditional mixture |
| Coherent decks | no: independent draws from means | yes | yes: archetype drawn first |
| Exact multiset likelihood | no | yes | yes |
| Per-card identity and frequency | from the frozen human prior | none (semantic only) | key-bound residual + counted frequency |
| Unseen card | `booster_fallback`, `SetTransformerPrior` | semantic encoder | semantic head backs off the count |
| Prior source | human `train_decks`, frozen | pools-v2 corpus | decks seen in the run's own games |
| Gameplay evidence | 16 scalars + event buffer | known cards only | policy trunk tokens + decision memory |
| Training data path | JSONL re-read, second engine replay | offline corpus, separate snapshot run | collector rows of the same update |
| Policy coupling | separate net, plus optional aux head | none | decoupled default, joint as an arm |
| Hand | means with sum and cap constraints | none | exact Fisher hypergeometric given the deck |
| Overrides | projection onto marginals | none | exact conditioning (follow-up) |
| Foretell hidden slots | none | virtual sightings | inherited from `sample_decks` |
| Foreign-policy opponent | none | n/a | null-context mode |
| Matchup equity `V_0` | yes | no | no; a separate outcome |
| Held-out K = 12 | not measured on this corpus | 3.841 (EM 3.733) | 3.733 at step 0; measured after |

### 5. Validation plan for the redone PR

Three stages, each on the laptop unless noted. Stage A can prove the plan wrong.

**A. Static head, minutes.** Deck path only, on the pools-v2 fit split (7,073 /
786 validation), scored by the existing `experiments/deck_belief.py score` on the
873 held-out pools. Arms: EM (64), the counts-MLP probe (ordered-shuffle bound,
3.63) and the conditional mixture with and without the basic-total head. Checks:
step-0 likelihood equals EM's; K = 12 nats per draw; 80% basic-land interval
coverage. **If the trained mixture cannot beat EM on validation, the component
family is wrong** and the design changes before any loop work.

**B. Live path with a frozen policy, about an hour.** Run the real collector and
`belief_step` with `tla_trophies_floor/tau-x2@40902` update 800 on both seats,
closed decklists, train-split decks, no policy update. That is the production
data flow without paying for RL. About 8,000 games (w64 played 437 games in
141 s; 16,000 deck sightings cover about 90% of the fit decks). Read out held-out
nats per draw on the report's two closed-game surfaces (10,292 w64 states,
10,879 heuristic states) at 500 / 1,000 / 2,000 / 4,000 / 8,000 games for:

- EM (64) refit on the decks seen so far (the like-for-like baseline),
- EM (64) on the full corpus (the incumbent: 3.817 and 3.818),
- learned with null context, and learned with context.

Also: hand loss per hidden card against the physical deal, and
`hypothesize_decklist` feasibility over 16 proposals per root (was 100%). The
heuristic surface is the cross-policy check for tells.

**C. One real training run.** A `tla_frontier`-based run with the belief on.
Checks: policy checkpoints byte-equal to the same seed with the belief off;
`time/belief` under 5% of `time/learning`; held-out closed-game loss with the
final policy as behavior beats EM refit on that run's decks. Laptop or one L4
under `--max-usd 25`.

Draft finding paragraph, to commit before scoring:

> **Question.** Does a belief trained only from self-play games predict held-out
> opponent decks better than EM (64), and do learned state features add to it?
> **Prediction.** On w64 closed games, pooled over K, the learned belief after
> 8,000 training games scores at most 3.77 nats per draw against 3.817 for EM
> (64) fit on the full corpus; context lowers it by at least 0.01 more.
> **Refuted if** it scores above 3.817, or above EM refit on the same decks at
> any checkpoint from 2,000 games on. **Confound.** Training games sample 7,073
> decks with replacement, so early checkpoints have seen fewer distinct decks
> than the corpus EM. **Cost cap.** USD 25.

The 3.77 figure is a guess from the probe's 0.10 margin over EM on uniform
reveals, discounted for thin real-game evidence. Stage A should replace it.

## Constraints

- Card tables bind by definition key, never `CardDefId`. Formats bind by
  `format_identity`.
- Belief inputs are viewer-safe by construction (trunk features come from the
  viewer's `Prepared` rows). True decks and hands touch only the loss.
- `manabot/belief/` stays Torch-free. The loop receives the backend capability
  and imports no `manabot.backends.*`.
- Exact likelihood holds for uncapped formats without hidden slots, as merged.
  Constructed 4-ofs need count-valued components (`p(n_c | z)`); that changes
  `DeckComponents`, not the trunk, loop or search boundary.
- Held-out pools never enter a training deck source.

## Delete — do not maintain

From the MTG-525 branch (`jack/mtg-525-train-learned-sorted-residual-deckcompleter-and`):

- `manabot/backends/torch/deck_completion.py` — the sorted-residual decoder,
  capacity/suffix masks, next-card head, embedding cache.
- `manabot/belief/deck_completion.py` — sort keys, `completion_order`,
  `DeckCompleterMetadata`, the `deck-completer/v1` format.
- The `uniform`, `trajectory`, `mix` and `uniform-frozen` arms, their tests, and
  the 3.45 prediction paragraph.

On main: the bodies of `MixtureDeckBelief.log_probability`, `.log_posterior` and
`.sample`, replaced by `ComponentDeckBelief`.

Must survive: the scorer's three surfaces, paired bootstrap, calibration and
feasibility tables; the snapshot collection; the published `scores.json` (v1's
result stays cited as the refuted attempt); `ArchetypeMixture` and its file
format; `MixtureDeckBelief`'s name, `kind` and identity string.

## Slices

1. **Static conditional mixture on `DeckComponents`** (Stage A). Could stand as
   its own PR; it replaces v1's model outright.
2. **Trunk context and hand factor** on MTG-525's existing scalar snapshot
   collection: `encode_viewer`, `BeliefContext`, null-context dropout.
3. **In-loop training**: `known_deck_counts`, `belief_targets`, `belief_step`,
   continuation and publish (Stages B and C).
4. **Report**: `experiments/reports/deck_belief.md` rewritten around the live
   result.

Follow-ups at intent level: joint aux arm; exact overrides; revealed-only
targets; printing features on `Format`; count-valued components for Constructed;
Slice 3 search receipts recording `context`.

Shape: an additive series. Slices 1–3 are the redone PR; split after slice 1 if
the diff passes about 1,000 lines. Wave placement is open.

## Done when

`uv run python -m experiments.deck_belief score` reports, on held-out w64 closed
games, a belief trained only from collector rows at or below EM (64) fit on the
full corpus, and `uv run --extra dev pytest tests/belief/test_deck_components.py -q`
passes the step-0-equals-EM and policy-unchanged checks.

## Open

1. **Is a 256-component conditional mixture enough to reach the probe's 3.63?**
   The probe updates after every draw; this model updates only through `z` and
   the evidence. Stage A answers it. If it stalls between 3.63 and 3.733, the
   fallback is a second refresh of the tables after half the residual is drawn,
   which keeps sampling but turns the likelihood into an estimate.
2. **Cost of reading proven counts on every learner row** in release. If it is
   material, read on a sampled subset of rows.
3. **Feature staleness** in a 32-update replay window against a moving trunk.
   Logged as the loss gap between fresh and replayed rows; the window is the knob.
4. **Whether the policy's definition table is a good `sem_c`** when detached. The
   standalone encoder is the alternative; v1's frozen arm failed for lack of
   identity terms, which this design has.
5. **Is the prediction paragraph wanted in this form?** It follows the checked-in
   experiment guidance.
