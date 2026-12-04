# Slice 2 kickoff: a deck belief for closed decklists

Independent design. Written against this checkout plus the Slice 1 checkouts
(`manabot.mtg-510-add-known-decklist`, `manabot.mtg-515-add-constructed-and`).
Numbers marked *probe* come from a throwaway NumPy script over
`experiments/data/mtg409/pools-v2/corpus.json` (7,859 train / 873 held-out);
it is not committed and Slice 2 must reproduce them in its report.

## 0. Position in one page

Slice 2 delivers three things, in this order of importance.

1. **One evidence value and one protocol.** `deck_evidence(engine, history,
   format) -> DeckEvidence` is the single engine read; `DeckBelief.sample(
   evidence, count, seed, check) -> DeckBatch` is the single distribution
   boundary. Every belief, analytical or learned, sees byte-identical evidence.
2. **An exact analytical incumbent**, a multinomial archetype mixture fitted by
   EM, NumPy only. It has a closed-form posterior, an exact likelihood, and a
   measured score (3.74 nats per draw at 12 known cards, *probe*). The learned
   model has to beat a number, not a strawman.
3. **A learned conditional completer** with an *exact* likelihood (sorted
   residual decoding over program-token card encodings), trained on uniform
   reveals of the train pools.

Four choices here differ from `scratch/plan.md` §2.2–2.3. They are mine:

| Plan | This design | Why |
| --- | --- | --- |
| `sample(known, history, …)` | `sample(evidence, …)` with a separate `deck_evidence` function | A belief needs public facts `KnownDecklist` lacks (hidden foretold count). One function reads the engine; no belief does. |
| Round-based Plackett–Luce decoder | Sorted-residual decoder, one sequence per multiset | Plackett–Luce over a multiset has no tractable likelihood. Held-out NLL against exact baselines needs an exact one. |
| Uniform sampler is the only baseline | Uniform floor, unigram, archetype mixture | Uniform is 5.85 nats per draw; the mixture is 3.74. A learned model that only beats uniform has shown nothing. |
| Sideboard decoded like the main deck | Sideboard from a cheap conditional; no learned stage | No TLA card reads the sideboard (*probe*: no Learn-style effect in the 342 pool cards). Its size must be right; its contents cannot change a TLA rollout. |

Slice 2 makes **no playing-strength claim**. It ends with held-out density and
calibration numbers and a proof that K hypothesized branches produce aligned,
leak-free, replayable root scores.

## 1. Problem formulation and the traps

### 1.1 What is being estimated

The viewer has seen a sub-multiset `k` of the opponent's main deck `D` (size
`N = known.main_size`, public), some sideboard cards, and public zone counts.
Slice 2 estimates `P(D, S | evidence)` where `S` is the sideboard, and hands
each sample to `hypothesize_decklist`; the engine's physical deal is Stage 2.

Under exchangeable draws (a shuffled deck, reveal independent of identity), the
exact posterior is

```
P(D | k) ∝ P(D) · ∏_c C(D_c, k_c)
```

The `C(N, K)` denominator is constant because `N` is public. Everything in
Slice 2 is either this formula computed exactly (mixture) or amortized
(learned model trained on uniform reveals).

### 1.2 Traps

**T1. Filtering is not conditioning.** Keeping prior decks that contain `k`
drops the `∏ C(D_c, k_c)` term. After one seen Mountain, a nine-Mountain deck
is nine times likelier than a one-Mountain splash, relative to the prior. Any
sampler built as "prior, then require `known ⊆ deck`" is wrong by that factor.
Training a conditional model on reveals drawn *uniformly without replacement*
from the true deck learns the term for free; training on "random subset of
distinct names" does not.

**T2. Lookup tables have no support.** No held-out deck equals any train deck
(*probe*: 0 of 873). The fraction of held-out roots for which *any* of the
7,859 train decks contains the known cards:

| Known main cards | 4 | 8 | 12 | 16 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Roots with a containing train deck | 94% | 51% | 15% | 2% | 0% |

An empirical-deck posterior is dead by the middle of the game. So is rejection
sampling from any prior. Every Slice 2 belief is **constructive**: it starts
from `taken = known` and only ever adds cards. Late-game collapse then cannot
happen by construction; at `K = N` the main deck is a point mass and only the
sideboard is sampled.

**T3. Sighting bias is real but second-order for the deck.** Cards are not
revealed uniformly: lands are played on sight, cheap spells early, reactive
and expensive cards are held. If the reveal propensity `g(c)` depends on the
card and not on the rest of the deck, then

```
P(revealed S | D, n draws) ∝ ∏_{c∈S} g(c) · C(D_c, k_c) · E[∏_{held} (1 − g)]
```

The first product is constant in `D`. The deck posterior differs from the
hypergeometric one only through the last term: what the unrevealed drawn cards
(the hand) say about the deck. That term is exactly what a behavioural Stage 2
hand model owns. So uniform-reveal training is a defensible Slice 2 choice,
and it is policy-free: it does not bake one opponent's habits into the belief.
It is still an assumption, so Slice 2 **measures** it (§4.3): score every
belief on engine-captured `known_decklist` values from real closed games and
report the gap against uniform reveals at matched `K`.

**T4. Class sightings and foretold feasibility.** A hidden foretold card is a
sighting of a *class*, not a card: its likelihood is `C(m_F(D), f)`, where
`m_F` counts unseen foretell bearers. Rejection on `InfeasibleHypothesis` uses
only the indicator `m_F ≥ f`, and in this corpus it also collapses: one TLA
pool card has foretell (Sozin's Comet) and 0.1% of trophy decks play it
(*probe*). With one foretold card on the table, 64 prior samples are all
infeasible with probability about 0.94. The fix is exact and needs no weights:
the hidden card's identity is a latent, so sample it from the belief's own
next-card predictive restricted to the class, add it as a **virtual
sighting**, then complete. For a one-card class this pins the card, which is
the deduction a person makes.

**T5. Weights.** All three Slice 2 beliefs sample their declared distribution
by ancestral sampling, so every weight is 1. `DeckSample.weight` exists
because Slice 3 freezes a receipt schema and two things will need it: a
proposal tilted toward decision-relevant decks, and likelihood corrections
from opponent behaviour. The estimator is always self-normalized,
`Σ w·v / Σ w`, and reports `ESS = (Σw)² / Σw²`. Two rules follow.
Dropping an infeasible deck is correct conditioning (weight 0). Dropping a
feasible deck after `SamplingExhausted` is bias; it is counted and must be
zero in the proof.

**T6. Limited and Constructed are different inference problems.**

| | Limited (TLA trophies) | Constructed |
| --- | --- | --- |
| Deck | 40 cards (95%), up to 44; 15.2 ± 1.5 basics; 2 colours 58%, 3 colours 32% | 60 cards, four-copy limit |
| Multiplicity | mostly singletons; 40% of decks have a three-of | one sighting implies about four copies (`C(4,1)` vs `C(1,1)`) |
| Posterior | never concentrates on a list; generalizes by colour and archetype | concentrates on a metagame archetype within a few cards |
| Sideboard | rest of the drafted pool, 15.6 cards mean, public size | at most 15, shares the copy limit with the main deck |
| Corpus | 8,732 trophy decks | none in the repository |

Slice 2 trains and scores **Limited only**. Constructed gets format masking,
the uniform floor, and one synthetic test: three archetype lists with noise,
where the mixture's posterior is checked against brute-force enumeration.
Claiming a Constructed belief without a Constructed corpus would be invention.

**T7. Sideboard.** `hypothesize_decklist` requires exact section sizes and
`known_sideboard ⊆ deck.sideboard`. 93% of trophy sideboards hold a Lesson
(mean 2.6), but nothing in TLA fetches from the sideboard, so sideboard
identity is inert in rollouts here. The belief must be *valid* and cheap, not
good. It becomes a modelling problem only with a Learn set or best-of-three.

**T8. The metric's unit.** Multiset NLL divided by the number of unknown cards
*rises* with `K` for every model, because a smaller residual has fewer
orderings (*probe*: mixture 1.59 at `K=0`, 2.28 at `K=28`). That is an
artifact. Report **nats per draw** — multiset NLL plus `log(R!/∏ r_c!)`, over
`R` — which is the log loss of predicting the next revealed card and is
comparable across `K`. Compare models on total multiset NLL at fixed `K`.

**T9. Independence that holds here and not elsewhere.** `UniformDecks`
samples the two seats independently, so the viewer's own deck carries no
information about the opponent's. In a real draft pod it does. Slice 2 does
not condition on the viewer's deck; doing so on this corpus would learn noise.

**T10. Stage 2 is physical in Slice 2.** After hypothesis the engine deals the
hand uniformly from `deck − known`. That is consistent with the exchangeable
model of §1.1, so the two stages compose into one coherent joint. A learned
hand model on top of a hypothesized deck is a different distribution shift
and is not in this slice.

## 2. APIs, types and placement

Nothing here enters `PUBLIC_MODULES`; no module defines `__all__`. Everything
under `manabot/belief/` and `manabot/sim/search/` stays Torch-free, with new
entries in `tests/test_package_boundaries.py`. `manabot/sim/search/
local_update.py` and the files in `local_search_source_sha256()` are **not
touched**, so admitted open-search identities do not move.

| Module | Holds | Imports |
| --- | --- | --- |
| `manabot/belief/deck_belief.py` | `DeckEvidence`, `ClassSighting`, `DeckSample`, `DeckBatch`, `DeckBelief`, `DeckFormat`, `deck_evidence`, `validate_deck`, `FormatDeckBelief` | NumPy, managym |
| `manabot/belief/deck_mixture.py` | `ArchetypeMixture`, `fit_archetype_mixture`, `MixtureDeckBelief` | NumPy |
| `manabot/belief/deck_data.py` | `DeckExample`, `corpus_decks`, `reveal`, `SightingRecord`, `capture_sightings` | NumPy, `manabot.pools` |
| `manabot/belief/deck_fit.py` | `DeckArmMetrics`, `score_deck_arm`, `DeckCompletion` protocol, `LearnedDeckBelief` | NumPy; reuses `CalibrationBin`, `calibration_error` |
| `manabot/backends/torch/deck_completion.py` | `DeckCompleter(nn.Module)`, `log_prob`, `sample_decks`, parameter codec | Torch, `semantic_cards` |
| `manabot/backends/torch/deck_completion_fit.py` | `fit_deck_completer` | Torch |
| `manabot/sim/search/deck_worlds.py` | `DeckWorld`, `hypothesized_worlds`, `closed_flat_mc_scores` | managym |
| `experiments/deck_belief.py`, `experiments/reports/deck_belief.md` | composition root, training job, report | chooses the backend |

Filenames are unique across packages. The Torch module is `deck_completion`,
not `deck_belief`, for that reason.

### 2.1 Evidence

```python
# manabot/belief/deck_belief.py

class DeckFormat(Protocol):
    """The part of managym.format.Limited and Constructed a belief reads."""
    @property
    def cards(self) -> NDArray[np.bool_]: ...
    @property
    def unlimited(self) -> NDArray[np.bool_]: ...
    @property
    def basics(self) -> NDArray[np.bool_]: ...
    @property
    def max_copies(self) -> int | None: ...
    @property
    def max_sideboard(self) -> int | None: ...
    def available(
        self, decks: NDArray[np.int32], max_cards: int | None = None
    ) -> tuple[NDArray[np.int32], NDArray[np.bool_]]: ...
    def issues(self, deck: managym.Deck | dict[str, int]) -> list[managym.DeckIssue]: ...


@dataclass(frozen=True, slots=True)
class ClassSighting:
    """A hidden opponent card known only to belong to a set of cards."""
    kind: Literal["foretold"]
    cards: tuple[str, ...]          # names, sorted
    count: int


@dataclass(frozen=True, slots=True)
class DeckEvidence:
    """What one viewer has proven about the opponent's deck at one revision.

    `known_json` is the canonical `KnownDecklist.to_dict()`; materialization
    rebuilds the native value from it, so a stale batch fails in the engine.
    """
    viewer: int
    history_identity: str
    format_identity: str
    known_json: str
    main_size: int
    sideboard_size: int
    known_main: tuple[tuple[str, int], ...]
    known_sideboard: tuple[tuple[str, int], ...]
    class_sightings: tuple[ClassSighting, ...]
    off_format: tuple[str, ...]     # known names outside format.cards

    @property
    def digest(self) -> str: ...


def deck_evidence(
    engine: managym.Env, history: ViewerHistory, format: DeckFormat
) -> DeckEvidence:
    """The one engine read. Raises ValueError when `history` does not match the
    viewer's current observation, when the decklist is already complete, or
    when the known cards exceed what the format can build."""
```

- The staleness check is the one `PhysicalHandSampler.prepare` already does
  (revision, viewer state hash, schema version).
- `known.complete` is refused: an open game has no deck to infer, and a belief
  silently returning the disclosed list would hide a wiring mistake.
- `off_format` is **evidence, not an error**. Fixed test setups and future
  matchups can show cards outside the belief's format. The belief keeps them
  (they are known) and completes the rest inside the format. A known count
  above the format's copy limit is the same case; `deck_evidence` records it
  and the mask for that card closes.
- The card axis is `card_def_id`, as in `managym.format`. A name↔row helper
  lives beside `deck_evidence`. Persisted artifacts never store an id (§3).
- Foretold count comes from the viewer's observation; the bearer set from
  card definitions (Foretell keyword). This re-derives one rules fact in
  Python. The right owner is the engine (`Env.hidden_slot_classes(viewer)`);
  that is a follow-up Task, not a Slice 2 blocker, because TLA has one bearer.

### 2.2 Samples and the protocol

```python
@dataclass(frozen=True, slots=True)
class DeckSample:
    deck: managym.Deck
    log_probability: float   # under the declared distribution; finite, <= 0
    weight: float = 1.0      # estimator weight; self-normalized by the caller


@dataclass(frozen=True, slots=True)
class DeckBatch:
    distribution_identity: str
    evidence: DeckEvidence
    seed: int
    samples: tuple[DeckSample, ...]


class DeckBelief(Protocol):
    """An interchangeable deck distribution. Implementations hold a format and
    fitted parameters; they never read an engine."""
    @property
    def kind(self) -> Literal["format_prior", "fitted", "learned"]: ...
    @property
    def identity(self) -> str: ...
    @property
    def format(self) -> DeckFormat: ...
    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None],
    ) -> DeckBatch: ...


def validate_deck(sample: DeckSample, evidence: DeckEvidence) -> None:
    """Sizes, known ⊆ deck per section, finite log probability and positive
    finite weight. Runs on every sample before any native branch opens."""
```

- `log_probability` is a recorded number per sample, as `HandSample` already
  carries. It is not a `log_prob(deck)` method on the protocol; differentiable
  batched likelihood stays on the backend module. Recording it costs nothing
  for an ancestral sampler and is what lets Slice 3 audit or reweight.
- `identity` binds format identity, parameters and, for fitted beliefs, the
  corpus digest and split rule. `(identity, evidence.digest, seed, count)`
  determines the batch byte for byte; that is a test.
- `history` is not a `sample` argument. Slice 2 uses it for binding only, and
  `DeckEvidence.history_identity` carries that. When Slice 3 adds behavioural
  features they become fields of `DeckEvidence`, read by the same function.

### 2.3 Materialization and the plumbing proof

```python
# manabot/sim/search/deck_worlds.py

@dataclass(frozen=True, slots=True)
class DeckWorld:
    sample: DeckSample
    engine: managym.Env
    deal_seed: int


@dataclass(frozen=True, slots=True)
class DeckWorlds:
    worlds: tuple[DeckWorld, ...]
    infeasible: int     # decks the engine proved impossible: weight 0, correct
    exhausted: int      # feasible decks dropped after retries: bias, counted


def hypothesized_worlds(
    engine: managym.Env,
    batch: DeckBatch,
    *,
    seed: int,
    attempts: int = 4,
    check: Callable[[], None],
) -> DeckWorlds:
    """Raises EmptyDeckSupport when no sample materializes."""


def closed_flat_mc_scores(
    engine: managym.Env,
    belief: DeckBelief,
    history: ViewerHistory,
    *,
    decks: int,
    rollouts: int,
    seed: int,
    max_steps: int = DEFAULT_MAX_PLAYOUT_STEPS,
) -> ClosedScores:   # scores [actions], ess, infeasible, exhausted, seconds
```

- Each branch calls `branch.flat_mc_scores(1, rollouts, deal_seed, max_steps)`:
  one hand per deck. Independent (deck, hand) pairs are the lowest-variance use
  of a fixed world budget; several hands per deck only pays if hypothesizing
  is expensive, and the proof measures that cost.
- `InfeasibleHypothesis` drops the deck. `SamplingExhausted` retries with a
  derived deal seed, then drops and counts.
- Score vectors align because the engine guarantees the branch's decision
  frame equals the root's; the function asserts the lengths.
- No receipt, no `LocalUpdateTeacher` mode, no registration change.

### 2.4 Backend seam

`manabot/belief/protocol.py` gains one optional capability beside
`BeliefSampling`:

```python
class DeckCompletion(Protocol):
    """A fitted completer as arrays in, arrays out."""
    def sample_residuals(
        self, known: NDArray[np.int32], sizes: NDArray[np.int32],
        masks: ..., *, seed: int,
    ) -> tuple[NDArray[np.int32], NDArray[np.float64]]: ...
    def next_card(self, known: NDArray[np.int32]) -> NDArray[np.float64]: ...
```

`LearnedDeckBelief` in `deck_fit.py` wraps a `DeckCompletion` and owns
evidence encoding, virtual sightings, the sideboard and `validate_deck`.
Only `experiments/deck_belief.py` resolves Torch. The artifact follows
`manabot/belief/checkpoint.py`: NumPy parameters through a codec, with schema,
format identity, corpus digest and token-vocabulary identity in the header.

## 3. Models

### 3.1 The ladder

| Belief | What it knows | Likelihood | Role |
| --- | --- | --- | --- |
| `FormatDeckBelief` | format legality | exact | plumbing floor; zero-prior ablation |
| mixture, `Z = 1` | card frequencies | exact | "does archetype matter" control |
| `MixtureDeckBelief`, `Z = 64` | archetypes, colours | exact | **incumbent** |
| `LearnedDeckBelief` | co-occurrence, curve, land count, unseen cards | exact | candidate |

*Probe* results, held-out, uniform reveals, nats per draw:

| Belief | K=0 | K=4 | K=8 | K=12 | K=16 | K=20 | K=28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Format uniform (347 cards) | 5.85 | 5.85 | 5.85 | 5.85 | 5.85 | 5.85 | 5.85 |
| Mixture, Z = 1 | 4.55 | 4.56 | 4.55 | 4.56 | 4.56 | 4.56 | 4.55 |
| Mixture, Z = 64 | 3.80 | 3.76 | 3.74 | 3.74 | 3.74 | 3.74 | 3.73 |

Z = 128 gains 0.003 over 64; the mixture is saturated. Its curve is nearly
flat in `K`: it identifies the archetype within four cards and then learns
nothing more. That flatness is the headroom. A rough floor: 15 of 40 draws are
basics worth under a nat once colours are known, and 25 are spells among
roughly 130 on-colour cards, giving about 3.0 nats per draw.

### 3.2 `FormatDeckBelief`

Fill the residual one card at a time, uniformly among cards with
`format.available(taken) > 0`; fill the sideboard the same way without basics.
This is uniform over *sequences*, not over decks, and the identity string says
so (`format-sequential-uniform/v1`). Its only jobs are the plumbing proof and
the floor row.

### 3.3 `MixtureDeckBelief` — the incumbent

A deck is `N` i.i.d. draws from `θ_z`, with `z ~ π`. Fit by EM with a
Dirichlet prior (`α = 0.05`), 80 iterations, on train main decks. Then, in
closed form:

```
π(z | k) ∝ π_z · ∏_c θ_{z,c}^{k_c}          # exact; the C(D_c,k_c) term cancels
residual | z ~ Multinomial(R, θ_z)           # independent of k given z
next card:  p(c | k) = Σ_z π(z | k) θ_{z,c}  # drives virtual sightings
```

- Sampling: draw `z`, then draw the residual sequentially with `θ_z`
  renormalized over `format.available`, so copy limits hold and
  `log_probability` stays exact for what was sampled.
- Sideboard: a second table `φ_z` fitted on pool-minus-build, sampled the same
  way with the same `z`. This is the sideboard model for every belief in
  Slice 2, including the learned one (T7).
- The artifact stores `θ`, `φ`, `π` with a **card-key axis**, reindexed to
  current definition ids on load. Rows for cards the corpus never showed get
  the smoothing mass. No `CardDefId` is learned.
- Known weaknesses, measured in the *probe* and expected in the report:
  basics total has standard deviation 3.1 against the real 1.5 (i.i.d. draws
  cannot hold a land count), and 51% of samples carry a three-of against 40%.
  Colour-count shares are close (2 colours 64% vs 58%).

### 3.4 `DeckCompleter` — the learned candidate

**Card representation.** `SemanticCardEncoder` over the format's cards gives a
definition table `E [C+1, H]` from program tokens. No per-card embedding table
exists, so the model binds by token vocabulary like the policy does, and a
card absent from training mains (the held-out split has one, Warstorm Surge)
still gets a representation from its text. Two arms: encoder trained from
scratch, and encoder initialized from the trophy `w64` policy checkpoint and
frozen. `H = 64`.

**Context.** A set encoder over `(E_c, count)` for known cards and for cards
picked so far, pooled separately (two-layer attention pooling), plus scalars:
`N`, `K`, slots left, basics already known. Slice 2 conditions on nothing
else: no history, no turn, no opponent hand size.

**Exact factorization of the main-deck residual** `r = D − k`, `|r| = R`:

1. **Basic total.** `b ~ Cat(0..R)` from the context. Land count is the
   sharpest statistic in the corpus and the one sequential pickers get wrong.
2. **Non-basics, sorted.** The `R − b` non-basic cards are emitted in a fixed
   canonical order (colour identity, then mana value, then key), each step a
   softmax over cards at or after the previous pick with a copy available.
   Repeats are allowed, so a multiset has exactly one sequence and
   `log p` is the plain sum of step log-probabilities. Colour-major order
   makes the first steps a colour commitment and the rest a fill within it.
3. **Basics split.** `b` is divided among the format's basic types in fixed
   order by a chain of categoricals, conditioned on the spells chosen.

About `R − b + |basics|` forward steps per deck, batched over samples; 64
decks at `K = 8` is under 30 small forwards.

**Masking.** At sampling time the host calls `format.available(taken,
max_cards=N)` each step; it is the authority. Training builds the same mask
on-device from `format.cards`, `format.unlimited` and `format.max_copies`,
and a test checks the two agree on random decks for `Limited` and
`Constructed`. Every sampled deck must give `format.issues(deck) == []`
unless `evidence.off_format` is non-empty.

**Next-card head.** `p(next revealed card | k)`, trained on one uniformly
drawn residual card per example. It supplies virtual sightings (T4) and is the
cheapest calibration target.

**Training.**

- Data: `corpus_decks(PoolCorpus, "train")`; main = `human_build`, sideboard =
  pool minus build, exactly as `experiments/tla_trophies.deck`. A validation
  tenth is carved from train by a salted hash. The 873 held-out pools are
  never used for selection.
- Reveal: `reveal(deck, rng)` draws `K` uniform on `0..N`, then `K` cards
  uniformly without replacement. Fresh reveals every epoch; 7,859 decks is
  small and this is the only augmentation that is also the right likelihood.
- Loss: the exact negative log-likelihood of the three stages plus the
  next-card cross-entropy. Dropout and weight decay; early stopping on
  validation nats per draw.
- Cost: minutes on CPU. It runs as an Etude training job under `--max-usd 3`
  with a local CPU smoke.

**Why not the alternatives.** A per-card count decoder in vocabulary order
(the shape of `AutoregressiveBeliefSampler`) is exact but spends 347 steps on
a vector that is 93% zeros. Any-order or round-based decoders are pleasant to
train but give only a bound on the multiset likelihood, which would make the
headline comparison against exact baselines unfair in an unknown direction.
A deck prior with importance sampling to the posterior degenerates exactly
where T2 says it will.

## 4. Evaluation and demo

The report is a finding, so `experiments/reports/deck_belief.md` opens with
this paragraph, committed before scoring:

> **Question.** Does a learned conditional completer predict held-out trophy
> decks better than an archetype mixture, given the cards a viewer has seen?
> **Prediction.** At 12 known cards the learned model scores at most 3.45 nats
> per draw against the mixture's 3.74, and its land-count 80% interval covers
> between 75% and 85% of held-out decks. **Refuted if** it is above 3.60, or
> worse than the mixture at `K = 0`. **Cost cap.** USD 5.

### 4.1 Held-out density

873 held-out pools × `K ∈ {0, 4, 8, 12, 16, 20, 28}` × 8 fixed reveal seeds,
identical evidence for every arm. Report nats per draw (one chart, one line
per belief) and total multiset NLL in a table. Paired bootstrap over pools for
learned minus mixture.

### 4.2 Calibration and sample quality

From 256 samples per root at `K ∈ {0, 8, 16}`:

- **Inclusion reliability.** Predicted `P(card in residual)` against truth,
  pooled over (root, card), through the existing `CalibrationBin` and
  `calibration_error`. Brier score alongside.
- **Statistic coverage.** For basics total, colour pair, mean mana value and
  creature count: rank histogram of the truth among samples, and 80% interval
  coverage. Land count is the one the prediction names.
- **Unconditional realism at `K = 0`.** Sampled against held-out decks:
  colours used (real 3% / 58% / 32% / 7% / 1% for one to five), basics total
  (15.2 ± 1.5), share with a three-of (40%).
- **Named-card Brier.** For the 20 highest-played removal spells and bombs,
  `P(card in unseen deck)`. This is the question search actually asks.

### 4.3 Sighting-bias gap (evaluation only)

Play closed games between held-out deck pairs with the native heuristic on
both seats; at each viewer decision record `SightingRecord(pool id, turn,
known, true deck)`. Score every belief on these records and on uniform reveals
at matched `K`. The difference in nats per draw is the cost of T3's
assumption. The same records give the real-game **feasibility rate**: sample
16 decks per record, hypothesize each, count `InfeasibleHypothesis` and
`SamplingExhausted`. Budget: 436 pairs, one game each, CPU only, under USD 3,
run as an Etude evaluation and not on the laptop.

Decision rule for Slice 3: a gap under 0.05 nats per draw keeps uniform-reveal
training; a larger one makes trajectory training (train-split records) the
first Slice 3 item.

### 4.4 Plumbing proof

`tests/sim/test_closed_deck_search.py`, with the cp313 extension from
MTG-510 and MTG-515:

1. **Runs.** A closed TLA game played to a mid-game acting-viewer root;
   `closed_flat_mc_scores` with each of the three beliefs returns one finite
   score per offered action.
2. **Replays.** Same seed, same `DeckBatch` (digest) and same scores.
3. **Does not leak.** Rebuild the same root with a different true opponent
   deck that agrees on everything the viewer has seen. Evidence digest, batch
   and scores are identical. This is the Python-level twin of the Rust
   metamorphic test, and it also covers the belief and the evidence function.
4. **Composes with Stage 2.** On each branch, `hidden_hand_constraints_json`
   reports a pool equal to `deck.main − known` on the names the viewer has not
   placed, and the branch observation still shows a closed opponent decklist.
5. **Foretold.** With the `{Mountain: 30, Sozin's Comet: 10}` fixture and one
   hidden foretold card, the mixture with virtual sightings materializes every
   sample; with virtual sightings off it raises `EmptyDeckSupport`. That pair
   is T4 as a test.
6. **Late game.** Evidence with `K = N` returns the known main deck in every
   sample; evidence with a card outside the format completes and reports it.
7. **Constructed.** A 60-card fixture under `Constructed.of_sets`: every
   sample passes `issues`, and no card exceeds four copies across main and
   sideboard.

### 4.5 Demo

`uv run python -m experiments.deck_belief demo --seed 7` plays a closed
held-out pair to turn five and prints, for the viewer to act: the known cards;
three sampled decks per belief as colour, land count and curve; the per-action
flat-MC scores under each belief; and the open-decklist scores as the ceiling,
with mean absolute score difference and argmax agreement against it. It is a
readout of whether deck-belief quality moves decisions at all, over a handful
of roots. It is not a strength measurement.

## 5. Trade-offs, risks and the Slice 3 line

### 5.1 Trade-offs taken

- **Exact likelihood over modelling freedom.** The sorted decoder is harder to
  learn than a free-order one. I accept that to keep the comparison honest.
  Fallback if it trains badly: an any-order decoder scored by an
  importance-sampled bound, stated as a bound.
- **Uniform reveals over trajectories.** Policy-free and nearly free to
  generate, at the price of T3. Measured, with a decision rule.
- **A sideboard that is only valid.** Right for TLA; wrong the day a Learn set
  or sideboarding arrives. The seam is one function.
- **Foretell knowledge in Python.** One re-derived rules fact, flagged for an
  engine accessor.
- **Limited only.** Constructed has masks and tests, no model claims.

### 5.2 Risks

| Risk | Signal | Response |
| --- | --- | --- |
| Learned model does not beat the mixture | prediction refuted | Ship the mixture as the Slice 3 belief; it is exact and Torch-free. The slice still succeeds. |
| 7,859 decks overfit a neural decoder | validation gap | Frozen policy encoder arm; smaller `H`; the mixture as a prior feature |
| Sorted order learns colour commitment poorly | bad colour-pair coverage at `K = 0` | Add an explicit colour-set stage before step 2; still exact |
| Card-axis mapping between names, keys and `card_def_id` is wrong for transforming or shared-name cards | `issues` or engine rejection in tests | Verify the helper against `managym.set_cards` first; it is the first thing built |
| `format.available` semantics for sideboard copy limits are not what §3 assumes | Constructed test 7 fails | Pass main plus sideboard as `decks`; `issues(Deck)` is the final authority |
| `hypothesize_decklist` is slow per branch | proof timing | Several hands per deck through `flat_mc_scores(W, …)` |
| Engine infeasibility beyond foretell (retained selections) | feasibility rate in §4.3 well under 100% | Read the rejected cases; each class becomes a `ClassSighting` kind |
| MTG-510 and MTG-515 are separate checkouts | cannot import both | Slice 2 builds on both through `lf sync`; nothing here starts before they land or are synced |

### 5.3 Slice 2 versus Slice 3

| Slice 2 | Slice 3 |
| --- | --- |
| `DeckEvidence`, `DeckBelief`, three beliefs | Behavioural evidence fields: turn, draws, land drops missed, public history |
| Uniform-reveal training; sighting gap measured | Trajectory training if the gap says so; likelihood weights from opponent actions |
| Unit weights; `weight` and `log_probability` recorded | Tilted proposals; weights and ESS in a new receipt schema |
| `closed_flat_mc_scores`, no receipt | Closed mode in `LocalUpdateTeacher`, receipt version, `verify_replay` |
| Physical Stage 2 hand | Learned hand belief over hypothesized decks |
| Held-out density, calibration, plumbing | Closed-match admission in `registration.py`; tournament against the floor and the open ceiling |
| Limited model; Constructed masks only | Constructed belief, given a corpus |
| Foretell bearers derived in Python | `Env.hidden_slot_classes`; opponent `sideboard_size` on the closed observation |

### 5.4 Build order

1. `deck_belief.py` with `deck_evidence`, `FormatDeckBelief`, `deck_worlds.py`
   and plumbing tests 1–4, 6, 7. This is the smallest thing that proves the
   Slice 1 primitives carry a search.
2. `deck_mixture.py`, `deck_data.py`, `deck_fit.py`, virtual sightings and
   plumbing test 5; the report's baseline rows.
3. `deck_completion.py`, its fit, the experiment file and the committed
   opening paragraph; then score.
4. Sighting capture and the gap readout; the demo.

Steps 1 and 2 are worth landing even if step 3 is refuted.
