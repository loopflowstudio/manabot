# Slice 2 Kickoff Design — Closed-Decklist Deck Belief Modeling (Gemini)

## 1. Problem Formulation & Statistical Traps

Under closed decklists, the two-stage search factorization is:
$$P(\text{deck}, \text{hidden\_zones} \mid \text{obs}, \text{history}) = P(\text{deck} \mid \text{known}, \text{format}, \text{history}) \times P(\text{hidden\_zones} \mid \text{deck}, \text{obs}, \text{history})$$

Slice 2 owns the first factor: generating complete, format-legal `managym.Deck(main, sideboard)` samples consistent with `KnownDecklist` and format rules (`managym.format.Limited` / `Constructed`), plus proving the closed-search plumbing end-to-end before Slice 3 wires full MMD receipt schemas.

### Key traps to design around from day one
1. **Joint deck samples, NOT independent marginals.**
   A marginal expected copy vector $\hat{d} \in \mathbb{R}_{\ge 0}^C$ (what Ryan's `BeliefState.deck_copies` produces) loses deck-level correlations: if the opponent has played one `Forest` and one `Island`, the posterior over archetypes might be 50% UG ramp + 50% UG tempo (or 40% UG + 30% Bant + 30% Sultai). Sampling each unseen card slot independently from the *average* marginal creates incoherent 4-color soup decks with bad mana curves. A deck belief must sample **coherent full decks** (correlated card sets + matching mana base + matching sideboard Lessons).
2. **Sighting bias (MNAR — missing not at random).**
   Seeing a subset `known_main` of size $R$ by turn $t$ is **not** a uniform random draw of $R$ cards from the deck:
   - Basic lands and 1–3 CMC spells are seen disproportionately early (played on turns 1–3, kept in opening hands).
   - Expensive finishers / situational counterspells / combat tricks stay hidden in hand longer.
   - A hypergeometric likelihood $P(r \mid d) \propto \prod_c \binom{d_c}{r_c} / \binom{N}{R}$ assumes uniform sighting (MCAR). It is still a huge improvement over uniform completion because color/archetype signal dominates, **and** is a clean Stage-2A baseline, but a learned model trained on real game trajectories (or turn-weighted sighting) can later correct for early-land / cheap-spell bias.
3. **Zero-support collapse in Limited.**
   In 40-card Draft/Sealed (`tla_trophies` has 7,859 training pools), almost every real draft deck is unique. Once the opponent reveals 6–8 distinct cards, **zero** training decks contain all 8 cards simultaneously. Any pure corpus-filtering method collapses to empty support unless it has either (a) ESS-shrunk smooth fallback to lower-order/archetype marginals, or (b) a parametric generative deck-completion model over format-legal cards.
4. **Sideboards in TLA Limited (Learn / Lessons).**
   `hypothesize_decklist` requires `sum(deck.sideboard) == known.sideboard_size`. In `tla_trophies`, `Pool.cards - Pool.human_build` is the player's actual unused draft pool (typically ~18–22 cards, containing Lessons fetchable by Learn). Padding with `Plains` disables opponent Learn in rollouts; conditioning sideboard Lesson counts on the hypothesized main deck's colors makes Learn realistic in search.
5. **Foretell feasibility (`InfeasibleHypothesis`).**
   `KnownDecklist` does not carry `foretold_count`, so if the opponent has $F > 0$ foretold cards in exile (`Sozin's Comet` in TLA), a deck sample with fewer than $F$ free foretell-bearing cards triggers `InfeasibleHypothesis`. Rather than coupling `DeckBelief` to every engine hidden-slot rule, keep `DeckBelief` deck-focused and allow the caller to pass optional `required_minimums` or reject-and-resample `(deck, deal)` pairs jointly within a bounded attempt budget.
6. **Weights vs unweighted Monte Carlo samples.**
   Carry `weight: float = 1.0` on `DeckSample` (normalized or unnormalized positive weights for $\sum w_i Q_i / \sum w_i$). Unweighted direct samplers (`Uniform`, `GenerativeDeckBelief`) emit `weight = 1.0`; importance-weighted or exact finite-support Constructed metagame priors can emit exact posterior weights without duplicating decks.

---

## 2. Python APIs, Types, and Module Placement

Respect `manabot`'s strict boundaries:
- `manabot/belief/` stays **Torch-free** (`tests/test_package_boundaries.py`).
- Neural deck belief modules live in `manabot/backends/torch/deck_belief.py` (selected only at composition roots).
- Keep `PUBLIC_MODULES` unchanged until the surface settles (`scripts/public_api.py check` stays patch-clean).

### `manabot/belief/deck_belief.py` (Torch-free core + uniform floor)
```python
DeckFormat = managym.format.Limited | managym.format.Constructed

@dataclass(frozen=True, slots=True)
class DeckSample:
    deck: managym.Deck
    weight: float = 1.0

@dataclass(frozen=True, slots=True)
class DeckBatch:
    distribution_identity: str
    distribution_digest: str
    history_identity: str | None
    seed: int
    samples: tuple[DeckSample, ...]

class DeckBelief(Protocol):
    @property
    def identity(self) -> str: ...

    def sample(
        self,
        known: managym.KnownDecklist,
        *,
        history: ViewerHistory | None = None,
        count: int,
        seed: int,
        check: Callable[[], None] = _noop,
    ) -> DeckBatch: ...
```
Also provides:
- `validate_deck_batch(known, fmt, batch) -> None` — enforces exact `main_size`, `sideboard_size`, `known_main ⊆ main`, `known_sideboard ⊆ sideboard`, positive finite weights, and `fmt.issues(deck) == []` (when `fmt` is provided).
- `UniformDeckBelief(fmt: DeckFormat, *, sideboard_filler: str = "Plains")` — draws remaining main slots uniformly from `fmt.available(...)` in NumPy and fills remaining sideboard slots legally.

### `manabot/belief/deck_pool.py` (Torch-free analytical baseline)
- `DeckPoolPrior` (frozen dataclass over NumPy arrays: `card_names`, `main_matrix: uint8[M, C]`, `sideboard_matrix: uint8[M, C]`, `mean_main`, `cond_main: float32[C, C]`, `sideboard_lesson_rates`, `corpus_digest`).
- `fit_deck_pool_prior(pools: PoolCorpus, *, split: PoolSplit = "train", fmt: DeckFormat) -> DeckPoolPrior` (also accepts a sequence of `managym.Deck` for Constructed!).
- `BayesianDeckPoolBelief(prior, fmt, *, temperature=1.0, min_ess=25.0)`:
  - Sparse hypergeometric log-likelihood over nonzero columns of `known_main` (plus `known_sideboard` if non-empty):
    $$\log w_i = \frac{1}{T}\left(\sum_{c: r_c > 0} \log \binom{n_{i,c}}{r_c} - \log \binom{N_i}{R}\right)$$
  - Effective sample size $\text{ESS} = 1 / \sum p_i^2$, shrinkage $\gamma = \frac{\text{ESS}}{\text{ESS} + \text{min\_ess}} \cdot \mathbb{1}[\text{has\_cover}]$.
  - **Sampling coherent decks (key difference from marginal-only priors):**
    - With probability $\gamma$: sample an entire covering training deck $i \sim p_i$ (preserving exact archetype, curve, mana base, and real sideboard Lessons, adjusting only if `main_size`/`sideboard_size` differs).
    - With probability $1 - \gamma$ (novel draft / late game): draw remaining unseen main slots sequentially from the shrunk pairwise-conditional marginal $(1 - \epsilon) \mu_{\text{cond}}(r) + \epsilon \mu_{\text{prior}}$, dynamically masked by `fmt.available(...)` (and respecting basic-land ratio bounds so fallback decks stay playable), plus color-matched Lesson draws for sideboard slots.

### `manabot/backends/torch/deck_belief.py` (Learned generative model — zero deck table at inference)
- **Card representation:** reuses `SemanticCardEncoder` program-token embeddings (`manabot/backends/torch/semantic_cards.py`) — zero fixed `CardDefId` embedding weights, generalizes across sets/cards.
- **Root encoder:** permutation-invariant set encoder over `(format_cards, known_main_counts, known_sideboard_counts, main_size, sideboard_size)` → context vector $z \in \mathbb{R}^D$ plus per-card contextual embeddings $h_c \in \mathbb{R}^D$.
- **3-stage masked deck-completion decoder** (hard-masked by `fmt.available` on the card axis):
  1. **Remaining basic-land count head:** categorical over `0 .. remaining_main` (so the model nails 16–18 land Limited curves or 20–26 land Constructed bases immediately instead of drifting slot by slot).
  2. **Non-basic spell completion:** sequential or small-round Plackett-Luce / masked categorical draws over remaining non-basic cards (updating taken counts and re-checking `fmt.available` copy limits between steps so 4-of limits and color synergies hold jointly across draws).
  3. **Basic-land color split:** multinomial / autoregressive split of the chosen `L_rem` basics across `{W, U, B, R, G}` conditioned on the **already-completed** non-basic spells!
  4. **Sideboard head (when `sideboard_size > 0`):** conditioned on completed main deck + `known_sideboard`, samples remaining sideboard cards (or Lesson counts + filler).
- **Training objective & data (`manabot/belief/deck_train.py`):**
  - Train strictly on `PoolCorpus` `train` split (7,859 TLA trophy decks).
  - Step 1 (deck-only): for each deck $D$, sample $R \sim \text{Uniform}(0, N)$, draw `known_main` hypergeometrically from $D$, optimize exact masked NLL across stages 1–4.
  - Step 2 (optional trajectory fine-tune): extract real `(known_decklist, true_deck)` pairs from frozen-policy self-play games so the model also learns play-order / early-land sighting bias.

---

## 3. Evaluation & Plumbing Demo Plan

### Offline belief quality (on `tla_trophies`'s 873 held-out pools, zero leakage)
Compare `UniformDeckBelief`, `BayesianDeckPoolBelief`, and `GenerativeDeckBelief` on held-out decks across reveal budgets $R \in \{0, 2, 5, 10, 15, 20\}$:
1. **Per-unseen-card NLL / bits per card** (exact on `GenerativeDeckBelief`; Monte Carlo / analytical marginal NLL on `BayesianDeckPoolBelief` and `UniformDeckBelief`).
2. **Color-identity accuracy & basic-land count MAE** (does the model infer the opponent's 2-color pair after 2–4 revealed cards?).
3. **Top-K recall for key interaction/removal & sideboard Lessons**.

### End-to-end closed-search plumbing proof (lightweight, before Slice 3's full MMD receipt schema)
- Add a small helper `closed_flat_mc_scores(env, viewer, deck_belief, worlds, rollouts, seed)` (or optional `deck_belief` parameter on `FlatMCPlayer`) that:
  1. Reads `known = env.known_decklist(viewer)`.
  2. Draws `batch = deck_belief.sample(known, count=worlds, seed=seed)`.
  3. Materializes each `sample.deck` via `env.hypothesize_decklist(known, sample.deck, world_seed)` (jointly retrying on `InfeasibleHypothesis` / `SamplingExhausted`).
  4. Runs `branch.flat_mc_scores(worlds=1, rollouts=rollouts, seed=...)` and combines scores weighted by `sample.weight`.
- Benchmark on `tla_trophies` held-out matchups:
  - Closed policy (no search) vs. `UniformDeckBelief` vs. `BayesianDeckPoolBelief` vs. `GenerativeDeckBelief` vs. Open-decklist oracle.

---

## 4. Slice 2 vs Slice 3 Boundary & Key Trade-Offs

- **In Slice 2:**
  - `DeckBelief` / `DeckSample` / `DeckBatch` + validation (`manabot/belief/deck_belief.py`).
  - `UniformDeckBelief` + `BayesianDeckPoolBelief` (`manabot/belief/deck_pool.py`).
  - `GenerativeDeckBelief` + training/eval CLI on `PoolCorpus` (`manabot/backends/torch/deck_belief.py`).
  - Lightweight closed `FlatMC` plumbing proof & throughput check.
- **Explicitly deferred to Slice 3:**
  - `LocalUpdateTeacher` closed deck-belief mode + new replayable receipt schema version (`local_update_receipt.py`).
  - Capability-based closed-match admission in `manabot/sim/registration.py` and Academy.
  - Stage-2 upgrade from `P(hand | deck, obs)` to `P(hand, face_down | deck, obs)` for Foretell / Manifest Dread.
  - Multi-turn behavioral history conditioning inside `GenerativeDeckBelief` (protocol already accepts `history: ViewerHistory | None`, so adding it later is non-breaking).

## 5. Follow-up Note: Counterfactual Editing APIs under Closed Decklists

Once closed-decklist search is further along, extend the counterfactual state-editing APIs (`GameStateEdit`, `create_token`, `move_to_battlefield`, hand/zone overrides) so callers can introduce cards **outside the opponent's true deck** — either standalone (for "what if the opponent had card X?" counterfactuals in Academy / Jace Studio) or conditioned on an active deck hypothesis.
