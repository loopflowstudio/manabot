# Slice 2 kickoff · A deck distribution for closed-decklist search

Give search a distribution over the opponent’s **original main deck and sideboard**. At a live decision it should be possible to draw eight plausible completions with replacement, play each through the same legal root actions, and explain precisely what probability was scored on a held-out human deck. Ship a generative TLA Limited model, a competitive analytical baseline, and a small native flat-MC demonstration. Constructed gets legality and support tests in this slice. Its metagame needs its own training population.

**Decoder decision.** Predict the two residual counts for each legal card in a fixed order. A complete deck then has exactly one path and an exact, normalized log probability. This is worth a few hundred small decoding steps. Drawing a sequence of card picks is attractive for simulation, but the likelihood of one shuffled teacher sequence is a different quantity from the likelihood of its unordered multiset. Land-total prediction can be added later if the held-out land distributions warrant it.

## What the source establishes

| Read or probe | Consequence |
|---|---|
| MTG-510 at `8d67efa69`, `managym/__init__.pyi` and `src/known_decklist.rs` | Use `known = env.known_decklist(viewer)` and `env.hypothesize_decklist(known, deck, seed)`. The native object carries the source observation in `to_dict()["source_observation"]`. Python has no property of that name. An already-hypothesized branch refuses another hypothesis. |
| MTG-515 at `71cca6d30`, `managym/format.pyi` and `src/format/mod.rs` | `available(decks, max_cards=...)` takes a partial count row on the full native card axis and returns remaining addable copies and a stop flag. `legal(decks)` checks mains. `issues(Deck)` checks both sections, including shared copy limits and sideboard size. |
| Frozen `pools-v2/corpus.json`, SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb` | Read-only audit of a manifest-matching copy found 7,859 training and 873 held-out pools. Training main sizes span 40–60 and sideboards 0–20. Hard-coding 40 or 15 loses labels. |
| Format audit with the MTG-515 extension | `Limited.of_sets(["tla"])` admits 286 names and misses 61 names in training. Use eligible `managym.set_cards(["tla"])` registry names plus the 61 `card_name` entries from `managym/cards/tests/fixtures/tle-bonus-sheet.jsonl` in `Limited(cards=...)`. This yields 347 eligible names and zero full-deck issues on **all 8,732** labels. The TLE reprints have original-set definition keys. The booster inventory is independently pinned in the repository. Never construct the format by scanning evaluation labels. |
| Native MTG-510 probe, closed root at seed 7, after keeping opening hands | Two hypotheses (40 Island or 40 Swamp, two Plains in the sideboard) each preserved the chooser’s frame and closed observation. Each produced two scores for two actions at one world × one rollout. Both playouts per branch hit the eight-step cap. The root digest held. This exercises the engine seam only. |

The design checkout is `bc4d2ac17`. The probes used the respective Slice 1 extensions separately. Implementation and the end-to-end demo need one build containing both APIs.

## Distribution and evidence

Let `M,S` be section sizes and `m,s` the viewer’s proven section minima. A sample is a pair of nonnegative integer vectors summing to `M,S`, dominating `m,s` respectively. Let `E` be the viewer’s root evidence and `F` the declared format. Fit a conditional distribution `q(D | F,E)`. Draw a proposed `D`, ask the engine for a branch, then draw hidden placements on that branch. The resulting search measure has a deck component and a conditional deal component. Its quality depends on both.

- **Limited.** The opponent’s drafted pool is latent. A TLA player can have more than four copies of a card. Give the sampler set-level Limited, with basic lands and bonus sheet, and the two section sizes. Passing the actual drafted pool as `pools=` would nearly supply the target. Unscoped `Limited()` requires such an argument and is the wrong runtime format. Booster collation, colors, splash patterns, and the frequency of sideboard-only cards are population evidence. Set legality alone does not supply those odds.
- **Constructed.** Decks come from a different construction process. Copy limits usually span both sections, including when the limit is one. Apply the instance’s actual `cards`, `unlimited`, minimum main, and optional maximum sideboard. `basics` and `unlimited` have different meanings. For example, Constructed may allow extra copies of a named nonbasic. TLA trophy fits establish no Constructed accuracy. Admit a Constructed model only against a separately identified Constructed population.
- **Learn and sightings.** The target sideboard is the initial roster, including the Lesson already fetched into hand or cast. The ledger records observed sideboard copies separately and supplies a conservative main minimum even when the same name occurs in both sections. A card played, bounced, and played again can give two behavioral events but only one proven copy. Preserve native minima as hard constraints. Preserve ordered public events as statistical features.
- **Selection bias.** Under uniform sampling of physical copies without replacement from a known main, seeing unordered counts `v` in a sample of size `k` has likelihood `∏ choose(D_i,v_i) / choose(M,k)`. This describes a synthetic reveal experiment. Playing a land early, holding a trick, tutoring, declining Learn and choosing a Lesson have policy- and opportunity-dependent likelihoods. The ledger is a lower bound, not a transcript of distinct uniformly drawn cards. Applying hypergeometric weights to every publicly played card would turn replayed cards into extra copies and penalize spells a player could not yet cast.
- **Open lists.** Route open matches through existing open search. `known.complete` means the roster is disclosed. The native minima remain sighting counts even there. A point-mass diagnostic uses the viewer-disclosed original roster, never a deck assembled from the minima.
- **Late roots.** An empirical table of whole decks can lose its last compatible entry after one reveal. Clipping logits to the most frequent cards can do the same to a generative model. Start from both minima and give every format-feasible completion a finite log probability. If both sections are already determined, return that deck with log probability zero. If a card or size contradicts the format, report the contradiction. Learnable rarity is distinct from a format or source-binding error.

## The internal Python boundary

The search caller retains the native authority token. The sampler receives immutable viewer-derived features, a format bound at construction, and a seeded draw request. This keeps offline examples and live inference on the same decoder without fabricating a native observation identity for synthetic reveals.

Proposed signatures in `manabot/belief/deck_completion.py` (stdlib, NumPy, managym and Torch-free history types):

```python
type DeckFormat = managym.format.Limited | managym.format.Constructed
type NamedCounts = tuple[tuple[str, int], ...]  # positive counts, sorted by name

@dataclass(frozen=True, slots=True)
class DeckEvidence:
    main_size: int
    sideboard_size: int
    known_main: NamedCounts
    known_sideboard: NamedCounts
    # None for synthetic reveals or unavailable prefix; () for observed empty history
    commitments: tuple[ViewerHistoryEvent, ...] | None

@dataclass(frozen=True, slots=True)
class DeckRoot:
    known: managym.KnownDecklist
    evidence: DeckEvidence
    history_identity: str

def deck_root(
    env: managym.Env, history: ViewerHistory, *, history_from_reset: bool
) -> DeckRoot: ...

@dataclass(frozen=True, slots=True)
class DeckSample:
    deck: managym.Deck
    log_probability: float  # normalized joint log q for this deck, before engine trials

@dataclass(frozen=True, slots=True)
class DeckBatch:
    distribution_identity: str
    distribution_digest: str
    history_identity: str
    seed: int
    samples: tuple[DeckSample, ...]

class DeckBelief(Protocol):
    @property
    def identity(self) -> str: ...

    def sample(
        self, root: DeckRoot, *, count: int, seed: int, check: Callable[[], None]
    ) -> DeckBatch: ...
```

`deck_root` obtains the native ledger and semantic observation for the same viewer. Compare viewer, revision, semantic schema and viewer-state hash across the serialized ledger source, `Observation.from_json(...)` and `ViewerHistory`. Require the expected opponent, closed disclosure and an active chooser for the demo. Read each history increment through `ViewerHistory.advance`. For a full-prefix run start at reset. A caller starting midgame marks history unavailable unless it has retained the prefix. The caller sets `history_from_reset` from its collection lifecycle; false yields `commitments=None`. Never reinterpret opaque `history.events` hashes as choices. The native engine rechecks `known` on every branch creation. Pool IDs, player names, deck identities, game seeds, hashes and raw object IDs never enter network features. Seat is used only to express actor roles.

Build `DeckBelief` once with its admitted format and, for the learned implementation, frozen parameters. The adapter reads the token and history identity for binding; only `root.evidence` reaches the density model. `identity` binds decoder order and version, format parameters and eligible definition keys, catalog/token binding, feature schema and weight digest (or baseline parameters). `distribution_digest` binds that identity to the canonical root features, native source and history identity. The seed identifies a draw separately. Compute conditioning once per root call and batch draws with replacement. Require positive count, check the caller budget before/after chunks and between bounded decoder blocks, and derive independent RNG streams by purpose and draw index. Keep the same execution mode, device and artifact in a deterministic replay. Sample duplicates retain their multiplicity.

| Proposed module or existing owner | Responsibility |
|---|---|
| `manabot/belief/deck_completion.py` | Types above, root binding, named/axis conversion, canonical residual count support and host analytical sampler. Implement one mask specification for sampling and scoring. |
| `manabot/belief/deck_examples.py` | Typed examples pairing `DeckEvidence` with a separate `managym.Deck` label and pool/game grouping IDs. The behavior collector freezes viewer inputs before joining the private target. No trainer import. |
| `manabot/backends/torch/deck_density.py` | `DeckCountModel(nn.Module)`, differentiable `log_prob(self, evidence: Sequence[DeckEvidence], targets: Sequence[managym.Deck]) -> torch.Tensor` of shape `[B]`, batched sampling, frozen inference adapter and fit function. Use the same conditional logits for draws and target counts. |
| `experiments/tla_deck_belief.py` | Composition root chooses the backend, constructs the public format, reads the frozen corpus, trains/scores the model and runs the demo. Reuse `experiments.tla_trophies.deck(pool)` at this level. Keep the experiment report alongside other Etude reports. |

`manabot/belief/state.py` owns `ViewerHistory`. `belief/checkpoint.py` and `backends/torch/belief_fit.py` demonstrate artifact binding and held-out hand scoring. The hand codec describes an incompatible fixed hand vocabulary. Give deck weights a distinct schema with the format, stable key order, program vocabulary, feature/version binding and corpus/training identities. Fail admission on a mismatch. Keep Torch imports in its backend and the experiment that chooses it. No changes to package initializers, the fifteen published modules, Academy discovery, actor-critic checkpoints or native stubs. Verify import from a Torch-free child, package boundary tests and `uv run python scripts/public_api.py check` on the integrated base.

## A normalized decoder with shared section capacity

Fix one order of eligible **definition keys**, saved with the artifact. Map registry names to native `card_def_id` only for gathering/scattering. At the root, validate the two minima and sizes, the main minimum, sideboard bound where present, and engine setup limits. Initialize full-axis int32 count rows with the **sum** of the two minima. Group rows by total target size and call `format.available(rows, max_cards=M+S)` once per group. Its first result gives the residual per-card joint capacity `u[i]`. The stop flag concerns a main build and is irrelevant here. For a supported scoped format each card's remaining limit is independent once the shared section minima are reserved. Suffix sums of those capacities suffice. Reject when the sum cannot fill the remaining slots. On completion verify `legal(main_rows)`, both section equalities and `issues(deck) == []`. Keep a parity test on int32 native-axis rows, including singleton, zero sideboard, unlimited nonbasic, and sideboard sizes below the minimum main size.

At definition `i`, let `a,b` be the still-unassigned main and side slots and `L = sum(u[j] for j > i)`. Select a main increment `x`, then a side increment `y`, with inclusive integer bounds:

```text
max(0, a-L)          ≤ x ≤ min(a, u[i])
max(0, a+b-x-L)      ≤ y ≤ min(b, u[i]-x)
```

Decrement the respective slots and advance once. Each pair reserves enough room for both sections among the remaining definitions. Every legal completion gives exactly one path, including zero increments. A small independent enumeration matched this decoder’s leaves to **all** legal assignments in 802 three-card cases with capacities and section residual sizes 0–3. The implementation test should also sum normalized probabilities to one and compare sampled frequencies to enumerated probabilities. This catches a plausible-looking sampler with a broken scorer.

**Analytical comparisons.** Use a uniform eligible-name per-slot floor and a population baseline. For each section estimate copy frequencies from training decks with additive smoothing (start at 0.5 per eligible name). For remaining slots `r`, the base logit for count `k` at card `i` is the log binomial mass with `r` trials and `p_i / sum(p_j for j >= i)`. Apply the feasible bounds above and locally renormalize. Handle the final card and forced choices exactly. Equal frequencies specify the floor. It is uniform over names on each unconstrained slot, which favors multisets with more orderings. Call it a slot prior. A finite copy cap changes the normalized conditionals. These odds describe the implemented decoder, without claiming to be an exact posterior for sampling from a known deck.

For a stronger analytical comparator, fit a mixture using the two most numerous colored basic land types in each training **main** (stable tie rule, mono and no-colored-basic groups). Fit main/side frequencies separately per group, shrinking toward the smoothed global frequencies. At inference use training group proportions, updated in log space by observed section counts times component log frequencies, as the gate. This gate explicitly approximates sightings as exchangeable, so evaluate it on played evidence too. Draw one group per deck, use its masked count law for both sections, and score with logsumexp over **all** groups. This stores aggregate counts and proportions, never a list of decks. It gives the learned model a color-coherent opponent to beat.

**Learned density.** Use width 64. Look up candidate vectors from `SemanticCardEncoder.definitions(CatalogPrograms)` in `manabot/backends/torch/semantic_cards.py`, with the existing `catalog_tables` definition-row mapping and one-based padding convention. Encode the eligible set and any viewer-visible commitment cards, including cards outside the proposed deck’s support. Cache detached program vectors only during frozen inference. During fitting, share one differentiable table across the minibatch. No learned scalar or embedding indexed by native card ID.

Form the root vector from separate count-weighted program pools for known main and side, their totals and remaining sizes, mean eligible-card vector, and a history encoding. Encode `(actor_role_id, commitment.kind, card program or zero)` in event order with a small GRU; the public schema includes `cast`, `play_land`, `discard`, `learn_take_lesson`, `decline_learn`, and `pass_priority`. Record history availability explicitly. Use the ledger for hard evidence even when the history shows the same card repeatedly. This first model conditions on those viewer-observable summaries; it cannot infer timing or alternate legal plays that the schema never recorded.

Initialize the decoder state from this context. At each definition score candidate counts with a shared MLP over state, card vector, section, both remaining slot counts, section minima for the card, the proposed count (`log1p(k)`, fraction of remaining slots), and, for the side head, the just-chosen main count. Add the correction to the **global smoothed section-frequency** logits. Initialize the final correction layer to zero. Update a GRU cell with the program vector and both chosen counts. Normalize with log-softmax over the feasible counts only. The count scorer can represent unbounded legal multiplicities up to actual remaining slots without a fixed 4/40/64-class vocabulary. Use the same masks, fitted frequencies and key order for teacher forcing and serving. Teacher-forced NLL is the negative sum of both heads’ log probabilities, with gradients through the context, previous teacher-forced count embeddings/features, count scorer and program encoder. Labels, sampled decisions and format constraints receive no gradients. The chosen representation learns correlated land counts, spell colors and sideboard composition from joint labels. A fixed order costs some directional inductive bias. Measure late-card calibration and runtime before buying a more elaborate decoder.

## Training and the evidence the corpus can teach

1. **Reconstruct labels once.** `Pool.cards` excludes basic lands. `Pool.human_build` is the observed main including basics. For each drafted nonbasic, put `max(pool_count - main_count, 0)` in the sideboard and drop zeroes, exactly as `tla_trophies.deck` does. Thus the target sideboard is the experiment’s reconstructed nonbasic remainder. Missing drafted basics provide no labels for how many spare basics a human owned. All generated decks must still meet the declared format. If the domain guarantees a nonbasic sideboard, that would be a separately specified population restriction. The initial model learns the corpus convention with smoothed support.
2. **Freeze splits before augmentation.** Use the salted pool-ID split in `manabot/pools.py`. Inside the 7,859 training IDs reserve a stable hash-ranked tenth for validation. Fit frequencies, mixture proportions, model weights, early stopping and any hyperparameters using fit/validation only. Keep both players of trajectory games in the same partition. Keep repeated games, both seats and all masks from a pool together. Evaluation replays use fresh seeds. Record exact duplicate deck identities crossing the historical split as a sensitivity stratum without changing split membership.
3. **Learn the prior and a controlled completion task.** Sample a fit pool uniformly per example. Draw an empty prefix or reveal physical copies without replacement within each section at predefined reveal depths. Include all-known, zero-sideboard, late and partially revealed sideboard examples. Insert only the resulting minima and sizes into `DeckEvidence`; synthetic history is absent. Distinguish artificial sideboard reveals from the Learn process. Minimize mean exact joint NLL per pool/root. Teacher-forcing additional orderings of the same deck would overcount it.
4. **Learn what plays reveal.** Generate closed trajectories from fit pools under a frozen TLA-compatible behavior policy or a recorded heuristic. Select one target seat, pair it with an independently sampled opponent, and snapshot at fixed public turn milestones before reading either setup label. Store actual native lower bounds and ordered viewer commitments. Join the original target deck afterward. Do not derive deck features from `HandSnapshot`, either player’s private replay track, deck hash, reset setup or post-cutoff moves. Select pools uniformly and give each trajectory equal total loss across its observed roots. Keep counts of short, capped and failed games so survival to a late milestone is visible. Start with a 1:1 mix of trajectory and synthetic examples and 20% full-history dropout on trajectory rows. Tune only on validation. Synthetic-only training is an ablation and supports claims only about thinned-deck completion. Reserve a second behavior policy for the shift test.
5. **Fit and freeze.** Start with AdamW, learning rate 0.001, minibatches of 32 roots, early stopping on validation trajectory NLL, up to 20 epochs and three independent training seeds for the comparison. Profile one batch and one eight-deck draw on CPU before estimating the full run. Batch count heads over roots and possible counts, reuse suffix limits, and skip forced logits. If fitting is compute-limited, report exposures and cost for the completed fits. Keep the corpus pointer and decoder identity with each artifact.

## Measuring probability on all 873 held-out pools

The 32 seatings in `experiments/tla_trophies.py` evaluate play on selected pairs. They are a different denominator. Use every held-out draft once per synthetic condition, with the same predetermined reveals for every method. For behavioral evidence, generate at least one closed trajectory per target pool, with opponent and seeds assigned independently of deck contents. Pair the target against a different held-out pool using a frozen seeded derangement; balance target seats. For uncertainty from varying the pairing, repeat the derangement with a second prespecified seed and report it separately. Use matched prefixes for every model. Publish the number eligible, the number reaching each milestone, failures and usable pairs. Only the opening condition is guaranteed to contain every pool. A failed collection is an operational result, never a silent denominator change.

| Readout | Computation and interpretation |
|---|---|
| Primary | Mean exact joint NLL in natural-log units per deck on real prefixes, averaged within target pool first. Primary prefix is the viewer’s first decision on or after turn 4 in the game against the target deck. Report defined-pair count out of 873. Separately show empty root, turns 2/8, synthetic depths 0/4/12 and all-known. Report both count-head contributions and nats per remaining slot as a secondary measure, omitting zero denominators. |
| Calibration | On 256 draws per selected root, predict `P(main_i > known_main_i)`, `P(side_i > known_side_i)`, and probabilities for a second residual copy. Compare with the held-out count label. Report Brier scores, bin counts and observed frequencies in fixed probability bins, split by section and train-frequency bucket. Use sample error bars or independent draw replicates. Report discrete 90% predictive intervals, empirical coverage and width for basic-land totals, colored-source proxies defined before scoring, and sideboard Lesson counts. Include empty/small sideboards. |
| Generalization | Compare slot prior, smoothed global frequency, color mixture, learned model with history disabled, and learned model with true ordered history. Score a matched shuffled-history ablation within comparable evidence strata plus the second behavior policy. Slice by known fraction, main size, duplicates and bonus-sheet exposure. Interpret tournament-winning builds as a trophy population. |
| Support and use | Measure fraction of labels with finite log probability, format/legal/minima violations, accepted branches per proposal, infeasible and exhausted attempts separately, fraction of roots delivering the requested batch, repeated deck frequency, and prepare/draw/materialize/flat-MC times (median and p95) for 1 and 8 draws. Report playout cap hits. Rarity of reproducing one whole deck from samples is a poor fit statistic. |

For a cited finding, commit the prediction before scoring. Proposed target: at turn 4 the learned model improves mean joint NLL by at least **1 nat/deck** over the color mixture. Report paired differences with a 95% bootstrap interval resampling target pools conditional on the fixed deals, and results per training seed. An interval crossing zero leaves an improvement unresolved; a point improvement below one misses the quantitative prediction. Report history gain separately. Require finite density for every format-consistent label, zero structural violations, and reproducible samples on a pinned CPU run before the model can advance. Freeze the evaluation recipe, cost cap (USD 25 total maximum for rented work), seeds and checkpoint selection before looking at held-out metrics. A completed negative result still answers the modeling question. It gives Slice 3 a measured baseline.

## Native feasibility and a demo a reviewer can repeat

A full-support deck decoder does not guarantee a possible deal. Consider a public foretold slot: a foretell bearer pinned to a known library position cannot simultaneously occupy that slot. A known Lesson originally belonged to the sideboard and can now occupy a main-game zone. Retained selections can compete for the same remaining copy. Native `hypothesize_decklist` checks these constraints and deals; MTG-512 fixes the physical foretold assignment law. For one foretold slot and physical copies F,F,B, drawing the bearer for exile leaves the other F and B equally likely in a one-card hand. Never approximate this by an unconstrained hand draw, or impose a foretell-name minimum by scanning the private root pool.

Use an acting-viewer, multi-action closed root. Generate K independent proposals. Materialize each from the **original root** with its own deal seed, then call `branch.flat_mc_scores(worlds=1, rollouts=R, seed=play_seed, max_steps=cap)`. This method redeterminizes inside the hypothesized deck. That inner call supplies the physical Stage 2 for the demo. A manually materialized behavioral hand would be redrawn. For a future behavioral Stage 2, obtain `SearchHandSampler.prepare(branch, history)` separately for every deck, materialize the sampled hand on that same branch, then exact-fork it across root actions. Current `public_sampler_input` rejects retained selections, foretold/other face-down exile and out-of-vocabulary pool names. Its hand model and `PhysicalHandSampler` do not supply a general joint hand/face-down decoder.

Use direct draws with **unit estimator weight**. If `q_i` is the score vector for draw i, average the vectors across accepted draws with equal inner budgets, then choose the action from that mean. Multiplying by `exp(sample.log_probability)` would weight common decks twice. Repeated decks count repeatedly. In a later proposal-sampling design, self-normalize weights `p(D|E)/g(D|E)` and publish effective sample size `(Σw)²/Σw²`; that needs an evaluable target and coverage by the proposal. Sample log probabilities here describe the learned/analytical **proposal before engine acceptance**.

For the smoke demo request K=8, with at most 32 deck proposals. On `InfeasibleHypothesis`, count the failure and draw again. On `SamplingExhausted`, retry that deck once with a fresh deal seed, then count it as unresolved. Never mark a deck impossible from exhaustion. Use attempt-indexed RNG streams and enforce the total budget. Stale source, wrong format, malformed deck or an unsupported prompt are errors of their own; propagate them. If fewer than K branches succeed, return an incomplete demo result with the counts and no chosen action. Even a full batch estimates a distribution proportional to the proposal times the acceptance probability of this bounded procedure. Deck-dependent exhaustion can tilt it further than deterministic feasibility truncation. Report rates by root/known fraction and stop a posterior-quality claim when this selection is material. Raw offline NLL has a known normalizer; accepted-deck NLL generally does not.

Proposed headless commands after implementation:

```sh
uv run python -m experiments.tla_deck_belief demo --sampler slot-prior --decks 8 --rollouts 2 --seed 7
uv run python -m experiments.tla_deck_belief evaluate --checkpoint "$DECK_BELIEF_CHECKPOINT" --split held_out
```

The first prints proposal/accept/retry counts, sampled deck identities and unit weights, root frame fingerprint, per-action means, simulations and cap hits. Use a small declared format including an eligible name absent from the actual opponent list. Pin a seed that exercises such a completion. Check root digest and viewer frame preservation, native offers and action order, closed opponent deck rows, identical seeded output on rerun, and `K × R × native_action_count` simulations at W=1 on a full batch. Use native counters to distinguish bounded draws from completed games. Include an intentionally inadequate foretell proposal and a stale-ledger negative control separately. The second command prints census, paired NLL and calibration against both analytical priors. A held-out label cannot be an input to the first command’s sampler. Private evaluation logs may pair labels with predictions.

## Delivery boundary

1. **First pass:** implement the two section masks and analytical samplers, enumerate small formats, audit every reconstructed label, and run the closed flat-MC demo. A format mismatch or probability sum error invalidates subsequent training.
2. **Second pass:** generate split-safe evidence, fit the count model, and freeze the artifact and validation choices. Re-run the same demo with the learned sampler. Measure fit and draw cost; a slow but calibrated model informs the serving budget.
3. **Third pass:** score the frozen models on 873 targets, publish the paired comparison, calibration, failure rates and ablations. Select a candidate for Slice 3 only on the preregistered readout and structural checks. Retain existing open sampling, receipts and player behavior throughout.

**Slice 3 owns production search.** Today `LocalUpdateTeacher` prepares one root hand distribution, materializes on that engine, averages action values and calls `regularized_update`. Closed search needs the outer deck loop, branch-specific Stage 2, common worlds across actions, then one update using the aggregated Q vector. Slice 3 also owns replayable private deck/deal receipts, deadlines and live fallback, registration and capability admission, rollout-policy compatibility, and paired playing-strength evaluation against closed policy and open-search references. Extending behavioral hand support to new cards/face-down zones, fitting Constructed from its own data, MLX parity and Academy UI are separate work. Slice 2 demonstrates one valid search path and measures how much the deck model learns. A low NLL or a successful playout alone cannot establish playing strength.
