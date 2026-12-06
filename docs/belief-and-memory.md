# Belief, Memory, and Hand-Conditioned Play

This note records the shared architecture plan emerging from `MTG-545` (PR #666)
and the follow-up tracks to iterate on opponent hand prediction, between-decision
history, unified hand representations, and main-player `ActorCritic` improvements.

> **Status & API policy:** The `MTG-545` baseline and Track 2's public
> checkpoints are implemented. Keep all belief, hand-prediction, and experimental
> memory modules **internal** (outside `PUBLIC_MODULES` and
> `tests/public_api.json`) while iterating across these tracks. Once the
> combined architecture settles on held-out likelihood and Elo, take one
> dedicated pass to standardize public APIs and checkpoint contracts.

---

## 1. Current Baseline (`MTG-545`) and Diagnosis

`MTG-545` establishes the end-to-end closed-decklist conditional hand predictor
`P(H | D, obs)` (`OpponentHandPredictor` = standalone `ObjectEncoder` +
order-agnostic sequential without-replacement `HandHead`), fixed-world search
scoring (`Env.flat_mc_scores_fixed_world`), portable `opponent-hand-predictor/v1`
safetensors checkpoints, and decoupled self-play
co-training (`SelfPlay.hand_belief`).

On the 1,200-game closed TLA heuristic pilot
(`experiments/reports/hand_belief.md`), `OpponentHandPredictor` scored:

- Physical deal: `2.2233` nats / hidden card
- Predictor: `1.9866` nats / hidden card (`-0.2367` vs physical)
- Shuffled-observation control (same deck & counts, board swapped within turn
  bucket): `2.0003` nats / hidden card (`-0.0138` predictor vs shuffled)
- Turns 1–3 regressed `+0.0151` vs physical; Turn 7+ held 77% of hidden cards.

Three independent reviews converged on the same root causes:

1. **Additive-before-`tanh` context cancellation:** `HandHead` computes
   `score(tanh(context[:, None] + per_card + features))`. Because `context` is
   constant across candidate cards, its first-order contribution cancels in
   `log_softmax`, leaving only second/third-order `tanh` saturation for
   board-to-card conditioning (the same pathology `policy.py` solved with
   `policy_film`).
2. **Board pooling dilution:** `encode()` compresses 25–50 live objects
   (graveyards, exiles, hand, lands, creatures) into one unweighted mean plus
   `objects[:, 1]` (opponent player row, which holds life/zone counts/floating
   mana rather than untapped lands or colored sources).
3. **Missing explicit size/progress cues:** `HandHead` omits explicit
   `hidden_size` / remaining-slot scalars, letting late-game survivorship priors
   bleed into Turns 1–3.
4. **Pilot confounds:** ~1.7 epochs (`2,000 × 16` over `18,545` roots),
   heuristic play (greedy on-curve, no bluffing), `DecisionMemory` off,
   `stream_norm=False`, `recent_events=False`, and 77% gradient mass on Turn 7+.

---

## 2. Core Design Principles

- **Generate high-dimensional hidden hands as a sequence (joint distribution),
  not independent marginals.** With $\binom{35}{7} \approx 6.7\text{M}$ possible
  hands per deck, sequential without-replacement factorization preserves joint
  correlations (land/spell balance, explaining away competing instants),
  enforces exact multiplicity constraints, supports tractable $O(h)$ sampling,
  and trains directly via MLE.
- **Supervise memory with hidden hands, not sparse RL reward.** Training an
  opaque recurrent memory purely from terminal 1-bit win/loss rewards has
  extremely low SNR. Every completed game provides exact per-step hidden hands
  $H_t$ as dense supervised targets—making supervised hand/deck prediction the
  right training signal for temporal memory.
- **Keep a latent state $h_t$ inside the predictor even if the policy reads
  marginals $b_t$.** Per-card marginals drop cross-turn joint correlations and
  explaining-away (e.g., turning down `{1}{U}` on turn 3 bumps both Counterspell
  and Bounce; casting Bounce on turn 4 explains away the turn-3 pause). A latent
  state $h_t$ tracks why probability mass moved and yields strictly sharper
  beliefs $b_t$.
- **Engine viewer-safety invariant for history:** Public between-decision
  records must depend strictly on **public state and public actions**—never on
  private action-space size (`space.actions.len() > 1`) or whether
  `skip_trivial` fired.

---

## 3. Research & Implementation Tracks

### Track 1 — Hand Predictor Head Architecture Bake-Off
Run a converged 3-seed bake-off on existing heuristic journals **plus** a strong
`w64` closed-game journal (6k–8k steps with LR decay, `prefixes_per_row >= 4`,
turn-stratified root sampling, and `stream_norm=True`), comparing:

1. **Current `HandHead`** (`additive tanh` + unweighted mean pool).
2. **`board=0` no-obs control** (isolates pure card-semantics + count
   survivorship ceiling cleanly).
3. **Surgical readout fix:** FiLM and/or bilinear board×card interaction +
   typed zone pooling (separating opponent permanents/lands, agent permanents,
   players) + explicit `hidden_size` / `remaining` / `played` scalars.
4. **Root-cached candidate→board cross-attention (#1 challenger):** Run
   `ObjectEncoder` once per root (`[B, N, D]`), then run one pre-norm
   multi-head cross-attention block once per root with the union of candidate
   definitions `definitions[U]` as queries and board objects (plus raw memory
   summaries when enabled) as keys/values (`num_heads` with head width `% 8 == 0`). Cache `[U, D]`
   in `HandEncoding` and score `M` decks × `h` draws with a cheap FiLM per-step
   head (zero-init final scorer = exact physical deal at init).
5. **Factorization checks:** Exact Fisher noncentral hypergeometric DP
   ($P(H) \propto \prod_c \binom{a_c}{H_c}\exp(\phi_c(H_c))$, exact multiset NLL
   and backward sampling with zero neural passes per draw) vs. sequential
   (optionally with 1-layer deck-set self-attention over the `C` deck cards for
   within-hand explaining-away).

**Diagnostics:** Paired actual-board NLL and `predictor - shuffled` /
`predictor - no_obs` per turn bucket (`1–3`, `4–6`, `7+`), **color-screw /
uncastable-card** slice, **open-mana instant** slice, p50/p95 root-to-hands
latency (1 / 8 / 32 decks), and materialization rate.

### Track 2 — Public History Between Decisions

A viewer can miss several priority rounds between its decisions. The native
public fact log records both kinds of priority pass, including those the
engine handles automatically. The internal reader attaches passes to the
preceding commitment when they share its board. Other consecutive passes
on one board form a pass run. Both forms keep the passers in step and seat
order. Each group before the tail is closed. The tail closes when the turn
changes or the game ends. Turn boundaries keep land-play totals attributable
to the correct turn.

1. **Public checkpoints.** Capture one board at each land play, stack
   placement, completed combat declaration, public choice or pass. Public
   choices cover searches, scry, surveil, keeps, mulligans, card reveals and
   resolution costs. Scry and surveil carry separate looked and moved counts.
   Only live objects on the commit board can carry roles. The payment receipt
   identifies sources that paid, including sources whose mana was already
   floating. Private hands, library order and face-down identities stay out
   of every checkpoint. Ambient changes appear on the next checkpoint or
   the current board. Reconstruct a stream by replaying the game record
   with capture enabled.

   The internal scalar reader `_public_groups(env, layout, viewer, since=0)`
   reads viewer-relative groups from a fact cursor and packs the slice's
   commit boards followed by the current board into v11 rows. The named
   `group_header` columns include the inclusive range `first_fact` through
   `last_fact` and the slice-local `board` index. Use `role_offsets` to slice
   the `roles` columns (`object`, `role`, `ordinal`) and `pass_offsets` to slice
   the `passes` columns (`step`, `seat`) for each group. To extend an open tail
   (`tail_closed=False`), re-read from its `first_fact` to include its
   earlier passes. `game_over` and `won` describe the current position for
   the requested seat.
2. **Offline hand prediction.** Compare no history, the current delta and
   full-history compression on strong self-play. Measure overall prediction
   loss and the tactical slices where the estimate could change a play,
   including open-mana responses, combat, missed land drops and competing
   explanations for the same play.
3. **Recurrent compression.** Train a fixed-size latent memory to recover the
   full-history gain, then evaluate frozen memory at search roots.
4. **Policy integration.** Compare reading frozen memory in the shared encoder
   and in the policy heads. Time the full training loop, including fitting
   the hand predictor.

The deck predictor's existing `PublicEventLog` omits dispatch-dependent passes
and retains their saved vocabulary index. Legacy `decision_memory` can still
reveal whether an opponent's pass was exposed to a policy, which depends on
private legality. The public fact stream supplies passes independently of
the decision surface. Legacy memory removal is planned for the next minor
release.

### Track 3 — Open-Decklist Search, Shared Replay, and Unified Hand Representation
1. **Open-decklist search (cleanest Elo test for `P(H | D, obs)`):** Wire
   `OpponentHandPredictor` into open-decklist search where $D$ is exact (zero
   deck-model error) to measure real playing-strength lift over uniform deals;
   mask opponent `decklists` rows inside `ObjectEncoder` so one model serves
   open and closed games with identical input distributions.
2. **Shared self-play replay & deck/hand history coupling:** Share one journal
   replay walk between `deck_belief` and `hand_belief` in `self_play.py`
   (halving duplicate ~8 s/update replay work), and later expose Track 2's
   public history stream to `OpponentDeckHypothesizer` too.
3. **Unified opponent-hand channel into `ActorCritic`:** Replace the split
   between `known_hand` (inside `SemanticCardEncoder`) and predicted hands
   (search-only) with one per-card opponent-hand belief channel where:
   - Known/revealed cards have `p = 1.0` (exact copies),
   - Unrevealed cards carry predicted marginals `p ∈ [0, 1]` from the detached
     hand predictor,
   - Oracle / counterfactual edits (e.g., clamping `p(Counterspell) = 0.5`) use
     the exact same representation.
   Validate with an **oracle-hand Elo probe** first, then A/B test detached
   unified marginals $b_t$ vs. $b_t + h_t$ (or small particle sets $H^{(1..M)}$)
   on Elo.

### Track 4 — `deck_belief` Continuation Parity
Bring `MTG-525`'s `deck_belief` continuation contract in `continuation.py` and
`self_play.py` to parity with `hand_belief`: hash `deck_belief` continuation
files into `learner.safetensors` (`deck_belief_sha256`) and wire `deck_belief`
into `fresh_iteration`.

### Track 5 — Main-Player `ActorCritic` Improvements
Reapply the architectural findings that transfer directly to the playing policy
on our TLA frontier recipe (`focus_film=True, stream_norm=True`):

1. **Enable `policy_film=True` alongside `focus_film=True`:** Zero new code;
   fixes the additive-before-ReLU cancellation trap on unfocused actions
   (`PassPriority`, `Mulligan`, `ChooseMode`, `NameCard`, `Done` actions where
   `focus_mask == 0` makes `focus_film` a no-op).
2. **Raw `K`-summary memory attention:** Replace `summaries.mean(1)` broadcast
   in `GameObjectAttention` (`manabot/backends/torch/policy.py`) with direct
   attention over the `K` summaries / Track 2 public checkpoints.
3. **Action-to-board cross-attention (conditional):** If #1 moves Elo, test
   reusing Track 1's cross-attention block so unfocused/multi-target actions can
   query arbitrary board objects (e.g., opponent's untapped mana) directly.

### Track 6 — Cross-Set Format × Archetype Deck Belief

Generalizes `OpponentDeckHypothesizer` across multiple Limited sets on one union
card axis and adds an optional shared archetype readout (`color` pip
profile and/or learned `prototypes`) for zero-shot transfer to unseen sets and
partial-deck archetype inference. All new modules and options remain internal
(outside `PUBLIC_MODULES`).

#### Usage

```python
import numpy as np
import managym
from manabot.backends.torch.deck_hypothesis import (
    OpponentDeckHypothesizer,
    infer_archetype,
)
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_hypothesis import ArchetypeSettings, member_format
from manabot.belief.deck_stats import deck_stats, summarize

sets = ("fdn", "vow", "fra", "tla")
union_fmt = managym.format.Limited.of_boosters(list(sets))
members = tuple(
    member_format(name, managym.format.Limited.of_boosters([name]))
    for name in sets
)

# Color × macro archetype readout on the four-set union (1,180 cards).
model = OpponentDeckHypothesizer(
    union_fmt,
    members=members,
    archetypes=ArchetypeSettings(color=True, prototypes=8),
)

# Infer archetype probabilities from a partial TLA deck (member index 3).
cards = format_cards(union_fmt)
known = np.zeros((1, len(cards.names)), dtype=np.float32)
known[0, cards.names.index("Mountain")] = 8
remaining = np.array([32.0], dtype=np.float32)
labels = infer_archetype(model, known, remaining, member=3)
# labels.color: float32 [1, 5] WUBRG simplex
# labels.prototypes: float32 [1, 8] macro-prototype simplex
# labels.macro: float32 [1, 7] non-land statistics in their original units

# Complete-deck coordinates come deterministically from DeckStats, not the model.
stats = deck_stats(cards)
profile = summarize(stats, known)  # float32 [1, 13] in STATS_NAMES order
```

To run the local CPU smoke check with every arm and causal control on a
deterministic fixture of 48 training and 16 held-out decks per set:

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

The smoke prints midpoint development and final held-out IWAE tables, paired
deltas versus `format`, and revealed-only diagnostics. For learned models the
ordered loss is split into basic and nonbasic contributions plus an
order-weighting correction. First-draw cross-entropy uses all remaining slots.
The full Etude comparison uses four optimizer seeds and scores the midpoint
on reserved training pools, never the 873 final TLA pools. It reports
within-guild B2-minus-color, marginal and per-row prototype entropy, set-NMI
against k-means on true profiles, and partial-deck R² against a shrunk
revealed-card baseline. See the [E0 protocol](../experiments/reports/cross_set_deck_belief.md).

#### Design and invariants

1. **Bit-identical single-format parity:** When `members=()` and
   `archetypes=None`, `OpponentDeckHypothesizer` keeps its `[C]` frequency
   buffers, draws no extra RNG values during initialization, and omits empty
   `members` and `None` `archetypes` from checkpoint headers and `identity`
   digests.
2. **Per-member priors and self-describing format vector (`MemberFormat`):**
   Multi-member models keep per-member empirical buffers (`[F, C]`), mask
   `sem_freq_logp` strictly to `member_mask[f]`, and form `format_vec[f]` as the
   mean of semantic-only embeddings `sem_to_in(sem)` over `member_mask[f]` (no
   `id_in` residual). An unseen member (`seen_total_copies[f] == 0`) uses
   only semantic features and its masked semantic prior. Training drops a
   member's empirical prior and all its card ID residuals together with
   probability 0.2, including the residuals for shared basics. Dropout never
   changes the stored counts or activates during inference. With multiple
   members, scoring, sampling and recording require an explicit `member`
   index in the checkpoint's member order. Callers pass union-axis capacities
   unchanged. The model intersects them with the selected member's card file.
3. **Archetype readout with feedback (`ArchetypeSettings`):** Reads trunk state
   `h` after `block1` and adds a zero-initialized residual back before `block2`.
   Because `h` still passes through the trunk unchanged, this is an auxiliary
   readout with feedback rather than an information bottleneck. `color: bool`
   and `prototypes: int` (0 or `>= 2`) select the code readout:
   - `ArchetypeSettings(color=True)` — 5-way WUBRG color-profile simplex only.
   - `ArchetypeSettings(prototypes=16)` (`b1`) — 16 learned prototypes
     decoding both supervised profiles from one simplex.
   - `ArchetypeSettings(color=True, prototypes=8)` (`b2`) — 5-way color simplex
     plus 8 macro prototypes whose stats head reads only the macro
     simplex (zero gradient coupling between color loss and macro head).
   - `ArchetypeSettings(aux_only=True)` — a linear stats readout without codes
     or feedback. Compare B1 and B2 against it, their residual-only fits
     (both auxiliary weights zero), and the same learned weights scored with
     `disable_archetype_feedback=True`.
4. **Format-invariant `DeckStats` (`manabot/belief/deck_stats.py`, Torch-free):**
   Computes 13 columns per card from `managym.card_definitions_json()`: 5 color
   pip counts (`pip_w..pip_g`, splitting hybrid pips `0.5`/`0.5`), 3 type flags
   (`land`, `creature`, `spell`), and 5 non-land mana-value buckets
   (`mv_1..mv_5p`). During training, complete-deck targets come from
   `revealed + sampled + unseen`. Color-pip KL skips decks without colored pips.
   Macro MSE omits land, centers the other seven columns on source-train means,
   and divides by fixed reference scales (`stats_weight=0.25`), with a separate
   batch prototype-balance term (`balance_weight=0.01`). Complete-deck
   coordinates for downstream curriculum cells come directly from `summarize`.
   Only partial decks or learned prototype IDs need `infer_archetype`.
5. **Checkpoints and replay buffers:** `OpponentDeckHypothesizerMetadata` stores
   `members` and `archetypes` when set; `load_deck_hypothesizer(path, fmt)`
   reconstructs the multi-member model from its header and rebinds `[F, C]`
   keyed buffers along the card axis. `save_buffer_npz` / `load_buffer_npz`
   persist `game_members` and `member_names` when non-zero and raise on
   member-name mismatches instead of silently re-indexing games.
6. **Current boundary:** `DeckHypothesisModel`, `LearnedDeckBelief`, and
   `DeckBeliefTraining` remain single-format for this increment; multi-format
   live self-play co-training and single-set play views over a union-axis model
   are deferred until after offline `E0` results land
   ([pre-run report](../experiments/reports/cross_set_deck_belief.md)).

---

## 4. Post-Convergence API Standardization Pass

Only after Tracks 1–6 identify the winning combined architecture (encoder
readout, history/memory representation, unified hand belief channel, and
checkpoint tensors), run a dedicated cleanup pass to:

- Standardize the checkpoint schemas (`opponent-hand-predictor/v2` / unified
  belief headers with explicit variant fields),
- Promote only the settled, minimal public interfaces into `PUBLIC_MODULES` and
  `managym/__init__.pyi`,
- Delete superseded experimental paths (including `DecisionMemory` if replaced
  by a cleaner public between-decision stream).
