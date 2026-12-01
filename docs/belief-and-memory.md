# Belief, Memory, and Hand-Conditioned Play

This note records the shared architecture plan emerging from `MTG-545` (PR #666)
and the follow-up tracks to iterate on opponent hand prediction, between-decision
history, unified hand representations, and main-player `ActorCritic` improvements.

> **Status & API policy:** Everything below beyond the `MTG-545` baseline is
> **proposed future work**. Keep all belief, hand-prediction, and experimental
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
safetensors checkpoints with Torch/MLX parity, and decoupled self-play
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
Run a converged 3-seed bake-off (`experiments/hand_heads.py`, reported in
`experiments/reports/hand_heads.md`) on 4,000 heuristic + 4,000 `w64` closed
TLA games (7,000 steps with cosine LR decay, `prefixes_per_row=4`,
surface-and-turn-stratified root sampling, and `stream_norm=True`), comparing
six arms:

1. **Incumbent (`additive`)**: current `HandHead` (`additive tanh` + unweighted
   mean pool) under the converged protocol.
2. **No-obs control (`film`, board zeroed)**: experiment-only FiLM subclass
   whose encoder still runs card semantics and `stream_norm["definition"]` but
   zeroes the board context, isolating the card-semantics + counts + scalar
   ceiling cleanly.
3. **FiLM (`film`)**: typed zone pooling over six board vectors (both player
   rows, opponent cards, viewer permanents, opponent permanents, stack), deck
   and partial-hand pools, and explicit `hidden_size` / `slots_left` / `played`
   scalars, applying per-channel FiLM modulation to `tanh(card + counts)`.
4. **Root-cached candidate→board cross-attention (`cross_attention`)**: run
   `ObjectEncoder` once per root (`[B, N, D]`), then one pre-norm multi-head
   cross-attention block once per root with the union of candidate definitions
   as queries and encoded board objects as keys/values (flat `q`/`k`/`v`/`out`
   `Linear`s and `LayerNorm(eps=1e-5)` so Torch and MLX share parameter names).
   Cache the attended rows in an opaque `HandEncoding` and score draws with the
   FiLM head (zero-init final scorer = exact physical deal at init).
5. **Fisher (`fisher`)**: exact Fisher noncentral hypergeometric DP
   ($P(H) \propto \prod_c \binom{a_c}{H_c}\exp(\phi_c(H_c))$) whose potentials
   $\phi_c(k)$ read the cross-attended card rows, per-card counts, and root
   `hidden_size`, with exact multiset NLL and backward sampling (no neural pass
   per draw).
6. **Fisher + deck set (`fisher`, `deck_attention=True`)**: adds one per-deck
   self-attention layer over each proposed deck's card rows inside the potential
   pass for within-hand explaining-away without cross-deck interaction.

**Protocol & adoption:** Factorization is owned by the head:
`HandPredictionModel` replaces `next_card` with multiset `draw` (forwarding
`check` into each draw step) and `nll`, `HandInputs` carries `hidden_sizes`,
`HandEncoding` stays opaque outside the backend, and `opponent-hand-predictor/v1`
records `head` (and `deck_attention`) in its header. After the run, the winning
head becomes the sole head on `OpponentHandPredictor` in Torch and MLX and
losing heads are deleted (checkpoints naming a retired head, or omitting `head`
once `additive` is retired, raise `ValueError` naming the head and commit
`b97334650`).

**Diagnostics:** Per surface (`heuristic`, `w64`, combined), paired actual-board
NLL and `predictor - shuffled` / `predictor - no_obs` / `predictor - physical`
per turn bucket (`1–3`, `4–6`, `7+`), public **color-screw** slice (turn ≥ 4
roots whose opponent deck holds a nonland whose colored cost the opponent's
battlefield cannot produce), **open-mana** slice (viewer-turn roots with ≥ 2
untapped opponent lands), p50/p95 `LearnedHandBelief.sample` latency (1 / 8 / 32
decks), materialization rate, Torch↔MLX parity, and dev convergence curves.

### Track 2 — Between-Decision Public Event Stream & `decision_memory` Fix / Replacement
Stepping memory only at the viewer's own non-trivial decisions misses crucial
intermediate states when the viewer does not receive priority or `skip_trivial`
auto-passes through combat, main phases, or the opponent's turn.

1. **Fix or replace the `decision_memory.rs:879` Arena-pause leak:**
   `managym/src/agent/decision_memory.rs:879` (and `flow/tick.rs:168`) currently
   skips recording opponent `PassPriority` when `space.actions.len() <= 1`,
   leaking private legality whenever a `PassPriority` record appears. Any
   retained `DecisionMemory` or replacement history stream must record public
   priority passes purely from public facts (step boundary + opponent hand size
   `> 0` + ready mana), including trivial auto-passes.
2. **Public between-decision checkpoint/event stream:** Express everything that
   happens between viewer decisions as an ordered public stream of state changes
   paired with public context at that moment (spells cast, lands played, combat
   declarations, scries/surveils, missed land drops, and public open-mana
   passes).
3. **Supervised recurrent memory:** Step the hand predictor's latent memory
   $h_t$ over these public checkpoints via BPTT supervised by exact hidden hands
   $H_t$ at every step, and let candidate cards attend directly to the `K` raw
   memory summaries instead of `summaries.mean(1)` broadcast.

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

---

## 4. Post-Convergence API Standardization Pass

Only after Tracks 1–5 identify the winning combined architecture (encoder
readout, history/memory representation, unified hand belief channel, and
checkpoint tensors), run a dedicated cleanup pass to:

- Standardize the checkpoint schemas (`opponent-hand-predictor/v2` / unified
  belief headers with explicit variant fields),
- Promote only the settled, minimal public interfaces into `PUBLIC_MODULES` and
  `managym/__init__.pyi`,
- Delete superseded experimental paths (including `DecisionMemory` if replaced
  by a cleaner public between-decision stream).
