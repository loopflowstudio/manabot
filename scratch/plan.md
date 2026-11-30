# MTG-545: supervised opponent hand predictor P(H | D, obs)

Stacked on the `OpponentDeckHypothesizer` branch (base `c48a0b7e6`); the parent
PR lands first.

## Outcome

Closed-decklist search stops dealing the opponent's hand uniformly from each
sampled deck. A separate supervised model, `OpponentHandPredictor`, reads the
viewer's full policy input and a decklist and gives a distribution over the
hidden hand. Search samples a deck from the `DeckBelief`, then a hand from the
predictor given that deck, and materializes that exact world.

Done when:

- `closed_flat_mc_scores(game, belief, history, hands=hand_belief, ...)` plays
  rollouts in worlds whose opponent hand is the predictor's sample, and the
  same viewer evidence, beliefs and seed give the same worlds whatever the
  opponent really holds.
- On held-out closed TLA games the experiment prints exact nats per hidden
  hand card for the physical deal, the predictor, and a shuffled-observation
  control, and the report states the result whichever way it falls.
- `self_play` with `SelfPlay.hand_belief` set co-trains the predictor after
  each policy update, leaves policy weights, EMA and RL RNG bit-identical,
  writes `hands/<update>.safetensors`, and resumes on Torch or MLX.
- A Torch-written checkpoint loads in MLX and gives the same probabilities.

## Findings that fix the design

**Hypothesized branches accept constraints and exact hands.**
`hypothesize_decklist` marks its branch `hypothesized_for = viewer`
(`managym/src/known_decklist.rs:612`), which `require_sampling_authority`
checks (`managym/src/flow/search.rs:351`), so on that branch
`hidden_hand_constraints_json(viewer)` and `materialize_sampled_hand` work as
in an open game. Probe, 6 closed games, 228 decisions (`/tmp/mtg545/probe3.py`):
hypothesizing the true deck, the true hand satisfying the constraints and
materializing it all succeeded 228/228; 0.9 ms hypothesize, 1.8 ms
materialize per world. Training and search therefore share one constraint
path; in training the deck is the recorded true deck, in search the sample.

**But scoring a world re-deals it (concept review, confirmed).**
`closed_flat_mc_scores` calls `world.engine.flat_mc_scores(1, ...)`
(`manabot/sim/search/deck_worlds.py:162`), whose `flat_mc_scores_checked`
(`managym/src/agent/env.rs:1852-1871`) runs `determinize_checked` on a clone
and deals a fresh uniform hand. An installed predictor hand would never reach
a rollout, and today's `hands=None` path already re-deals a dealt branch. Fix:
native `Env.flat_mc_scores_fixed_world(rollouts, seed, max_steps)` over
`flat_mc_scores_prepared` with a prepare closure that clones the game as is
(it still calls `require_sampling_authority`). Both arms use it. This is the
one engine change; it moves the numbers of existing `closed_flat_mc_scores`
callers (one fewer re-deal per world), which is a correction.

**The policy encoder has no separable trunk, and the container is
policy-shaped.** Torch's trunk is private methods on `ActorCritic`
(`_gather_object_embeddings`, `_attend_objects`,
`backends/torch/policy.py:842,1010`); MLX's is inline in `forward_heads`
(`backends/mlx/policy.py:879-1050`); rows are `[B, N, D]`, N = 482 at TLA.
Concept review, each checked against code:
- `admit_checkpoint` / both `assemble()` require exactly a full policy's
  parameters, so a file without RL heads and with `hand.*` tensors fails.
- Copying the run's `ModelConfig` leaks policy-side settings into the
  encoder: `value_aggregation="value_token"` appends a token to object
  attention; `attention_feedforward_dim`, `policy_film`, `focus_film` carry
  over. (The field is `num_attention_heads`.)
- Training `prepare` sets `select_programs=True`
  (`backends/torch/policy.py:566`), so definitions for format cards not on
  the board are never encoded and `e_c` has no row for them.
- Torch packs attention `qkv_weight`; MLX splits `query/key/value_proj`.
  Cross-backend AdamW state needs the canonical conversion
  (`backends/mlx/checkpoint.py:102,132`), not the deck hypothesizer's flat
  key copy.

**Hidden exile slots and retained selections break count-only hands.**
`avail = pool - known_library - known_hand - S` ignores `foretold`,
`face_down_exile` and `retained_selection`: a sampled hand can take the last
foretell bearer and fail `materialize_sampled_hand` (`possible_worlds.rs:667`),
and the hypergeometric baseline puts mass on impossible hands. Open-decklist
sampling already rejects such roots. `materialize_sampled_hand` also refuses
non-acting viewers, which `hypothesize_decklist` accepts.

**Sequential draws give an ordered-draw probability**, off from the multiset
probability by up to log h!; `HandSample.log_probability` means the multiset
one, and `DeckSample` dropped its log-probability for the same reason.

**`managym.Env` defaults to `decision_memory=False`**
(`managym/src/python/bindings.rs:3707`), so a memory-trained predictor could
be fed blank memory at search time without notice.

**Observation rows are small** without decision memory: 2–9 kB per
single-row `ObservationBatch.to_bytes()`, fed back through
`ObservationSelection` (`manabot/policy/spans.py:177`). With memory, raw rows
repeat the growing prefix; `MemoryArchive` (`policy/captured_observations.py`)
interns it.

## Design

### Model

`OpponentHandPredictor` = an encoder plus a card-scoring head.

- **Encoder.** Its own instance of the policy network class, built from the
  run's `ObservationSpace` and `hand_encoder_config(run_model, hidden_dim=64,
  attention_layers=2, num_attention_heads=4)`: keeps observation fields
  (readings, vocabulary, decision memory), sets
  `value_aggregation="masked_mean"`, `focus_film=False`,
  `attention_feedforward_dim=None`, and passes `validate_training_model`.
  The memory configuration requires the policy FiLM setting, whose unused
  tensors are frozen and excluded from the hand checkpoint.
  Both backends gain one public method,
  `encode_objects(prepared) -> (rows [B, N, D], validity [B, N], definitions
  [K, D])`, which the policy forward then calls; `definitions` are the
  program rows the pass encoded, so the predictor prepares with the format's
  programs (`select_programs=False` or format union) and indexes `e_c` by
  format key with one card-GRU pass. `tests/model/test_pinned_pilot.py` and
  parity stay green with no re-record. The RL heads are never trained or saved.
- **Head.** Sequential and order-agnostic. For partial hand `S`,
  `p(c) ∝ avail_c(S) · exp(g(z, e_c, features_c))`; `avail` is the constraint
  pool minus known-library and known-hand copies minus `S`; `z` = masked mean
  of rows ⊕ opponent player row; `features_c` = deck, pool, known-hand and
  partial-hand counts plus count-weighted sums of `e` over the deck and `S`.
  `g` is zero at initialization, so a fresh predictor **is** the physical deal.
- **Late fusion.** One encoder pass per root, cheap head passes per deck and
  draw step.
- **Loss.** Rao-Blackwellized random-prefix cross-entropy reusing
  `sample_random_prefixes`.
- **Exact likelihood.** DP over sub-multisets of the true hand (≤ 128 states
  at h ≤ 7), capped at 512, beyond that the deck model's multi-order bound.

Passed over: (a) deck written into the observation's `decklists` rows, encoder
per deck (next to try if pass 1 shows no gain); (b) Fisher noncentral
hypergeometric tilt; (c) native `hypothesize_decklist(..., hand=)` (saves one
~1 ms clone per world; still optional); (d) a standalone `ObservationEncoder`
class (would rename pinned policy parameters or fork ~400 lines of v11
encoding per backend).

### Roots the model covers

Roots with `foretold > 0`, `face_down_exile > 0` or `retained_selection` are
skipped in extraction and exact NLL; in search they keep the branch's native
deal and count under `hand_belief/native_roots`. Reservation floors in
`avail` (enforcing bearer counts) are the alternative, passed over for now as
more mechanism than a first signal needs. `hands=` on a non-acting viewer
raises `ValueError`.

### Training data

`extract_hand_trajectory(game, cards, space, ...)` replays one completed
closed game (admission as `extract_game_trajectory`). Candidate decisions are
first filtered cheaply (opponent hand count > known hand cards, sampling
stride) so only selected roots pay for encoding and hypothesizing. At each:

1. encode the viewer's observation (`encode_policy_batch(space, [obs])`, replay
   `Env` with decision memory when the space has capacity);
2. `hypothesize_decklist(known_decklist(viewer), true_opponent_deck, seed)`,
   read `hidden_hand_constraints_json` on the branch; skip covered-out roots;
3. only then read `hand_snapshot(opponent)` as the target.

Roots store observation bytes, deck counts, constraint counts and target
counts on the format card axis. `HandPredictionBuffer` is game-indexed and
bounded (default 512 games × 8 roots per seat), saved as pickle-free `.npz`;
with decision memory its rows intern prefixes like `MemoryArchive`. The
replay walk becomes one generator in `deck_gameplay.py` shared with
`extract_game_trajectory`; each trainer keeps its own `JournalCursor`.

### Search

`manabot/belief/hand_prediction.py` (Torch-free): `HandBelief` protocol,
`HandPredictionModel` protocol (`encode`, `next_card`), metadata,
`HandBeliefTraining`, the buffer and `LearnedHandBelief`; the NumPy sampling
loop is written once.

`hypothesized_worlds(..., hands: HandBelief | None = None)` and
`closed_flat_mc_scores(..., hands=...)`: after a deck's branch opens, read its
constraints, draw one hand per world in one batch, check it, re-deal with
`materialize_sampled_hand`, score with `flat_mc_scores_fixed_world`.
`DeckWorld.hand` is a new `HandDraw` record (counts, no log-probability) that
shares constraint checking with `validate_hand`. Deck pooling weights are
unchanged. `hands=None` is the physical baseline arm. A predictor whose space
has decision-memory capacity raises `ValueError` on an `Env` without decision
memory.

### Checkpoint and continuation

One safetensors file, format `opponent-hand-predictor/v1`, with its own
writer and reader beside the policy container: encoder tensors under their
unprefixed policy names (so `canonical_name`, `bind_catalog`,
`mlx_parameters` and the canonical Adam conversion apply), an explicit
excluded-head set checked strictly on load, head tensors under `hand.`; the
header records the encoder `ModelConfig`, readings, column names, definition
keys and the format's card keys, admitted through `model_interface`. Header
read is framework-free. `load_hand_predictor(path, fmt)` per backend.
Continuation adds `hand_belief*.{safetensors,json,npz}` when
`SelfPlay.hand_belief` is set; optimizer state crosses backends through the
canonical conversion.

### Self-play

`SelfPlay.hand_belief: HandBeliefTraining | None` (requires recorded games).
The step mirrors `deck_hypothesis_fit.step_from_games`: private NumPy RNG,
forked framework RNG, own optimizer, metrics under `hand_belief/` and
`time/hand_belief`.

## Surfaces

| Surface | Change |
| --- | --- |
| `managym/src/agent/env.rs`, bindings, `__init__.pyi` | `flat_mc_scores_fixed_world` |
| `backends/{torch,mlx}/policy.py` | public `encode_objects`; forward unchanged in value |
| `backends/{torch,mlx}/hand_prediction.py`, `hand_prediction_fit.py` | new, matched |
| `belief/hand_prediction.py`, `belief/hand_trajectories.py` | new, Torch-free |
| `belief/deck_gameplay.py` | replay walk becomes a shared generator |
| `sim/search/deck_worlds.py` | `hands=`, `HandDraw`, fixed-world scoring |
| `training/loops/self_play.py`, `training/state/continuation.py` | setting, step, publish, save/restore |
| `experiments/hand_belief.py`, `experiments/reports/hand_belief.md` | new |
| Docs | `manabot/README.md` closed-decklist section, `manabot/backends/README.md`, `experiments/README.md`, `docs/engine.md` |
| Boundaries | `tests/test_package_boundaries.py`; no `__all__`, `PUBLIC_MODULES` unchanged |

### Docs written

Drafted in place before implementation (read these when implementing):

- `manabot/README.md` (`## Closed-decklist beliefs and search`, `### Learned opponent hand predictor`, `### Evidence, protocols, and limits`, `### Training and simulation ownership`)
- `manabot/backends/README.md` (`## Layout`, `### Inspection and belief`, `## The torch backend`)
- `experiments/README.md` (`### Conditional opponent hand belief experiment`)
- `docs/engine.md` (`### Closed-decklist hypotheses`: `Env.flat_mc_scores_fixed_world`)

## Absent and error states

- No hand predictor: native deal, scored as a fixed world.
- Predictor bound to another format or observation space, non-acting viewer,
  or memory-trained predictor on a memoryless `Env`: `ValueError` before any
  game.
- Root with hidden exile slots or a retained selection: native deal, counted.
- Hand failing the check or `materialize_sampled_hand`: world `infeasible`;
  all failing raises `EmptyDeckSupport`.
- Open-decklist or incomplete journal games: skipped by extraction.
- Fewer than `warmup_games`: metrics only.

## Viewer safety

Inputs are the viewer's observation and a caller-supplied deck; constraints
are the engine's viewer-safe projection. Tests: two games identical to the
viewer with different hidden opponent cards give byte-identical stored
inputs and identical samples; extraction reads the label last. No
credentials, network or telemetry; no `lf security-review`.

## Exclusions

- Open-decklist search stays as it is.
- Training on open or mixed-open games.
- Sideboard, library order, face-down exile and foretold contents stay with
  the native deal.
- No playing-strength claim; the experiment is exploratory, local, USD 0.

## What goes

- The inline replay loop in `extract_game_trajectory`.
- The private-only spelling of the encoder path in both policy files.
- The re-deal inside `closed_flat_mc_scores`.
- Nothing stored is rewritten.

## For review

- **Checkpoint layout** (persisted once shipped): own `opponent-hand-predictor/v1`
  writer, unprefixed encoder names plus `hand.` head. Alternative: prefix the
  encoder too (`encoder.*`) for a self-describing file; passed over because
  every name-keyed helper (binding, MLX mapping, Adam conversion) would need a
  prefix strip.
- **Covered-out roots use the native deal** rather than bearer-count floors.

## Passes

1. **Signal and encoder, Torch.** Built in `0f2aa0b08` and `75b2ce7a4`. [Held-out run](../experiments/reports/hand_belief.md) scored 1.9925 nats/hidden card against 2.2233 physical and 2.0033 shuffled, with 1,478/1,478 materializations. Keep late fusion.
2. **Search.** `flat_mc_scores_fixed_world` (Rust, debug nextest, rebuild),
   with a test that a forced opponent hand governs playouts. Add `hands=`,
   `HandDraw`, and `LearnedHandBelief` in `sim/search/deck_worlds.py` and
   `belief/hand_prediction.py`, reusing the count-only parser and draw loop
   from pass 1. Verify viewer safety, guards and determinism. Add the
   materialization counter and the `demo` subcommand in `experiments/hand_belief.py`.
   Deck proposals can retain publicly known off-format copies. Treat a
   branch that the format's hand axis cannot represent as a native deal,
   without discarding those copies.
3. **Self-play and continuation.** Setting, decoupled step, prefix-interned
   buffer, publish, save/restore; bit-identical-policy and deterministic-resume
   tests.
4. **MLX.** `encode_objects`, matched modules, Torch→MLX probability parity,
   cross-backend resume through the canonical Adam conversion; docs.

## Deferred findings

- **Serve open-decklist search with the predictor and share one replay pass
  with the deck belief in self-play.** Worth it only after pass 1 beats the
  physical deal; keep `HandBelief` shaped around (observation, deck,
  constraints) so it stays cheap.

## Demo

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run python -m experiments.hand_belief live --games 1200 --policy heuristic --steps 2000 --device mps
uv run python -m experiments.hand_belief demo --seed 7
```

`live` prints a table of held-out exact nats per hidden hand card (physical,
predictor, shuffled-observation) by turn bucket with paired bootstrap deltas
and the share of sampled worlds that materialized. `demo` prints one closed
TLA root: three sampled worlds, each with its deck summary, the uniform hand
and the predictor's hand, then per-action scores for both arms.

## Acceptance check

```sh
uv run python -m experiments.hand_belief live --games 64 --steps 50 --device cpu --out /tmp/hand-smoke
uv run --extra dev python -m pytest tests/belief/test_hand_prediction.py tests/sim/test_closed_deck_search.py tests/model/test_pinned_pilot.py -q
```

The first writes `hand_scores.json` with finite NLLs for all three arms and a
materialization share of 1.0; the second passes, including Torch→MLX
probability parity where MLX is installed.
