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

**No engine change is needed.** `hypothesize_decklist` marks its branch
`hypothesized_for = viewer` (`managym/src/known_decklist.rs:612`), which is
what `require_sampling_authority` checks (`managym/src/flow/search.rs:351`).
So on a hypothesized branch `hidden_hand_constraints_json(viewer)` and
`materialize_sampled_hand(viewer, constraints, hand, seed)` work as they do in
an open game. Probe over 6 random closed games, 228 decisions
(`/tmp/mtg545/probe3.py`): the root refuses constraints ("decklist closed");
hypothesizing the *true* opponent deck succeeded 228/228; the true hand
satisfied the branch's constraints 228/228; materializing it reproduced that
hand 228/228. Cost per world: 0.9 ms hypothesize, 1.8 ms materialize. An
earlier probe with `UniformDeckBelief` decks kept the viewer state hash and
ran `flat_mc_scores` on 38 of 40 re-dealt worlds; the other 2 raised a
`TypeError` that was not traced to the probe script or the engine, so pass 3
keeps a materialization-rate counter.

This gives training and inference one constraint path: the pool, known hand
cards, known library cards and hand size all come from
`hidden_hand_constraints_json` on a hypothesized branch. In training the deck
is the recorded true deck; in search it is the sampled one.

**The policy encoder has no separable trunk.** Torch's is private methods on
`ActorCritic` (`_gather_object_embeddings`, `_attend_objects`,
`backends/torch/policy.py:842,1010`); MLX's is inline in `forward_heads`
(`backends/mlx/policy.py:879-1050`). It yields per-object rows
`[B, N, D]` (N = 482 at TLA capacities), no pooled vector. `HandProbe`
(`backends/torch/decision_memory_probe.py:47`) is the precedent for a second
model that instantiates the whole class with its own weights. Decision memory
arrives through `Prepared.memory` when `ModelConfig.decision_memory` and the
`max_decision_*` capacities are set, so a model built on this encoder reads it
whenever enabled without code of its own.

**Observation rows are small enough to keep.** A single-row
`ObservationBatch.to_bytes()` is 2–9 kB (median 5 kB) at TLA capacities, and
`ObservationSelection` over stored single-row batches feeds `prepare`
directly (`manabot/policy/spans.py:177`, `policy/captured_observations.py`).

**Existing hand types fit.** `HandSample`, `validate_hand` and the
constraints JSON shape (`manabot/sim/search/sampling_receipt.py`) already
describe a sampled hand and its public constraints for open-decklist search.

## Design

### Model

`OpponentHandPredictor` = an encoder plus a card-scoring head.

- **Encoder.** Its own instance of the policy network class, built from an
  `ObservationSpace` and a `ModelConfig`, sharing no parameter, optimizer or
  gradient with the RL policy. Both backends gain one public method,
  `encode_objects(prepared) -> (rows [B, N, D], validity [B, N])`, which the
  policy forward then calls; this is the only change to policy code, and
  `tests/model/test_pinned_pilot.py` plus the parity check must stay green
  with no re-record. The actor, value and action heads of the predictor's
  instance are never trained or saved.
- **Head.** Sequential and order-agnostic, like the deck hypothesizer. For a
  partial hand `S`, the next hidden card is
  `p(c) ∝ avail_c(S) · exp(g(z, e_c, features_c))`, where `avail` is the
  constraint pool minus known-library and known-hand copies minus `S`; `z`
  pools the encoder rows (masked mean concatenated with the opponent player
  row); `e_c` is the encoder's own definition row for format card `c`, so an
  unseen card scores from its program; `features_c` are deck count, pool
  count, known-hand count and partial-hand count, plus count-weighted sums of
  `e` over the deck and over `S`. `g` is zero at initialization, so a fresh
  predictor **is** the physical deal it replaces.
- **Late fusion.** The deck enters the head, not the encoder: one encoder
  pass per root, then cheap head passes for every sampled deck and draw step.
- **Loss.** Rao-Blackwellized random-prefix cross-entropy over the hidden
  hand cards, reusing `sample_random_prefixes`.
- **Exact likelihood.** Hidden hands are small (≤ 7 in the probe), so held-out
  NLL is exact: a dynamic program over sub-multisets of the true hand, one
  batched head pass per state, capped at 512 states (beyond that, the
  multi-order bound the deck model uses).

Made for review, passed over: (a) writing `D` into the observation's
`decklists` rows and running the encoder per deck — richer attention between
deck and board, but K encoder passes per root and a hand-written "unseen"
column; (b) a one-shot Fisher noncentral hypergeometric tilt — exact density
and host-only sampling, but no within-hand correlation, against the
no-parametric-assumption direction of the deck model; (c) a native
`hypothesize_decklist(..., hand=)` — saves one branch clone (~1 ms) per world
at the price of Rust, bindings and a rebuild.

### Training data

`extract_hand_trajectory(game, cards, space, ...)` replays one completed
closed game (same admission as `extract_game_trajectory`: complete, closed,
two players, no interventions, in format). At each selected viewer decision,
in this order:

1. encode the viewer's observation with `encode_policy_batch(space, [obs])`
   (replay `Env` built with decision memory when the space has capacity);
2. `hypothesize_decklist(known_decklist(viewer), true_opponent_deck, seed)`
   and read `hidden_hand_constraints_json` on the branch;
3. only then read `hand_snapshot(opponent)` as the target.

A root is skipped when hypothesizing fails, the prompt is not sampleable, or
no hand card is hidden. A root stores observation bytes, deck counts,
constraint counts and the target counts on the format card axis.
`HandPredictionBuffer` is game-indexed and bounded (default 512 games × 8
roots per seat ≈ 40 MB), saved as pickle-free `.npz` for continuation.
The replay walk is shared with `extract_game_trajectory` as one generator in
`deck_gameplay.py`; each trainer keeps its own `JournalCursor`.

### Search

`manabot/belief/hand_prediction.py` (Torch-free) holds the `HandBelief`
protocol, `HandPredictionModel` protocol (`encode`, `next_card`), metadata,
`HandBeliefTraining`, the buffer and `LearnedHandBelief`. The sampling loop
is NumPy, written once; a backend only supplies probabilities.

`hypothesized_worlds(..., hands: HandBelief | None = None)` and
`closed_flat_mc_scores(..., hands=...)`: after a deck's branch opens, read
its constraints, draw one hand per world in one batch, `validate_hand`, and
re-deal with `materialize_sampled_hand`. `DeckWorld` records the `HandSample`.
Deck pooling weights are unchanged (the hand is drawn from its target). With
`hands=None` the native uniform deal stands; that is the physical baseline
arm, not a fallback.

### Checkpoint and continuation

One safetensors file, format `opponent-hand-predictor/v1`: encoder tensors
written and admitted through the existing policy container code (readings,
column names, definition keys, `model_interface`), head tensors under a
`hand.` prefix, header naming the format's card keys and identity. Header
read is framework-free. `load_hand_predictor(path, fmt)` in each backend.
Continuation adds `hand_belief*.{safetensors,json,npz}` to the expected files
when `SelfPlay.hand_belief` is set, beside the deck-belief files.

### Self-play

`SelfPlay.hand_belief: HandBeliefTraining | None` (requires recorded games).
Encoder config = the run's `ModelConfig` with `hidden_dim`, `attention_layers`
and `attention_heads` overridable (default 64 / 2 / 4) and the run's
`ObservationSpace`, so decision memory follows the run. The step mirrors
`deck_hypothesis_fit.step_from_games`: private NumPy RNG, forked framework
RNG, own optimizer, metrics under `hand_belief/` and `time/hand_belief`.

## Surfaces

| Surface | Change |
| --- | --- |
| `backends/{torch,mlx}/policy.py` | public `encode_objects`; forward unchanged in value |
| `backends/{torch,mlx}/hand_prediction.py`, `hand_prediction_fit.py` | new, matched; `backend.hand_prediction*` properties and `_FILES` entries |
| `belief/hand_prediction.py`, `belief/hand_trajectories.py` | new, Torch-free |
| `belief/deck_gameplay.py` | replay walk becomes a shared generator |
| `sim/search/deck_worlds.py` | `hands=` on worlds and scores; `DeckWorld.hand` |
| `training/loops/self_play.py`, `training/state/continuation.py` | `hand_belief` setting, step, publish, save/restore |
| `experiments/hand_belief.py`, `experiments/reports/hand_belief.md` | new; reuses `play_and_record_closed_games` |
| Docs | `manabot/README.md` closed-decklist section, `backends/README.md`, `experiments/README.md` |
| Boundaries | `tests/test_package_boundaries.py` entries; no `__all__`, `PUBLIC_MODULES` unchanged |

## Absent and error states

- No hand predictor: uniform deal, as today.
- Predictor bound to another format or observation space: `ValueError` at
  `LearnedHandBelief` construction, before any game.
- Sampled hand that fails `validate_hand` or `materialize_sampled_hand`: the
  world counts as `infeasible`; all worlds failing raises `EmptyDeckSupport`.
- Open-decklist or incomplete games in the journal: skipped by extraction.
- Fewer than `warmup_games` ingested: metrics only, no gradient step.

## Viewer safety

Model inputs are the viewer's own observation and a caller-supplied deck;
constraints are the engine's viewer-safe projection. Tests hold this:
two games identical to the viewer but with different hidden opponent cards
give byte-identical stored inputs and identical samples; extraction reads the
label last. No credentials, network or telemetry are touched; no
`lf security-review`.

## Exclusions

- Open-decklist search (`LearnedHandSampler`, `autoregressive-hand-counts/v1`)
  stays as it is, though the predictor could serve it.
- Training on open or mixed-open games; registered search players still
  require open decklists.
- Sideboard, library order, face-down exile and foretold contents stay with
  the native deal.
- No playing-strength claim; the experiment is exploratory, local, USD 0.

## What goes

- The inline replay loop in `extract_game_trajectory`, replaced by the shared
  walk.
- The private-only spelling of the encoder path in both policy files, once
  `encode_objects` names it.
- Nothing stored is rewritten: deck-hypothesizer checkpoints, buffers and
  `live_scores.json` keep loading.

## Passes

1. **Signal and encoder (could prove the plan wrong).** `encode_objects` in
   Torch with pinned-pilot green; Torch predictor, extraction, offline fit;
   `experiments.hand_belief live`. Shows: zero-initialized predictor equals
   the hypergeometric NLL exactly; after training, held-out exact nats per
   hidden card against the physical deal and the shuffled-observation
   control, by turn bucket. If the predictor does not beat the physical deal,
   the report says so and the encoder-per-deck design (a) is the next thing
   to try, not more head capacity.
2. **Search.** `hands=` in `deck_worlds`, `LearnedHandBelief`, viewer-safety
   and determinism tests, materialization-rate counter, `demo` subcommand.
3. **Self-play and continuation.** Setting, decoupled step, publish,
   save/restore; the bit-identical-policy and deterministic-resume tests the
   deck belief has.
4. **MLX.** `encode_objects`, matched modules, checkpoint parity test,
   cross-backend resume; docs.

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
