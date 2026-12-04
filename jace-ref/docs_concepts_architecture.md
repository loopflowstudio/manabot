# Architecture

Magic: The Gathering poses three coupled difficulties for reinforcement
learning. The card pool spans thousands of distinct cards and grows with every
new set. Games have hidden information in hands, libraries, and closed opponent
decklists. In Limited formats, decisions also span three distinct stages:
drafting from unseen boosters, building a legal 40-card deck, and playing out
the games.

jace addresses all three with one architectural thesis: **every model reads
cards through a shared program-reading card encoder, feeding a format-agnostic
gameplay self-play core, with Limited plugging in as the flagship end-to-end
benchmark.** No model uses per-card IDs, fixed card output heads, or human usage
statistics. Because cards are represented strictly by their executable `managym`
rules programs, policies and value estimators transfer across unseen cards,
sets, and formats from mechanics alone.

## How the system works end to end

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-flow-dark.svg">
  <img alt="End-to-end data and model flow across jace packages." src="../assets/architecture-flow-light.svg">
</picture>

Data, card vectors, trajectories, weights, and checkpoints move through four
connected layers.

### 1. Representation layer

`managym` compiles every deck-eligible card into a token sequence describing its
rules program (`jace.data.catalog`, `program_tokens`). During gameplay training,
`ActorCritic` encodes the active catalog once per epoch through a packed-GRU
program encoder instead of re-encoding cards at every decision step, keeping
observation cost bounded as curricula expand across hundreds of cards.

`jace.cards` stays a zero-engine leaf for card identities, pools, decks, and
rarities. Pure-tensor belief and matchup models (`jace.belief.embeddings`) read
fixed `CardTable` buffers through the `CardVectors` protocol and
permutation-invariant `CardSetEncoder` layers with zero per-card ID parameters.

### 2. Format-agnostic gameplay self-play core

Gameplay self-play makes no assumptions about how a deck was produced. Any legal
deck source works, from the 10-deck lab to cached 17Lands decks or constructed
decks.

- **Policy and critic (`jace.policy`, `jace.collect.agent`).** `jace.policy`
  owns Jace's v11 `PolicyNet` directly on `managym.ObservationBatch` and
  `jace.cards.packed_gru` (scoring legal moves through a FiLM-conditioned action
  head and estimating outcomes with a 3-class Win/Draw/Loss critic, with exact
  `.safetensors` weight parity for existing checkpoints). `jace.collect.agent`
  still wires the training/collector factory through `jace.manabot_seam` while
  collection migrates onto `managym.VectorEnv`.
- **Parallel collection (`jace.collect`).** Persistent CPU worker processes
  (`MultiProcessCollector`) or local collectors (`LocalShardedCollector`) play
  complete games under a frozen behavior snapshot, isolate per-game engine
  errors, and pack trajectories (including compact decision-memory archives)
  back to the learner.
- **Pure-tensor learner (`jace.rl`).** `jace.rl.loop` feeds collected
  trajectories into pure PyTorch/NumPy RL routines: undiscounted WDL GAE
  (`gae_wdl`), top-fraction advantage filtering (`top_fraction`), and the
  Ataraxos dual-KL damped objective (`damped_policy_loss`) over length-bucketed
  minibatches.
- **Opponent diversity and intervention (`jace.rl.pool`, `jace.forks`).**
  `SnapshotPool` keeps a bounded FIFO ring of CPU checkpoints and pairs seats by
  even-odds EMA win rate so self-play avoids cyclic forgetting. When a policy
  collapses onto a low-entropy habit (such as attacking blindly every turn),
  `jace.forks` clones exact `managym` states (`env.clone_env()`), runs batched
  counterfactual playouts over alternative actions, and adds pairwise
  cross-entropy supervision.

See [Gameplay RL](gameplay-rl.md) for the loss equations, schedules, and
curriculum details.

### 3. Closed-decklist belief, Turn-0 equity, and local search

Real Magic games hide the opponent's hand, library, and decklist. jace splits
hidden-information inference from engine search across two layers:

- **Pure-tensor belief and `V_0` (`jace.belief`).** `FormatPrior` and
  `BayesianDeckPoolPrior` compute a legal deck-copy prior strictly from training
  decks. `BeliefNet` refines that prior from public board signals and a
  multi-turn `BeliefHistoryBuffer` (public events and earlier beliefs with
  sinusoidal recency encoding). `project_belief_overrides` projects interactive
  pin/exclude/multiplier edits onto the legal deck/hand simplex, and
  `MatchupPredictor` (`V_0`) predicts pre-game win equity for Turn-0 mulligan
  comparison. During self-play, `--belief-stream` (`jace.train.belief_stream`)
  replays recorded games incrementally to train `BeliefNet` and `V_0` decoupled
  from policy gradients (`--belief-aux-weight 0.0`).
- **Confidence-gated local search (`jace.forks.search`, `jace.forks.arena`).**
  `SearchPlayer` maintains a per-game `BeliefHistoryBuffer`, auto-pins publicly
  revealed opponent hand cards, samples legal opponent worlds, and runs
  horizon-bounded playouts under the policy. Setting `confidence_skip_prob=0.98`
  skips rollouts on near-certain moves (cutting median latency while preserving
  strength), and optional `prior_alpha` adds MMD KL regularization toward the
  policy prior.

### 4. Scientific evaluation, Studio, and provenance

Opening hands, mana screw, and play/draw order introduce large single-game
variance. `jace.eval` and `jace.studio` separate real policy gains from deal
noise:

- **Unified players and mirrored deals (`jace.eval.players`, `jace.eval.deals`,
  `jace.eval.parallel`).** Every built-in bot, checkpoint, or ensemble resolves
  through one player registry and plays two mirrored legs per deal (identical
  decklists and shuffles, swapped seats) on held-out CRC-32 decks.
- **Adaptive judging, Arena, and puzzles (`jace.train.harness`,
  `jace.eval.arena`, `jace.eval.puzzles`, `jace.eval.forensics`,
  `jace.eval.diffs`).** Sequential stages (`100 -> 200 -> 500` deals) stop early
  on clear separations, Bradley-Terry Arena tracks Elo across checkpoints and
  search budgets, tactical puzzles test exact spots, and forensics plus probe
  diffs catch behavioral drift.
- **Jace Studio (`jace.studio`, `web/`).** A local FastAPI + DuckDB + React
  workbench indexes runs and replays, serves Tabletop game inspection with
  history-aware `BeliefNet` inference, an interactive Belief Editor drawer,
  98%-gated local search by default, Turn-0 `V_0` keep/mulligan strips, and
  Arena/Puzzle benchmark dashboards.
- **Plain-file run storage (`jace.storage`).** Gameplay runs write
  Academy-compatible `.safetensors` checkpoints, `.policy.json` specs, replays,
  and atomically renamed `resume-state.pt` bundles so preempted local or Colab
  runs resume cleanly at `iteration + 1`.

See [Evaluation](evaluation.md) and [Run records](../reference/run-records.md)
for the exact protocols and file layouts.

### 5. Limited extension (Phase B)

Phase B has not started yet. It will extend jace into an end-to-end draft,
deck-building, and play loop on the same packed-GRU program-token representation
(with separate per-task projection heads) and gameplay engine, so self-play win
rates feed back into drafting and deck building. See
[Limited models](limited-models.md).

## Architectural boundaries and why they exist

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/modules-dark.svg">
  <img alt="Package layers of jace and the managym/manabot import seam." src="../assets/modules-light.svg">
</picture>

jace organizes its packages into a strict downward DAG (and right-to-left within
a row). Four seams do most of the structural work:

- **Pure-tensor RL and belief math stay engine-free (`jace.rl`,
  `jace.belief`).** Every module in `jace.belief`, and every module in `jace.rl`
  except `loop.py`, uses only PyTorch and NumPy with zero `managym`, `manabot`,
  or `jace.collect` imports. Separating math from the simulator keeps credit
  assignment, losses, belief inference, and override projection fast to test on
  synthetic tensors and reusable across formats.
- **Separate `managym` and `manabot` import boundaries.** Only
  `src/jace/manabot_seam.py` imports upstream `manabot`, and upstream training
  loops or learner recipes are never imported. Direct `managym` imports stay
  inside designated engine-facing layers (`data.catalog`, `policy`, `rl.loop`,
  `collect`, `eval`, `forks`, `storage.gameplay`, `studio`, `train`), keeping
  pure math and non-RL code decoupled from upstream `manabot`.
- **Leaf packages never depend on higher orchestration.** Leaf packages
  (`modules`, `cards`, `data`, `storage.pretrain`) cannot import higher layers
  or `manabot_seam`; `jace.collect` cannot import `eval`, `forks`, or `train`;
  and nothing outside `jace.train` may import `jace.train`.
- **State machines and storage have single owners.** Each stateful component
  (run locking, historical snapshot ring, and spawned worker pool) is owned by
  one module, and disk artifacts are written atomically with hash verification
  so evaluation and resume never read half-written state.

For the package directory table, CLI entry points, and state-machine ownership
map, see [Contributing](../contributing/README.md).
