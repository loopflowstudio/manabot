# Manabot

Manabot is an open-source Magic: The Gathering environment and reinforcement learning research stack, released as two paired Python distributions at the same version (`0.3.2`, CPython 3.12–3.13):

- **`managym`** — a deterministic Rust rules engine with PyO3 bindings, vectorized rollout stepping, viewer-safe structured and native CSR tensor observations, snapshots and branching, format/decklist legality, exact replay, and the local **Academy** browser UI. Installs without Torch, Gymnasium, or Etude.
- **`manabot`** — the reference RL agent, policy/value network, self-play trainer, paired evaluation harness, and search/belief modules built on `managym`, launched and tracked with [Etude](https://github.com/loopflowstudio/etude).

Dependencies flow strictly one way: `managym.academy` → `managym` and `manabot` → `managym`. `managym` (including Academy) never imports `manabot` or Torch, and `manabot` never imports Academy. You can build an independent agent directly on `managym`, plug it into Academy to watch or play against it, or reuse individual `manabot` modules (policy input preparation, collection, evaluation) alongside your own code.

- [Driving managym](#driving-managym)
- [Contracts the code enforces](#contracts-the-code-enforces)
- [What manabot provides](#what-manabot-provides)
- [Current state](#current-state)
- [Repository map and guides](#repository-map-and-guides)
- [Development](#development)
- [Licence](#licence)

## Driving managym

Install the engine wheel alone (Linux x86-64 glibc 2.28+ or Apple Silicon macOS 14+, CPython 3.12–3.13; no Rust or Torch needed):

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: managym
uv run --no-project --python .venv/bin/python python -c 'import managym; print(managym.__version__, managym.world_identity())'
```

From a checkout (requires `uv` and a Rust toolchain):

```bash
uv sync --locked --python 3.13 --extra dev
uv run --extra play maturin develop --release --manifest-path managym/Cargo.toml --features python
```

### Single games, observations, and action spaces

Every card is defined as a Rust function in the engine's own rules types under `managym/cards/src/`. Between choices, the engine advances turn steps, priority, stack resolution, triggers, state-based actions, and forced single-action choices (`skip_trivial=True` by default) and yields only when a seat has at least two distinct legal actions.

```python
import managym

decks = [
    managym.Deck({"Mountain": 24, "Lightning Bolt": 16}).player(),
    managym.Deck({"Forest": 24, "Llanowar Elves": 16}).player(),
]
setup = managym.GameSetup(decks, decklists="closed")
env = managym.Env(seed=7, player_policies=("agent", "heuristic"))
obs, info = env.reset(setup)
while not env.is_game_over():
    actions = obs.action_space.actions  # variable-length legal offers (>= 2)
    obs, reward, terminated, truncated, info = env.step(0)
```

- **Per-seat players:** `player_policies` accepts any pair of `"agent"` (external caller), `"random"`, `"heuristic"`, or `"heuristic:<N>"` (capped to the first `N` legal actions). Default `("agent", "agent")` surfaces both seats' decisions to your loop.
- **Variable action spaces:** `obs.action_space` carries `action_space_type` (`ActionSpaceEnum`) and `actions` (`list[Action]`). Each `Action` exposes `action_type` (`ActionEnum`), `focus` (public object IDs the action acts on), `mode_index`, `ability_index`, `description`, and naming/payment fields. `step(index)` takes a positional index into the current `actions` list; semantic JSON `Command` execution is also exposed (`semantic_decision_frame_json`, `execute_semantic_command_json`).
- **Structured vs. native tensor observations:** `Observation` exposes typed Python views (`agent`, `opponent`, `agent_cards`, `agent_permanents`, `stack_objects`, `continuation`, `shared_effects`, `recent_events`, `decklists_closed`, plus `toJSON()` / `from_json()`). For neural policies, `managym` encodes observations directly into v11 CSR tables (`managym.ObservationBatch`) configured by `ObservationLimits` and `ObservationLayout`, and exposes schema metadata via `managym.observation_layout()`.
- **Card rules programs:** `managym.catalog_tokens()` and `managym.runtime_tokens()` export every catalog definition's typed rules-program token stream directly from the Rust definitions, alongside `record_vocabulary()` for hashed fact/effect names. Policies can read what a card does without hand-coded card features.

### Vectorized environments, snapshots, and branching

`VectorEnv` steps many games in parallel in Rust (releasing the GIL) and returns either Python `Observation` lists or packed v11 `ObservationBatch` tables. Finished slots park until reset or explicitly reloaded via `SlotLoad`.

```python
import managym

layout = managym.ObservationLayout(
    limits=managym.ObservationLimits(permanents_per_player=96, actions=64),
)
vec = managym.VectorEnv(num_envs=4, seed=0, threads=2)
decks = [
    managym.authored_deck_setup("tla-baseline-v1", key)
    for key in ("tla_red", "tla_white")
]
vec.reset_all(decks)
batch, rewards, terminated, truncated = vec.step_observation_batch(
    [0] * 4, layout, action_overflow="first-legal"
)
# batch.batch_size == 4; batch.action_counts gives legal action count per slot;
# batch.tables() maps each table name to (seat_grouped, offsets_bytes, values_bytes).
```

- **Buffered and isolated stepping:** for zero-copy training loops, bind outcome arrays once with `set_observation_layout(state, layout, action_overflow=...)`, then drive `reset_all_into_buffers` / `reset_each_into_buffers`, `step_into_buffers` (or `step_isolated_into_buffers` for per-slot fault isolation), `load_slots_into_buffers`, and `observation_rows()`.
- **Snapshots and counterfactuals:** `env.snapshot()` (or `vec.snapshot_slots(mask)`) returns an immutable `GameSnapshot` that restores across threads with `RestoreOptions.exact(...)`, `RestoreOptions.shuffle_libraries(seed, ...)` (Common Random Numbers preserving known library positions and hands), or `RestoreOptions.determinize(viewer, seed, ...)`. `env.edit_game_state(edits)` and the `RestoreOptions` constructors (`game_state_edits=...`) apply typed `GameStateEdit` mutations (create tokens, move permanents, set life/counters/damage/tap state) for board probes. `env.rollout_pool(...)` runs batched multi-world rollouts natively.

### Decklists, sets, and formats

```python
import managym

dl = managym.Decklist("24 Mountain\n16 Lightning Bolt\n", "burn.txt")
(admitted,) = managym.admit_decklists([("burn", dl)])   # DeckImport -> .deck.player()
tla_limited = managym.format.Limited.of_boosters(["tla"])   # 347 cards (includes TLE bonus sheet)
sealed = managym.format.BoosterCollation.of_set("tla", arena=True).open_sealed(seed=7)  # 84 cards
fdn_constructed = managym.format.Constructed.of_sets(["fdn"])  # 517 cards
```

`Decklist.read(path)` parses counted-line decklists (`Main`/`Sideboard` sections); `admit_decklists` and `check_decks` validate against the installed world without allocating a game; `managym.set_cards(sets)` queries cards by set code including reprints. `managym.format.BoosterCollation` opens realistic seeded paper or Arena packs (`open_packs`) and sealed pools (`open_sealed`) from per-set collation tables. `managym.format.Limited` and `managym.format.Constructed` enforce format legality both interactively (`Limited().build(CardPool(...))`) and as batched NumPy masks (`available(decks, pools=...)`, `legal(decks, pools=...)`) over the engine's `card_def_id` axis. See [docs/deck-building.md](docs/deck-building.md).

### Recording, replay, and statistics

```python
from pathlib import Path
import managym
from managym.recording import ScalarCapture, read_records
from managym.replay import walk

decks = [
    managym.Deck({"Mountain": 24, "Lightning Bolt": 16}).player(),
    managym.Deck({"Forest": 24, "Llanowar Elves": 16}).player(),
]
env = managym.Env(seed=7)
capture = ScalarCapture(seed=7, games_path=Path("games.jsonl"))
capture.reset(env, managym.GameSetup(decks, decklists="closed"))
while not env.is_game_over():
    capture.step(env, 0, annotation={"value": 0.0})
capture.close()

replay = walk(next(read_records(Path("games.jsonl"))))
decisions = list(replay)   # verifies every pre/post state digest natively
# replay.stop -> ReplayStop(status='complete', index=33, reason=None, winner=1)
```

`RecordedVectorEnv` wraps `VectorEnv` with the same recording options (`games_path`, `record_fraction`, `statistics_path`, `journal_path` for crash-durable per-call journals). `managym.statistics.CardPerformance` reduces native per-game card counts; `managym.export_arena` exports Arena-style logs; `managym academy replay games.jsonl` opens any recorded game in the browser. Full engine reference: [docs/engine.md](docs/engine.md), [docs/engine-python.md](docs/engine-python.md), [managym/README.md](managym/README.md), and the typed stub [managym/__init__.pyi](managym/__init__.pyi).

## Contracts the code enforces

- **One rules authority.** Only `managym` commits state transitions. Stale revisions fail closed (`SemanticError::StaleRevision`); neither `manabot` nor Academy patches state, invents legality, or re-derives visibility.
- **Forced decisions are played by the engine.** `skip_trivial=True` is on everywhere; choices among game-indistinguishable objects fold into one offer before the check, and every decision count excludes forced choices.
- **Observations are viewer-safe at the source.** `Observation::for_player` omits hidden hands, library orders, and closed opponent decklists (`GameSetup(..., decklists="closed")`) before encoding. Legal actions appear only in the chooser's view; viewer-equivalent states hash identically.
- **Identity is typed.** `ObjectId` names one appearance in one zone and invalidates on zone change; `CardId` follows the physical card; action indices live for one decision epoch. Checkpoints bind named policy inputs and card keys, so they keep loading as new cards are added.
- **Replay is exact and branching is a full clone.** Every recorded game regenerates deterministically from seed, setups, and actions with BLAKE3 state digests checked at each step; search forks clone the `Game` so source state is untouched.
- **Hidden information has one domain.** [`managym/src/possible_worlds.rs`](managym/src/possible_worlds.rs) owns the hidden-hand domain, `WorldQuery`, compatible-deal weights, and materialization (`Env.possible_world_space_json`, `Env.hypothesize_decklist`); `manabot.belief` owns probability models over it.

## What manabot provides

- **Published library surface:** `manabot` exposes 15 patch-compatible modules (`PUBLIC_MODULES` in [scripts/public_api.py](scripts/public_api.py), documented with a full training example in [manabot/README.md#library-api](manabot/README.md#library-api)): `ObservationSpace`, `Match`/`Reward`, `UniformDecks`, `ActorCritic`/`PolicyInference`, `save_checkpoint`/`load_checkpoint`, `evaluate_observation`, `open_collector`/`collect`/`RolloutBatch`, `AdmittedRollout`, `Prepared`/`reference_distribution`, `MemoryArchive`, and `GameErrorPolicy`. Package `__init__.py` files stay empty so inference children avoid importing Torch. PyTorch is the training, belief, and reference inference backend; Apple Silicon MLX ([manabot/backends/mlx.md](manabot/backends/mlx.md)) provides a forward-only Metal evaluation path over the same `Prepared` host contract and `.safetensors` checkpoints.
- **Policy input and network** ([docs/observation-and-model.md](docs/observation-and-model.md)): reads `managym`'s v11 CSR batches (`manabot.env.observation`), embeds visible objects plus card rules-program tokens via a GRU over `catalog_tokens()`, mixes valid tokens with live-token self-attention (`QK-RMSNorm`, `stream_norm`), scores variable legal actions through focus-object FiLM and a shared action head, and predicts categorical win/draw/loss value.
- **Evaluation** ([docs/evaluation.md](docs/evaluation.md)): compares agents on crossed paired deals (four legs per seeded deal swapping both decks and seats) through one vectorized runner (`manabot.eval.vector`), in-memory `managym.replay.walk` verification, and Etude `evaluating` / `statsdb`, scoring only terminal replay-verified games with uncertainty resampled over whole deals. Working anchors are the native `heuristic` (`native-v4`, ~4.4 µs/decision) and frozen checkpoints; head-to-head and anchor evaluations stay within a pinned arena, information boundary, and compute class. Scores never enter training.
- **Etude — experiment launching and tracking** ([docs/experiments.md](docs/experiments.md)): [Etude](https://github.com/loopflowstudio/etude) runs local and remote training (`uv run etude train ...`, `uv run etude launch ...`), checkpointed evaluation (`uv run etude eval ...`), and HTML reports (`uv run etude report ...`) with durable resume and digest-verified artifacts ([`experiments/data.manifest.json`](experiments/data.manifest.json), fetched via `uv run --extra artifacts python -m manabot.data fetch`).

### Academy

Academy ([docs/academy.md](docs/academy.md)) is a local browser UI for playing against a bot, watching bot-vs-bot matches, and stepping through recorded replays. It ships inside `managym[academy]` with no `manabot`, Torch, Node, or Rust required:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'
uv run --no-project managym academy
```

Run any external Python callable `(obs) -> int | probs`, `managym.policy.Policy` object, `managym.bots` entry point, or saved `PolicySpec` JSON directly from the CLI ([independent Python policies](docs/academy.md#independent-python-policies)):

```bash
uv run --no-project managym play --opponent ./my_bot.py:choose --decklists closed
uv run --no-project managym watch --bot1 ./my_bot.py:choose --bot2 heuristic
uv run --no-project managym academy replay games.jsonl
```

From a checkout, `./scripts/play` launches Academy with hot reload and local checkpoints.

### How a manabot learns

Self-play uses only terminal win/loss/draw outcome (no reward shaping) in a four-step iteration ([docs/learning.md](docs/learning.md), [docs/training-loop.md](docs/training-loop.md)):

1. **Play.** Step vectorized self-play streams in lockstep with both seats learning by default (`batch_closure="complete-games"`, or opt-in `"exact-quota"`).
2. **Assign credit.** Compute per-decision same-seat GAE advantages and categorical win/draw/loss value targets from the game outcome.
3. **Filter.** Keep only rows with the largest advantages (`advantage_quantile=0.75`, `min_advantage=0.01`).
4. **Update.** Run clipped damped policy gradient regularized toward both the behavior policy and a fixed action-type-uniform reference policy, plus policy-logit z-loss (`1e-4`), then discard the batch.

### Beside the loop

These modules run end to end and are outside the self-play training loop today:

- **Search players** (`manabot/sim/search`, `managym.search`): flat Monte Carlo, determinized PUCT (`determinized_puct`, `agent_puct`), and `LocalUpdateTeacher` (`local_update`, regularized rollout update over determinized worlds with replayable receipts; registered search players require open decklists; see [manabot/README.md#local-update-search](manabot/README.md#local-update-search)).
- **Beliefs** (`manabot/belief`): `AutoregressiveBeliefSampler` over `PossibleWorldSpace` for open-decklist hidden hands, plus closed-decklist opponent deck and hand models (`UniformDeckBelief`, EM `MixtureDeckBelief`, `LearnedDeckBelief` / `OpponentDeckHypothesizer`, `LearnedHandBelief` / `OpponentHandPredictor`, and `closed_flat_mc_scores`; see [manabot/README.md#closed-decklist-beliefs-and-search](manabot/README.md#closed-decklist-beliefs-and-search)).
- **LLM players** ([docs/evaluation.md](docs/evaluation.md)): read viewer-safe text observations and submit Commands through the same rules authority.

## Current state

- **Card and set coverage:** `1,569` deck-eligible cards (`1,726` total catalog definitions including back faces, tokens, meld results, emblems, and rules fixtures) across `142` first-printing set files under `managym/cards/src/`. Major sets:
  - **TLA** (*Avatar: The Last Airbender*): `286` `tla` + `114` `tle` cards (`347` in `Limited.of_boosters(["tla"])`, including TLE Source Material).
  - **FDN** (*Foundations*): `517` `fdn` + `16` `spg` cards (`286` in `Limited.of_boosters(["fdn"])`: 276 Play Booster cards + 10 Special Guests).
  - **FRA** (*Reality Fracture*): `Limited.of_boosters(["fra"])` includes all 285 main-set cards and 10 Special Guests (295 total).
  - **VOW** (*Innistrad: Crimson Vow*): `179` `vow` cards (in progress).
  - **Comprehensive Rules ledger** ([`managym/tests/fixtures/cr_examples.jsonl`](managym/tests/fixtures/cr_examples.jsonl), 278 worked examples from the 2026-11-06 CR): `138` tested, `84` needing unimplemented mechanics, `56` out-of-scope (multiplayer, table procedure, casual variants).
- **Standing training recipe (`tla-v3`):** defined in [manabot/recipes/tla_trophy.py](manabot/recipes/tla_trophy.py) (promotion ledger and guards in [manabot/recipes/tla_trophy.md](manabot/recipes/tla_trophy.md)). Closed-decklist two-seat self-play over 7,859 TLA Premier Draft trophy pools (873 disjoint holdout pools), policy input v11 (`max_facts=2048`, `max_actions=64` with `first-legal` overflow), `w384l8` (`hidden_dim=384`, 8 attention layers, 6×64 heads, FFN 1,536, ~25.3M parameters), `QK-RMSNorm`, `stream_norm`, `focus_film`, policy-logit z-loss `1e-4`, damped policy learning (`tau_scale=0.1`, 1 epoch, `minibatch_rows=256`, 256 streams), `bf16` on CUDA and `float32` on CPU and MPS.

### Scale

Training scale is measured in **learner decisions** (excluding forced single-action choices). All tested levers and verdicts live in [experiments/ledger.tsv](experiments/ledger.tsv); the active research agenda is in [manabot/RESEARCH.md](manabot/RESEARCH.md).

- **TLA `tla-v1` `LARGE` (`w160l8`, 2,000 updates, ~514k games, 95.5M learner transitions, $7.76 on 2-slot Colab L4):** `89.0%` vs `native-v3` heuristic, `65.6%` vs the stronger `native-v4` heuristic, and `61.2%` head-to-head over `w64` at u2000 (`58.1%` at equal active time). Serves as the standing anchor and kickstart teacher.
- **TLA `tla-v2` (`w160l8` 8-aligned `5×32` `bf16`, fused Adam, `minibatch_rows=256`, 2 epochs):** beat `tla-v1` `54.69% ± 3.23` at u400 in `1.38` fewer active hours (`8.85 h` vs `10.23 h`), scoring `50.55% ± 2.93` vs `native-v4`.
- **TLA `tla-v3` (`w384l8`, QK-RMSNorm, logit z-loss, 1 epoch):** promoted directly from exploratory `w384l8` screens (`46.1% ± 6.5` vs `w160l8@u2000` by u800 in the L4 scaling screen); direct `tla-v3` vs `tla-v2` equal-time verification and full-run guards are pending.
- **Multi-set screen (FDN+TLA, exploratory single-seed, 800 updates, $14.86 on 2-slot L4):** kickstarted joint `w160l8` scored `64.4%` vs `native-v4` on held-out FDN and `62.3%` on TLA (`80.3%` H2H over FDN-only on TLA; `47.0%` on FDN at unequal 65/35 exposure).
- **Prior scale reference:** on the earlier 10-deck Elemental world, MTG-183 (`w64l2`) trained for `331.2M` learner decisions across both seats (`1,248` Elo vs `1,000` heuristic anchor).

### Known gaps

- **Pending `tla-v3` verification:** direct head-to-head comparison against `tla-v2` at equal active L4 hours and full-run guard measurements ([tla_trophy.md](manabot/recipes/tla_trophy.md)).
- **Multi-set retention:** balanced-exposure, multi-seed joint training across sets is open ([manabot/RESEARCH.md](manabot/RESEARCH.md)).
- **Deckbuilding and drafting:** `managym.format` provides realistic booster pack collation (`BoosterCollation`), legality checks, and array action masks, but no agent in the repository drafts or builds decks yet.
- **Search and belief strength:** both run end to end (open and closed decklists) without a demonstrated matched-compute win over raw policy yet.
- **Observation capacity limits:** rare extreme token/trigger boards exceed the TLA recipe's bounds (`max_permanents_per_player=96`, `max_stack_objects=32`; ~0.02% of games in the FDN stress test); engine defaults allow up to `256` permanents per player.
- **Out of scope:** multiplayer / Commander, natural-language / LLM legality authority, and broad eternal-format legality.

## Repository map and guides

| Path | What it covers |
| --- | --- |
| `managym/` | Rust rules engine (`src/`, `state/`, `cards/`), PyO3 bindings, `managym.academy` ([managym/README.md](managym/README.md), [managym/__init__.pyi](managym/__init__.pyi)) |
| `manabot/` | Published library API, Torch training/inference backend, MLX Metal evaluation forward, self-play recipes, search, beliefs, evaluation ([manabot/README.md](manabot/README.md), [manabot/RESEARCH.md](manabot/RESEARCH.md)) |
| `experiments/` | Etude experiment modules, reports, [experiment ledger](experiments/ledger.tsv), [artifact manifest](experiments/data.manifest.json) |
| `academy/ui/`, `protocol/` | Svelte frontend source for Academy and its [wire protocol](protocol/experience-protocol-v1.md) |
| `docs/` | Deep guides: [engine](docs/engine.md), [engine-python](docs/engine-python.md), [deck-building](docs/deck-building.md), [observation-and-model](docs/observation-and-model.md), [learning](docs/learning.md), [training-loop](docs/training-loop.md), [training](docs/training.md), [evaluation](docs/evaluation.md), [experiments](docs/experiments.md), [academy](docs/academy.md), [development](docs/development.md) |

## Development

Read [TESTING.md](TESTING.md) before running checks (never induce artificial load). Contributor and agent rules live in [AGENTS.md](AGENTS.md).

```bash
# Rust (CI runs cargo test in debug)
cd managym && cargo fmt --all -- --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test && cd ..

# Python tests, published API check, and 2-update CPU smoke
uv run --extra dev pytest tests/
uv run python scripts/public_api.py check
uv run etude train manabot/recipes/local.py
```

## Licence

Manabot is licensed under the [MIT licence](LICENSE).

Manabot is an independent research project and unofficial Fan Content
permitted under the Wizards of the Coast
[Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy).
Not approved or endorsed by Wizards. Magic: The Gathering and its card names
are property of Wizards of the Coast LLC.
