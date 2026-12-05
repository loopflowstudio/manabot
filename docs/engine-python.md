# Install the rules engine

For an unpublished candidate, install the local wheels using
[Build and verify](development.md#build-and-verify). The PyPI commands below
apply after the paired release is published.

Install `managym` in a fresh directory outside the repository:

```bash
mkdir managym-example
cd managym-example
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: managym
uv run --no-project --python .venv/bin/python python -c 'import managym; print(managym.__version__, managym.world_identity())'
```

The last command prints the engine version (`managym.__version__`) and card
digest, both read directly from the compiled extension without requiring
installed package metadata. The `managym` distribution contains the compiled
engine and its Python API. It installs without Torch, Gymnasium, Etude or the
training CLI. NumPy supports native observation buffers; Pydantic supports the
structured decision API. No Rust compiler is needed when installing a wheel.

To play in the browser instead of from Python, install the `academy` extra and
run `uv run --no-project managym academy` ([running Academy](academy.md#running-academy)); it adds
FastAPI and Uvicorn and still needs no manabot or Torch.

Supported wheels target ordinary CPython 3.12 and 3.13 on Linux x86-64 with
glibc 2.28+ and Apple Silicon macOS 14+. To use 3.12, change the environment
creation command to `uv venv --python 3.12`. Free-threaded Python, Windows,
Intel Mac, Linux ARM and musl are outside this wheel matrix. If installation
reports no matching distribution, check Python, architecture and platform.
`--only-binary :all:` prevents an unexpected source build; building from the
source archive requires Rust and a C linker.

Save this as `play.py` in the example directory:

```python
import managym

game = managym.Env(seed=42)
observation, info = game.reset([
    managym.authored_deck_setup("tla-baseline-v1", key)
    for key in ("tla_red", "tla_white")
])
observation, reward, terminated, truncated, info = game.step(0)
print("chooser:", game.current_agent_index())
print("game over:", terminated or truncated)
```

Reset starts before turn one. Each seat can keep or mulligan. After both seats
declare, those taking a mulligan redraw and privately choose cards for the
bottom of their library, deepest first. After both keep, each can put eligible
cards from their opening hand onto the battlefield in any order. Finishing
passes that opportunity to the next seat. A snapshot taken between bottom
selections restores the chooser, the remaining offers and each viewer’s
knowledge of the cards already placed.

The experimental Scene input shows how many mulligans each player has
declared and whether they have kept. The bottom-card prompt gives
the number of placements still due. Each bottom or pregame entry offer points
to its card in the chooser's hand. A remembered library card has a rank
counted from the top. The chooser retains that private order into turn one.
Scene can stack interchangeable cards that have no individual binding. Each
stack carries a count. The remaining disclosed cards form one pool per owner,
with one entry per printing across the hidden zones. Known hand and library
cards are accounted for once, including during live inspection. In a closed
game, the viewer sees their own pool and any facts learned about the opponent
during play.

Both players’ observations expose public player counters through
`player.counters`, keyed by kind (for example, `"poison"`). Ten poison
counters cause a loss at the next state-based check unless the player is
protected. Both indexed and semantic steps report the losing seat’s reason under
`p0_loss_reason` or `p1_loss_reason`. When several causes apply to a seat,
the reported reason is the first applicable one in the order `deck_empty`,
`life_total`, `poison`. A simultaneous loss by both seats is a draw.
A resolving Demonic Pact loss reports `instructed_loss`. Maze's End sets
`winner_index` directly when its controller has ten differently named Gates
after searching. Herald of Eternal Dawn prevents its controller’s loss and
an opponent’s explicit win. Play continues when either instruction is prevented.

Run `uv run --no-project --python .venv/bin/python play.py`. It starts a game
from two bundled decks and executes the first legal action, then prints the
next chooser and whether the game ended. Both seats' choices belong to the
caller. To play against a built-in without installing `manabot`, construct
`managym.Env(seed=42, player_policies=("agent", "heuristic"))`; `agent` is an
external human, model or tool, while `random` and `heuristic` choose natively.
The same tuple works with `managym.VectorEnv`. Either seat may be external.
For two built-ins, reset constructs the game and each `game.step()` advances
one decision; a vector uses `games.step([-1, ...])`. See
[per-seat players](engine.md#per-seat-players) for rewards,
terminal reset and Command stepping.
Forced single-action decisions are skipped by default. See the
[engine guide](engine.md#choosing-a-python-api) for complete games, batches,
reset behavior, Commands and hidden-information boundaries, and
[encoded observations](engine.md#encoded-observations) for reading the native
arrays by column name and joining card definition IDs.

In a viewer observation, `card.cast_permissions` lists the grants on that
visible card, including grants the player cannot currently afford.
`player.spent_graveyard_types` lists each granting permanent's public ID and
the permanent type already played through it this turn. It stays available
when the graveyard is empty. Use the current action space to choose a cast.

## Collect in-game statistics

Give a capture a private statistics file to count every game, independently of
record sampling. It enables the native counters before reset and drains them
at game boundaries and close:

```python
from pathlib import Path
import managym
from managym.recording import ScalarCapture
from managym.statistics import CardPerformance, read_statistics

game = managym.Env(seed=42)
capture = ScalarCapture(seed=42, statistics_path=Path("statistics/worker.jsonl"))
players = [managym.PlayerConfig(str(seat), {"Mountain": 12}) for seat in (0, 1)]
capture.reset(game, players)
while not game.is_game_over():
    capture.step(game, 0)
capture.close()
performance = CardPerformance()
print(performance.from_statistics(read_statistics(Path("statistics"))))
print(performance.excluded_games)
```

The same `statistics_path` option works on `RecordedVectorEnv`. Use one file per
producer. Rows carry the card digest and the capture's `context` labels at the
game's end, so a table can be split by run, update or cell; they use mode 0600, flush at each game boundary
and fsync at close. The reader accepts a file or directory and ignores a torn
last line. A game that keeps playing after a raised failure still writes its
terminal row. Partial summaries from replaced or closed games are counted in
`excluded_games` and excluded from the table. These private every-game rows
never join audited evaluation populations automatically.

For low-level counters without a capture, enable statistics before the first
reset and own the drain yourself:

```python
import managym

game = managym.Env(seed=42)
game.enable_statistics()
players = [
    managym.authored_deck_setup("tla-baseline-v1", key)
    for key in ("tla_red", "tla_white")
]
observation, info = game.reset(players)
observation, reward, terminated, truncated, info = game.step(0)
print(game.statistics())
```

The typed summary describes this game's native seats, seed, generation,
completion and winner, alongside per-card counts. It counts opening and deck
copies, actual library draws (including redraws), nontrivial opportunities and
selections, and completed resolutions. Opportunities and selections count each
definition once per chooser and committed nontrivial decision, even when several
copies occur among its options. Tutors and returns to hand are not
library draws. A focused card identifies the choice's subject; it does not
establish that the card caused the eventual outcome. Rejected or stale Commands
contribute no committed choice. Missing historical exposure is unavailable,
not an observed zero.

Statistics default off. `enable_statistics()` must precede reset; enabling it
partway through a game fails rather than presenting incomplete counts as a full
game. `statistics()` reads the current summary without consuming it; disabled
or uninitialized statistics report unavailable. `take_statistics()` drains
summaries of completed or replaced generations. Replacing an unfinished game
retains a partial summary, never a fabricated result. The same enable/read/drain
methods apply to `VectorEnv`, with each summary identifying its stream and game
generation. Drain regularly: queued summaries accumulate until consumed.

Native counters require neither detailed recording nor replay and do not
enable card/exposure history capture. Direct Env calls perform no file writes;
a capture with `statistics_path` owns the drain and persists summaries. Counter storage grows
with encountered card definitions and physical copies, rather than decisions;
generated copies can still grow during a game. The Env's existing action trace
remains independent, so this is not a constant-memory promise for the whole
Env. Statistics and private recording can be enabled separately or together;
neither changes actions, seeds or legal choices.

These summaries include private deck facts; do not expose them as Academy viewer
data. Persist summaries yourself when needed. An interrupted process can lose its
in-memory counts; label the last saved summary partial and report the gap.
Counts alone cannot reconstruct a game; [record the games](#record-games) to
ask questions the counters do not answer. Live summaries also do not replace
replay verification for audited evaluation: manabot retains its replay-passed
eligibility rules and participant mapping when exporting Etude statistics.

## Record games

Wrap every mutation from the first reset onward in a capture, give it a file,
and each finished game becomes one row:

```python
from pathlib import Path

import managym
from managym.recording import ScalarCapture

game = managym.Env(seed=7)
capture = ScalarCapture(seed=7, games_path=Path("games.jsonl"))
players = [
    managym.authored_deck_setup("tla-baseline-v1", key)
    for key in ("tla_red", "tla_white")
]
capture.reset(game, players)
while not game.is_game_over():
    capture.step(game, 0, annotation={"value": 0.31})
capture.close()
```

```bash
uv run --no-project managym academy replay games.jsonl
```

Academy opens in **Replay** at the game's first decision. Each step shows the
board, the legal actions and the one chosen, with "Value 0.3100" beside it and
"not retained" for the probabilities this loop did not supply
([Open a replay directly](academy.md#open-a-replay-directly)).

A record holds what is needed to play the game again: the seed, both players'
setups, the world and build that played it, each committed action with the
state digest read before it, and how the game ended. It stores no boards.
Anything that shows or counts a game re-executes it with managym and checks
every digest, so a record is small and cannot disagree with the engine. The
same record serves training, evaluation and your own loop.

Keep the capture's seed and trivial-decision setting equal to the Env's, and
use the capture for every later mutation; a direct Env call leaves the record
behind. Call `capture.reset` again to start the next game in the same file.
Recording changes no action, seed, legal choice or outcome, and does not enable
statistics; add `statistics_path` to collect those independently.

| Option | Meaning |
|---|---|
| `games_path` | File that receives one row per finished game. Without it nothing is written at game end. Give each vector its own file. |
| `record_fraction` | Share of games to record, `1.0` by default. A game is selected at reset from its seed and stream, never from engine or policy randomness, so the same run selects the same games. An unselected game costs no extra native read. |
| `statistics_path` | Private native summaries for every game, independent of record selection. |
| `journal_path` | [Durable journal](#keep-a-durable-journal) of the game in progress. When supplied before reset, it records digests and annotations at the default fraction, without requiring a games file. A journal enabled mid-game keeps diagnostic inputs for that root and starts full recording at the next root. Set `record_fraction=0` for diagnostic cursors without digest reads. |
| `context` | Your own labels (run, update, attempt), kept with every row and never shown to an Academy viewer. |

`annotation` is optional per step and says what the chooser knew:
`probabilities` (one per legal action, in offer order), `value`, `update` and
`extra` for anything else JSON can hold. Academy shows the first three and
marks an absent one "not retained"; it never recomputes them.

For native batches, `managym.recording.RecordedVectorEnv` owns its `VectorEnv`
and takes the same options. Construct it with `num_envs`, `seed` and
optionally `threads`. Use `reset_all(players)` and `step(actions)` or the
buffered methods, and pass `annotations=` with one entry (or `None`) per
stream. One vector writes to the supplied `games_path` and uses one journal
cursor at any thread count. Use `stream_offset` when several independent
vectors need distinct stream identities. A game recorded from a batch opens
exactly like a scalar one.

To reopen buffered streams at saved game seeds or per-slot policies, call
`reset_each_into_buffers(setups, seeds=seeds, player_policies=policies)` after
binding the buffers. Pass one setup, and optionally one seed and one two-seat
policy pair, per slot in stream order; an omitted `player_policies` uses the
`VectorEnv`'s default pair. This can be the first reset.
The next game in each stream advances from its supplied seed by the normal
stride. Replay the committed actions to reach a saved decision. When slots hold
different policy pairs, each stream's `GameInputs` records `player_policies`
whenever it differs from the record's default, and single-game records written
from a slot carry that slot's pair.

An isolated native failure ends its own slot. In a vector snapshot or journal,
that game's ending carries a `failure` with the operation (`reset` or `step`),
error class and any native traceback. Failed steps also retain the attempted
action and its frame. Diagnostic snapshots keep failures even for games
outside the recording sample. Single-game rows, including those returned by
`take_slot_record(slot)`, put the operation, error and traceback at the top
level of the record.

`capture.close()` writes each selected game still in progress as
**interrupted**, with the reason, and syncs the file. Rows written at game end
are flushed but not synced, so a process that is killed can lose its most
recent rows and its games in progress; the journal below is for that case.

### Read and re-execute a record

```python
from pathlib import Path

from managym.recording import read_records
from managym.replay import walk

record = next(read_records(Path("games.jsonl")))
replay = walk(record)
for decision in replay:
    offered = decision.observation.action_space.actions
    print(decision.index, offered[decision.chosen].action_type, decision.annotation)
print(replay.stop)   # complete, winner 0
```

`read_records` takes a file or a directory of them and yields one `GameRecord`
per game, including each stream of a vector snapshot or journal.
`read_record(path)` reads exactly one row or projected journal and keeps all its
streams together for failure reproduction. `walk` plays the game in a scalar `Env` and
yields each decision only after its digest matched. For a record with a native
built-in seat (including `"heuristic:<N>"`), `walk` recomputes the built-in
turns between recorded external actions and checks the next surfaced digest and
final digest. Because `Env.reset`, `Env.step` and `Env.state_digest` release
the Python GIL, independent `walk` calls run concurrently across worker
threads. It ends with a typed
`stop`:

| Stop | Meaning |
|---|---|
| `complete` | Every action replayed and the final digest matched; the winner is the recorded one. |
| `interrupted` | The recording ended before the game did. The decisions before it are verified; there is no winner. |
| `diverged` | At this index the digest differed, the recorded action was not offered, or the engine raised. Nothing after it is produced. |

`walk(record, capture_choices=True)` also collects the published choices
from both seats, including choices made during native opening and settlement.
After traversing the record, `replay.choices()` returns the acting seat and
selected action index for each choice in execution order. The stop index uses
the offsets in the source record's action list. For live scalar games,
`Env.enable_choice_capture()` before reset enables the same log, read through
`Env.committed_choices()`.

A failed reset walks an empty verified prefix and stops at index zero. A
failed step walks up to the last committed action. Diagnostic replay through
`replay_failure_inputs` attempts the failed call with the recorded seat
policies. The command-line replay checks the whole record for failed or pending
calls, including failures in later slots of a vector journal.

Statistics, the Arena-style export and Academy read games through `walk`, so
they agree on where a game stops. The bounded command-line replay also uses
this walker for game history:

```bash
uv run --no-project --python .venv/bin/python python -m managym.replay games.jsonl --seconds 30
```

Add `--statistics` to print the replayed game's `terminal`, `winner` and
per-card counts, reduced from the walker's verified card facts (the same
counts as the [native counters](#collect-in-game-statistics)); for a game that
stopped early these describe the replayed prefix, never the original unknown
outcome. Reproducing a failed or pending call prints the full native summary
instead, with seed, stream and generation.

A record opens only in the world that played it. A different world or card
content is refused, and the message names the recorded and the running
managym version, world and engine digest, so you know which build to install:

```text
record world or cards differ: recorded managym 0.3.2 world w17 cards 5be01c9a2f31… engine 9c0e…; running managym 0.3.4 world w18 cards e07a44d1c8b2… engine 42da…. Open it with managym 0.3.2.
```

The same world on a different engine build (another platform, or a patch that
left the world alone) opens, says the build differs, and is checked decision by
decision like any other; if the builds do not play the game alike it stops as
`diverged` with the same names. To keep a game readable across worlds, write
its [Arena-style log](#export-an-arena-style-log).

A record holds the seed and both decks, so it holds both hands. Files use mode
0600 and directories 0700. Share one as you would share both players' hidden
cards; Academy still shows each viewer only what that seat could see.

Rows written before this format (`native-failure-v1` receipts and journals)
read through the same functions. Private snapshot replays (`managym-snapshot-v1`
exported by `GameSnapshot.to_replay_json()`) also open directly through
`read_record`, `read_records`, `records_from_source`, `walk`, and
`managym academy replay`, executing any recorded boundary interventions natively.

### Keep a durable journal

A journal is the same record written earlier: before and after every native
call instead of once at game end. It is for a call that may never return.
`ScalarCapture.command` creates a diagnostic journal under its
`failure_directory` when none was supplied, so a pending Command is durable
before execution. This automatic journal does not enable game sampling or
digest reads. A failed call freezes that automatic journal as failure evidence;
later resets cannot overwrite it. An explicitly configured journal stays a live
cursor and also retains a separate immutable failure snapshot.

```python
capture = ScalarCapture(
    seed=42,
    journal_path=Path("private-games/game.jsonl"),
    context={"attempt": "local-example"},
)
```

The journal retains actual observed setups, known action prefixes and
pending/returned native-call boundaries. Cached intent is durable before native
decision-frame preparation. A pending call means no durable return
acknowledgment: it may not have entered native code, or may have returned before
the acknowledgment could be saved. Batch return does not prove each row
succeeded. Sampled reset inputs remain unknown until observed; previous decks
are never substituted as the new setup.

The command chooses failure reproduction when the record has an error, a
pending boundary or a search call. It reconstructs the original scalar, vector
or search execution and tries the retained failing call. This requires the same
native bytes and recording source; `--allow-changed-runtime` explicitly permits
a different build of the same world. Viewing through `walk` or Academy instead
uses the world/card admission above and never attempts a pending call.

Copy the file to a private location before inspecting a live writer, then read
it with `read_record` and replay it with the command above. Replay reconstructs
the known prefix and, for this diagnostic command only, can attempt a pending
indexed action with its retained fresh binding; Academy and `walk` never
attempt a pending call and show the game as interrupted there. Unknown setup or
binding is reported as unavailable, and the original interrupted outcome stays
unknown even if replay succeeds. Older receipts with a legacy source digest
require `--allow-changed-runtime` or the revision that wrote them. Replay does
not restore a process or optimizer.

Each boundary requires serialization and fsync, which can reduce throughput;
no training measurement of that cost exists yet. Automatic atomic compaction
replaces superseded journal history when appended bytes reach the larger of
the last checkpoint size and 64 KiB, allowing one record's overshoot and a
temporary checkpoint. Storage still grows with active prefixes. A finished
game supersedes its journal; set `games_path` as well to keep finished games.

The reader warns on a torn final append and uses complete records; complete
corruption, sequence gaps or an incomplete first checkpoint fail inspection.
If pending intent cannot be persisted, the native operation is not entered.
A persistence error after execution does not mean the operation did not run.
Retain existing evidence and repair storage before starting a new attempt;
there is no automatic retry or game skipping. Local durability cannot protect
against host deletion: collect private files before removing the machine.

## Save and restore game positions

An immutable `GameSnapshot` can restore independent games on several threads,
even after the source `Env` is gone. Here two opening choices share the same
unseen library order.

```python
import json
from pathlib import Path

import managym
from managym.journal import DurableJournal
from managym.recording import read_record
from managym.replay import walk

game = managym.Env(seed=42, decision_memory=True, decision_memory_include_own=True)
players = [
    managym.PlayerConfig(f"p{seat}", {"Mountain": 8, "Gray Ogre": 4})
    for seat in (0, 1)
]
game.reset(managym.GameSetup(players, decklists="closed"))

snapshot = game.snapshot()
meta = snapshot.metadata()
print(meta.turn, meta.phase, meta.action_count, meta.terminal)
# 0 PhaseEnum.Beginning 2 False

del game
branch_a = snapshot.restore(
    managym.RestoreOptions.shuffle_libraries(seed=101, forced_first_action=0)
)
branch_b = snapshot.restore(
    managym.RestoreOptions.shuffle_libraries(seed=101, forced_first_action=1)
)

# Atomically save both decks and the branch seed in an owner-only file.
replay_path = Path("branch-a.json")
DurableJournal(replay_path).replace(json.loads(branch_a.snapshot().to_replay_json()))

reopened = managym.GameSnapshot.from_replay_json(replay_path.read_text())
continuation = reopened.restore()
assert continuation.state_digest() == branch_a.state_digest()

# The same snapshot replay feeds managym.replay and Academy Watch directly.
replay = walk(read_record(replay_path))
for _ in replay:
    pass
print(replay.stop.status, replay.stop.index)
# interrupted 1
```

```bash
uv run --no-project --python .venv/bin/python python -m managym.replay branch-a.json --seconds 30
uv run --no-project managym academy replay branch-a.json
```

`game.snapshot()` accepts a decision boundary or a finished game and raises
before the first reset. Each restored game starts a fresh generation with
empty projection caches. The source keeps its profiler, statistics and
recording sinks. Use `snapshot.restore()` for exact continuation, or pass
`RestoreOptions` to change the branch at its root.

| Constructor | Effect at the saved boundary |
|---|---|
| `RestoreOptions()` / `RestoreOptions.exact(*, reseed=None, ...)` | Preserves full game authority state. Supply `reseed` to replace only future rules RNG. |
| `RestoreOptions.shuffle_libraries(seed, ...)` | Permutes only exchangeable slots in each player's library using a local seeded RNG, on open or closed decks. Preserves both hands, face-down exile, future rules RNG, and every inspected, revealed, or positioned library card until a genuine rules shuffle. Reusing `seed` across sibling branches gives Common Random Numbers. |
| `RestoreOptions.determinize(viewer, seed, ...)` | Redraws hidden opponent cards consistently with what the chosen seat can see. The constructor requires `viewer` to be 0 or 1. Restore requires an open opponent decklist, or a branch created with [`Env.hypothesize_decklist`](engine.md#closed-decklist-hypotheses) for `viewer`. |

If a redraw exhausts the seeded attempts, snapshot restore and vector slot
loading raise `managym.SamplingExhausted`.

The three named constructors also accept these keyword arguments.

- `enable_decision_memory` defaults to the live capture setting. Set it to
  `False` to freeze the existing logs or `True` to append from this boundary.
  Both retain the prefix and the setting for own-seat records. Search forks
  (`Env.clone_env()` and `fork_exact()`) always freeze their logs.
- `forced_first_action` commits one legal index after sampling and setting
  capture. It returns the resulting game, including a terminal result.
  Restore rejects a terminal root, an out-of-range index, a choice changed
  by determinization, or any combination with non-empty `game_state_edits`.
  For a built-in seat it records the override for replay.
- `game_state_edits` accepts a sequence of `GameStateEdit` values applied
  **before** the restore mode (`reseed`, `shuffle_libraries`, or
  `determinize`). See [counterfactual state edits](#counterfactual-state-edits).

`snapshot.metadata()` returns a frozen `SnapshotMetadata` with `turn`, `phase`
(`PhaseEnum`), `life`, `board_counts` (live battlefield permanents by
controller, including tokens), `stack_len`, `action_count`, `action_kind`
(`ActionSpaceEnum | None`), `acting_player` (`int | None`), `terminal`, and
sorted unique `active_card_defs` (catalog `CardDefId`s on the battlefield or
stack). On a terminal snapshot, `terminal` is `True`, `action_count` is `0`,
and `action_kind` and `acting_player` are `None`. Reading metadata never builds
observation JSON or opens hidden zones. `snapshot.state_digest` returns the
cached state digest, `snapshot.seed` returns the originating reset seed, and
`snapshot.skip_trivial`, `snapshot.decision_memory_enabled` and
`snapshot.decision_memory_include_own` expose the boolean compatibility flags
checked when loading the snapshot into a `VectorEnv`. An explicit
`RestoreOptions.enable_decision_memory` selects capture for that loaded slot.
Use `snapshot.acting_player` to read the chooser alone. It returns `None`
at a terminal and skips the board summary.

`snapshot.to_replay_json()` exports the seed, both decks, chooser and memory
settings, committed external actions, and ordered branch interventions. It
retains fingerprints for issued semantic frames so Commands keep their object
bindings. `GameSnapshot.from_replay_json(raw)` checks the schema, catalog and
replay checksum, replays the inputs, and verifies the final state digest.

`read_record(path)` checks the snapshot replay and its intervention offsets before
simulation. `walk(record)` then yields the verified decisions and reports
the first detected divergence if the rules have changed.

Unrecorded operations such as `scenario_*`, hidden-world materialization,
structured submissions, and external `random_action_index()` calls still
allow in-memory restore. Export raises when it cannot reconstruct the prefix.

Keep snapshot replays private. Academy opens one as a **Recorded game** when
forced-decision skipping is enabled and decklist disclosure agrees. Replay
shows both seats’ choices, including built-in players’ turns. The acting view
hides the opponent’s hand. The spectator view shows both hands. Branch seeds
stay on the server.

### Batched slot loading and snapshots

A terminal step on `VectorEnv` or `RecordedVectorEnv` reports the finished
game's observation, reward, flags and winner. The slot then parks with chooser
`-1`. Reset the whole vector (`reset_all_into_buffers` for buffered callers),
or load individual slots as in this example.

```python
import numpy as np
import managym

layout = managym.ObservationLayout()
state = {
    "rewards": np.zeros(2, dtype=np.float64),
    "terminated": np.zeros(2, dtype=np.uint8),
    "truncated": np.zeros(2, dtype=np.uint8),
}
games = managym.VectorEnv(num_envs=2, seed=42)
games.set_observation_layout(state, layout)
players = [
    managym.PlayerConfig(f"p{seat}", {"Mountain": 8, "Gray Ogre": 4})
    for seat in (0, 1)
]
games.reset_all_into_buffers(players)

# Read metadata or clone snapshots only for masked slots.
[meta, _] = games.slot_metadata([True, False])
[snap, _] = games.snapshot_slots([True, False])
assert meta is not None and snap is not None

# Restore slot 0 and deal slot 1 at an explicit seed with a capped native heuristic in seat 0.
alt_players = [
    managym.PlayerConfig(f"alt{seat}", {"Forest": 8, "Llanowar Elves": 4})
    for seat in (0, 1)
]
results = games.load_slots_into_buffers([
    managym.SlotLoad.snapshot(
        0, snap, managym.RestoreOptions.shuffle_libraries(seed=101)
    ),
    managym.SlotLoad.fresh(
        1,
        player_configs=alt_players,
        seed=99,
        player_policies=("heuristic:64", "agent"),
    ),
])
for result in results:
    print(result.slot, result.seed, result.acting_player, result.terminal)
# 0 42 0 False
# 1 99 1 False
print(games.next_fresh_seeds())
# [42, 45]
```

`slot_metadata(mask)` reads the live position without cloning it or advancing
its RNG. `snapshot_slots(mask)` returns detached handles. Both return `None`
for skipped slots and reject requests to read an unset or poisoned slot.

`load_slots_into_buffers(requests, *, isolated=False)` accepts live, finished,
poisoned and uninitialized slots: a fresh `VectorEnv` with a registered
observation layout can load pure `SlotLoad.snapshot(...)` requests directly
without a prior `reset_all` or `reset_all_into_buffers`, and steps those slots
without requiring default `player_configs`.

- `SlotLoad.fresh(slot, player_configs=None, *, seed=None, player_policies=None)`
  deals the slot's next scheduled seed and advances it by `seed_stride`,
  saturating at the maximum u64; passing an explicit `seed` deals that seed
  instead without advancing the slot's schedule. An explicit setup becomes the
  default for subsequent fresh loads. With a uniform or
  [training roster](#weighted-and-matched-group-deck-rosters), omit
  the setup so the roster can draw the decks. Supply `player_policies` (for
  example `("heuristic:64", "agent")`) to override the `VectorEnv`'s policy pair
  for that game; omitting it uses the `VectorEnv`'s default pair, never the
  slot's previous occupant. Read the pairs for all slots with
  `current_player_policies()` in native seat order.
- `SlotLoad.snapshot(slot, snapshot, options=None)` restores a branch along
  with the snapshot's own policy pair.
  Replacing an untouched fresh opening with a snapshot refunds that opening's
  seed. Other snapshot loads leave the seed sequence unchanged.
- `SlotLoad.slot`, `SlotLoad.with_slot(slot)` and `SlotLoadResult.with_slot(slot)`
  remap requests and results when callers organize several independent vectors.

The loader checks distinct slot indices, setups, restore options and encoding
capacity across the request before writing any row or spending a seed. You can correct a rejected request and retry it. Results follow request
order and carry the slot, generation, seed, acting player, terminal flag and
source digest. `next_fresh_seeds()` gives each slot's next unspent seed, and
`winner_indices()` returns a `list[int]` of winning native seats (`0` or `1`, or
`-1` for unset, non-terminal or drawn slots), mirroring `current_agent_indices()`
without allocating `get_last_info()` dictionaries.

When a slot uses a seat-0 built-in policy, resetting or loading it settles that
seat's opening turns immediately. A built-in opening can finish the game before
seat 1 acts, producing `terminal=True` and `acting_player=None`. Pass
`isolated=True` to `reset_each_into_buffers` or `load_slots_into_buffers` to
isolate native `AgentError` and panic failures during construction and
opening settlement per slot. The failing slot becomes poisoned
(`acting_player=None`, `terminal=False`) and `get_last_info()[slot]` carries
`game_error` plus `game_error_seat` when a chooser was acting. The other slots
load normally. Setup and deck validation still reject invalid requests.
`RecordedVectorEnv` retains the attempted setup as a failed opening in its
snapshot and writes it immediately when the game is selected for file recording.
Isolated step receipts from
`step_isolated_into_buffers` report `game_error_seat` the same way, naming the
acting seat when a mid-game built-in turn fails. For a gameplay failure or a
recoverable observation overflow, `game_error_frame` contains the scalar
decision frame JSON immediately before the attempted action, even when that
action finished the game. Successful isolated steps skip this diagnostic read.

Mask parked slots out of steps until you reset or reload them. A forced action
can finish a restored game during the load itself. Its result then has
`terminal=True` and `acting_player=None`, its buffer has `terminated=1`, and
its last info carries the winner when there is one.

Game recordings, statistics and exposure count fresh games. Replacing a played
fresh game retains its evidence. Replacing an untouched opening with a branch
discards that opening. A recorded fresh terminal includes its winner and final
digest even if the slot stays parked. For branch evidence,
`RecordedVectorEnv.game_inputs(slot)` joins the original commitments and
interventions to the attempted suffix on demand. Failure capture and durable
journaling use the same replay inputs.

### Weighted and matched-group deck rosters

Partition a `VectorEnv` training roster into contiguous groups, weight each
group's draw probability, control whether both seats draw from the same group,
and shift group weights between games without restarting streams:

```python
import numpy as np
import managym

fdn = [
    managym.PlayerConfig("fdn_0", {"Plains": 40}, world=managym.WORLD_SETUP),
    managym.PlayerConfig("fdn_1", {"Mountain": 40}, world=managym.WORLD_SETUP),
]
vow = [
    managym.PlayerConfig("vow_0", {"Island": 40}, world=managym.WORLD_SETUP),
    managym.PlayerConfig("vow_1", {"Swamp": 40}, world=managym.WORLD_SETUP),
]
decks = fdn + vow

layout = managym.ObservationLayout()
state = {
    "rewards": np.zeros(4, dtype=np.float64),
    "terminated": np.zeros(4, dtype=np.uint8),
    "truncated": np.zeros(4, dtype=np.uint8),
}
games = managym.VectorEnv(num_envs=4, seed=42)
games.set_observation_layout(state, layout)
games.set_training_decks(
    decks,
    distinct=False,
    group_sizes=[len(fdn), len(vow)],
    group_weights=[0.75, 0.25],
    same_group_prob=1.0,
)
games.reset_all_into_buffers(managym.GameSetup([decks[0], decks[1]]))

# Every game pairs two decks from the same group (same_group_prob=1.0).
groups = [(s[0].name[:3], s[1].name[:3]) for s in games.current_player_configs()]
print(all(a == b for a, b in groups))
# True

# Shift subsequent fresh roots to 100% VOW; slots 1..3 keep their in-flight decks.
games.set_group_weights([0.0, 1.0])
games.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
slot0 = games.current_player_configs()[0]
print(slot0[0].name[:3], slot0[1].name[:3])
# vow vow
```

`VectorEnv.set_training_decks(decks, distinct=True, *, group_sizes=None, group_weights=None, same_group_prob=0.0)`
validates every deck and argument before replacing the roster; on any error,
the previous roster stays intact. Every deck must be submitted to the world
(`world=managym.WORLD_SETUP`, as returned by `Deck.player()`) and pass native
admission.

- `group_sizes` partitions `decks` into contiguous nonempty groups summing to
  `len(decks)` and requires `distinct=False` (independent draws, mirrors
  allowed).
- `group_weights` accepts nonnegative finite weights with positive sum and
  length `len(group_sizes)`, normalized internally to sum to `1.0`. Omitting it
  draws groups uniformly (`1 / len(group_sizes)`). A group with weight `0.0`
  has strictly zero draw probability.
- `same_group_prob` (default `0.0`, finite in `[0.0, 1.0]`) sets seat pairing:
  `1.0` pairs both seats from the same drawn group (matched-format play), `0.0`
  draws each seat's group independently, and intermediate values match with
  probability `same_group_prob` and draw independently otherwise. Within each
  selected group, decks are drawn uniformly from the game's native seed.
- Passing `group_weights` or `same_group_prob > 0.0` without `group_sizes` is
  rejected. Omitting `group_weights` with `same_group_prob=0.0` follows the
  unweighted uniform path bit-for-bit.

`VectorEnv.set_group_weights(weights)` updates the normalized weights on an
active grouped roster in place. In-flight games finish untouched; subsequent
fresh roots (`reset_all_into_buffers` or `SlotLoad.fresh` without explicit
`player_configs`) draw with the new weights. It rejects Elemental rosters,
ungrouped rosters, empty or wrong-length vectors, non-finite or negative
entries, and zero-sum vectors without modifying the active weights.

`RecordedVectorEnv.set_training_decks` accepts the same keyword-only
`group_weights` and `same_group_prob` arguments, and
`RecordedVectorEnv.set_group_weights(weights)` forwards live updates while
keeping the recorded `deck_source` identity in sync. When `group_weights` is
set or `same_group_prob > 0.0` (including after `set_group_weights`), the
recorded identity writes `"sampling_policy": "group-weighted-v1"` with the
normalized `group_weights` and `same_group_prob`; an unweighted roster with
`same_group_prob=0.0` keeps writing `"uniform-independent-v1"` (or
`"uniform-distinct-v1"`) with no extra keys.

### Counterfactual state edits

At a `Priority`, `DeclareAttacker`, or `DeclareBlocker` decision, apply a batch
of `GameStateEdit` values to compare choices on a different board. Address an
existing permanent by its observed `Permanent.id` (`permanent.characteristics.name`
gives its effective name) and an off-battlefield card by the seat whose zone
contains it and its deck-entry name. The source zone is optional. Use native
seat indices (`obs.agent.player_index` or `obs.opponent.player_index`). Use
`managym.token_definitions()` to find the catalog key for `create_token`. Each
entry includes `key`, `name`, `power`, `toughness`, `colors` (mana symbols such
as `"W"`), `types`, `supertypes`, `subtypes`, `keywords`, and `text_box`.
For example, the Spirit keyed `"token.spirit"` has a blocking restriction in
its rules text, while `"token.plain_spirit"` has an empty text box.

```python
import managym

blocker = next(
    p for p in obs.opponent_permanents if p.characteristics.name == "Gray Ogre"
)
edits = [
    managym.GameStateEdit.create_token("token.spirit", obs.agent.player_index),
    managym.GameStateEdit.move_to_battlefield(
        obs.agent.player_index, "Pacifism", zone="hand", attached_to=blocker.id
    ),
    managym.GameStateEdit.move_to_battlefield(
        obs.opponent.player_index, "Gray Ogre", zone="library", ready=False
    ),
    managym.GameStateEdit.set_life(obs.opponent.player_index, 5),
]

# Probe a live decision. The clone retains decision memory and freezes capture.
probe = game.clone_env()
edited_obs = probe.edit_game_state(edits)
# edited_obs shows the Spirit, Pacifism attached to the blocker, and a
# summoning-sick Gray Ogre with fresh Permanent.id values and active static
# abilities. The agent's hand and opponent's library each shrink by one card.

# Fork the same decision with its original memory capture setting.
options = managym.RestoreOptions.exact(game_state_edits=edits)
branch = game.snapshot().restore(options)
replay = branch.snapshot().to_replay_json()
assert managym.GameSnapshot.from_replay_json(replay).state_digest == branch.state_digest()
```

| Constructor | Effect |
|---|---|
| `create_token(key, controller, *, ready=True, tapped=False)` | Creates one token per edit under `controller`, using its catalog key (for example `"token.spirit"`). |
| `move_to_battlefield(player, name, zone=None, *, controller=None, ready=True, tapped=False, attached_to=None)` | Moves one copy with the deck-entry `name` from `player`'s library, hand, graveyard, or exile. Pass a zone to search only there. |
| `move_permanent(permanent, to="graveyard")` | Moves a card to its owner's `"graveyard"`, `"exile"`, or `"library_bottom"`. A melded permanent moves both cards. Tokens cease to exist. Cards exiled until the permanent leaves stay in exile. A bottom placement stays pinned through `shuffle_libraries`. |
| `set_tapped(permanent, tapped)` | Sets tap state directly, bypassing stun counters and tap or untap triggers. |
| `set_damage(permanent, damage)` | Sets nonnegative marked damage. Zero also clears the deathtouch mark. `dealt_damage_this_turn` keeps its value. |
| `set_counters(permanent, kind, count)` | Sets a nonnegative count of one named kind, updating keyword-counter timestamps. Zero removes that kind. Use `"plus_one_plus_one"` for the count exposed as `Permanent.plus1_counters`. Other counter names appear in `Permanent.counters`. |
| `set_life(player, life)` | Sets life for native seat 0 or 1, preserving turn history. |

A successful non-empty batch applies in order and journals one
`"game_state_edits"` intervention at the current action offset. The engine
publishes the same decision with refreshed legal actions. Commands bound to the
previous revision become stale. Opening hands, pending choices, suspended
decisions and finished games cannot be edited. An empty live batch at a
supported decision returns its observation and preserves the revision.

`move_to_battlefield` uses the card's owner as controller unless you pass
`controller`. It chooses among copies present before the batch, skipping
those already moved.

| Source zone | Copy selected |
|---|---|
| Hand or graveyard | First in zone order. |
| Library | Bottom-most unpinned copy unknown to both players, falling back to the bottom-most copy. |
| Exile | First unmarked copy, falling back to the first copy. An exile link, active play grant (such as foretell), object counters, or a trigger that remembers the card (such as Kykar’s end-step return) marks it. Moving a linked copy clears its exile link. |

Omit the zone or pass `None` to search in this order.

1. Library, using the selection above.
2. Hand, if the remaining matching copies outnumber the publicly known copies.
   The known count is preserved.
3. Unmarked exile copies.
4. Graveyard.
5. The remaining hand copies, decreasing the known count.
6. Marked exile copies.

Replay journals write the automatic source as `"zone": null`.

When automatic selection takes a hand card, the engine refills the hand after
the batch. It chooses at random among remaining pre-batch library cards,
preferring unpinned cards unknown to both players. If every candidate is
known or pinned, all are eligible. If the batch leaves no candidate, the
hand shrinks by one. Replay reproduces the choice and records it as a quiet
library selection. An explicit `zone="hand"` takes the card without a refill.

Pass a permanent card's front-face name. The constructor raises
`managym.AgentError` for an unknown name, catalog key, token name, back face,
meld result, instant, or sorcery. An Aura requires its host's observed
`Permanent.id` as `attached_to`. Other cards reject that argument.
Each addition gets a fresh `Permanent.id` and timestamp in batch order. To
edit a new permanent or attach an Aura to it, use its id from the returned
observation in a second batch.

Static abilities apply immediately. With `ready=True`, added permanents count
as on the board since before this turn. With `ready=False`, they have
summoning sickness and `entered_this_turn` is true. They enter without
attacking or blocking. Cards enter face up on their printed front face, even
from face-down exile. Planeswalkers get printed loyalty, Sagas get one lore
counter, and Equipment enters unattached.

Quiet entry skips replacement effects (including “as this enters” choices),
arrival and counter events, and triggers such as landfall, constellation and
Saga chapter I. A Clone enters as a 0/0. Lands played and other turn history
keep their values.

Edits preserve turn, stack, mana, decision memory and the 32-row policy-history
window. Moving a permanent or a card expires its live object links in policy
history. Native card capture records quiet zone changes when enabled,
including during replay with `walk(record, capture_cards=True)`. The engine
checks added Auras against the state-based Aura rule on the layered board
after the whole batch. Other state-based actions, including lethal damage,
0 toughness, the legend rule, and existing Auras whose host moved, wait until
the next ordinary check.

During declarations, newly eligible creatures (including ready creatures added
in the batch) join the remaining prompts. The current declarer must stay
eligible and retain a legal action. Constructors also reject unknown token
keys, zones, destinations or counter kinds, invalid seats, and negative damage
or counter counts. Applying a batch raises `managym.AgentError` and preserves
the original state and journal if a source zone runs out of copies, a referenced
permanent is unknown, phased out or already moved, or an added Aura has an
illegal attachment.

Snapshot restore applies edits before reseeding, shuffling or determinizing.
Omit the zone with `RestoreOptions.determinize` when the named card's source
zone is uncertain in the original snapshot.
`SlotLoad.snapshot` accepts the same options for a vector slot. A non-empty
batch excludes `forced_first_action` because the action indices can
change. For recorded counterfactuals, export via `snapshot().to_replay_json()`
or load into `RecordedVectorEnv` with `SlotLoad.snapshot` rather than calling
`env.edit_game_state` directly on a `ScalarCapture`-tracked `Env`, which does
not record mid-game branch interventions. Cold replay and `walk` reapply
journaled edits. Academy Replay labels the choice recorded after the edit
**Branch · game state edited**.

## Ask questions of recorded games

```python
from pathlib import Path

from managym.recording import read_records
from managym.statistics import Behaviour, CardPerformance, reduce

cards, behaviour = reduce(
    read_records(Path("games.jsonl")), [CardPerformance(), Behaviour()]
)
for row in cards[:3]:
    print(row)
print(behaviour)
```

```text
CardRow(seat=0, card='b9344ef3…:153', name='Fire Sages', games=1, wins=1, opening_hand=4, opening_won=4, drawn=0, drawn_won=0, gih=4, gih_won=4, not_seen=0, not_seen_won=0)
…
[BehaviourRow(seat=0, land_opportunities=15, lands_played=13, attack_opportunities=12, attacks=12), …]
```

Rows hold counts, so tables from different files add up; `row.gih_win_rate`
and `row.not_seen_win_rate` give the rates (`None` without games). `card` is
the card content digest and definition, unique within a world; `name` is for
reading.

`reduce` re-executes each record once and feeds every reducer the same
verified decisions. Three reducers are built in:

- `CardPerformance`: per card, games played, opening-hand and drawn copies, and
  the win rate of games with the card in hand against games where it was never
  seen. Game-in-hand, opening-hand and drawn count copies; games played and
  not-seen count games (`gih-copies-v1`). These are associations, not causal
  card values.
- `Behaviour`: per seat, how often a land was played at a decision that offered
  one, and how often at least one attacker was declared when one could be.
- `Totals`: per seat, the game's turns, spells cast (cards put on the stack;
  copies of a spell are never cast), cards drawn from the library after the
  opening hand, damage dealt by the seat's sources to the other player and
  damage dealt to the seat from any source. Damage is `None` in records
  captured before damage was counted.

A decision with one legal action is never shown to the chooser and so never
counts as an opportunity.

Your own question is a class with three methods. This one asks how often a
seat passed priority while a spell was castable:

```python
from managym import ActionEnum
from managym.statistics import Reducer


class HeldSpells(Reducer):
    def start(self, setup):
        self.able = self.passed = 0

    def decision(self, decision):
        actions = decision.observation.action_space.actions
        if any(a.action_type == ActionEnum.PRIORITY_CAST_SPELL for a in actions):
            self.able += 1
            self.passed += actions[decision.chosen].action_type == ActionEnum.PRIORITY_PASS_PRIORITY

    def end(self, result, capture):
        return [{"able": self.able, "passed": self.passed}]
```

`start(setup)` receives both players' setups. `decision(decision)` receives
one `RecordedDecision`: the chooser's observation, original positional index
or native Command (`commitment`), the legal semantic `frame` for a Command,
and optional annotation. `chosen` gives its aligned action index. The native
semantic executor currently accepts action-aligned Commands with empty
answers; compound-offer submissions use a separate API and cannot be recorded
through `ScalarCapture.command`. Rejected inputs never reach reducers.
`end(result, capture)` receives the winner or stop and the game's
card movements and resolutions, and returns that game's rows. `reduce` returns
one list of rows per reducer, in the order given. A judgement such as "attacked
when the attack was good" belongs in a reducer of your own, since the engine
has no opinion on good.

The same reducers run during scalar or vector play. Pass `reducers=[...]` to
`ScalarCapture` or `RecordedVectorEnv`, and call `capture.rows()` for tables from
completed or closed games:

```python
from managym.recording import RecordedVectorEnv

capture = RecordedVectorEnv(num_envs=32, seed=7, reducers=[Behaviour(), HeldSpells()])
# Reset and step through the capture, using ordinary or buffered vector calls.
# No games_path is needed: these questions cover every game, not a saved sample.
capture.close()
print(capture.rows())
```

Each vector stream receives a deep copy of your reducers and owns independent
per-game state. `start` resets that state at every native root, including
`load_slots_into_buffers` and same-seed resets. Only committed, active-stream
decisions reach `decision`; rejected isolated calls do not. `end` receives a
finished game's card facts when it reaches terminal, or an interrupted result
when an unfinished slot is replaced or closed. Per-game rows are combined and the original reducer's
`finish(rows)` aggregates them; do not depend on stream-local mutable state in
`finish`. Rows accumulate until the capture is released, so return compact
per-game summaries. Record annotations are available to live hooks even when
record sampling is off.

A catchable custom callback error stops the custom analysis and is available
as `capture.analysis_error`; `capture.rows()` raises `AnalysisFailure` instead
of returning a partial table. It does not fail a committed native step or rewrite
the game record. A strict vector batch failure leaves commitment coverage
unknown, so its custom table is unavailable. Native errors still follow the
call's existing strict/isolated behavior. Offline `reduce` also raises
`AnalysisFailure` when its question fails.

With no reducers registered, there is no analysis observation read, card/exposure
capture or Python callback. Enabled hooks materialize each active chooser's full
observation and retain native card/exposure history; this is additional work on
the buffered path, not a zero-cost extension. Callbacks execute synchronously
in the calling producer's Python thread; they must return promptly. Built-in
native summaries remain the cheaper option when they answer the question.

During evaluation replay, `manabot.eval.pairing.settle_leg` runs
`manabot.eval.behaviour.Play` alongside card capture in one
`managym.replay.walk` pass. To run additional custom reducers over retained
evaluation games, pass their `GameRecord`s to `managym.statistics.reduce`
([play behaviour and custom statistics](evaluation.md#play-behaviour-and-custom-statistics)).

A record that stops early contributes its verified decisions and no result;
`CardPerformance` leaves it out of win rates and reports how many games it left
out. Reducers describe the games they were given. When only a share of games
was recorded, the rows describe that sample; the [native counters](#collect-in-game-statistics)
are the statistics meant for every game. Rows include private deck facts and
never reach an Academy viewer. manabot's audited card evaluation adds its
replay-passed eligibility, participant mapping and intervals on top of these
counts ([card evaluation](evaluation.md)).

## Export an Arena-style log

A record replays only in its own world. To keep a game readable after the
engine changes, or to hand it to a tool that reads MTG Arena logs, export it:

```python
from pathlib import Path

from managym.export_arena import export_log
from managym.recording import read_records

record = next(read_records(Path("games.jsonl")))
Path("game-seat0.log").write_text(export_log(record, viewer=0))
```

The export re-executes the game once and writes what seat 0 saw, in the shape
Arena's client logs: the connection message with the viewer's deck, a
`GREMessageType_GameStateMessage` for each card movement with its turn number
(the first also names phase, step and active player), and the match result.
Its first line marks the log as synthetic. The pinned 17Lands client parses it
into the opening hand, drawn cards, turns and result; no mulligan is recorded,
so that client reports its count as unavailable
([reader and limits](arena-export.md#reader-and-limits)).

Cards carry the Arena id of their recorded printing, from a table shipped with
managym. `managym.export_arena.coverage()` reports, for the running world, how
many cards have one; tokens and printings with no Arena id are written with id
`0` and counted there. The basic lands are among them: their recorded printing
is Alpha's, which Arena never had.

The log is a lossy, one-seat projection. Against the record it does not hold:

- the seed and setups, so it cannot be re-executed or opened in Academy;
- annotations: probabilities, values, update numbers and `extra`;
- the other seat's hand, library order and anything else the viewer could not
  see (export the other seat separately with `viewer=1`);
- the legal actions that were offered and not taken;
- cards without an Arena id, beyond their count and zone movements.

Keep the record as well for as long as its world is installable. These logs are
synthetic; never submit them to 17Lands or any other service.

## Locate a stall

Hold one `Diagnostics` for the run and name each phase of your loop:

```python
from pathlib import Path

from managym.diagnostics import Diagnostics

with Diagnostics(Path("run/diagnostics"), captures=[vector]) as diagnostics:
    with diagnostics.operation("collection") as operation:
        vector.step_into_buffers(actions)
        operation.progress(len(actions))
    with diagnostics.operation("learning"):
        update(batch)
```

Read `run/diagnostics/operation.json` for the most recent phase, its sequence
number and whether it returned. On escalation, the watchdog dumps each Python
thread's stack to `stacks.txt` and saves each capture's cached games to
`PRODUCER.snapshot.json`. Subsequent native calls write `PRODUCER.jsonl`,
readable with `read_record`.

| Level | What runs |
|---|---|
| `"standard"` (default) | The operation marker, one small write per phase and never per step. A watchdog thread. A stack dump on `SIGUSR1` and from the watchdog. |
| `"detailed"` | Also the durable per-call [journal](#keep-a-durable-journal) of every capture and the engine's profiler scopes, reported in `info["profiler"]`. |
| `"off"` | Nothing: no per-step read, no write, no thread. |

The watchdog raises `diagnostics.level` to `"detailed"` when a pending
operation goes `stall_seconds` without a transition, or when
`operation.progress(decisions)` reports a rate below `slow_fraction` of the
trailing rate. Progress measures time in that phase. The trailing rate includes
the triggering sample so it can adapt to sustained slowdowns. It skips samples
during automatic escalation because they include journaling time.

Recovery requires a non-`per_step` operation that starts after escalation,
returns cleanly within `stall_seconds`, and either repeats the stalled phase
name or reports progress. For an escalation outside a phase, a subsequent
top-level `diagnostics.progress(decisions)` within `stall_seconds` also counts.
Until recovery the watchdog stays detailed, including across a raised
operation. On recovery it returns to `"standard"` and stops writing markers for
`operation("inference", per_step=True)`. At the next native boundary each
capture closes the watchdog's journal, stops requesting isolated-step decision
frames for it, and disables the profiler if the watchdog enabled it.
Caller-supplied journals, Command journals and previously enabled profilers
keep recording. Use `profiler_enabled` and `disable_profiler()` on `Env` or
`VectorEnv` for direct profiler control.

Each row in `escalations.jsonl` records the `event` (`escalate` or
`stand_down`), `automatic`, `reason`, `operation` and `timestamp`. Older rows
without `event` record escalations. The snapshot and journal remain on disk.
Each later escalation replaces the snapshot. Its first journaled call starts
a fresh file if the previous journal closed, or continues the open file if
both transitions happened between native calls.

Starting with `level="detailed"`, calling `diagnostics.escalate("reason")`, or
creating `run/diagnostics.request` sets `diagnostics.requested` to
`"detailed"` for the rest of the run and records `"automatic": false`. The
watchdog continues logging automatic stalls and slowdowns, refreshing snapshots
and dumping stacks.

What a stall leaves depends on the call that hung. The buffered `VectorEnv`
calls, the rollout pool and flat-MC scoring release Python's interpreter lock
while the engine works, so the watchdog runs during them and writes the game
cursors and stacks itself. Scalar `Env.step` and `reset`, and the
object-returning `VectorEnv.step` and `reset_all`, hold the lock: during one of
those no Python thread runs, the marker still names the phase, and the stack
comes from `kill -USR1 <pid>`, which is handled without the lock. A journal
that was not on when a call hung cannot be written for that call afterwards;
the cursors are the games up to the last call that returned.

A pending marker means no return was recorded. It does not mean the call
failed, or that it entered the engine. Diagnostics skip no game and retry
nothing. Engine-side messages for people go to the `managym` logger, which you
configure like any other.

## Add training or migrate an existing project

Install `manabot` when you need training, evaluation or its optional clients:

```bash
uv pip install --python .venv/bin/python --only-binary :all: --torch-backend cpu manabot
uv run --no-project --python .venv/bin/python manabot --help
uv run --no-project --python .venv/bin/python python -c 'import managym; from manabot import managym as compatibility; assert compatibility.Env is managym.Env'
```

`manabot` requires exactly its own version of `managym`; resolution may update
the existing engine to that matching version. When the environment already has
`manabot` 0.2.0 or 0.2.1, which bundled the engine and owns `managym/__init__.py`,
uninstall it before installing `managym` or a newer `manabot`; removing it
afterwards deletes that file. Repair an affected environment by reinstalling
the engine (`uv pip install --reinstall-package managym 'managym==<version>'`
with uv). Keep a project lockfile, or pin
both to the same published version. A resolver conflict between the two is
fixed by aligning versions, not by using `--no-deps`. See
[training installation](development.md#install) for extras and Torch backends.

Engine-only projects should depend on `managym` and use `import managym`.
Projects using `from manabot import managym` or `manabot.managym` can keep those
imports when `manabot` is installed: they reach the same engine classes and
submodules, without a second extension or game state. Installing `managym`
alone does not provide the `manabot` namespace. The native batch class is `managym.VectorEnv`. Training uses
`manabot.env.failures.RecordedVectorEnv`. The legacy Torch tensor wrapper
`manabot.env.vector_env.VectorEnv` is deprecated for removal in 0.3.0.

The two packages release together at the same version. Package upgrades do
not change frozen observation layouts. Retain the package versions, configuration
and seeds with collected data, and reproduce old runs in their original
environments.

Recorded search annotations can also supply `search_scores` in legal-action
order and a `belief` summary (`model`, `digest`, `condition_mass`,
`sampled_worlds`). Academy presents those public outputs. The annotation's
arbitrary `extra` payload and record context remain private; evaluation keeps
its full search receipts there for offline audit.
