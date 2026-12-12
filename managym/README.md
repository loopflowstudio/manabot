# managym

The deterministic Magic: The Gathering rules engine and training environment
behind Manabot. Rust, with PyO3 bindings consumed by `manabot` (the agent).
Install the `managym` distribution for `import managym` without the training
stack. `manabot` depends on the exact same version and keeps `manabot.managym`
as a compatibility alias. Rust sources stay in this directory. Start with the
[Python installation example](https://github.com/manabot-community/manabot/blob/main/docs/engine-python.md).
Both `Env` and `VectorEnv` accept `player_policies=("agent", "heuristic")`:
each native seat can use an external agent, random play or the built-in
heuristic, without installing `manabot`. See
[per-seat players](https://github.com/manabot-community/manabot/blob/main/docs/engine.md#per-seat-players).

## Recording, statistics and diagnostics

```python
capture = ScalarCapture(seed=7, games_path=Path("games.jsonl"))
capture.reset(game, players)
while not game.is_game_over():
    capture.step(game, choose(game), annotation={"value": 0.31})
capture.close()
```

`managym.recording` writes one small row per finished game: seed, setups,
actions and state digests. That one record is what `managym academy replay
games.jsonl` steps through, what `managym.statistics.reduce` computes card
performance, behaviour rates and your own reducers from, and what
`managym.export_arena` turns into an Arena-style log that outlives the engine
version. `record_fraction` samples games; a `journal_path` writes the same
record durably around every native call, for a call that may never return.
`managym.diagnostics` marks the phases of your loop and leaves the phase,
stacks and games in progress when one stalls.

Give the capture `statistics_path=Path("statistics/worker.jsonl")` for native
per-game card counts on every game, independent of record sampling. Read them
with `read_statistics` and `CardPerformance.from_statistics`. Low-level callers
can enable/read/drain counters directly on the Env.

All of it works without manabot, Torch or Etude. Records and statistics hold
hidden information: keep them private; Academy shows each viewer only what
that seat could see. See the
[engine guide](https://github.com/manabot-community/manabot/blob/main/docs/engine-python.md#record-games)
for options, costs, interrupted games and replay.

Decision memory is also opt-in: construct `Env` or `VectorEnv` with
`decision_memory=True` to retain past decisions. The training
wrappers derive this choice from positive observation record capacity; disabling
it leaves empty logs and skips capture. `decision_memory_include_own=True` enables
both capture and own-seat records. Search clones retain the existing log without
recording hypothetical choices. Saved diagnostic inputs retain the setting;
older inputs with no setting keep their original enabled behavior on replay.
An opponent's recorded priority pass can disclose that the engine offered a
decision, which depends on private legality. The internal public fact log
records both explicit and automatic passes for consumers that need public
history.

## Play in the browser

The distribution includes Academy, a browser table for playing a game against
the engine's built-in opponents and stepping through recorded games:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'
uv run --no-project managym academy
```

This starts a local server and opens `http://127.0.0.1:8000`; Ctrl-C stops it.
It needs CPython 3.12 or 3.13 and nothing else: no manabot, Torch, Node or
Rust. Opening `/` resumes your unfinished game at its pending decision, or
opens setup when none is in progress. Finished and unfinished games are listed
under **History** (`/games`), with **Replay** on every row and **Resume** on
unfinished played games. `uv run --no-project python -m managym.academy` is the
same command, and `uv run --no-project managym academy --help` lists the port,
host and storage options. Cards show their Scryfall art with no extra step: the
server fetches each image the first time it is shown and keeps it in
`~/.cache/managym/card-art`; `ACADEMY_CARD_ART=off` turns that off
([card art](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#card-art)).
Installing `manabot` in the same environment adds trained opponents.
The [Academy guide](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#running-academy)
covers playing, replays, trained bots and launch troubleshooting.

### Start a game with your chosen decks

```bash
uv run --no-project managym academy play --deck ur_lessons --opponent-deck ./my-deck.txt \
    --opponent search --sims 64 --seed 7
```

The browser opens already in that game: UR Lessons against the decklist in
`my-deck.txt`, played by Search 64, with deal seed 7. Each deck is a bundled
deck name or a decklist file; `--opponent` is `search`, `random`, `passive`
or a registered policy alias/identity. A rejected decklist or unknown deck stops the command
with the reason before anything opens.
Bundled names take precedence over same-named files; use `./ur_lessons` to
select a file named `ur_lessons`.

The same choices are in the browser. On the setup screen (`/` or **New game**
from a board), expand **Browse decks and cards** and assign a bundled deck to
each native seat. Choose an opponent such as **Search 64**, then click
**Start**.

For your own lists, expand **Import decklist files** and check **Use imported
decks for the next game**. Upload or paste both decks, one `count card name`
per line, with optional `Main` and `Sideboard` headings. Click **Check decklists**,
fix any reported issues, and select **Start**. Imported decks use the
development format and supported cards. Registered policies check the complete
setup, including imported lists, against their own admission requirements. See the
[play guide](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#play-a-game).

When a game finishes, **Rematch**, **Swap sides** and **Deal new decks** (for
deck pools) carry forward the setup of the game just played. Closing the tab or
restarting the server never ends an unfinished game: opening `/` or pressing
**Resume** in **History** rebuilds it from its stored record at the pending
decision. See
[rematch, swap sides and resuming](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#rematch-swap-sides-and-resuming).

### Play against your own policy

Academy loads external bots without importing your training framework or Torch.
Pass a Python file, a saved `PolicySpec` JSON, or a `managym.bots` entry point:

```bash
# Plain (obs) -> int | probabilities function, or a managym.policy.Policy object
uv run --no-project managym play --opponent ./my_bot.py:choose --decklists closed

# Saved PolicySpec JSON (e.g. {"provider": "manabot", "artifact": ".../iter-0010.safetensors"})
uv run --no-project managym play --opponent ./iter-0010.policy.json --decklists closed

# Pit two policies against each other in Watch, or list discovered policies
uv run --no-project managym watch --bot1 ./my_bot.py:choose --bot2 heuristic
uv run --no-project managym opponents
```

When you pass a `.py` file without `:attr`, Academy looks for `policy` or `choose`
at module scope. For stateful/recurrent bots, probability/value outputs, or
custom model architectures, implement `managym.policy.Policy`
(`describe`, `admit`, `load -> PolicySession`) or register a provider under the
`managym.bots` entry-point group. From Python, pass a live policy directly to
`managym.academy.launch.serve(policies={"my-bot": policy})` or
`managym.academy.launch.play(opponent=policy)`. See
[independent Python policies](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#independent-python-policies)
for the full contract.

### Watch a recorded game

```bash
uv run --no-project managym academy replay games.jsonl
uv run --no-project managym academy replay .runs/demo/games --game 3
```

Any game managym recorded opens with only `managym` installed: one your own
loop wrote through `managym.recording`, a training run's `games/` directory
(a recipe config's `record_games`) or an evaluation's. The browser opens in
**Replay** at the first recorded choice or this tab's saved position; use
**Next**, **Previous** or **Play** to follow choices, consequences and the
result. Each choice shows the probabilities, value and update the chooser
recorded, and **not retained** for what it did not. `--game` is the game's
position, counted from 0, or the start of its digest; run the command without
it to list the games. In the browser, the same is **Open a game file** under
**History** (`/games`).

Academy plays the recorded actions through the engine again and checks the
recorded state digest before every decision, without running the original
players or loading their checkpoints. A game cut off part-way, or one this
build does not reproduce, opens up to its last verified decision and says
where and why it stops. A game from another world is refused with the managym
version that recorded it. `managym academy replay <recording-id>` reopens any
saved game from **History**, finished or unfinished.

Evaluation command traces (`traces/<cell-id>.commands.jsonl.gz`) and exported
training games written by earlier releases still open; those two are verified
by manabot, installed at the same release version. The
[replay guide](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#open-a-replay-directly)
covers selection and troubleshooting.

### Launch from Python

```python
from pathlib import Path

from managym.academy.launch import serve

with serve(port=0) as academy:
    game = academy.new_game(deck="ur_lessons", opponent_deck=Path("my-deck.txt"), seed=7)
    replay = academy.replay(Path("out/traces/c41.commands.jsonl.gz"), game=3)
    academy.open(game.url)
    academy.wait()  # until Ctrl-C; leaving the block stops the server
```

`serve` opens no browser; call `academy.open()` to open the bare table.
`game.url` and replay URLs open in any browser that can reach the server.
Failures raise `AcademyLaunchError` with a `code`. See
[Launch from Python](https://github.com/manabot-community/manabot/blob/main/docs/academy.md#launch-from-python).

Use `managym.format.Limited()` with `pools=` / `pool=` for a known pool, and
`managym.format.BoosterCollation.of_set(set_code, arena=...)` to open seeded
paper or Arena booster packs (`open_packs`) and sealed pools (`open_sealed`).
For sets with a checked-in [collation](cards/src/collation/),
`Limited.of_boosters` reads booster membership from it:
`["fra"]` includes all 285 main-set cards and 10 Special Guests, `["fdn"]`
includes Foundations and its Special Guests, `["tla"]` includes Avatar and its
TLE Source Material cards, and `["hob"]` includes all 193 Hobbit Play Booster
cards. Use `Limited(cards)` with a verified card list for sets without a booster
index. `Constructed.of_sets(["tla"])` uses supported TLA printings with
Constructed copy and sideboard limits.
The [deck-building guide](../docs/deck-building.md) shows how to open packs,
check a named deck, and compute legal picks for a batch.

[Engine development principles](PRINCIPLES.md) records the lessons from
Allies–Lessons, Elemental and TLA: shared rule ownership, preserved choices and
timing, trustworthy learning evidence, and measured runtime/search performance.

## Architecture

managym is Manabot's authoritative world: match execution, semantic
Commands, viewer Observations, deterministic replay, exact forks, and the
meaning and materialization of possible worlds. The cross-package contracts
are in the [README](../README.md#contracts-the-code-enforces).

1. **`src/agent/`**: RL-facing API (`Env`, action spaces, observations)
2. **`src/flow/`**: Game progression (turns, priority, combat)
3. **`state/`**: the `managym-state` crate — rules vocabulary, game-state
   types (cards, zones, mana, effects) and `CardSets`, re-exported here as `managym::state`;
   **`src/state/`** adds players, decks and the canonical match-state hash
4. **`cards/`** holds first-printing authoring JSON files in `data/<set>.json`,
   plus `data/tokens.json`, `data/emblems.json`, and `data/meld_results.json`.
   At build time, `cards/build.rs` validates every file and compiles a compact
   binary catalog blob (`OUT_DIR/cards.bin`) embedded via `include_bytes!` and
   decoded once into `OnceLock`. `managym-cards` exports the link-time
   `managym_card_sets() -> CardSets` provider alongside `src/printings/` and
   `src/collation/`. The engine's `ContentPack` reads the definitions and
   printing indexes through that provider.
   **`src/cards/`** also holds rules fixtures, authored setups, pool support and
   learning tokens
5. **`src/format/`**: Format construction rules, card selection, and pack
   collation; `mod.rs` owns the card axis and shared rule, `limited.rs`
   provides `CardPool`, `Limited` and `LimitedBuild`, `constructed.rs` provides
   `Constructed`, and `collation.rs` provides `BoosterCollation`
6. **`src/infra/`**: Logging and profiler infrastructure
7. **`src/extension.rs`** (root `Cargo.toml`): the `managym` crate (`cdylib` +
   `rlib`), binaries, examples and integration tests that re-export `managym-engine`
   and link `managym-cards`. The `python` feature builds the extension and
   private policy input in place from **`src/python/`** and **`src/policy_input/`**.
   This preserves wheel source paths under `managym/src/`. PyO3 classes and
   methods on engine-owned types stay in the engine behind its `python`
   feature, including **`src/python/deck_bindings.rs`**.

Each card is a JSON object sorted by `key` in the file of its first printing's
set under `cards/data/<set>.json`, compiled at build time into the engine's own
`CardDefinition` (key, Scryfall id and `PrintedCharacteristics`) in its rules
types (`Effect`, `Ability`, `ObjectClause`, `TargetSpec`, …). Tokens are not
cards: each is a `TokenDefinition` in `cards/data/tokens.json` with the same
`PrintedCharacteristics`, keyed `token.*` and created by that key, with a
Scryfall id unless it has no printing. Emblems live in `cards/data/emblems.json`
(`emblem.*`), meld results live in `cards/data/meld_results.json` (supplied
through `CardSets.meld_results`), and rules fixtures live in
`src/cards/fixtures.rs`.
`ContentPack` registers every catalog row as an `ObjectDefinition` paired with
its recorded `DefinitionKind` (`Card`, `BackFace`, `MeldResult`, `Token`,
`Emblem`) and `fixture` flag. Read the row with `row(id)` or iterate `rows()`.
Pool admission, state edits and Python consumers use this classification.
In a game every object has a kind (`ObjectKind::Card`, `Token`, `Emblem` or
`Copy`): a token is never
a card, every zone change makes a new object with a new `ObjectId` while a
`CardId` follows the physical card, and
each zone holds only the objects the Comprehensive Rules allow it
([objects and zones](../docs/engine.md#objects-and-zones)). The engine runs these values
directly, and
the learning catalog (`src/cards/tokens.rs`, `managym.catalog_tokens`)
derives printed policy tokens from it; runtime program tokens
(`managym.runtime_tokens`), hashed record names (`managym.record_vocabulary`)
and decision-memory names (`managym.decision_memory_names`) live in separate
lists ([program-token vocabulary](../docs/engine.md#program-token-vocabulary)).
`src/cards/pool.rs` marks non-fixture `DefinitionKind::Card` rows eligible for
deck entry. `src/world.rs` filters the pool by set. Known rules bugs are
tracked as Tasks without revoking playability. Keep
decklist data separate from card behavior; see
[the content contract](../content/semantic/README.md).

Dependencies flow inside `managym-engine` from agent to flow to state/infra.
Across crates, `managym` depends on both `managym-engine` (`src/`) and
`managym-cards` (`cards/`), and both depend on `managym-state` (`state/`).
Editing `src/python/bindings.rs` therefore recompiles `managym` without
rebuilding `managym-engine` or `managym-cards`.
The engine uses the catalog as a dev-dependency for its unit tests. Card tests
link `managym` and share `managym-test-support` with rules tests. The support
crate depends only on the engine, so card edits leave it fresh.

Authored setups come from `AuthoredSetup::player_config` (Python:
`managym.authored_deck_setup(setup, deck_key)`, naming the setup by preset or
by the `pack_key` frozen evidence records). The setup resolves each card key
against eligible rows in the world pool. Carry that complete config
when swapping seats or rebuilding roots: deck and sideboard together identify
an authored setup. `PlayerConfig::new` intentionally gives custom setups an
empty sideboard; it does not infer one from card names or a matching main deck.
Sideboard rosters are fixed at setup, and remaining copies are derived from
absence from game zones. They are not part of the library or a new game zone.

Viewer observations carry remaining owner copies in `agent_sideboard`, using
private `candidate_id` values that join Learn action focus. These are outside-game
descriptors, not `CardData` with a fabricated zone or in-game `ObjectId`.
Decklists visible to the viewer expose initial and remaining sideboard counts
by definition. Copy candidates are private to the owner. Python observation
JSON and validation use the native Rust implementations so new visibility
fields cannot drift.

Scene shares the remaining-sideboard traversal with v11. Both Scene layouts
give each offered, selected or publicly revealed copy its own node. Other
copies stack by owner and printing when the viewer knows that owner's decklist
and its main deck or a visible in-game object can access outside the game.
A main-deck Pop Quiz therefore shows available Lessons before casting. A Pop
Quiz left in the sideboard cannot disclose that inventory.

Outside-game nodes have `zone = 0`. The expanded layout also sets `outside = 1`
to distinguish them from departed targets. A Learn offer points to the Lesson
to retrieve or the hand card to discard. Under turn control the controller
can see their own disclosed inventory, while the controlled player's closed
sideboard stays hidden and Learn offers only hand choices and decline.
After retrieval, both viewers know a minimum count of the revealed Lesson in
hand without identifying a hand slot.
[Experimental Scene graph](../docs/engine.md#experimental-scene-graph)

The policy input factors resolved `EffectRecords` and functioning static
player-protection grants (`PlayerHas` with `GrantStatic(Protection(_))`) through
`agent/shared_effects.rs` before admission: complete equal payloads share one
header and typed detail slice, with one explicit membership per entry (static
player protections use `Indefinite` duration and their source's timestamp,
continuing the membership order after resolved records). Controller, exact
source appearance, timestamps, fixed affected sets and duplicate edges survive.
Public object IDs are joins; private object storage slots do not enter this view.
The native encoder writes bounded arrays sized by `ObservationLimits`
(128 × 18, 4096 × 3 and 2048 × 2 by default); every capacity fails explicitly
with `managym.ObservationCapacity`. Local facts exclude
active effects.
Projection never mutates or semantically coalesces the engine’s records.

Catalog naming uses `Decision::NameCard` over a shared immutable `NameVocabulary`.
The catalog builds sorted names once, including printed card faces and meld
results. It also retains the fixture back faces Kelp Warden and Tidal Haven to
preserve recorded name-choice indices. Decisions and forks share that
allocation, and canonical state records its digest. A decision holds a
`NameScope` over all names or the printed artifact names for Dispossess. A
scope over `NAME_BRANCHING` (64) names offers a deterministic balanced
partition of its eligible names. Choosing a group only narrows the scope.
Dispossess and The Rise of Sozin then search the target player's zones when
the player commits a name. Public names and optional learning definition
references are separate from in-game objects and deck admission. The policy
input carries name joins, group spans, and the artifact flag in
`name_candidates[A,5]` at ordinary action capacity.
See [policy inputs](../docs/observation-and-model.md#catalog-naming-input).

Spells and triggered abilities announce their modes in printed order before choosing targets.
Each offer names one remaining bullet. Once the minimum is met, the player can
finish choosing modes. Reaching the limit or exhausting the remaining bullets
starts targeting immediately. Spells and abilities choose targets in clause order.
A divided clause assigns its shares before targeting moves to the next clause.
Spell and activation payment follow targeting. Independent target
clauses use `Effect::TargetClause` directly in the spell or ability program,
or directly in a mode chosen before placement. Each clause declares its
`TargetSpec` once — on `Effect::TargetClause` or on the first inline
target-reading selector of an implicit single-target program — and later reads
in that placement scope are spec-less back-references. Effects within a clause
share its targets. A reflexive or delayed trigger starts its own program and
chooses its own targets when it goes on the stack.
Repeated specs in separate clauses may choose the same object. A resolving
frame retains its active clause and each chosen slot's resolution-start eligibility
across suspended decisions (CR 608.2b). All target selectors (`Target`,
`Targets`, `ClauseTarget`, `AllTargets`) read those retained legal slots without
falling back to the source, triggering context, or another clause; live
presence checks separately prevent following departed objects (CR 400.7).
Spells and triggered abilities both hold a `Program` (`Program::Effects` or
`Program::Modes`), so a spell or trigger's controller chooses CR 700.2 modes
from `Program::Modes` before choosing targets during casting or placement
(CR 601.2b, 700.2b). The stack shows the chosen modes. An intervening "if"
must hold when the ability fires and again when it starts resolving (CR 603.4).
Observations project the condition and program together as a `TriggerRuleBody`.
A suspended resolution shows its selected effects, and the trigger stays on the
stack until it finishes.

An inherited trigger keeps its source, donor definition and ability slot
through placement, copying and resolution. Per-turn counts for both triggered
and activated abilities share one ledger keyed by source incarnation, printed
face or acquired grant, and ability slot. See the
[resolution contracts](../docs/engine.md#resolution-contracts) for event
descriptions, once-each-turn uses and departed spell copies.

Mode and target choices, changes of target, and resolution all check
source-relative restrictions. A power bound reads the live source's
effective power or its last battlefield power after departure. On a
departure-following trigger (CR 400.7e, f), “another” also excludes a
departed source's immediate graveyard arrival—including both halves of a
melded source—until each changes zones again. Illegal slots remain
positional, and zero optional targets still resolve.
A predicate for a creature that entered this turn reads that exact
battlefield appearance. A creature that leaves and returns can qualify as
the new appearance. Gallia and Mabel can target a qualifying creature
controlled by either player.
`ObjectSelector::Targets` applies one verb to all eligible slots of that clause
in one event batch. `ForEachTarget` instead runs a separate child program per
slot, retaining its position across choices. Leaves from the Vine's simultaneous
counter placement uses the former.
A clause with `TargetRequirement.division` assigns its total among the chosen
targets before moving to the next clause or paying costs (auto-assigning when
only one legal split remains), and reads each legal slot's share through
`EffectValue::TargetDivision`. The stack retains the shares in target order.
Biogenic Upgrade uses that same clause division for its three +1/+1 counters:
it places the announced shares in one batch, then reads the new counts for
doubling.
Graveyard targets
carry an exact `ObjectId`, so continuations cannot follow a physical card into
the object it later becomes. Mutate permanents at their event authority;
source-relative effects require the original battlefield object.

For a damage trigger (including `DealsDamage { per: Batch }` totals), a
life-gain or life-loss trigger, or a counter-placement trigger,
`EffectValue::TriggeringAmount` reads the amount of the event that fired it:
the damage dealt, the life gained or lost, or the counters placed — leaving
`EffectValue::X` strictly for CR 107.3 X and explicit delayed-trigger `x`
captures. The player ordering
simultaneous triggers sees each amount in its offer, and both players see it
on the stack. Quilled Greatwurm counts all combat damage each creature dealt
in that step, including trample damage split across recipients. Drake Hatcher
puts that many incubation counters on its source even if its power has since
changed. Its activation
spends three incubation counters during payment. Countering the ability
leaves them spent, and resolving it creates the flying Drake.

A trigger that asks about a spell after it leaves the stack reads the spell
as cast. After Charring Bite is countered, the waiting trigger still sees a
red sorcery with mana value two. Its pending description names Charring Bite
even though Twinmaw Stormbrood is a creature card again.

An activation with a filtered discard cost is offered only when a card in
hand satisfies the filter. Solitary Cell offers only legendary cards for
payment. The chosen card moves through the ordinary discard event, so
Tinybones and a discarded Titanbones trigger from that payment.

Death triggers check whether each permanent was a creature as it left the
battlefield. High-Society Hunter draws for each other nontoken creature that
dies alongside it, including a land that was copying a creature. Sacrificing
a creature token to its attack trigger puts a counter on Hunter without a draw.
That sacrifice also satisfies Cackling Prowler's end-step condition. Both
viewers can see whether a creature died this turn, including a token or a
land copying a creature. Exile does not count. The fact resets each turn.

Delayed abilities compose event matching, frequency, expiry, captured subjects
and a `Program`. `CreateDelayedTrigger.event` is either `DelayedEvent::Dies`
(an exact-object death watcher on the captured appearance) or
`DelayedEvent::Whenever(TriggerCondition)` (reusing `TriggerCondition` for
step, cast, death, and mana-tap triggers while preserving v11 relation codes
`1..=9`). `DelayedFrequency::Once` consumes its watcher on the first match,
even if the occurrence is countered or later does nothing. `EachMatch` keeps
waiting until `DelayedExpiry::ThisTurn` removes the watcher at cleanup, or
`Never` supplies no stated expiry. Exact-object death watchers retire when the
watched appearance leaves, regardless of frequency. Expiry removes waiting
watchers, never queued or stacked occurrences.
`CreateDelayedTrigger.remember` resolves an ordinary `ObjectSelector` when the
ability is created. Its exact appearances travel through placement, stack and
suspended resolution; `ObjectSelector::Remembered` never follows a departed
object into a new appearance. Event context (such as the spell just cast) stays
separate. End-step timing can wait for either player's step or the controller's,
independently of what was captured. Viewer-safe relations and text expose
the remembered references, expiry and frequency. Relation row kind 9 carries
frequency (column 28: 1 once, 2 each match); column 48 keeps its expiry meaning.
Missing historical frequency is unknown.

Public hand knowledge is a minimum multiset of `CardDefId` counts on `Player`,
not a set of revealed physical cards. Exact library positions are retained
per viewer in `Player.known_library`, and projected as `PlayerData.known_library`
([library knowledge](../docs/engine.md#remembered-library-positions)).
A face-down permanent reveals its printing when it leaves the battlefield or
the game ends, and a face-down spell when it leaves the stack without
resolving. A bounce adds one known copy to its owner's hand. A sampled world
backs a card that was cast face down only with a morph card.
[Face-down reveals](../docs/engine.md#recent-events-and-hidden-zone-moves)

Private moves discard uncertain locations and both world samplers preserve the
remaining facts. Under CR 401.5, a top card that changes during a cast,
activation or special action stays concealed through costs and nested mana
abilities. The engine reveals it when the enclosing operation commits if a
rule grants that access. Search forks by full clone: clone the
`Game` before a normal Command `apply` and compare `search_state::witness` to
check that the source is unchanged. Exercise nested choices through Commands,
not by direct calls to resolution helpers.

## Build and test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features
cargo test
```

For a card edit in `cards/data/<set>.json`, run these from `managym/`.

```bash
cargo check -p managym-cards
MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

Pass all affected `--test <root>` flags to one invocation. Add directed
engine or rules tests when `state/` or `src/` changes. CI runs the full suite.
[Card test roots, filtering and rebuild behavior](cards/tests/cards/README.md)

**CI runs the Rust suite in debug.** The engine guards its invariants with
`debug_assert!`, which compiles out of release. A test can pass in
`--release` and still fail CI.

After registering cards, meld results, or printed tokens, run
`uv run python scripts/refresh_card_fixture.py` to update the line-per-printing
snapshot (`managym/tests/fixtures/scryfall_cards/<set>.jsonl`) used by the offline
catalog and Oracle text checks.
[Scryfall printing check](cards/tests/cards/README.md#scryfall-printing-check)

`Env.state_digest()`, `GameSnapshot.state_digest`, and
`VectorEnv.state_digests()` all emit canonical match state hashes
(`MATCH_STATE_HASH_VERSION = 59`), which serialize stable card keys and bind
only the definitions referenced by the state (including runtime-created
tokens). Adding unrelated cards leaves unaffected state digests, digest-bearing
recordings, new Academy played games, Academy fixtures, conformance receipts,
and tactics admissions (which bind referenced definitions through
`managym.definitions_digest`) unchanged. `GameSnapshot.from_replay_json` accepts
snapshots from other catalogs when the restored state digest matches. Digest-less
recordings and checkpoints still check the whole-world identity in
`world_identity()["card_digest"]`. When rules
behavior, the hash format, or a card referenced by a conformance matchup
changes, inspect any drifted cases first, then re-record the canonical
conformance receipts in place with `./scripts/record-conformance` (git history
retains prior receipts; never add suffixed copies or new `-vN` directories). See
the [conformance fixture index](../conformance/README.md).

For an edit limited to `src/python/bindings.rs`, type-check the top crate from
`managym/` before rebuilding the extension (set `PYO3_PYTHON=../.venv/bin/python`
if the default `python3` is newer than PyO3 supports):

```bash
cargo check -p managym --features python
```

After changing Rust, build the Python wheel from `managym/` with the root uv
project and install the matching extension atomically. For a 3.12 compatibility
check, build for that interpreter in a separate environment.
[Extension rebuild instructions](AGENTS.md#rust-commands-and-bindings)

The [pinned Comprehensive Rules audit](https://github.com/loopflowstudio/manabot/blob/cac6fa27d/docs/rules/audit-2026-10/README.md)
inventories every numbered entry, with explicit unknowns and scoped evidence.
Card-shell checks and replay agreement do not independently prove rules
correctness. Prefer directed tests with independently specified outcomes and
small bounded combinations before adding longer random-game cohorts.

Check the committed inventory offline from the repository root with
`uv run python scripts/audit_rules.py`. Supplying `--source <downloaded-txt>`
also checks the pinned byte digest and exact source inventory. Do not upgrade
child rules merely because their family has a test or a matching citation.
The Prism/Treasure audit probe now follows explicit nested payment decisions
and passes its final mana, sacrifice and empty-stack assertions. Its original
failure remains historical evidence; this bounded pass does not certify all
payment rules. See the audit's
[ownership review](https://github.com/loopflowstudio/manabot/blob/cac6fa27d/docs/rules/audit-2026-10/unification.md)
before using its historical Task attribution.

### Comprehensive Rules example ledger

The ledger tracks all 278 worked examples in the Comprehensive Rules effective
2026-11-06. Each JSON line records the rule, its one-based example number
`n`, a one-line paraphrase and a status. Rows follow rules order.
[Example ledger](tests/fixtures/cr_examples.jsonl) · [Wizards rules edition](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)

Run the ledger guard in debug from the repository root.

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_examples)' --test-threads 2
```

```text
    PASS [   0.02s] managym::rules_tests rules::cr_examples_ledger::cr_examples_ledger_is_valid
     Summary [   0.03s] 1 test run: 1 passed, 0 skipped
```

```json
{"rule":"510.1c","n":1,"status":"tested","test":"rules::cr_510_combat_damage::cr_510_1c_elvish_regrower_damage_split","summary":"Elvish Regrower can allocate all four damage among its two blockers in any split."}
{"rule":"111.4","n":1,"status":"tested","test":"cards::khm::cr_111_4_dwarven_reinforcements_unnamed_token_name","summary":"Dwarven Reinforcements derives a token name from both creature subtypes."}
{"rule":"704.8","n":1,"status":"needs","needs":["undying"],"summary":"Young Wolf's death snapshot retains its positive counter before counter cancellation."}
{"rule":"608.2f","n":1,"status":"out-of-scope","reason":"multiplayer","summary":"Blatant Thievery transfers the targets of all opponents in the same action."}
```

- **`tested`** — names `test` as `rules::<mod>::<fn>` (`tests/rules/<mod>.rs`)
  or `cards::<set>::<fn>` (`cards/tests/cards/<set>.rs`). The guard checks that
  the module and `#[test]` are unconditional. For a known bug, the test carries
  `#[ignore = "<task ID>: …"]` (six-hex ID or `MTG-<n>`) with a reason.
  Several rows may name one test. Removing the ignore restores default coverage.
- **`needs`** — carries a nonempty `needs` list of lowercase kebab-case slugs
  naming the missing mechanics, subsystems, or card definitions. For example,
  `["undying"]` names one mechanic and `["multi-kicker", "regeneration"]` names two.
- **`out-of-scope`** — carries `reason` for examples outside modeled 2-player
  competitive rules. The ledger uses `multiplayer`, `table procedure` and
  `unmodeled casual variant` (for example, stickers).

The guard checks the edition count, rule order, example numbers, paraphrases,
status fields and referenced tests. [Ledger guard](tests/rules/cr_examples_ledger.rs)

To run a single referenced test from the repository root, select
`--test rules_tests` for `rules::` entries. For `cards::` entries, select
`-p managym-cards --test <root>` using the [card test roots](cards/tests/cards/README.md#test-roots)
and filter by the set and function without the `cards::` prefix.
Pass `--run-ignored all` to run a known-bug test.

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_510_1c_elvish_regrower_damage_split)' --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym-cards --test h_l -E 'test(khm::cr_111_4_dwarven_reinforcements_unnamed_token_name)' --test-threads 2
```

To list every missing mechanic in the ledger with the rows each unlocks:

```bash
jq -r 'select(.status=="needs") | .needs[] as $s | "\($s)\t\(.rule) #\(.n)"' \
  managym/tests/fixtures/cr_examples.jsonl | sort
```

```text
arbitrary-count-targeting	608.2f #2
...
undying	704.8 #1
```

When adding or updating CR example tests:

- Put generic and multi-card scenarios in `tests/rules/cr_<section>_*.rs` and
  single-card scenarios in `cards/tests/cards/<set>.rs`.
- If an example names a card the engine lacks, define the full card in its
  first-printing set file when it composes from existing rules types or a small
  shared primitive; keep the row `needs` if any ability on the card requires a
  whole unimplemented keyword mechanic rather than authoring a partial card.
- Never weaken an example to make it pass. Fix a small general engine bug in
  the same change; otherwise leave the faithful test `#[ignore = "<task ID>: …"]`
  with a filed bug Task and mark the row `tested`.
- When updating to a newer Comprehensive Rules edition, update `RULES_EDITION`
  and `EXAMPLE_COUNT` in `tests/rules/cr_examples_ledger.rs` and classify every
  added example as `tested`, `needs`, or `out-of-scope` in the same change.

### External-engine rules scenarios ledger

The ledger maps whole-file catalog coverage from XMage and Forge — every XMage
test file named for a catalog card, the six recent-set mechanic suites, and
every Forge rules or simulation test file naming a catalog card — plus selected
rules scenarios from XMage, Forge and Phase to managym witnesses. The
Comprehensive Rules and Oracle rulings decide the expected outcome. For example,
CR 510.1c allows free combat damage assignment even when an older upstream test
expects blocker ordering.
[Scenario ledger](tests/fixtures/external_scenarios.jsonl) ·
[Comprehensive Rules effective 2026-11-06](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt) ·
[XMage](https://github.com/magefree/mage/tree/2fa03deedc0950efa2a41563ea01c86823962524) ·
[Forge](https://github.com/Card-Forge/forge/tree/068513f95dba4820cd02d9c7c96581559f364fda) ·
[Phase](https://github.com/phase-rs/phase/tree/9afbeabdbb819761a01ea3b4b3267247befe4f8d)

Each JSON line identifies one upstream test by `(engine, source_file,
source_test)`. Use `xmage`, `forge` or `phase` for the engine. Copy the
repository-relative path and test name from the pinned revision. Record the CR
subrule the scenario turns on in `rule` (also for single-card rows; find a
card's rows by `source_file`) and describe the behavior in a one-line
`summary`. Sort rows by numeric rule, then by engine, path and test name.

```json
{"engine":"forge","source_file":"forge-gui-desktop/src/test/java/forge/game/combat/PlayerMustAttackTest.java","source_test":"neverRequiredToPayForAnAttack","rule":"508.1d","status":"needs","needs":["player-must-attack"],"summary":"A player may declare no attackers when their only attack would require paying a cost."}
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/combat/FirstStrikeTest.java","source_test":"firstStrikeLostMidCombat","rule":"702.7c","status":"tested","test":"rules::cr_702_keywords::cr_702_7c_losing_first_strike_after_first_damage_step_skips_regular_damage","summary":"A creature that loses first strike after dealing first-strike damage deals no regular combat damage."}
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/cards/cost/kicker/GatekeeperOfMalakirTest.java","source_test":"testCard","rule":"702.33e","status":"tested","test":"cards::zen::gatekeeper_of_malakir_triggers_only_when_kicked","summary":"Paying the kicker cost enables the creature's enters trigger, which makes the targeted player sacrifice a creature."}
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/multiplayer/BloodchiefAscensionTest.java","source_test":"test_BloodchiefAscension_DieBeforeEndTurn","rule":"800.4j","status":"out-of-scope","reason":"multiplayer","summary":"A turn continues to completion without an active player after that player leaves a multiplayer game."}
```

- **`tested`** — names an unconditional `#[test]` in a registered module.
  Reuse a `rules::<module>::<test>` or `cards::<set>::<test>` witness whenever
  it covers the scenario; several rows can share one test. Put general and
  multi-card witnesses in `tests/rules/cr_<section>_*.rs` and single-card
  witnesses in `cards/tests/cards/<set>.rs`. Use catalog cards or
  scenario-local effects; substituting an unauthored vanilla or generic-removal
  dummy is fine when its text is irrelevant, but never weaken an interaction
  with an unauthored mechanic. Fix localized bugs in `src/flow/` or a single
  card definition in `cards/data/<set>.json`. For a larger divergence, file one
  Task per root cause, keep the failing assertion, and mark the witness
  `#[ignore = "<task ID>: <reason>"]`.
- **`needs`** — lists one or more missing mechanics, subsystems or substantive
  unauthored card definitions as lowercase kebab-case slugs (use the mechanic's
  slug when a mechanic is missing, or the card's name when only the definition
  is). Reuse slugs across both ledgers so one search finds all affected rules.
  Reserve `needs` for work someone could author.
- **`out-of-scope`** — carries `reason` for methods inside a covered whole file
  that are not two-player Magic rules scenarios. Uses `multiplayer` (matching
  `cr_examples.jsonl`) for multiplayer-only tests and `upstream engine internals`
  for engine-specific assertions such as XMage turn rollback or Forge
  cache/serialization checks.

The offline guard checks row order, source uniqueness, status fields, test
references, and that every engine has at least one tested row.
[Ledger guard](tests/rules/external_scenarios_ledger.rs)
After adding a card batch, `scripts/external_census.py` checks that every
`@Test` in whole-file scope has a row and that no row is stale. It prints
each missing `(engine, source_file, source_test)`, each XMage or Forge row
whose test no longer exists at the pin and each `needs` slug that is now a
catalog card, and exits nonzero if any are listed. It is stdlib only and not part of
CI. Its first run makes gitignored sparse checkouts at the pinned commits under
`.cache/external/` (network once) and later runs read them offline. Selected
topic-file and Phase rows stay curated by hand.

Run these from the repository root:

```bash
# Check the ledger, then its whole-file coverage at the pins.
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(external_scenarios)' --test-threads 2
uv run --no-project python scripts/external_census.py

# Run all active rules witnesses, or count ledger rows by rule section, engine and status.
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test-threads 2
jq -r '[(.rule|split(".")[0]), .engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c

# Find all rows for one card test file, or affected rules across both ledgers.
jq -r 'select(.source_file|endswith("/DoublingSeasonTest.java"))|[.source_test,.status,(.test//.reason//(.needs|join(",")))]|@tsv' \
  managym/tests/fixtures/external_scenarios.jsonl
jq -r 'select(.needs|index("multi-blocking")?)|.rule' \
  managym/tests/fixtures/{cr_examples,external_scenarios}.jsonl

# Locate filed bugs across both rules and card tests, then run ignored tests.
git grep -n 'ignore = "' -- managym/tests/rules managym/cards/tests/cards
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --run-ignored only --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym-cards --test hob --run-ignored only --test-threads 2
```

The census prints:

```text
catalog: 1838 non-basic cards
whole-file scope: 92 files, 391 tests (xmage 301, forge 90)
cards with dedicated XMage files: 71 (3.9%)
dedicated XMage subjects with only out-of-scope rows: 4
whole-file ledger rows: 59 needs, 51 out-of-scope, 281 tested
missing ledger rows: 0
stale ledger rows: 0
```

### Oracle rulings ledger

The ledger records Wizards rulings attached to deck-entry cards in
`managym_cards::catalog()`. Every catalog card is audited in either the ruling
ledger or the zero-ruling list; VOW, FRA, HOB, FIN, TLA, TLE, FDN, and MSH also pin
their deduplicated ruling counts in `CLOSED_SETS`, including reprints.
Meld rulings appear on the component cards. General release-note rulings have
their own ledger below.
[Oracle rulings and cards audited with zero rulings](tests/fixtures/oracle_rulings/) ·
[Scryfall bulk data](https://scryfall.com/docs/api/bulk-data)

When adding cards, rebuild the extension and refresh the printing records.
The census joins each card's Oracle ID to Wizards' ruling text and prints
JSONL stubs for missing rulings on stdout. The report and missing zero-ruling
keys go to stderr. [Card-batch handoff checks](../docs/development.md#card-batch-handoff-checks)

```bash
uv run python scripts/cards/refresh_printings.py <default-cards.jsonl.gz>
uv run --no-project python scripts/rulings_census.py --set <set> --dump-missing
```

Review each stub against the ruling and the Comprehensive Rules. Replace the
authoring-only `comment` with a one-line `summary` and verify any prefilled
classification. Use one of the following dispositions.

| Status | Required evidence |
| --- | --- |
| `tested` | A registered Rust `#[test]` named by `test` as `cards::<set>::<fn>` or `rules::<module>::<fn>`. Fix a divergence or file it and mark the reproducer `#[ignore = "<bug task ID>: <reason>"]`. IDs may be six lowercase hex digits or `MTG-<n>`. |
| `needs` | One or more missing card or mechanic slugs in `needs`. Reuse the lowercase kebab-case slugs from the other rules ledgers. |
| `out-of-scope` | A specific `reason`, such as Commander, multiplayer, table procedure, or an informational note. |

Each row has a unique `(card, ruling_hash)`. Append each batch's new rows to
the shard. The hash is the first 12 lowercase
hex digits of SHA-256 over the text after straightening curly quotation marks,
collapsing whitespace to single spaces, and trimming. Keep the earliest
publication date in `YYYY-MM-DD` form. Identical text across cards shares
its summary and disposition, including the reason or missing slugs.
Tested rows may name different witnesses. When a ruling restates a release-note
ruling, give both ledgers the same disposition and reuse its witness when it
covers the full ruling. Write Oracle rulings to `oracle_rulings/<set>.jsonl`,
using the set in the card's definition key. For a card with zero rulings, add
its key at the end of that set's `<set>.none.txt` in the same directory. Local `lf sync`
union-merges additions to the same set file.

To read all rulings for a card, select its definition key.

```bash
jq 'select(.card == "vow.arm_the_cathars")' managym/tests/fixtures/oracle_rulings/vow.jsonl
```

Run both checks from the repository root.

```bash
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci \
  --ignore-default-filter --test rules_tests -E 'test(oracle_rulings)' --test-threads 2)
uv run --no-project python scripts/rulings_census.py
```

A clean whole-catalog census prints:

```text
rulings snapshot: 2026-12-06T22:00:33.124+00:00
scope: catalog (2147 cards: 1246 with 5288 rulings, 901 with none)
ledger rows: 5039 tested, 3 ignored, 99 needs, 147 out-of-scope
missing rulings: 0
missing zero-ruling cards: 0
stale rows: 0
```

The offline guard checks row schema, unique identities (accepting any line order
after a `merge=union` merge while rejecting duplicate keys), shared
classifications, and test references. It requires every
catalog card to appear in exactly one ruling fixture and verifies the pinned
counts for closed sets. The printing-record guard checks that every card
has a record and a unique Oracle ID.
[Ledger guard](tests/rules/oracle_rulings_ledger.rs) ·
[Printing records](cards/src/printings/)

The census fetches a fresh Scryfall snapshot. Use `--rulings <path>` for local
JSONL or gzip and repeat `--set` to scope an audit to specific sets. A changed
publication date or a `needs` card now in the catalog counts as stale. In-flight
and partial sets stay unpinned until they close.

### Release-note mechanic rulings ledger

Each covered set has one row per mechanic ruling or prose rules update in
Wizards' release notes, including rulings for returning mechanics. When adding
a set, record its code, release-note URL and ruling count in the guard's
`SETS` table. Append new rows, numbering rulings
from 1 within each section in `mechanic_rulings/<set>.jsonl`. Local `lf sync`
union-merges additions. The offline guard accepts any line order and rejects
duplicate `(set, mechanic, n)` keys. Give each ruling its governing CR subrule
and a one-line paraphrase.
[Mechanic rulings ledgers](tests/fixtures/mechanic_rulings/) ·
[Guard and release-note sources](tests/rules/mechanic_rulings_ledger.rs)

Use the [CR example ledger's status fields](#comprehensive-rules-example-ledger).
A `tested` row points to a test using a real card from the set, or to a
rules test for an engine-wide change. Follow current Comprehensive Rules
when they supersede a published ruling. Keep the original ordinal and explain
the change in the summary. For `needs`, name the missing behavior or card.
Commander rulings and informational notes can be `out-of-scope`.

Name the ruling beside its test, for example
`// Release notes: vow/cleave #1 (CR 702.148a)`. When several sets share a
ruling, put the scenario in `tests/support/cards.rs` and call it with each
set's card. Card-specific Oracle rulings can reference the same test.

Run the guard from the repository root to print the count table for a closing
PR. The `tested` column counts rows with active witnesses. The `ignored`
column counts rows whose witness carries a bug ticket. The guard reads test
attributes to produce these counts.
[Card-batch handoff checks](../docs/development.md#card-batch-handoff-checks)

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(mechanic_rulings)' --no-capture
```

Inspect one section.

```bash
jq 'select(.set=="vow" and .mechanic=="cleave")' managym/tests/fixtures/mechanic_rulings/vow.jsonl
```

### Judge rules Q&A ledger

The ledger covers English Cranial Insertion columns from January 2021 through
the July 2025 hiatus. Verify each interaction against current Oracle text and
the Comprehensive Rules effective November 6, 2026.
[Judge Q&A ledger](tests/fixtures/judge_qa.jsonl) ·
[Archive index](tests/fixtures/judge_qa_index.json) ·
[Comprehensive Rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt) ·
[Cranial Insertion](https://www.cranial-insertion.com/)

The census uses card links in the prompt and quiz choices. All linked nonbasic
cards must be catalogued, and at least one must belong to a closed set in
`SETS` (`fdn`, `tla`, `fra`, `hob`). Selected `QUIZ_COLUMNS` waive the
closed-set requirement and can include cardless questions. The two
`FOUNDATIONS_COLUMNS` (4314 and 4318) qualify in full. Record any unbuilt
card or mechanic the interaction requires, including cards named without links.

Each row has a unique question permalink (`url`), publication `date`,
one-line `summary`, and current CR subrule (`rule`). Sort by numeric rule,
then URL. An out-of-scope question governed solely by tournament policy can
omit the rule and sorts first. Coverage uses the same statuses as the
[CR example ledger](#comprehensive-rules-example-ledger).

- `tested` names a Rust witness as `rules::<module>::<test>` or
  `cards::<set>::<test>`. Fix divergences or tag a reproducing witness with
  `#[ignore = "<bug task ID>: <reason>"]`.
- `needs` lists missing mechanics or cards as lowercase kebab-case slugs.
  The report counts these questions as blocked.
- `out-of-scope` gives the `reason`, such as multiplayer or tournament policy.

Record CR numbers printed in the answer under `cites`. Use `disagreement`
for an answer that was wrong when published, or `superseded` to name a later
rules or Oracle change. Both apply alongside the coverage status. For example,
the Bear Cub witness tests damage assignment under CR 510.1c, and its
`superseded` note records when Foundations removed blocker ordering.
[Bear Cub question](https://www.cranial-insertion.com/article/4302#q5)

For `judge_qa.jsonl` edits, `scripts/verify_plan.py` runs the Rust guard and
offline census without building the native extension. Local card-source checks
are Rust-only. Before publishing a card batch, run `check` to see which rows
are missing or stale. Use `mine` to print qualifying candidates as JSON lines.
CI's Python Unit Tests run `check` on catalog, ledger, index, and census script
changes. Update newly qualified questions and catalogued `needs` slugs in the
same PR, with witnesses for `tested` rows.

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(judge_qa_ledger)' --test-threads 2
uv run --no-project python scripts/judge_qa_census.py check
uv run --no-project python scripts/judge_qa_census.py mine | head -3
```

A clean census prints output like:

```text
index: 236 columns (4307 questions) since 2021-01-01
in-scope mined: 51 (tested 45, blocked 3, out-of-scope 3)
overlays: superseded 1, disagreement 0, ignored divergences 0
superseded: tested 1, blocked 0, out-of-scope 0
missing ledger rows: 0
stale ledger rows: 0
```

If `judge_qa_index.json` is missing or disagrees with the pinned archive counts
or Comprehensive Rules effective date, `mine` and `check` exit 1 and prompt you
to run `fetch`. `fetch` is the only networked command (`--delay 1.5`,
`--cache-dir`, `--timeout 60`, `--retries 3`): it downloads the pinned archive
and Comprehensive Rules into `${XDG_CACHE_HOME:-~/.cache}/managym/judge_qa`,
validates each source by parsing before writing it to the cache, retries
transient HTTP, timeout, and truncated-body errors with backoff, and rewrites
`judge_qa_index.json` once every pinned source parses. Rerunning `fetch` after
a failure resumes from valid cached files. Run it after changing `ISSUES` or
the CR pin. `mine` and `check` apply `SINCE` when reading the index.

```bash
uv run --no-project python scripts/judge_qa_census.py fetch
```

To audit the index against upstream, pass a fresh directory to `--cache-dir`
and review `git diff -- managym/tests/fixtures/judge_qa_index.json`.

### Comprehensive Rules citation check

An offline guard verifies that every `CR <num>` citation under `managym/`
(`.rs`, `.py`, `.md` and card `notes` in `cards/data/*.json`, excluding
`target/`), repository `docs/` and the release-note ledger's `rule` field names a rule
in the pinned Comprehensive Rules (`cr_rules` in
[judge_qa_index.json](tests/fixtures/judge_qa_index.json), effective
2026-11-06). It proves the number exists, not that it is the right rule. Run it from the repository root:

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_citations)' --test-threads 2
```

The scanner parses single citations (`CR 605.1a`), comma- and slash-separated
lists (`CR 601.2b, 605.3b`), range endpoints (`CR 601.2a–i`, `CR 704.5g-h`),
and bare section numbers (`CR 605`, accepted when any rule in that section
exists). A failure prints each `path:line` and unknown rule number so shifted
subrules (such as Meld moving to `713` or Adventures to `716`) are caught before
merge. When updating to a newer Comprehensive Rules edition,
`uv run --no-project python scripts/judge_qa_census.py fetch` refreshes
`cr_rules` in `judge_qa_index.json`.
[Citation guard](tests/rules/cr_citations.rs)

### Ability coverage fuzzing

`semantic_conformance coverage` sweeps catalog cards in bounded seeded play,
reports which printed abilities resolved, and records failure receipts for
panics, timeouts, invariant breaks and `AgentError`s. The runner checks engine invariants after setup and after every command,
with native trivial-decision skipping enabled. Run it in debug (without
`--release`) so engine `debug_assert!` invariants stay live:

```bash
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report target/semantic-conformance/ability-coverage.json \
  --summary-md target/semantic-conformance/summary.md \
  --failure-dir target/semantic-conformance/coverage-failures
```

A passing sweep prints the report paths and counts.

```text
coverage: <definitions> definitions, <abilities> abilities (resolved <N>/<M> rated, <S> stacked_never_resolved, <U> never_reached; <A> applied, <P> never_applied), 0 failures
report: target/semantic-conformance/ability-coverage.json
summary: target/semantic-conformance/summary.md
played <cases> cases / <commands> commands
```

The optional `--summary-md` writes the Markdown that nightly CI publishes,
including coverage totals by ability kind and status and a replay command for
each recorded failure.

Scope selection takes either `--sets all|<csv>` (for example `--sets fdn` or
`--sets vow,fra,hob,tla,fdn`) or `--cards <csv>` using comma-separated catalog
keys (for example `--cards m13.krenko_mob_boss,lea.lightning_bolt`), never
both. A named set selects every catalog card printed in that set, including
reprints (matching `world::set_cards` and format admission — for example,
`--sets fdn` includes `m13.krenko_mob_boss`), while `--sets all` sweeps every
non-fixture card once. Unknown set codes or card keys fail before any game
starts.

In each card's first game, the selected front-face card starts in its owner's
hand. Both players keep their opening hands, and every card moved during setup
comes from its owner's 60-card deck. The owner has four of each basic land, two
ready Changelings, support spells in hand and cards in the graveyard. The
opponent has creatures of all five colors, an artifact, an enchantment, a
nonbasic land and targeted instants.

The selector prioritizes legal actions that exercise unresolved printed
abilities on the card's front, back and meld faces. For example, it taps a
wanted mana source to pay for a spell and passes priority to let a wanted
activation resolve. The catalog key and `--seed` determine tie-breaking.

The first game runs for up to `--max-commands` steps. With a cap of at
least two, unresolved abilities get a shared follow-up for each starting
zone they need. Their printed rules determine which cards, tokens and counters
to stage and which legal actions to prefer.

- **Battlefield.** The card starts ready. A planeswalker gets loyalty for
  its wanted activations. A Saga starts one lore counter below the earliest
  wanted chapter, including the chapter that transforms it for a back-face
  ability. The player who needs to scry gets a scry spell. A Werewolf can
  transform at upkeep after a spell-free turn or two spells cast by one player.
- **Graveyard.** The card can activate or trigger here, or use a cast route
  such as Disturb or Flashback. A follow-up can stage a land for graveyard
  landfall or Blood tokens for a sacrifice cost.
- **Hand.** Casting the card can exercise entry choices, Ward or a
  counterspell. The selector can satisfy raid before casting or wait for
  night so a Daybound card enters on its back face.
- **Omen and Adventure.** A separate hand game reserves the card for its
  inset spell. Prepared spells follow their printed route instead. The card
  starts in hand if it enters prepared, or on the battlefield if an ability
  there prepares it.

A follow-up for a mana ability allows either player to float mana at
priority. This also lets an opponent use a mana ability granted by the
tested card.

Shared games use half the command cap, rounded down. A battlefield game
can use the full cap for three or more loyalty activations or to transform
a Saga and use its back face. After the shared games, each remaining ability
gets a solo attempt at the full cap unless an earlier attempt resolves it.
The ability determines its staging. Its seed combines the run seed, card key
and ability key. Every follow-up ends early when its wanted abilities resolve.

Counts accumulate across a card's games, and each card and its back face are
measured only in that card's games, so their rows agree across `--sets all`,
`--sets <csv>` and `--cards <csv>` at the same seed and command cap. Meld
results can gain coverage in any game. In the summary and report, `cases`
counts completed front-face cards and `commands` totals steps across first
games, follow-ups and solo attempts.

The JSON report at `--report` is deterministic apart from `elapsed_ms`. It
lists every non-fixture `Card`, `BackFace` and `MeldResult` row in scope, with
each printed ability keyed by `(definition, face, kind, printed_index)`.
The definition uses the catalog key when assigned and the registered name
for a keyless meld result in the full sweep. Each ability has a status:

- **`resolved`** — `resolved > 0` (declining a "may" still resolves under CR
  608.2d; mana abilities increment `stacked` and `resolved` together; spells and
  abilities whose resolving effect ends the game, such as Felidar Sovereign,
  also count as resolved).
- **`stacked_never_resolved`** — `stacked > 0` and `resolved == 0` (countered,
  fizzled, failed intervening "if" triggers, or still on the stack when the
  command cap hits).
- **`never_reached`** — `stacked == 0` and `resolved == 0` (start-state,
  generator or rules-impossible slots).
- **`applied` / `never_applied`** — replacement and prevention effects, which
  never use the stack.

Keywords and ordinary statics are listed. Ward and vanishing's generated
triggers count toward their printed keyword static slot. A static replacement can be
`applied` or `never_applied`. A static that grants a tracked ability receives
that ability's counts. Unused grants read `never_reached` for resolution or
`never_applied` for prevention and replacement. The report includes `totals`
by kind and status. `never_reached_by_kind` and `stacked_never_resolved_by_kind`
rank ability kinds by how many rows have that status, with sample cards; row
counts live in `totals`. The CLI prints `resolved N/M rated` for the resolution-rated rows.
An in-scope count without a rated printed row fails the run and names the key.

Every distinct failure writes one `FailureReceipt` JSON under `--failure-dir`
(deduplicated by error string, keeping the shortest action tape). Coverage
receipt filenames include the card key. Each schema-v3 receipt records the
start, seeds, action tape up to the failing step, last checkpoint and error
string. The start contains the decks and `GameStateEdit`s. Two optional fields
record counters placed after the edits (`post_counters`, default empty) and
whether both seats can float mana at priority (`mana_floats`, default
`false`). The writer omits both fields at their defaults. Paired `fuzz`
receipts require those defaults and empty edits for an ordinary turn-one start.

The watchdog bounds each step and the initial setup by `--case-timeout-ms`
(default `30000`). On Unix it measures process CPU time. Other platforms use
wall time. A timed-out step writes a receipt with the pending action on the
tape and exits non-zero. Coverage writes partial reports for the completed cases
and prints its `coverage:` summary line. The Markdown names the stopped card.
In the JSON, `stopped_at` names that card and `not_run` lists the remaining
front-face keys. Pass those keys back as
`--cards "$(jq -r '.not_run | join(",")' report.json)"` when the list is nonempty.
A completed sweep also exits non-zero if any failure was recorded. The
`fuzz` watchdog uses the same 30-second default.

Replay any failure receipt from `coverage` or `fuzz` with:

```bash
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  replay target/semantic-conformance/coverage-failures/<receipt>.json
```

Replay follows the recorded `action_tape` for every `FailureReceipt` (so
coverage receipts keep reproducing even when selector heuristics change under
the same `content_digest`). If the engine no longer offers a recorded action,
replay reports a drifted reproduction. If the tape ends before the command cap,
replay also checks whether the next decision is stuck with a missing or empty
action space. It does not take another action. Timeout receipts report
`reproduced` with the timed-out step and its measured time, or
`no longer times out` with the slowest recorded step. Other failure receipts
compare the original step, action tape, last matching checkpoint and error.

### Differential conformance checks

The conformance runner checks the same properties in `fuzz`, `coverage`, and
failure-receipt `replay`. Each receipt records the action tape and the failed
property. These checks run outside the engine's normal game loop.

- **History.** At setup and after each command, fold the committed event
  ledger and compare it with current and previous turn history, casts, damage,
  attacks, graveyard arrivals, step draws, and day/night. Life totals start
  from the post-setup values so scenario life edits work. The fold also checks
  ordinals recorded in events, including draw number and mana spent casting.
- **No-op writes.** At setup, every 16 commands, and at the final boundary,
  apply no-op writes to a clone. Tapping a tapped permanent, removing an
  absent counter, and other no-ops must preserve the entire checkpoint,
  including the state hash and committed, pending, and observation event counts.
- **Replacements.** At those same boundaries, audit automatic replacements
  and player choices on clones. Candidate identities must be distinct, each
  effect may apply only once (CR 614.5), and a prohibition must leave the
  checkpoint intact with no replacement applied (CR 614.17). Constructed
  boards check precedence (CR 616.1c–g), affected players, and APNAP order.

The ledger omits some event-time characteristics. Combat-hit snapshots need
matching source appearances and recipients in ledger order. Land-entry and
+1/+1 counter history use bounds from recorded entries and placements. Meld
departures account for the second card's graveyard arrival. The exhaustive
`PlayerTurnHistory` comparison in `src/conformance/differential.rs` identifies
the fields that have no ledger event.

Run the checks in debug mode.

```bash
CARGO_BUILD_JOBS=2 cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  fuzz --root conformance/semantic-kernel-w17-v6 --seed 24301 --cases 32 \
  --max-commands 512 --failure-dir target/semantic-conformance/failures

CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --profile ci --test-threads 2 --ignore-default-filter \
  -E 'test(differential) | binary(semantic_conformance_tests)'
```

### Native allocator

Native builds use `mimalloc` by default (`default = ["mimalloc"]`). Pass
`--no-default-features` to Cargo to select the system allocator. Build and
install the matching extension from `managym/`, then measure native four-thread
collection from the repository root.
[Extension rebuild instructions](AGENTS.md#rust-commands-and-bindings)

```bash
uv run --no-sync python scripts/bench_sharded_collection.py --expect-allocator mimalloc
```

For the system comparison, pass `--no-default-features --features python` to
Maturin and `--expect-allocator system` to the benchmark. `--no-sync` preserves
the local build. The benchmark checks `managym.NATIVE_ALLOCATOR` before timing.
The separate Cargo feature `benchmark` counts Rust allocation requests
on either allocator and sets `managym.ALLOCATION_COUNTING` to true. Use it for
footprint diagnostics. Collection timings require counting to be disabled.

## Style

```rust
// filename.rs
// One-line purpose of file

use crate::flow::game::Game;
use crate::state::player::PlayerId;
```

Prefer explicit types and focused modules. Keep game behavior in enums +
`match` expressions instead of inheritance-like abstractions.

Bounded observation encoders reserve card rows after the owner's visible cards
for outside candidates. Their seven zone bits stay zero and the explicit outside
bit is set; action focus uses the same padded object table as the model. The
current default has 512 action rows. Card, permanent, action and focus capacity
excesses raise encoding errors by default; they must not be treated as a random-policy
fallback. An explicit `action_overflow="first-legal"` policy retains the first
`max_actions` legal actions with their original indices and Commands. The TLA
pilot selects 64 slots and records replay-linked cutoff counts; the native and
Academy legal action sets remain complete. Other capacity excesses still fail.
Complete outside program bindings and public known-hand definition
counts still require the semantic input path during the Learn migration.

The optional [policy-history v1 projection](../docs/observation-and-model.md#policy-inputs) is a bounded
derived suffix updated at the native event append. Observation reads share it;
clone and diagnostic injection must preserve its documented lifecycle.

Every match, authored or not, runs on the world's one catalog
(`cards::content_pack::default_content_pack`): every set-file definition in name
order, so authored setups are decklists over the world pool, not packs.
`PlayerConfig.submitted` (Python: `world="world"`, `managym.WORLD_SETUP`, set by
`Deck.player()`) submits a deck to the installed world: it must pass
`development-v1` admission against the world's supported cards (see [decklist
import](../docs/engine.md#decks)) or reset fails. Fixed setups and tests leave
it unset and run as given without submitted-deck construction checks.
Any other `world` value is rejected: authored content packs are retired.

Mana feasibility and production share typed costs and pools. `ManaClass`
retains each class's spending restriction and spend effect; `SpendingContext`
distinguishes casting, activation and resolving costs. A player's `ManaPool`
keeps, unit for unit, the object that produced its mana (`ManaOrigin`); units
of one class and color are interchangeable, so the oldest is spent first.
Among pooled units of different classes that can pay the same pip, the
automatic payer spends the most specific first (`ManaClass::spend_order`):
mana only some costs can use, narrowest restriction first, or mana whose rider
applies to this cost; then ordinary mana; last, mana whose rider this cost
would waste. Manual payment offers every class in its usual order.

A spell moves to the stack when announced (CR 601.2a). Its stack entry
shows X, kicker, modes, targets and their divided amounts as the caster
chooses them. Payment refers to that entry for the announced targets instead
of keeping its own copy. Permissions, alternative costs and exile links use
the recorded origin. When the move can change a cost reduction, the
affordability check prices the spell on a fork after the same move.

For casts and activations, `Payment` holds the announced operation, its
ordered list of costs still owed and one receipt. Mana abilities happen
before cost payment (CR 601.2g–h). They add mana to the pool without spending
it, so later abilities can read those unspent units. A sacrifice or discard
chosen in advance stays available until it moves. Once mana abilities finish,
the payer can delve a card that such a cost puts into their graveyard. Printed
graveyard exiles are chosen after spending mana, so they can include a card
sacrificed for mana. The receipt records each chosen object, its contribution,
mana spent with its origin and rider, and life paid. The spell, its resolution
and the entering permanent's triggers share that receipt. An activated
ability keeps its own as `paid`.

Waterbend, convoke, improvise and delve pay part of a mana cost with something
other than mana, so they are the `Help` of the `Mana` component and no step of
their own: while it is owed the payer may tap a creature or artifact, or exile
a card from their graveyard, each paying {1} and adding a contribution, or pay
the rest with mana. One rule (`Game::help_taps`) says what a direct tap may
pay: by convoke an owed pip of the creature's color or {1}, by improvise {1},
and {1} of the announced waterbend part by any artifact or creature. Each
payment that leaves the rest payable is offered, and the payer chooses
(`CostComponent::TapPays`) when a tap has more than one: a white creature may
convoke {W} or {1}, and under Hama's waterbend a creature may convoke or
waterbend {1}; the receipt's `Toward` keeps which. That choice's mode names
the payment, the same in every decision (`TapPayment::mode`): 0-4 one
{W}/{U}/{B}/{R}/{G} pip by convoke, 5 {1} by convoke, 6 {1} by improvise and 7
{1} of the waterbend part. Only payable modes are offered, so they are sparse,
and the choice focuses the permanent just tapped. The pure solver splits a
cost's generic mana into what those taps may pay (`help_obligations`).
Coupled payments keep the whole remaining cost and recalculate legal taps
and Delve exiles after each step. A direct tap or delve closes the
mana-ability window. On a coupled board, a waterbend payment therefore offers
legal fixed-source `TapForMana` steps so mana production can finish ahead of
waterbend taps; uncoupled boards keep waterbend spaces without extra fixed-land
taps. A creature can still tap toward a cost before being
sacrificed for another part of it. `PrintedCharacteristics.mana_assists`
(`ManaPaymentAssists` over `ManaPaymentAssist::{Convoke, Improvise, Delve}`)
gives a spell those keywords and `StaticAbility::SpellsHaveAssist` gives them
to other spells; per CR 601.2f–h and 702.51b, payment assists apply only after
the spell's total cost is determined.
The same witness reserves a creature tapped for a colored pip, including
while a nested mana ability is being paid. For example, Airship Engine Room
can supply generic mana while a white creature remains available to convoke
a white pip for Guardian of Vitu-Ghazi. The player chooses convoke, improvise
and delve contributions even with automatic mana payment.

The same mana payment matches either color of a two-color hybrid symbol
(CR 107.4e and 601.2h). Exact floating mana pays without an extra decision.
If different units can be spent, the ordinary mana-spend decision records
what the caster uses. When the half affects the total cost, such as a
monocolored hybrid symbol or a matching colored reduction, the caster fixes
the half before pricing and only sees choices that leave a payable completion.
Printed mana value and colors follow the card.

For each Phyrexian pip or symbol covered by K'rrik, the payer can choose
“Pay 2 life” and keep funding the remaining cost. The engine records the
life on `PaymentReceipt.life` when payment completes. A creature of the
matching color can also convoke a printed Phyrexian pip.
[Phyrexian mana and life-for-mana substitution](../docs/engine.md#phyrexian-mana-and-life-for-mana-substitution)

Spell costs on `PrintedCharacteristics` separate the three Comprehensive Rules
layers:

- **`alternative_costs: Vec<AlternativeCost>` (CR 118.9)** — mutually exclusive
  replacements for the mana cost (`Pay { cost, condition }`, `Evoke`, `Sneak`,
  `WebSlinging`, `Cleave`, `Overload`), plus battlefield grants via
  `StaticAbility::SpellsHaveAlternative`. For example, Force of Negation uses
  `AlternativeCost::Pay` with `PaymentCost::ExileFromHand` and
  `Condition::not(Condition::YourTurn)`; Blasphemous Edict uses
  `AlternativeCost::Pay` with `PaymentCost::Mana({B})` and a 13-creature
  condition; Leonardo, Leader in Blue uses `AlternativeCost::Sneak({3}{W}{W})`
  and checks `Condition::CastWithKeyword(PlayKeyword::Sneak)`.
- **`additional_costs: Vec<AdditionalCost>` (CR 118.8)** — mandatory and
  optional additive costs (`Pay`, `Kicker`, `Optional`, `FlashSurcharge`,
  `Replicate`, `Bargain`, `Gift`) that still compose with any chosen
  alternative (CR 118.9d).
- **`mana_assists: ManaPaymentAssists` (CR 601.2h)** — 1-byte bitset
  (`Convoke`, `Improvise`, `Delve`), plus `StaticAbility::SpellsHaveAssist`.

Casting Goblin Bushwhacker under World War Hulk's `NextSpellFree` opens
`PendingChoice::FreeCastChoice` before X and optional cast costs: choosing the
waiver records `CastAlternative::Free`, still asks kicker (`kicked = true`,
total `{R}`, CR 118.9d), and never offers a second alternative such as cleave,
web-slinging, or sneak on spells that have one (CR 118.9a). `CastChoices`
enforces that exclusivity with one `alternative: Option<CastAlternative>` field
(`Free`, `Permission`, `Warp`, `Cost(usize)`, `TextSwap(Cleave | Overload)`), written only through
`CastChoices::choose_alternative`. `Cost(i)` indexes the spell's unified
alternative-cost list (`Game::alternative_costs(object, cast)`): printed
`alternative_costs` followed by functioning `SpellsHaveAlternative` grants in
announcement order, deduplicated by value (CR 118.9a, 601.2b). `PendingChoice::CastCostChoice`
advances through `CastChoiceStep::Alternative(usize)` over that list (skipping
closed, unpayable, and face-bound `Cleave` and `Overload` entries; web-slinging prices ordered
first) — accepting any alternative skips all remaining alternatives and moves
straight to `CastChoiceStep::Additional`, while declining moves to the next
alternative and then to additional costs over the base mana cost.

`AlternativeCost` answers `mana()`, `nonmana()`, `condition()`, and
`keyword()` (matching `PlayCost::nonmana()` for permission-granted alternatives
such as graveyard sneak), so casting flow never branches on printed keyword
variants. `Game::spell_cost_branches` compiles every non-mana component —
chosen alternative non-mana costs (`PaymentCost::ExileFromHand`,
`web_slinging_return()`, `sneak_return()`), permission extras, mandatory
`AdditionalCost::Pay`, and chosen optional additional costs (`Kicker`,
`Optional`, `Bargain`) — through `CostComponent::resolving_toward`, keeping a
single branch when no `AnyOf` component is present and avoiding allocations on
plain spells. `CastChoices.kicked` records only optional additional costs
(`Kicker`, `Optional`, `Bargain`, `Gift`), never `FlashSurcharge` or any
alternative cost (`Sneak`, `Evoke`, `WebSlinging`, `AlternativeCost::Pay`).
Replicate tracks its replication count separately from announced `{X}`
(CR 702.56a). Keyword alternatives record their `PlayKeyword` on the payment
receipt's `cast_with` (propagating through stack copies and
`SpellEntry.cast_keyword` to `Condition::CastWithKeyword`) and project
`cast_with` across Scene, `Experience`, and `text_observation` without setting
`kicked`. Catalog `public["cast_option"]` reads
`PrintedCharacteristics::kicked_cost` strictly from optional additional costs
that set `kicked` (never alternative costs or flash surcharges). Optional
waterbend labels as `"optional cost"` and still feeds frozen `v11`
`kicker_cost` via `PrintedCharacteristics::optional_cost`.
[Spell costs](../docs/engine.md#spell-costs) · [Casting rules](../docs/engine.md#zone-changes)

Alternative costs (`AlternativeCost::Pay` and keyword return constructors) and
mandatory or optional additional costs (`AdditionalCost::Pay`, `Kicker`,
`Optional`) share the `PaymentCost` vocabulary an activation uses: "sacrifice a
creature" is `Sacrifice`, "exile a blue card from your hand" is
`ExileFromHand` (excluding the spell being cast), "discard a
card" is `Discard` (every card in hand but the spell being cast), "waterbend
{X}" is `Waterbend { x: 1, .. }` with its {X} announced with the spell's,
"pay X life" is `LifeValue(Box::new(EffectValue::X))`, owed and announced
even under a mana waiver and sharing one budget with life spent on mana,
optional waterbend is `PaymentCost::waterbend(n)`, teamwork is
`PaymentCost::teamwork(power)`, and an "or" ("sacrifice a creature or pay {3}",
"pay 5 life or pay {2}", "forage or pay {B}") is an `AnyOf` whose way of paying
is announced before targets (CR 601.2b). The forage branch is one `Forage`
component whose step offers a Food to sacrifice or the graveyard cards to exile
(the first commits to three). An activated ability lists its costs in `costs`
as `PaymentCost` entries, which become these components in a fixed order: {T}
is `PaymentCost::source(How::Tapped)` and a loyalty symbol is
`PaymentCost::Loyalty`. Its mana cost stays the separate `mana_cost`, as a
spell's does, because it carries the spending purpose, {X} and the reductions
and increases statics apply. Crew, saddle, and teamwork (`PaymentCost::crew`,
`saddle`, `teamwork`) are the same `TapPower` component, toward `Crew`,
`Saddle`, or `Teamwork`. The payer can finish after meeting the power
threshold, or keep choosing contributors. The selected creatures tap together,
using their power before any of them tapped. A contributing creature can
trigger a `Crews` ability above the crew activation. A saddled Mount carries a
`Modification::Saddled` record until end of turn.
Station
(`PaymentCost::station()`) is a one-creature `Tap` component
toward `Station` that never offers the source; an activated ability's
resolving frame carries its receipt, and the station effect reads the tapped
creature's power from it (`EffectValue::StationAmount`). While the ability
is on the stack, both viewers see the amount used by the counter instruction
before replacements. It follows the tapped creature's power, down to zero,
and uses its last known power if it leaves the battlefield. Tapestry Warden
uses higher toughness for combat damage and station. A Spacecraft's
"N+" lines are static abilities conditioned on its charge counters.
Elvish Refueler lets you reuse a spent exhaust ability during your turn
until you begin your first exhaust activation. The turn record counts the
announcement before costs. A previously used exhaust mana ability cannot
fund the activation that closes this permission.

The automatic payer funds the mana component with mana. Both payment settings
let the player choose objects for crew, saddle, station and other costs,
contributions for convoke, improvise or delve when mana alone falls short,
and whether to spend life on a pip. Waterbend taps are automatic.
Spending is a native unit/class decision whenever receipts or remaining pools
differ, including generic colors, restrictions, riders and combat expiry. Each
offer can complete every saved payment. Partial spending, nested activation
fees and their saved caller survive exact forks and Command replay; the spell's
receipt excludes those fees. Academy and policy inputs expose the same choices.
Chosen-color mana abilities pay their activation costs before their
immediate output decision. `Game::characteristics` derives battlefield grants;
those granted mana abilities never become activated stack objects. Waterbend
taps are cost payment, not tapping for mana. The view is the one reader of a
battlefield permanent's characteristics, legendary and ward included: the
legend rule reads its `is_legendary`, and every permanent observation characteristic reads it there (`tests/cards/observability.rs` classifies each
field as layered or printed by definition).

The cached raw layer board tracks discovered reads of mana pools and tapped
state, including nested predicates and granted statics. Independent pool/tap
writes retain the board and fixed activations; dynamic activation outputs and
costs refresh separately. While the ability layer reads one unchanged board,
it remembers the last simple card-type threshold it checked. Copies of
Hallowed Haunting reuse the seven-enchantment result until a different
controller, card type or count replaces it.
Each grant still applies in dependency and timestamp order. During a batch of
power and toughness modifiers, Dollhouse of Horrors tokens with the same
controller share one Construct count. The next batch counts from its updated
board. Source-relative counts use each source separately.
On an unchanged position, Voldaren Estates controlled
by the same player share one Vampire count. A discount that reads its source
checks that source separately. Trigger kinds follow raw layer dependencies. Immutable
scans use `layer_views` (or `characteristics_many` when activation finalization
is needed), preserving caller order and validating the shared board once in
debug. Singular reads retain their cache checks. Opt-in `benchmark`
instrumentation attributes board, clone and dependency work without adding
counters to ordinary wheels.

A resolving spell remains on the stack until the zone-move authority commits
its departure. A spell cast with flashback carries that choice onto the stack.
A Zombie cast from the graveyard with Zul Ashur pays its normal cost, enters
the battlefield on resolution and returns to the graveyard if countered.
With Muldrotha in play, you can choose which permission casts the Zombie.
Casting through Muldrotha spends its creature allowance for the turn, even
if the spell is countered. Using Zul Ashur leaves that allowance available.
The zone-move authority applies flashback exile replacement and captures
cast provenance before removing the stack object. Do not remove spells early in
countering or finalization. Copied tokens detach immutable characteristics from
the source definition, retain its semantic identity, and expose their actual
legendary status in observations; canonical hashing includes their copied data.

Thousand-Year Storm counts earlier instant and sorcery casts by its controller,
including spells cast before it entered. Each copy offers its own target choices.
If the original was countered, the copy takes the spell's last targets, mode and X.
Keeping a target with ward triggers ward for the copy.

With Divine Resilience, paying kicker changes how many creatures you can
target. You can cast it kicked with an empty battlefield. Charming Prince can
exile a creature you own that an opponent controls and return it under your
control at the next end step. Affectionate Indrik's controller chooses its
opposing target when the ability goes on the stack and decides whether to
fight when it resolves.

For Deadly Brew, the active player chooses which eligible permanents to keep
first. Both players finish choosing before the sacrifices happen together.
If you sacrificed one, you can return another permanent card in your graveyard.
Tribute to Hunger uses the toughness the creature had just before its sacrifice,
including temporary bonuses.

Resolving optional costs use `Effect::OptionalPayment` and `PaymentProgress`.
Their [ownership and authoring contract](../docs/engine.md#resolution-contracts)
covers both ordinary mana and waterbend without a card-specific decision.
`OptionalManaPaymentX` first chooses an affordable X, then uses the same payment
progress. Its `WhenYouDo` branch creates a distinct occurrence retaining X;
`TargetRequirement.total_mana_value_at_most` bounds the whole chosen clause,
including retargeting. Named searches retain native permission to inspect the searched
zones only during the instruction; semantic capture uses that permission too.

Mana offers and waterbend affordability ask whether payment can finish.
Automatic production uses an executable witness from `flow/mana.rs`.
A mana source is reserved while its printed
upfront cost is pending; `Decision::ManaUpfront` retains the parent decision
and frame. Only after that obligation finishes do its tap/life/sacrifice costs
commit and its output become a visible color decision. Mana abilities do not
create stack objects. A delayed mana trigger such as Molten Tide joins the
same planner and production path through cleanup. The initial fixed-source witness keeps source order;
[automatic source preference](#automatic-source-preference) selects the taps.
A nested automatic prefix considers concrete pool remainders and the parent's
completion.
An announced mana ability keeps its priced cost and rules text even if its
source loses the ability during payment. It reserves the source’s owed tap,
counters and sacrifice through nested decisions. Its unpaid life fee
follows its mana, including when a spending decision holds the announcement.
Mana output reads the board after all activation costs and their replacements
resolve. Bloom Tender adds one mana per distinct color among its controller's
permanents, using their effective colors. If none have a color, it produces
zero mana and no mana abilities trigger from that tap.
Bloom Tenders sharing a controller read one color union per layer board.
An output restricted to matching permanents checks its predicate at each use.
A sacrificed source keeps its entry choice for output that depends
on its chosen color or type. A non-mana activated ability carries its
announced X and reduced mana cost through targeting and payment. The same
ability goes on the stack even if paying mana ends the effect that granted
it or shifts its index on the permanent. Card activations also check that
the card remains in its activation zone.

For Boolean affordability on independent boards, the engine builds an
index of equivalent single-unit taps. One permanent has one unit of capacity,
whether it can make several colors or can tap for convoke, improvise or
waterbend instead. Pooled units and tap classes are matched to the owed pips,
including hybrid colors and restrictions on what each unit can pay. When
checking a particular tap, the index subtracts it from its class. For a
counted tap cost, eligible members of the same class share one check, and
each tap can pay the counted cost or produce mana. Priority windows and
exact search forks share each player's unreserved sources and their index.
On a board where every mana ability requires tapping its source, the scan
also counts the most each permanent can contribute in mana or a waterbend
tap. An independent payment that exceeds this total plus the ordinary mana
pool can skip building the index. Saved mana outputs still count toward
their caller's payment. Rules writes invalidate the affected state's cache.
Each payment applies its own reservations.

The matcher can prove a payment with the sources it understands. It can reject
a payment only if its supply accounts for every way to fund it. For effects
like Supportive Parents, the eligible untapped creatures divided by the
number of taps per activation cap the extra single units of mana. If even
that many units cannot fill the shortfall, the matcher rejects without
trying tap combinations. A match that needs this bound still goes to exact
search, since the same creature may also be needed elsewhere. A filter adds no
new way to fund an unpinned payment if the same permanent can tap for any of
its single-unit outputs for free under the same or weaker spending restrictions.
A prospective activation reserves its own tap, if any. Its output can fund
the caller, never its own fee. The two costs keep their own spending
restrictions, and an already pending output follows the same rule. Fixed-only
queries omit activated abilities and help taps. A nested automatic prefix can
still use abilities after its first spend, so the fixed-only index answers
only single-spend prefixes. Unsupported shapes still use exact search.
A coupled payment uses native transitions to prove that a sacrifice reaches
the graveyard or another cost changes the board.
Once those transitions are done, its feasibility check can count the full
output of an independent fixed tap, including mana multiplied by Nyxbloom
Ancient. Counting the bundle uses up that permanent's tap. For a free tap
with several output modes, one unit of any offered color can prove
affordability. If the payment needs more from a mode or needs a different
use of a committed tap, the exact solver checks those choices.

For a single mana spend, an executable match expands to concrete taps and
modes, spending from the pool first. The fixed-only automatic payer keeps its
source-order seed for choosing which lands to leave open. Saved callers and
other ordered costs still use exact witnesses. Debug builds compare indexed
affordability on small boards with the exact search.

Before searching tap orders for Avatar Kuruk's Waterbend `{20}`, the planner
counts spendable pooled mana and each untapped permanent's larger contribution.
A creature that taps for two usable mana can contribute two mana or waterbend
for one. A shortfall rules out the activation only when the rules on both
seats keep the payer's supply from growing. Ozai's changing keywords,
Gran-Gran's spell discount and Ty Lee's untap-step restriction preserve that
ceiling. A mana ability that becomes available after another tap requires an
ordered search.

Payment search tracks an object's untapped resource, presence and used limited
abilities separately. Counted tap costs select distinct untapped matching
permanents through ordinary SelectCard decisions; The Cabbage Merchant can
activate twice by tapping four distinct Foods without tapping itself. Each
selected tap stays reserved and unavailable to nested costs or waterbending
until the chosen costs commit. Pending tap counts use the continuation mode
field; source and ability retain their usual joins. Single-object costs keep
their serialized definition shape.
Every registered mana ability must consume a finite resource. Search bounds
count repeatable outputs optimistically; every accepted payment still requires
an identity-preserving witness with explicit tap choices. Every saved counted-tap
cost must retain enough present, untapped candidates throughout the search;
production and spending cannot restore a consumed resource. The whole-payment
bound counts only outputs a pending cost could spend and takes the maximum of
competing uses of one tap. A separate conservation bound counts every mana
class and the net gain after future activation fees; saved outputs stay gross
supply beside their explicit unpaid costs. Restricted mana can therefore seed
a filter without being mistaken for mana the parent can spend. The color-set
bound applies the same supply to every set of owed colors, so one "U or R"
source cannot cover `{U}{R}`. Search
memoization shares feasibility across interchangeable sources (including
membership in every counted-tap set), while retaining source order and exact
identities in the first witness. An immutable branch state also serves as its
memo key; canonical permutations copy only when resource order changes.
The per-cost optimistic pool projects allowed classes onto color counts after
taking each class's output-mode maxima, without copying restriction metadata.
The source scan ends as soon as the usable total and projected colors cover
the cost. Later sources remain available when the search builds its witness.
Concrete pools retain their exact classes throughout execution and search.
Spending alternatives are explored only after the pool covers the whole current
cost; a partial spend cannot interleave production, and its remaining pool must
cover the unpaid pips before saved callers are checked.
Repeated lands therefore contribute resource
counts instead of all identity subsets. A search checks the color-set bound at
its root and keeps identity keys until it has expanded 16 states; only then
does it classify the sources and apply both to every state, so ordinary small
payments pay nothing for them. Distinct
source behaviors, overlapping tap sets, nested obligations and concrete pool
remainders can still make exact search combinatorial; there is no general
large-board work limit or truncation of legal payments. The
[stress states](../docs/development.md#stress-states) measure payment and every
other engine layer on large duplicative and large diverse boards; run them when
changing this search.

Each Game caches at most 64 searched queries in FIFO order, retaining negative
answers and complete first witnesses. Exact keys include ordered source
identities and capabilities, tap resources, pool classes, payable life, ordered
caller obligations and source policy. Forks own independent FIFOs but share
immutable entries, source lists, output alternatives and tap-candidate lists.
Reservations detach source lists on writes. Debug builds recompute every hit.
The cache stays outside hashes and observations.

A cached board profile identifies payments where one step can change a later
cost or mana output. For those payments, `PaymentModel` tries activations,
taps, Delve exiles and choices on game forks. Once the player has chosen
the objects for an activation, the fork tries to pay its fee from its own
mana pool before scanning sources. The fork can finish with the pure solver
once its remaining sources suffice.
The search remembers failed payment states within the query. Its key includes the
remaining obligations, board resources and continuation. Each branch tests
one representative of interchangeable sources or graveyard cards. The
graveyard and exile reads determine which card characteristics matter. Each
legal Delve card is still available in the payment decision. Ordinary boards
use the pure solver and its shared `PaymentCache`. Delve uses the graveyard
count directly when no payment rule reads the moved cards or their zones.
Granting Delve sets the spell's payment permissions during announcement.

For Feed the Cycle under Teval, a sacrificed Food can pay one generic mana
with delve if its card reaches the caster's graveyard. On a board with fixed
mana sources and an unconditional delve grant, the engine checks the remaining
cost once for the graveyard cards and offers each legal exile in order. When a
mana source depends on which card leaves, the engine checks each exile on its
own fork.

Kessig Wolfrider can activate with two cards in the graveyard, two Swamps
and a ready Clone copying a Sculpture Treasure. The Clone supplies the red
mana and becomes the third graveyard card. When checking whether a mana
source or color is legal on a board with this shortfall, the search tries
an output that covers a missing pip first. Each offered choice still needs
a complete payment. When several Clones can make that payment, the engine
checks one activation for copies that the rules and the remaining costs
treat as interchangeable. Each physical source keeps its place in the
offers or their aliases. Reserving one Clone for another cost or redirecting
its death to exile keeps it separate. Executable payment plans keep their
canonical order.

Web-slinging checks the tapped-creature return together with mana and life
at cast admission and after each proposed payment. A mana ability, teamwork,
convoke, or waterbend can tap the creature that will return. Bargain or a mana
ability can sacrifice a creature only if the return remains payable. Suburban
Sanctuary offers only colors that leave a way to finish. On an ordinary board,
a tapped creature that no payment competes for lets the pure solver handle the
remaining costs without forking.

When Paradise Druids pay for Grim Tutor, each Druid appears in source order.
The engine reserves one Druid’s tap and matches its possible outputs and
the remaining tap classes against the spell’s cost. Interchangeable Druids
share the answer. If another mana ability needs a creature with hexproof,
tapping the last untapped Druid can disable it. The engine then checks each
activation on its own game fork.

For example, at 4 life with Tarnished Citadel, The Great Henge and a damage
replacement that adds life gained this turn, only Citadel first lets the payer
finish at 1 life. If paying opens `Decision::OrderReplacement`, the payer sees
only orders that can complete the payment. An opponent keeps every choice,
so the payment must succeed in every order the opponent can choose.
`skip_trivial` takes a sole completing order. Outside a payment, all
replacement orders remain available.

Automatic-prefix searches start at the fewest taps whose largest fixed outputs
or waterbend contributions could cover the pool shortfall, conservatively
ignoring colors and tap competition. The cache and lower bound preserve complete
choices and first witnesses; neither substitutes a fallback for an infeasible
payment.

The same cast restriction checks priority offers and casts made during
resolution. Split second and combat-wide prohibitions leave mana abilities
and trigger placement available. A free cast still owes cost increases and
additional costs.

A `ManaRestriction::Only` matches spells or activated abilities by predicate.
Activation predicates can restrict the source's card types and subtypes or
require an equip ability. [Authoring spending restrictions](../docs/engine.md#mana-spending-restrictions)
`ExceptNonartifactSpells` is a Powerstone's exclusion and
`ExceptSpellsFromHand` is Heartwood Crafter's. Every cost carries a
`SpendingContext`: `Cast` with the spell's announced subtypes and types and
the zone it is cast from, `Activate` with the source's zone, a snapshot of
its card types and subtypes, and whether the ability is an equip ability, or
`Resolving`, which only exclusions admit. Observation data names each
restriction whole. The policy input's restricted-mana columns name exactly
Lesson and Shrine spells, Ally spells or sources, and Powerstone
mana; every other restriction is a `pooled_mana_classes` class and a
`PooledMana` fact program, never a player column.

`Env.capture_decision(viewer, history_capacity=0)` supplies atomic decision capture
v7 with the schema-8 semantic Observation, native continuation frames, bound
public card characteristics, visible object joins, authorized opponent hand
references, content identity and optional public history v1 (0 disables it
and 1..32 admits a chronological suffix). Its SHA-256 covers
all fields except the digest itself using recursively key-sorted compact JSON.
`DECISION_CAPTURE_VERSION` owns this aggregate's inclusion/order/digest contract;
`SEMANTIC_DECISION_VERSION` owns embedded schema 8. Historical captures retain
their original schema; w14 deliberately changes the current action contract.

The opaque native capture binds an Env and reset generation. Use
`execute_captured_command_json(capture, command_json)` for atomic origin and
current-digest validation plus ordinary semantic execution. Portable capture JSON
is evidence, not execution authority; clones need their own live capture.

Frozen viewer JSON omits continuation frames. To reconstruct a complete
stateless policy observation, use
`Observation.from_json(viewer_json, continuation_json=frames_json)`; the frames
pass through the same canonical validator as retained decision captures.
Neither input creates an executable decision binding.


> **0.3.4 deprecation notice:** The v11 flat-layout bindings described below
> (`ObservationLimits`, `ObservationLayout`, `observation_layout`,
> `ObservationBatch`, `encode_observation_batch`, `ObservationRead`,
> `ObservationValueLayout`, `ObservationColumnLayout`, `ObservationArrayLayout`,
> `record_vocabulary`, `decision_memory_names`, `unrepresentable_state`, and
> the flat-layout methods on `VectorEnv` and `RolloutPool`) emit
> `DeprecationWarning` in `0.3.4` and are scheduled for removal in `0.4.0`, when
> the Scene API is published. `Env`, `VectorEnv`, `RolloutPool`, `Observation`,
> `ObservationCapacity`, `policy_action_count`, token catalogs, and
> `Env`/`Observation`/`GameSnapshot` decision-memory capture remain
> non-deprecated.

All fourteen policy-input row capacities are configured through
`managym.ObservationLimits` (256 permanents per player, 1024 relations, 2048
facts, 512 actions and 128 shared effects by default; see
[observation limits](../docs/engine.md#observation-limits)). The policy input keeps
trigger-placement action joins and retained
resolution-start eligibility in native current stack/continuation relations, and
widens player and card rows for cast permissions, the hand-only lock, restricted
mana by spending subtype and announced X. Its
layout, checkpoint admission and measurement commands are documented in
[the observation input contract](../docs/observation-and-model.md#policy-inputs).

To encode observations into an `ObservationBatch`, call
`encode_observation_batch(items, layout, action_overflow="error")` with `Env`
or `Observation` items (`ObservationLayout` accepts policy input v11 only).
Strict fixed-layout callers (`encode_observation_batch`, `VectorEnv`,
`RolloutPool`) raise `managym.ObservationCapacity` whenever an observation
exceeds a configured limit. Live policy serving
(`managym.policy.encode_policy_observations`) encodes the complete offer —
every legal action and the continuation relations those actions join
(`action.continuation_index` -> relation frame) — widening `actions` and
`relations` on demand when a board exceeds a narrower layout (such as a saved
checkpoint with `relations=64` or `256` on a trigger-heavy decision), while
object strides and other row limits (`facts`, `effects`, `effect_details`,
`effect_members`) continue to refuse overflow. Search rollouts hold one fixed
layout with at least the default `actions` (512) and `relations` (1024); a
rollout that reaches a larger offer raises `ObservationCapacity`.

`RolloutPool.set_observation_layout(layout, action_overflow="error")` pairs with
`encode_active_batch()` and `step_active_batch(actions)` to return
`(active_slots, ObservationBatch)`.
`VectorEnv.step_observation_batch(actions, layout, action_overflow="error")`
returns the batch from the step together with per-stream rewards, terminated
flags and truncated flags. Each stream emits its observation and step events
as it advances. A strict stepping error can leave streams advanced.

Set `VectorEnv(..., threads=4)` to use the calling thread and up to three
workers for each parallel call. Workers handle contiguous active slot ranges
and finish before the call returns. The default is one thread, and the maximum
is the number of streams. The same seed gives the same game and roster draw
in each slot regardless of thread count.

For repeated collection, call `VectorEnv.set_observation_layout(state, layout,
action_overflow)` with separate writable arrays for `rewards` (float64),
`terminated` and `truncated` (uint8), each with one entry per stream. Use the
ordinary buffered reset, replacement and step methods. After reset,
`observation_rows()` returns one `(batch, index)` per stream in slot order,
with all rows in one owned batch. Masked steps preserve parked slots and
publish the successful active rows together. Isolated stepping reports the failed slot and keeps every
successful sibling's observation. A rejected slot load preserves the prior
games, packed observations, step outcomes and fresh seed schedules.
Rust callers using `load_slots_into` own any side effects their write callback
made before it returned an error.

`observations_for_players(players)` freezes the requested viewers at their
current decisions. Pass one seat or `None` per stream. The result contains the
selected slot identities and a batch in that order. Any batch's
`gather(coordinates)` copies just the selected live spans from compatible
batches without holding Python's GIL, preserving the requested order and
repeated rows. `blank_decision_memory()` returns a copy with empty decision-memory
spans for memory-reliance ablations.

Each `ObservationBatch` owns its snapshot across later steps and certifies its
v11 layout, CSR row offsets, capacities and native joins. Its `tables()` maps
each value table to `(seat_axis, offsets, values)`, with immutable byte
strings for native-endian int32 row offsets and packed, native-endian records.
One span belongs to each batch item, or to each (item, seat) if `seat_axis`
is true. Subtract consecutive offsets for live counts, including all-zero
live rows. Companion validity masks derive from those counts. Object joins
retain the layout's coordinates. The default overflow policy rejects excess
actions. With `"first-legal"`, `action_counts` gives the retained prefix.

`ObservationBatch` supports `pickle`, `copy.copy` and `copy.deepcopy`. Pickling
transports the layout, batch size and immutable byte tables without copying or
densifying live spans, preserving shared buffers across batches (such as after
`blank_decision_memory()`). Unpickling validates the v11 layout, table keys,
`seat_axis` flags, monotonic in-bounds span offsets and packed byte lengths,
raising `ValueError` on corrupt data.

For offline parity captures and probes, `batch.to_bytes()` serializes an
`ObservationBatch` and `ObservationBatch.from_bytes(data)` reloads it after
validating the layout, CSR offsets, capacities and native joins once in Rust
(raising `ValueError` on corrupt, truncated, out-of-bounds or non-v11 bytes).

`layout.csr_fields[key]` lists each record field's name, dtype and logical
column index in byte order. IDs, joins, enums, unscaled counts and full signed
words use int32. Flags use uint8 and scaled scalars use float32. A packed word
field carries the full signed int32 value under its logical name and first
column index. Both fact payloads use raw integer units. Divide by
`layout.csr_fact_divisors[kind]` for their logical numeric values.
Decision memory includes separate presence flags for optional selectors.

```python
fields = batch.layout.csr_fields["actions"]
dtype = np.dtype([(name, dtype) for name, dtype, _ in fields])
_, offsets, values = batch.tables()["actions"]
starts = np.frombuffer(offsets, dtype=np.int32)
actions = np.frombuffer(values, dtype=dtype)
first_game_modes = actions["mode"][starts[0]:starts[1]]

reloaded = managym.ObservationBatch.from_bytes(batch.to_bytes())
assert reloaded.action_counts == batch.action_counts
```

For element arrays, the single field describes each element. An action-focus
row contains `layout.shapes["action_focus"][1]` consecutive int32 elements,
with -1 for unused focus slots. For each variable axis, `layout.axis_buffers`
lists the table names and their unbatched row dimensions; for a pair `(key, dim)`,
`layout.shapes[key][dim]` is the configured capacity of that axis.

The presentation context and text capture derive from the same typed frames;
portable schema-8 viewer JSON is validated by the native observation types.

Confiscate changes control for as long as it enchants the permanent. Harmless
Offering targets both the opponent and the permanent being given away. Control
effects apply in layer 2. When one ends, the remaining effects determine who
controls the permanent. A change removes it from combat and preserves its tapped
state. Observations and wire projections carry `entry_controller_id` when a
permanent's current controller differs from its CR 110.2 entry controller, and
the v11 permanent row derives its `control_differs_from_entry` flag from it. A
blocked attacker keeps its `blocked` flag even if its last blocker changes
control or phases out and leaves combat.

`Game::object_pt` reads contextual power and toughness in every zone: the layered view on
the battlefield, and characteristic-defining abilities with the spell's
controller or card's owner elsewhere (including outside the game). Zone
filters evaluate `CardPredicate` through `object_matches_predicate` with an
`Asker` that identifies the ability source, resolution frame, or source-free
rules operation. Printed-only matching belongs to structural definition
checks and private layer stages. [Predicates](../docs/engine.md#predicates)

“Look at the top N cards” uses `Effect::SelectObjects` (card JSON `"SelectCards"`) from `LibraryTop`. Its effects
move `Selected` and `Unselected` cards to their printed destinations.
`Effect::look_at_top` covers cards such as Cartographer’s Survey that put
the remainder back in the library. Scattered Thoughts puts it in the graveyard.

When several cards go to the top or bottom of the same library in a chosen
order, `OrderLibrary` asks the owner for the first card to draw, then the next.
`BottomRandom` shuffles the cards onto the bottom. Bottom ordering exposes the
remaining inspected cards to the chooser. Surveil uses the same decision for
cards kept on top and keeps the chosen prefix private. The obligation codes
are 27 for top order and 23 for bottom order. For top order, the mode gives
the committed prefix length.

`EffectFrame::completion` owns the return destination: the interrupted scope,
a retained caller decision, a completed-operation event, root spell cleanup,
or root priority. Completion events fire before the caller's suffix; Scry and
Surveil wait for every partition and ordering choice. `continue_resolution` runs
any pending batch before exposing the next decision. An `EventBatch` on the active
frame retains every proposal, applied replacement identity, pre-departure facts
and result until replacement choices and consequent linked returns finish. The
affected player chooses each replacement; applicability is recomputed after every
transformation. No member
commits until the complete batch is ready. Native obligation code 29 names this
choice, with source-specific labels and focus.

Entry replacement filters apply continuous effects to the proposed permanent
while battlefield counts still describe the position before the batch.
At night, copy choices precede the daybound face check (CR 616.1c–d).
The engine reads daybound on the prospective entrant after each replacement,
including counters and continuous effects that grant or remove the ability.
A card entering transformed has undergone zero transforms.
With seven Phoenix Fleet Airships already in play, the eighth enters untapped
under an opponent's Authority of the Consuls. It is a creature on arrival,
so Authority gains its controller one life. A copy put onto the battlefield
attacking by Krothuss uses that arrival type to choose its defender.

Mana activation sacrifice effects retain their output and parent payment there
after upfront mana, tap and life costs commit. Returning from a linked-entry
replacement restores the saved decision without paying costs again or opening
priority. Combat, SBA departures, spell finalization, activated costs, token
entry and Surveil movement use this owner. SBA progress distinguishes stable,
changed and pending; a pending turn action cannot enter priority stabilization.
Immediate fixture/arithmetic helpers require completion without a question and
fail explicitly if used for a choice-bearing event. Sacrifice facts match their
pre-move subjects after replacement choices and before any batch member leaves;
trigger placement still waits for resolution. The policy input projects the
retained program, results, completion and proposals through fact-kind 14 as bare
name/value facts, with viewer-safe reference slots in relation kind 10; a frame
that retains nothing emits no occurrence. Each frame that reads a departed
object carries its last-known snapshot. Catalog-matched copies use a
definition reference and ordered exceptions. Decision context and capture
render text with the same projection.
See [relations and facts](../docs/observation-and-model.md#relations-and-facts)
for the token and text encodings.

A permanent's `damaged_permanents` lists the live permanents it dealt damage
to this turn. Multiple hits on one recipient give one entry. Either permanent
leaving and returning breaks the relation. Both viewers get the public
permanent IDs in the observation and Academy frame. Policy input v11 joins
their permanent rows in relation kind 11, including with policy history off.
A permanent's `crewed_vehicles` lists the live Vehicles that exact
permanent tapped to crew this turn (CR 702.122a), recorded when the crew cost
is paid, so a countered crew ability still counts (CR 702.122d). Either one
leaving and returning breaks the relation (CR 400.7). V11 joins the crewer and
Vehicle rows in relation kind 12; `TriggerSubject::CrewedByThis` reads it.
For combat damage to a player, `combat_damage_to_players` lists the seats hit
by that exact source this turn. An activated ability on the stack retains
this information when its source leaves. V11 encodes each seat relative to
the viewer on the permanent and stack rows. Steel Hellkite checks those
players’ current nonlands and their mana values when its ability resolves.
Each Hellkite can activate once per turn, including for X=0 before any hit.
Each combat hit on a player also snapshots its source as it dealt the
damage (CR 510.2) in `TurnState.combat_hit_sources`.
`Condition::DealtCombatDamageBy { who, source }` matches that snapshot, so
Blitzball's legendary attacker still counts after it dies or loses legendary
status (CR 608.2h), and a creature that becomes legendary later does not. The
damaged player's `combat_damage_sources` shows each source's definition (none
face down) and legendary status then; v11 writes one `combat_damage_source`
fact per entry on that player's row.

Arcanis's activated ability and Avatar Destiny's death trigger both use
`ObjectSelector::This`. Arcanis must still be on the battlefield and phased
in when the ability resolves. Avatar Destiny's trigger can return the Aura
from the graveyard when its enchanted creature dies.
[Source identity](../docs/engine.md#source-identity)

An effect on the enchanted or equipped permanent uses `ObjectSelector::Attached`.
It reads the attachment at resolution. If the source left in response, its last
known attachment identifies the exact permanent it last enchanted or equipped.

`Effect::SelectObjects` (card JSON `"SelectCards"`) snapshots eligible exact objects from its selector, retains min/max
cardinality across choices, and runs the chosen effects in a child scope with
`ObjectSelector::Selected`. `CardsThisWay` names the scope's latest mill/discard
result independently of a later `Move`. A mill instruction tracks only the
cards that arrive in public zones (CR 701.17c). Sphinx's Tutelage repeats with
the same opponent target when two nonland arrivals share a color, including
cards redirected to exile. The caller keeps its instruction results while
selection effects run. Mill, optional discard/draw and basic/tutor searches use
ordinary `MillCards`, `If`, `SelectObjects` (`"SelectCards"`), `DiscardCards`,
`Move` and `ShuffleLibrary` composition.
An unrestricted `Effect::search_for_card` requires a choice while the library
contains cards. Rune-Scarred Demon uses an unrevealed move into hand. Micromancer
reveals the chosen card, which gives both viewers knowledge of it in hand.
`ObjectSelector::Zone` records source-zone/predicate provenance; both hidden-world
materializers refresh unknown selected subsets throughout saved callers and child
scopes, preserving cardinality and exact viewer-known choices. Restricted partial
selections exclude incompatible count worlds. Foretold assignments use the same
subset constraints: exact weights count only compatible ordered fills, and the
materializer samples that conditional measure. Commitments are captured before
zone reassignment, so a sampled face-down slot cannot erase an earlier selection.
Frozen count-only belief samplers reject these additional constraints before
inference. `ObjectBinding` carries exact appearance, captured zone/predicate and
per-seat exact knowledge through waiting, queued, placing, stack and resolving
trigger lifetimes. Both samplers use one assignment across those captures and
active selections; known exact captures remain fixed, and departed appearances
never follow a later object. Capturing `Moved` uses its new zone. This binding
provenance is canonical state, independent of viewer-safe reference projection. Library inspection exposes membership in stable definition/object order,
never draw order. Prospective battlefield entrants are public during replacement
choices and remain pinned in both samplers.

At opponent priority, hidden-world sampling deals uninspectable manifested
printings from the same pool as hidden hand and library cards. A pending spell
keeps its battlefield target and that target’s exact appearance across deals.
The controller can still inspect the printing in the sampled world. Restoring
the original snapshot restores the actual printing.

`Effect::Move.library_end` states top/bottom placement without a shuffle; its
placement commits before linked returns can pause. `put_in_library` authors that
operation, and `ShuffleLibrary` can follow after all child work. Ordinary `move_to`
retains shuffle-into-library behavior. Search instructions that shuffle and put a
selected card at a library end (CR 701.24b — `Cruel Tutor`, `Campus Guide`,
`Loyal Tutor`, `Old Thrush`) use `Effect::ShuffleAndPlace`
(`Effect::shuffle_and_place(what, end)`) instead of sequencing `ShuffleLibrary`
before `put_in_library`: it excludes the selected card from the shuffle and
places it at `end` before standing top-of-library visibility refreshes, so
continuous top-reveal effects such as `Melek, Izzet Paragon` never observe an
intermediate random card beneath the placed card and an already-on-top card
keeps its appearance live (an empty selection shuffles the whole library). See
[Zones](../docs/engine.md#zones) for library reveal and shuffle appearance
boundaries (CR 701.20a, 701.20d, 701.24b). Shared selection has obligation code
28; retired codes 5, 6 and 7 keep their historical meanings.

`SuspendedResolution::continuation` walks retained frames and decisions root first;
observation projection and hidden-world sampling share that chain for caller
ancestry and inspection permissions.

### Indistinguishable objects

When several legal actions in one decision differ only in which of several
game-indistinguishable objects — or, for an opponent's hidden draw history,
chooser-indistinguishable hand copies — they name, the engine offers one action
for the class and keeps the first in its existing emission order. Every
consumer — policies, search, Python callers and Academy — sees the shorter
action space:

- **Hand plays and discards.** Two identical unpinned Forests in hand with a
  land drop open yield one `PlayLand`; two castable copies of the same creature
  card yield one `CastSpell`. Discarding one card from a hand of two identical
  unpinned cards folds to one action and is skipped under `skip_trivial` with no
  prompt.
- **Mana taps, targets and costs.** Paying `{1}{W}` manually with Kyoshi Village
  and three identical untapped Plains offers three actions instead of five (see
  [manual mana sources](#manual-mana-sources)); floating mana with eight
  identical untapped Forests offers one `TapForMana`. Targeting a creature an
  opponent controls among three identical unreferenced tokens offers one
  `ChooseTarget`, and paying convoke, sacrifice, discard, crew, exile or delve
  costs with identical copies offers one choice per class.
- **Combat.** Attack and block declarations ask about one creature at a time.
  After one creature declines to attack (or block), later indistinguishable
  copies in that declaration are not offered that choice, so their forced
  decline is skipped — three identical tokens produce four attacker-count lines
  (0, 1, 2 or 3) instead of eight yes/no paths. Indistinguishable attackers
  with the same defender and no blockers yet fold to one `DeclareBlocker`
  target.
- **Distinguishing state stays separate.** If one of two Forests is enchanted,
  targeted on the stack or carries a counter, or if one of two identical cards
  in hand or library is pinned by a reveal (`ObjectBinding.known_to` or an
  active library reveal), it stays in its own class and keeps its own offer.
  Turn-history differences fold only when no card in the match can read them:
  two identical Forests where one was tapped and untapped earlier this turn
  fold into one `TapForMana` offer when neither decklist nor sideboard reads
  first-tap-this-turn, and stay separate when Captain America, Living Legend is
  in a player's decklist (even while still in hand) or when the opposing
  decklist is closed. For a revealed hand, `drawn_this_turn` follows the
  chooser's information boundary (`shares_information`): when an opponent
  controls Sylvan Library and holds one held copy and one drawn-this-turn copy
  of the same spell during Duress, a chooser who does not share the opponent's
  information sees one folded `SelectCard` offer (with one alias, or skipped
  under `skip_trivial` when no other spell matches), whereas the owner — or a
  player controlling the owner — sees two separate offers.

Two objects in the same zone (or outside-game sideboard entries for
`LearnTakeLesson`) are interchangeable when all of the following hold:

- **Same object state.** Same zone, owner, controller, definition, object kind
  and form, neither face down, and — on the battlefield — equal layered
  characteristics and permanent state. A settled permanent's `spell_entry`
  compares whether it was paid, whether it was kicked, its X value, the
  zone it was cast from, and its cast keyword.
  Plain non-creature, non-animating lands ignore summoning sickness; creatures,
  non-lands, and self-animating lands (such as Soulstone Sanctuary) compare it.
  Per-object history facts are checked only when gated in below.
- **No match-pool reader for differing turn history.** Per-object turn-history
  fields on `Permanent` and `TurnState` — tapped this turn, dealt or taken
  damage this turn, counters put this turn, attacks, crewing, turn of entry,
  damage pairs, combat-hit sources, graveyard arrivals, discards, and
  `drawn_this_turn` — distinguish two otherwise identical objects only when a
  card in the match's card pool can read that fact. The pool covers both
  rosters, sideboards, and definitions they can create (named tokens, back
  faces, and meld results), so a reader still in a hand keeps objects distinct
  before it is cast without inspecting private hands. Self-only checks
  (`power_up` reading turn of entry, `Condition::SourceDealtCombatDamage`
  reading lifetime combat damage, and source-scoped counter checks) additionally
  check the candidates' shared layered abilities, so a single `power_up` card in
  the pool does not stop plain lands from folding across turn of entry. Under a
  closed opposing decklist, every gated history fact counts as read so folded
  action spaces never depend on hidden rosters; a `hypothesize_decklist` branch
  uses the same closed-decklist gate throughout its continuation. Action and
  target folding also apply the chooser's `shares_information` boundary
  (resolved via the decision controller, including under player-control effects)
  to `drawn_this_turn`, so an opponent's private draw history folds for a
  chooser who cannot see it while rules-level `Game::interchangeable` still
  reports the held and drawn copies distinct. Always-active legality fields
  (such as `loyalty_activated_this_turn`, `spent_abilities`,
  `control_differs_from_entry`, `casts`, and per-turn ability use or resolution
  counts) remain unconditionally compared.
- **No live rules reference.** Neither object is named anywhere in live rules
  state outside its own zone slot, its own record, or the current decision's
  candidate list (already-chosen targets or selections still distinguish them).
  Historical logs and a settled permanent's payment receipt do not distinguish
  objects. After a spell leaves the stack, a trigger that checks where its
  mana came from still distinguishes the lands that paid for it. A trigger
  that only copies the spell keeps its targets and choices and allows
  equivalent lands to share a payment offer.
- **No layer-ordering timestamp or hidden identity.** Face-down objects never
  fold in any zone. Battlefield permanents with any keyword counter, or with
  a layered static ability (printed or granted) that does more than grant
  their own triggered ability, never fold; equal ordinary counters (such as
  three tokens each carrying one `+1/+1` counter) still fold.
  Hand and graveyard order and card `incarnation` are not distinguishing.
- **Eligible decision.** Folding applies to `PlayLand`, `CastSpell`,
  `ActivateCardAbility`, `Foretell`, `ActivateAbility`, `TapForMana`,
  `WaterbendTap`, permanent and graveyard `ChooseTarget`, `LearnDiscard`,
  `LearnTakeLesson`, cost-component selections, `DeclareBlocker` over
  interchangeable attackers, and `SelectCard` over Battlefield, Hand,
  Graveyard, face-up Exile or outside-game Sideboard. `TurnFaceUp` never folds
  (its object is face down), nor do positional and order-sensitive choices:
  Library cards, Stack objects as fold members, `ChooseMode`, `ScryCard`,
  `OrderLibrary`, `ChooseTrigger`, `DistributeCounters`, `PassPriority`,
  `PayCost` and `Decline`. Multi-pick permutation orders (picking A then C
  versus C then A) and assigning two interchangeable blockers across two
  different attackers in either order remain separate.

Surviving actions keep their relative order, and choosing a folded offer —
including lowering an object-bound Command through `Game::action_aliases` or
clicking a folded alias in Academy — always acts on that class's first-emitted
copy (even when chooser-scoped folding merges an opponent's held and
drawn-this-turn copies). `ActionSpace`'s shape and policy input layouts are
unchanged, and a space folded to one action is skipped under `skip_trivial`
like any forced choice (and counts as no choice for loop detection).
`Offer.aliases` and experience `InteractionOffer.aliases`
(`list[SubjectRef]`, omitted when empty) list live in-zone folded copies only so
Academy can keep every copy on the board or in hand interactive while sending
the one canonical Command; outside-game sideboard `LearnTakeLesson` copies stay
in `Game::action_aliases` for lowering, and compound offers lower folded members
through `Game::action_aliases`. A Command naming an offer id removed by folding
is rejected as unknown; recordings written before this change replay by action
index only at their own engine revision.

### Automatic source preference

Pay `{1}{G}` with an empty mana pool and two untapped Mountains and a Forest:
automatic payment taps one Mountain and the Forest. With equal follow-up
scores, it uses a basic Forest before a green mana creature to pay `{G}`.

Automatic payment removes unnecessary fixed-source taps and uses a bounded
mana-cost heuristic to prefer the remaining sources (`flow/mana/autotapper.rs`).
It prefers, in order: more affordable follow-up costs, more hand costs, then
more instant-timing hand costs. It considers at most 64 distinct hand-cost and
ability records. Targets and other costs are only partially checked, and
different follow-ups may need incompatible spending remainders: the score is
not a count of playable cards or a global optimum. Single-use abilities with
the paid cost are excluded, including another source's equal-cost ability.

Ties among fixed sources favor basic lands, other lands, utility lands, other
permanents, then creatures. Within each tier, colorless output comes first.
A land whose only battlefield activation taps for fixed, unrestricted mana
with no extra cost or effect keeps its basic or nonbasic tier. For example,
Magus of the Moon puts Dark Depths in the ordinary nonbasic tier (applied in
engine choice-tap surplus pruning and built-in heuristic fixed taps; engine
fixed-source selection currently reads `mana_abilities` only). A second
mana option or any other battlefield activation puts a noncreature land in
the utility tier.

The class search stops after 1024 arithmetic checks and keeps a payable
candidate. Payments with saved obligations only receive surplus pruning.
If fixed sources cannot pay, the planner can choose the output of a simple
tap activation such as Kyoshi Village and use the same tiers to prune
surplus taps.
The preview shows that source and its output. In manual payment mode, sacrifices, life payments and abilities with other
effects remain explicit payment choices. Native spending choices determine
the exact mana receipt. Source preference has no setting.

### Manual mana sources

Under the default `mana_payment="manual"` (with `mana_floats="off"`), a cast,
activation or resolution payment opens a prompt only when the player can finish
it in two distinguishable states. Simple tap-for-mana abilities — dual lands
such as Kyoshi Village, any-color sources such as Birds of Paradise or Arcane
Signet, Great Divide Guide grants, and restricted simple taps such as Jasmine
Dragon Tea Shop or Hermitic Herbalist — follow the same rule as fixed-output
lands.

With Kyoshi Village and one Plains untapped, casting a `{1}{W}` spell finishes
at once with no payment prompt. With four identical untapped Mountains for
`{2}{R}`, or Kyoshi Village and two identical Plains for `{1}{G}`, the game
likewise pays without prompting — tapping Kyoshi Village and one Plains,
leaving the other Plains untapped.

With Kyoshi Village and three identical untapped Plains for `{1}{W}`, choosing
between the dual land and a Plains is a real difference, so the payment stops
and offers one action per class of
[indistinguishable](#indistinguishable-objects) useful sources beside `PayCost`:

```text
0  ActivateAbility  Tap Kyoshi Village for {G}/{W}
1  TapForMana       Tap Plains for {W}
2  PayCost          Pay the cost
```

Selecting action 0 taps Kyoshi Village and skips the `{G}`/`{W}` modal because
either color finishes identically (one Plains tapped, two Plains untapped).
Tapping Kyoshi Village toward `{1}{G}` with a Plains and a Forest left keeps
the color modal, because `{G}` leaves a choice between Plains and Forest while
`{W}` forces Forest.

- **When a manual payment skips.** A pending mana payment completes
  automatically when no non-simple mana ability, help action (convoke,
  improvise, delve, waterbend), life-payment offer (Phyrexian pip or
  `PayLifeForMana`) or extra float tap is available, automatic
  payment can fund the cost, no choice source floats unspent mana, spent-color
  counts cannot differ (converge spells keep the prompt when a source can
  contribute more than one color), useful modes on each source share one spend
  effect, and the useful sources produce exactly the mana needed. A payment
  with spare sources can also skip when each useful tap produces one unit,
  the number of taps is fixed, and every optional tap comes from a single
  class of game-indistinguishable, unreferenced permanents. With Sol Ring and
  two Mountains for Gray Ogre, **Pay the cost** leaves one Mountain untapped.
  Tapping both Mountains before Sol Ring leaves one colorless mana floating.
  Any distinguishing state — a land targeted on the stack,
  enchanted, animated, carrying counters, or referenced by a trigger or
  continuous effect — places that permanent in its own class and keeps the
  prompt. Plain non-creature, non-animating lands played this turn stay
  interchangeable with earlier copies when no card in the match pool reads turn
  of entry and the opposing decklist is open; creatures, non-lands,
  self-animating lands (such as Soulstone Sanctuary), and permanents with
  `power_up` abilities stay distinct when summoning sickness or turn of entry
  differs.
- **What always stops.** Non-simple mana abilities (sacrifices such as
  Treasure, life payments such as pain lands, mana fees such as filter lands,
  counted taps, once-per-turn limits, non-mana side effects, or triggered mana
  bonuses that open a color choice on either a choice ability or a fixed-output
  tap), extra taps under
  `mana_floats="usable"` or `"all"`, costs needing help taps, and
  life-for-mana payment choices (Phyrexian pips and `PayLifeForMana`) keep the
  payment open. Life-for-mana choices stop under `mana_payment="auto"` as well:
  casting K'rrik, Son of Yawgmoth (`{4}{B/P}{B/P}{B/P}`) with four Plains,
  three Swamps and 20 life under automatic payment offers:

  ```text
  0  ChooseMode  Pay 2 life for {B/P}
  1  PayCost     Pay the cost
  ```

  Picking `PayCost` taps four Plains and three Swamps and loses 0 life; picking
  `Pay 2 life for {B/P}` once and then `PayCost` taps four Plains and two
  Swamps and loses 2 life. With only four Plains and 20 life (no black mana),
  `skip_trivial` takes the three forced life payments. The caster ends at 14
  life with four tapped Plains.
- **Actions and wording.** When a payment stops, each class of
  [indistinguishable](#indistinguishable-objects) useful permanents gets one
  offer (its other copies travel in `InteractionOffer.aliases` on Academy
  frames) and must make progress
  while leaving the announced costs and saved payments payable. Fixed-source
  taps stay `TapForMana` (policy action `TapForCost` with
  `pays_directly=False`, Command verb `tap_for_mana`); simple choice-of-color
  taps stay one `ActivateAbility` per ability rather than expanding into
  per-color actions, keeping policy input and protocol shapes unchanged.
  Native `action.description` labels simple choice taps to match fixed
  sources — `"Tap <Name> for {G}/{W}"` for 2–4 explicit modes,
  `"Tap <Name> for any color"` for all five single colors, and unit or
  restriction detail when needed (such as
  `"Tap Hermitic Herbalist for 2 mana (Lesson spells only)"`) — while
  non-simple mana abilities keep `"Activate ability: <Name>"`.
- **Color modals and resolution payments.** During an announced or resolution
  payment with `skip_trivial` enabled, `Decision::ManaChoice` skips
  automatically when every legal mode leaves the same remaining state or the
  same determined completion with no floating surplus; deliberate floats at
  priority always keep the color choice. Resolution payments (`TurnFaceUp`,
  `Ward`, and other `Decision::Payment` prompts) share the same per-source tap
  and forced/interchangeable skip rules for both basics and simple choice
  sources: when only one outcome exists, turning a creature face up pays
  immediately and ward offers only pay or decline; when there is a real source
  choice, both fixed and simple choice taps are offered alongside pay (and
  non-simple mana abilities such as Treasure remain explicit). On coupled
  boards, completing choice taps stay available alongside Pay, and both
  announced and resolution waterbend payments offer each legal fixed-source
  `TapForMana` that leaves a complete payment. For example, with Ozai, the
  Phoenix King and a flying-reading static such as Air Nomad Legacy on the
  battlefield (so mana state is payment-relevant) alongside an untapped
  Island, Plains, and Katara, Water Tribe's Hope (0 mana floating), activating
  Katara for
  `Waterbend {3}` cannot waterbend Katara first (tapping her would close the
  mana-ability window on the coupled board) and cannot pay with mana alone, so
  the `Waterbend` prompt offers both fixed taps first:

  ```text
  0  TapForMana  Tap Island for {U}
  1  TapForMana  Tap Plains for {W}
  ```

  Tapping both lands floats `{U}{W}`, after which `WaterbendTap` for Katara
  completes the payment. Under `mana_payment="auto"`, an offered
  `WaterbendTap` still runs when legal; when none is legal yet, the witness's
  fixed taps, activations and outputs run first, and optional resolution
  payments still wait for the player. Uncoupled waterbend boards keep their
  compact action space without extra fixed-land taps.

Cast, activation and resolution payments use the same feasibility check.
Each offered payment step leaves a way to finish.
An activation that requires a sacrifice accounts for waterbend when offering
the ability and each sacrifice or mana alternative.
Fiend Artisan offers an X only if the player can pay the mana and still
sacrifice another creature. A creature reserved for the sacrifice can tap
for mana first, while a mana ability that sacrifices it consumes that option.
The `fixed_mana_tap_can_open_a_bonus_choice` regression gives a Mountain
`{U}{R}` production in a constructed position. Tapping it beside Heartbeat of
Spring opens the blue/red bonus choice before production finishes. The
automatic payer also completes through that choice. In an ordinary Academy
game, Mountain makes `{R}`, and Heartbeat adds `{R}` without asking.
A Delve exile that would weaken a needed mana source becomes available after
the source produces its mana or another source can cover the cost.

The check carries signed life through production, self-damage, life gain and
their replacements. Paying zero life is always legal. Positive
fees require a life total that can change and covers the fee (CR 119.4, 119.8).
A life fee on the announced cost follows mana production, so life gained along
the way can fund it. State-based loss for zero or less life is
checked after the payment completes. An empty non-terminal choice returns a
step error under either skipping setting.

While a resolution payment such as ward can still be declined, the payer may
float mana before declining. Paying still requires enough life for the full
cost when the player commits to it.

These choices are on by default for every consumer. They do not expose undo,
or production at priority unless a seat
[asks for it](#mana-taps-at-priority-and-during-payment).

### Behold and other nonmana costs

When Countersculpt is cast, its caster chooses a payable additional cost
before choosing the target spell. To behold, choose a Jace you control or
reveal an eligible Jace card from your hand. The opposing viewer learns only
the printing you reveal. Theorist's Sanctum offers the same choice during
entry, with decline leaving it tapped. A land that needs two other lands to
enter untapped counts lands already on the battlefield under its entering
controller.

Warrior's Blades offers each creature its controller can afford to equip
after reading that creature's +1/+1 counters. Twinned Vision's printed
flashback route requires both the stated mana and a discard.

### Mana taps at priority and during payment

The seat chooses when to offer mana abilities at priority, including sources
with a choice of colors. With `off`, Kyoshi Village can pay for a green or
white spell during payment and can activate its draw ability at priority.
Two independent settings follow each seat. `mana_payment="manual"` offers useful source taps and automatic completion. With `"auto"`, the engine chooses how to fund each accepted cost, including sources, their colors and the units to spend. Optional costs still offer pay or decline. A deliberately floated source retains its output choice. Both payment modes support all three float levels.

```python
import managym

setup = managym.GameSetup([first, second], mana_floats=("all", "off"), mana_payment=("auto", "manual"))
```

Use `mana_floats=("usable", "off")` to offer priority floats when a listed action can
spend mana, the activation has additional costs or effects, or tapping that
source can trigger an ability.
The engine inspects the listed actions without checking individual mana colors.
Manual payment with usable or all floats also offers extra payment-time taps.

With two identical untapped Forests and a creature spell in hand, the first
seat's priority space is what it was, followed by one tap per class of
[indistinguishable](#indistinguishable-objects) sources:

```text
0  CastSpell     Badgermole Cub
1  PassPriority
2  TapForMana    Forest
```

Taking action 2 taps that Forest and adds `{G}` to the seat's pool. The seat
keeps priority and is offered the remaining Forest; casting then spends the
floating mana first. Unspent mana empties with the pool at the end of the step
or phase, as any floating mana does. There is no undo.

- **The space only grows at its end.** Every action offered without the option
  keeps its index, `PassPriority` included; taps follow in battlefield order,
  one per equivalence class (eight identical untapped Forests are one action; a
  Forest that is enchanted, targeted or otherwise distinguished keeps its own
  offer). Under `action_overflow="first-legal"` the taps are the first
  actions dropped.
- **Manual payments.** During cast, activation and resolution payments,
  extra fixed-source taps follow the ordinary payment choices. A tap must
  leave reserved resources available and the committed cost payable. During a
  cast or activation payment, mana stays in the pool through production.
  The payment prompt shows what eligible floating mana can cover without
  spending it. The receipt names the units and their sources only when the
  cost is paid. Choices between colors or mana classes (such as riders or
  restrictions) remain available. For example, with Heartbeat of Spring, {U}{R} from a land
  and a bonus {U} can pay {1}{U} by spending two blue and floating red. Surplus
  stays in the pool for the priority that follows. A cost whose mana is {0}
  from the start never opens its mana step.
- **Automatic payments.** Once the player accepts a cost, the engine selects
  the sources, their outputs, any waterbend contributions and the units to
  spend. The player still chooses X, optional costs and spell targets.
- **Skipped decisions.** With floats off, a priority window offering only
  a pass is skipped. With all floats, any legal mana activation can open the
  window. With usable floats, a sacrifice or tap trigger can open it even
  without a listed spend. `Env.skip_trivial_count()` includes forced passes,
  other skipped single choices and internal automatic payment actions.
- **Seat order and replay.** Both settings follow the chooser. Fixed-source
  taps and direct taps use the `TapForCost` policy action with the
  permanent as focus, told apart by `pays_directly`.
  Choice-output abilities use their activation action. Both fixed-source taps
  and mana-producing activated abilities set `Action.is_mana_ability` to
  `True`, distinguishing mana abilities from non-mana plays. Omitting both fields
  produces the same native setup, game digest and recording bytes as explicit
  manual/off for both seats. Invalid values raise `ValueError`.

### Inspecting automatic payment

Ask what automatic payment would tap for one legal action, without taking it:

```python
from managym.decision import DecisionFrame
from managym.payment import preview_payment

frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
preview = preview_payment(
    env,
    viewer=frame.actor,
    revision=frame.revision,
    fingerprint=frame.fingerprint,
    action_index=pay_cost_index,  # position in the current action space
)
preview.state                       # "exact"
[s.label for s in preview.sources]  # ["Mountain", "Forest"]
preview.pool_after_spending         # the pool once {1}{G} is paid
```

Stepping that action next taps exactly those permanents in that order. The
preview is the first half of the payment itself (`Game::automatic_taps`, which
`produce_mana` calls and then taps), so it cannot propose a plan execution
does not use. The call is read-only: the state digest, RNG, revision, trace
and pending decision are the same before and after it.

When a single mana cost needs simple choice taps, the matcher assigns
floating units first, then picks taps and colors to cover the rest. The
engine still spends the resulting pool through the normal payment rules,
including restrictions and spend effects. Ordered costs and bundled mana
outputs can use the exact payment search instead.

`viewer`, `revision` and `fingerprint` bind the question to one decision. A
viewer who is not the chooser, a revision that has moved on or a fingerprint
from another offer set raises `managym.AgentError` and returns no plan.

| `state` | Meaning |
| --- | --- |
| `exact` | `sources` is the plan, in tapping order; empty when the cost is zero or the pool covers it. `pool_after_production` is always present. `pool_after_spending` is present only when every unit spend is forced. |
| `needs_choice` | X, an optional, alternative or additional cost, an open target, or a triggered bonus mana choice on the hovered tap can still change the cost or output, or mana alone cannot pay a cost that life, taps or exiled cards may help pay. `explanation` names the choice; there are no sources. |
| `unavailable` | Automatic payment cannot fund the cost; only activated mana abilities could. |
| `not_applicable` | The action has no automatic payment to preview. This includes choosing which floating mana to spend, paying 2 life for a pip, and activating a mana ability (whether it has a color choice or its own fee). |

The preview reads the cost as the payment owes it (`Payment.owed`). While a
sacrifice, discard, exile or forage is still the payer's to choose, the state
is `needs_choice`; once those are paid and only mana is owed, the plan is
exact. The preview is a forecast only: what is committed to the cost is a fact
of the pending decision, `decision_context.paid`, one phrase per object in the
order committed ("Gray Ogre will tap when you finish") with the current
object. Same-name reserved creatures include the board number from that object
reference. It is there at every payment step, including one with no Pay offer. A
chosen sacrifice or return-to-hand permanent leaves as the payment completes, so
until then its phrase is "Gray Ogre, sacrificed when the payment completes" or
"Gray Ogre, returned to its owner's hand when the payment completes". A
waterbend paid as an
effect resolves lists its taps the same way. A cost with Phyrexian pips, `PayLifeForMana` substitution, convoke, improvise
or delve previews its mana route like any other: automatic payment pays mana
with mana and never spends life or picks a creature, artifact or card. When
mana alone cannot pay, the state is `needs_choice` until the payer's own life
payments, taps or exiles leave a remainder mana covers.

A cast offer, or the target that completes it, previews the spell's cost; a
non-mana activated ability previews its fee; `PayCost` previews the pending
payment. A fixed source-tap offer previews tapping that source and then paying
automatically, with the chosen source first; if tapping that source triggers a
bonus mana choice or leaves a waterbend cost that mana alone cannot cover, the
preview reports `needs_choice`. Each source carries its
object reference, name and output. Pools carry the six amounts and the restriction, spend-effect and
combat-expiry classes of the mana in them.

This is an inspection API for Academy and tools. It adds no action,
observation field or encoder column, and nothing in `Env.step`, `VectorEnv`,
search or training calls it.

When choosing targets, a spell uses the colors and card types of the face being
cast. An ability uses its source’s current characteristics, or its last known
characteristics if the source has left. The engine checks each target again
on resolution. Knight of Grace therefore permits its controller’s black
spells and excludes an opponent’s black spells and abilities from black
sources. Shroud bars both players from targeting a permanent. Python exposes
it as `Keywords.shroud` and policy observations report it in keyword fact rows.
Choices, batches and entry copies share the [object clause](../docs/engine.md#object-clauses)
used by targets and can select a shrouded permanent. Academy and the text
observation show effective protection and qualified hexproof on permanents
and hexproof on players.

### Interactive decisions (single and grouped)

Crew and saddle let the player keep choosing eligible creatures after reaching
the required total power. Choose **Finish crewing** or **Finish saddling** to
tap the selected creatures together and put the ability on the stack. When no
further selection is legal, the cost completes automatically.

When a spell produces a copy for each eligible target, the player who controls
the copies chooses which target's copy resolves next. Academy and the text
view show each committed recipient in resolution order, using the same object
references as the offers. The copies go onto the stack together after the
order is complete.

Multi-part decisions such as combat declarations and library arrangements still
execute as sequential native `Action`s (`Game::step`, `Env.step(action: int)`),
keeping RL/search action spaces, observations and replay digests unchanged.
Above `Env.step`, `Env` exposes one unified interactive decision surface
(`managym/src/flow/decision_group/`, typed models in `managym.decision_group`):

```python
from managym.decision_group import DeclareAttackersChoice, ScryChoice

decision = env.decision()  # defaults to current actor; None if terminal
if decision is not None:
    if decision.kind == "declare_attackers":
        choice = DeclareAttackersChoice(
            attackers=[c.item for c in decision.declarable[:2]]
        )
        preview = env.preview(choice, at=decision.address)
        # preview.complete is True, preview.refused is None
        # preview.outcome.attackers lists the declared attackers
        # [(s.action_index, s.revision) for s in preview.steps] are the sequential steps
        obs, reward, done, trunc, info = env.submit(choice, at=decision.address)
    elif decision.kind == "scry":
        choice = ScryChoice(
            top=[decision.items[0].item],
            bottom=[c.item for c in decision.items[1:]],  # top-most of bottom group first
        )
        obs, reward, done, trunc, info = env.submit(choice)
    else:
        # SingleDecision (or any single raw step via decision.offers):
        obs, reward, done, trunc, info = env.submit(decision.offers[0].id)
```

Supported `Decision` kinds and grouped activation thresholds:

| `kind` | Active when | Descriptor fields (besides `address`, `offers`) | `Choice` model and fields | `Outcome` fields |
| --- | --- | --- | --- | --- |
| `single` | any other decision, or below threshold | — | `int` (raw offer id) | `offer_id` |
| `declare_attackers` | `>= 1` declarable creature | `declarable` (`AttackerItem`: `item`, `label`, `can_attack`, `must_attack`), `committed` (`PlannedAttack`) | `DeclareAttackersChoice(attackers)` (`PlannedAttack`: `entity`, `incarnation`, optional `defender`) | `attackers` (`PlannedAttack`) |
| `declare_blockers` | `>= 1` declarable creature | `declarable` (`BlockerItem`: `item`, `label`, `can_block`, `must_block`), `committed` (`PlannedBlock`) | `DeclareBlockersChoice(blocks)` (`PlannedBlock`) | `blocks` |
| `scry` | `>= 2` remaining cards | `items` (`DecisionCard`), `committed_top` (`DecisionCard`), `committed_bottom` (`DecisionCard`) | `ScryChoice(top, bottom)` | `top`, `bottom` |
| `surveil` | `>= 2` remaining cards | `items` (`DecisionCard`), `committed_graveyard` (`DecisionCard`) | `SurveilChoice(graveyard)` | `graveyard`, `kept` |
| `order_library` | `>= 2` remaining cards | `end` (`"top"` or `"bottom"`), `items` (`DecisionCard`), `committed` (`DecisionCard`) | `OrderLibraryChoice(order)` | `end`, `order` |
| `partition_piles` | `>= 2` remaining cards | `items` (`DecisionCard`), `committed_face_up` (`DecisionCard`), `committed_face_down` (`DecisionCard`), `public` (when both piles are revealed) | `PartitionPilesChoice(face_up)` | `face_up`, `face_down` |

- **`env.decision(viewer=None)`** returns the active `Decision` for `viewer`
  (defaulting to the current acting player), or `None` when the game is over or
  `viewer` is not the chooser. Every `Decision` carries its optimistic-concurrency
  `address` (`DecisionAddress(viewer, revision, fingerprint)`) and the raw
  single-step legal `offers` (`list[Offer]`), where each `Offer` carries a
  human-readable `label` (such as `"Play Mountain"`, `"Cast Gray Ogre"`,
  `"Pass priority"`), its viewer-safe `source: SubjectRef | None`, and any
  viewer-visible live in-zone folded copies in `aliases: list[SubjectRef]`
  (omitted when empty; outside-game sideboard `LearnTakeLesson` copies stay in
  `Game::action_aliases` for lowering) without changing
  `semantic_decision_frame()` fingerprints. Halfway through raw
  stepping a grouped decision, `env.decision()` returns the remaining undecided
  items plus immutable `committed*` state (and drops to `SingleDecision` below
  threshold).
- **`env.preview(choice, *, at=None)`** is read-only: the live game's state
  digest, RNG, revision, trace and pending decision do not change. `choice` is
  either a single `int` offer id or a grouped `Choice`; `at` defaults to the
  current decision's address and accepts an explicit `DecisionAddress` for
  optimistic concurrency (raising `managym.AgentError` on stale/non-actor
  address or mismatched choice kind). For attackers, each `AttackerItem.can_attack`
  lists permanent defenders (planeswalkers); supply a
  `PlannedAttack(entity=..., incarnation=..., defender=...)` to attack one, or
  omit `defender` to attack the defending player. When
  [indistinguishable](#indistinguishable-objects) creatures are declared, after
  one declines to attack or block later identical copies are not offered that
  choice; `env.preview` normalizes a combat choice onto the copies the engine
  asks and resolves folded attacker targets, so drafting any subset of identical
  creatures (such as the second and third of three identical tokens) succeeds
  and `outcome.attackers` / `outcome.blocks` report the canonical copies
  declared. A structurally incomplete
  choice (for example, unplaced cards in `scry` or `order_library`) returns
  `complete=False, refused=None, steps=[], outcome=None` without cloning.
  Otherwise it clones the game with its `skip_trivial` setting, compiles each
  step from the clone's own legal action space, and returns `DecisionPreview`
  with `steps`, `complete`, `outcome` and optional `refused` (`DecisionRefusal`
  carrying `item`, `label` and the engine's `reason`, such as a lone blocker on
  a creature with menace or a skipped required attack/block).
- **`env.submit(choice, *, at=None)`** commits the whole decision atomically
  (all-or-nothing): it previews first, raises `managym.AgentError` without
  mutating the live game if the choice is refused, incomplete or stale, and
  otherwise steps all compiled sequential actions, drains `observation_events`,
  and settles any built-in opponent policies so mixed-policy envs match manual
  `env.step` identically. It returns `(obs, reward, done, trunc, info)`.
- **Scry bottom order:** `ScryChoice.bottom` uses top-to-bottom reading order
  (`bottom[0]` is drawn first among bottomed cards and `bottom[-1]` sits on the
  very bottom of the library), matching `OrderLibraryChoice` with `end="bottom"`.
- Each `OrderLibrary` choice records the next card in the order. The engine
  places all the ordered cards after the final choice.
- **Purity boundary:** A grouped choice covers consecutive steps of one decision
  by one player. Between step `i` and step `i+1` (while the group is still
  active), the compiler verifies that no `CardDrawn` or `CardRevealed` event
  occurred, the RNG did not advance (catching any shuffle), and no unseen
  hidden-zone object became visible to `viewer`. If a boundary trips mid-group,
  preview stops with `complete=False, outcome=None` and `submit` refuses it.
  Effects that fire after the final step exits the group — such as drawing a
  card after Scry 2 resolves or revealing the face-up pile when `PartitionPiles`
  transitions to `ChoosePile` — complete cleanly. Surveil finishes when its
  graveyard picks commit; any following `order_library` is its own decision.

### Resolution choices

Single-branch optional "you may" instructions use `Effect::May`, and
multi-branch resolution-time pick-one choices (CR 608.2d, such as choosing a
zone to search) and choice-of-output mana abilities (CR 605.3b) use
`Effect::ChooseOne`. Both suspend on `Decision::ChooseOption` (distinct from
announced CR 700.2 modes on `Program::Modes`, while keeping the wire action
`Action::ChooseMode` / `ActionSpaceKind::Modal`), emitting stage
`"optional_effect"` for binary take-or-decline choices and `"resolution_mode"`
for multi-branch choices.

Proliferate offers each permanent and player with counters and a finish action.
Finishing puts one counter of each existing kind on every chosen recipient as
one batch. Repeated proliferations open separate choices. When an Aura would
enter without an attachment, its controller chooses a legal permanent already
on the battlefield. With no legal attachment, an Aura stays in its original
zone or goes to its owner’s graveyard from the stack.

Owned outside-game copies appear as candidates for Learn and Extrapolate the
Impossible. Extrapolate keeps the selection private until two differently
named copies are chosen, then shows both to the opponent for their choice.
Arc of Fortune collects both players' answers in active-player order before
any discards or draws. Ancestral Recall and Ancestral Craving each offer both
players as targets. The chosen player draws three cards when the spell resolves.

### Combat declaration and damage rules

Each offered block or decline can still complete a legal declaration satisfying
the greatest possible number of requirements (CR 509.1b–c). Blocking a creature
with menace commits at least two blockers. During attacker selection both
viewers can see the attackers
chosen so far. Raid becomes true for the attacking player when a nonempty
declaration finishes and lasts through the turn, even if those creatures leave.
Linden triggers for each white attacker her controller declares. With two white attackers
and an ability that doubles her triggers, each attacker accounts for two
occurrences. A creature that enters attacking can deal combat damage. Its
first declaration in a later combat still counts as its first attack for
Aurelia. Leaving and returning starts a new attack history for that creature.
Extra combats preserve raid and each creature’s history until the turn ends.
Yuriko, Blade of the Mighty gives double strike to a creature that is the sole
attacker at a player. An attacker at that player's planeswalker has a separate
destination.

Jiang Yanggu, Alone triggers when exactly one creature attacks a particular
player, even if another creature attacks that player's planeswalker (CR 506.6).

At the combat damage step, the attacking player assigns damage among the
remaining blockers. Each choice names the attacker, the current blocker and
the amount. A trampler can assign damage to the defending player once every
blocker has been assigned lethal damage. For example, a 5-power trampler
blocked by an undamaged 2/2 can assign 2, 3, 4 or 5 to it. The defender takes
the rest. Without trample, that sole blocker takes all 5. The engine deals
the assignments together after the final choice.

In the experimental Scene input, the attacker holds the amount still to
assign. Each offer gives the amount for the current blocker. An edge joins each earlier assignment to
its source and recipient, including a choice of zero. With trample, the last
split points to the player or planeswalker who will take the remainder.
Damage marked on permanents changes when the engine deals the assignments.

When a combatant has first strike or double strike (CR 510.4), the first damage
step is exposed as `StepKind::FirstStrikeCombatDamage` (`COMBAT_FIRST_STRIKE_DAMAGE`,
discriminant `7`), followed by the regular `StepKind::CombatDamage`
(`COMBAT_DAMAGE`, `8`) through `StepKind::Cleanup` (`ENDING_CLEANUP`, `12`).
`Observation.toJSON()` writes `turn.phase` and `turn.step` as their public enum
names while `Observation.from_json` continues to decode 0.2.x integer codes
([turn steps and Observation JSON](../docs/engine.md#turn-steps-and-observation-json)).
Each permanent's `first_strike_participant` remembers whether it had first strike or
double strike when the first step began, including after its abilities change.

When no creature attacked or entered attacking, Scene's `step_after_passes`
reports `EndOfCombat` during `DeclareAttackers` priority on an empty stack.
The public fact log omits `BlockersDeclared` and passes in the skipped blockers
and damage steps. [Empty combat steps (CR 508.8)](../docs/engine.md#empty-combat-steps)

After declaration, effects can make a creature block, put a creature onto the
battlefield blocking, or make an attacker blocked without a blocker. Each
route sets the combat state used by damage, observations and block triggers.
[Block triggers and effect-added blockers (CR 509.3)](../docs/engine.md#block-triggers-and-effect-added-blockers)

Unconditional static "can't block" rules (`StaticAbility::restriction(..., Restriction::CantBlock)`)
and duration-limited `Modification::Restriction(Restriction::CantBlock)` effects
exclude the creature from eligible blockers and report
`PermanentRestriction::CantBlock` once per source in permanent details;
filtered `BlockRestriction` rules (`CantBlock` and `CantBeBlockedBy`, in either
`StaticAbility::BlockRestriction` or `Modification::BlockRestriction`) require
a nonempty predicate and share one attacker–blocker pair check.
[Blocking restrictions (CR 509.1b)](../docs/engine.md#blocking-restrictions)

### Reading creature types and counted bonuses

Taurean Mauler has every creature type in every zone. Master Piandao can
reveal it as an Ally from the library. On the battlefield Dwynen counts it
as an Elf, and Crossway Troublemakers grants it deathtouch and lifelink
while it attacks. A type-setting effect can replace its creature types in
layer 4. Removing its abilities in layer 6 leaves those types in place.

Counted bonuses read the source's controller. Blanchwood Armor counts that
player's Forests even when another player controls the enchanted creature.
Tempest Djinn counts each basic Island its current controller controls.
Lost Order of Jarkeld is 1/1 in hand, on the stack, and in the graveyard.
As it enters, its controller chooses an opponent. On the battlefield its
power and toughness track that player's creature count plus one, even if
someone else gains control of Lost Order.

### Types and abilities during entry

When Arbiter of the Ideal untaps, reveal the top card of its controller's
library. If it is an artifact, creature, or land, that player may put it onto
the battlefield with a manifestation counter. It is already an enchantment
when entry triggers see it. The added type lasts for that battlefield
appearance, including if the counter is removed.

Each Voice of All chooses a color as it enters, including a token copy.
Doubling Season increases the token count before either entrant asks for its
color. Both choices are made before the two tokens enter.

Rune of Flight gives an enchanted creature flying. When it enchants
Colossus Hammer, the Rune grants the Hammer an ability that restores flying
to the equipped creature. Moving the Hammer keeps its removal before the
Rune's grant. If Emerald Charm then removes flying, the creature regains it
at cleanup when the Charm expires.
[Layer 6 keyword timestamps (CR 613.7)](../docs/engine.md#layer-6-keyword-timestamps)

### Reading power during combat

Tapestry Warden makes your attackers and blockers use their toughness to
assign combat damage when it exceeds their power. Their power continues to
govern crew costs and noncombat effects.

Courageous Goblin and Ruby, Daring Tracker check for a creature with power
four or greater as attackers are declared. Once either ability triggers, removing that
creature leaves the bonus intact. Nessian Hornbeetle and Surrak, the Hunt
Caller also check their conditions as their beginning-of-combat abilities
resolve. Hornbeetle needs another creature with power four or greater.
Surrak needs total power eight or greater, counting negative power as well.

When Ashroot Animist or Halana and Alena, Partners has a trigger on the
stack, both viewers can inspect the source power in the stack label. The
amount follows changes to the source until resolution or departure. If the
source leaves, the trigger retains its last battlefield power even if the
card returns. Bulk Up similarly reads the target's power at resolution. A
creature at −2 power goes to −4, and flashback uses the same calculation.
Bite Down uses the power of the creature dealing damage at resolution.
If either target leaves and returns first, it deals no damage.

### Ordering graveyard replacements

With two Dryad Militants on the battlefield, discarding Lightning Bolt to pay
for Seize the Spoils pauses before the card leaves the hand. Choose which
Militant applies. The Bolt goes to exile and the same payment continues.
A spell whose targets have all become illegal stays on the stack until its
controller chooses the replacement. For a card in hand or library, its owner
makes that choice.

Progenitus and Darksteel Colossus reveal and shuffle into their owner's
library when they would go to a graveyard. A milled Colossus stays in its
library, and both viewers lose their knowledge of its position when the
library is shuffled. Its old object reference expires. On the battlefield,
losing all abilities removes the replacement.

When Gravebane Zombie and Darksteel Colossus would die together, the
Colossus is shuffled into the library and the Zombie remains on top.
Both players can follow the Zombie's position after the shuffle.

When Myojin of Night's Reach makes an opponent discard their hand, all its
cards remain in hand until the replacement choices are complete. Wilt-Leaf
Liege enters from that hand and still counts as discarded. Discarding the
Liege to pay for your own spell puts it in the graveyard.

When an instruction or cleanup requires multiple discards, each selection
remains in hand until the set is complete and the engine resolves its
replacement choices. Tinybones, Pocket Nuisance triggers once for that
player's entire discard. Titanbones, Towering Heart can trigger when exile
replaces its discard destination. Jiang Yanggu counts every committed
discard by its controller that turn, including payments and replaced moves.

`Effect::Discard` selects its discarding player(s) with `who: PlayerSelector`
(defaulting to `You`) and prompts a single player with cards in hand directly;
discarding already-selected cards (from `SelectCards` or `EachPlayerChooses`)
uses `Effect::DiscardCards { what }`, keeping only objects currently in a hand
(CR 701.9a). Whole-hand discards use `Effect::DiscardHand { who }`, which moves
every selected player's hand together in one event.
When both players discard, as in Chapter II of The Death of Gwen Stacy,
they choose privately in active-player order. A player with at most the
requested count chooses their entire hand automatically. All three verbs bind
their committed discards to `CardsThisWay` (not `Moved`), and catalog checks
reject hand-to-graveyard `Effect::Move` in authored cards.

Banner of Kinship asks for a creature type before it enters. Choose the
alphabetical group, then the type. Both players can inspect the chosen type
after entry. A changeling counts toward the fellowship counters and receives
the bonus. Giada and Prime Speaker Zegana likewise count creatures already on
the battlefield before a simultaneous entry.

### Searching for matching names

Splinter searches the artifact's controller's graveyard, hand, and library
using the artifact's name as it last existed. Every match in the graveyard
must be exiled before the player can finish. The player may leave any number
of matches in the hand or library. Lobotomy with an empty revealed hand
still lets the caster inspect the searched zones and then shuffles the
library.

### Revealing a hand and paying by revealing a card

Telepathy lets its controller see the opponent's hand. Those cards stay in
hand and hidden-world sampling keeps their exact printings while they are
visible. The viewer keeps the deck composition facts they learned when the
hand becomes hidden again. Silvergill Adept can reveal another Merfolk from
its controller's hand even while Telepathy already shows it. Each explicit
reveal emits a reveal event. The mana branch adds its cost before casting
cost reductions.

### Shuffling chosen graveyard cards

Loaming Shaman's trigger first targets a player, then offers cards from that
player's graveyard. The player shuffles their library after the chosen cards
move, including when the controller chooses zero cards.

### Reading turn and combat damage history

Cruel Calculations draws cards equal to the number of cards that went from
the target player's library to their graveyard this turn. A card sent to
exile by a replacement does not count. Scry and surveil count when the
instruction completes, even if the library is empty or every looked-at card
stays on top. That history lets Surveillance
Phantasm attack despite defender, lets Proctor of Potential return from the
graveyard, and changes Desperate Futurescribe's combat bonus to a counter if
it holds when the ability resolves.

Darklight Phoenix counts creature deaths under either player's control.
Grim Repriser looks for positive noncombat damage to an opponent this turn.
Command the Stage checks the immediately preceding turn at each upkeep.
Ruric Thar, Magecrusher loses hexproof after dealing combat damage. That
history survives turn changes and starts fresh if Ruric Thar leaves the
battlefield and returns.

## Licence

`managym` is licensed under the [MIT licence](../LICENSE) for project-authored
software.

Manabot is unofficial Fan Content permitted under the Wizards of the Coast
[Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy).
Not approved or endorsed by Wizards. Portions of the materials used are
property of Wizards of the Coast. ©Wizards of the Coast LLC.
