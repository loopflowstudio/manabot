# academy

The Academy experience server: authoritative play, presentation, and
replay. The Svelte client in [academy/ui/](../../academy/ui/) renders what this
package decides; the client never invents rules meaning.

## Authority model

One versioned experience protocol drives direct play, replay, and decision
inspection as projections of the same authority. The server owns legality,
hidden information, and state; the client receives `ExperienceFrame`s and
`PresentationEvent`s and returns `Command`s bound to the exact frame that
offered them. Recovery envelopes make sessions reloadable — including fully
offline. Schemas and three-language conformance fixtures live in
[protocol/](../../protocol/README.md).

Before choosing an action, read the scheduled turns and extra combats beside
the turn heading. These are already committed events in execution order;
later effects can change them. Turns and combats are separate lists. A current
or pending restricted combat states which creatures may attack; ordinary attack
offers remain authoritative. After reconnecting, the schedule comes from the
recovered game state. Older recordings without schedule data say “Schedule not
recorded,” rather than claiming nothing is scheduled.

When you control another player, the board stays in your perspective. The
decision context names who chooses for whom and whose resources apply. **Search
cards** introduces the native search instructions without assuming whose zones
are searched. Private inspection labels retain each card's owner and zone;
inspection does not make an opponent's cards yours. Reconnect resumes the
pending choice with the same legal offers and permitted information.

## Modules

- **`server.py`**: FastAPI WebSocket server (`/ws/play`) — live games keyed by
  game id, authoritative game loop, rebuild-from-record resume, viewer-safe
  observation serialization. `observation` and `game_over` frames travel once in
  `recovery.frame` (`RecoveryEnvelope`); accepted `command_outcome` replies
  carry `update.frame` and duplicate/rejected replies carry `recovery`.
- **`play_protocol.py`**: Pydantic models for `/ws/play` requests (`resume`,
  `new_game`, `rematch`, `swap_sides`, `command`, `decision_group_command`,
  `pass_turn`, `retry_mirror`, `set_stops`, `show_analysis`, `set_open_hands`)
- **`presentation.py`**: per-viewer semantic presentation projection (moves,
  consequences, causes, rules, and viewer-safe per-event labels) derived from
  the engine's unhashed presentation sink
- **`curated_pack.py`**: the frozen curated matchup asset pack
- **`trace.py` / `attempts.py`**: viewer-safe trace projection and SQLite game
  store (`ACADEMY_TRACES_DIR/play.sqlite`, default `academy/traces/`).
  New records have one SQLite authority storing `events` (each with one
  `observation` and, for deliberate steps, slim `decision` metadata) plus
  top-level per-seat `presentation_tracks`. Older SQLite rows with
  `canonical_replay` upgrade in memory at load in `attempts.py` (and rewrite
  once in the compact shape on the first save after resume); legacy JSON traces
  remain read-only.
  `attempt_players` identifies both seats with public IDs, types, recorded
  names, decks and bot versions (the human seat is `"You"`, `human:local`).
  A closed opponent's deck reads `closed` in those rows until the game is
  `completed` (`CLOSED_DECK_SQL`), the rule the live frame and setup echo also
  follow. Games in memory are a cache: played games with no connection leave it
  after 15 idle minutes or beyond `IDLE_GAMES_KEPT`, payment and decision-group
  previews never rebuild one, and a finished game is never taken up again.
  Every saved game in `traces_dir` is readable and every unfinished played game
  stays resumable across idle eviction and server restarts, with no credentials
  or privacy gates. `ACADEMY_PLAY_RECORD_ORIGIN` distinguishes declared automated
  validation from human play; absent provenance is unknown.
  A live game is saved when its match, revision or event count changes, not on
  every projection. Each event and presentation entry is encoded to compact
  JSON once (`append_json.py`).
- **`recording.py`**: sole replay, review and watch position reader
  (`/api/traces/{id}/recording` and `/api/traces/{id}/positions/{key}` with
  keys `choice:{i}`, `after:{i}` and `latest`, where `i` is the stored event
  index). `record_of(attempt)`
  builds the engine's `GameRecord` from a played game's stored seed, setups
  and actions, so a played game is re-executed like any other record.
- **`analysis.py`**: a policy's reading of a played game's deliberate human
  decisions across whichever seats the person piloted (`analyse_game`), saved
  per decision in the `analyses` and `analysed_decisions` tables beside the
  game, never in its trace; and the same reading during play (`LiveAnalysis`).
- **`numbers.py`**: a played game's numbers (`game_numbers`), reduced with
  `managym.statistics` over one re-execution and saved in
  `attempts.numbers_json` (cleared on append when a resumed game moves on).
- **`card_faces.py` / `card_art.py`**: catalog definition matching, printed
  card faces (`/api/card-faces`), and Scryfall art and credits cached on first
  view (`/api/card-art/`)
- **`villain.py`**: opponent policies for the hero to face
- **`opponent.py`**: the server-scoped registered policy catalog
  (`GET /api/opponents`), chosen by exact Policy ID and verified before play

Academy never imports manabot or Torch, eagerly or lazily. Direct Python factories
and installed `managym.bots` providers supply playing policies, including manabot's
trained, greedy and heuristic players. Optional historical replay verification
uses the separate `managym.academy.bots` group; when several such extensions are
installed, the first by entry-point name supplies that legacy capability.
Built-in play and finished replay work without a provider.

## Run it

To use Academy, install it and run one command; no checkout is needed:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'
uv run --no-project managym academy
```

[Running Academy](../../docs/academy.md#running-academy) is the guide: options,
the URL, stopping, playing, replays, trained bots and troubleshooting.
`managym academy play` and `managym academy replay` open a chosen game or a
selected replay directly, and `managym.academy.launch` does the same from
Python ([Launch from Python](../../docs/academy.md#launch-from-python)). The
commands below are for working on Academy from a checkout.

```bash
./scripts/play          # certified one-command path from fresh checkout
./scripts/play --demo learn  # checked prefix into Learn, then ordinary play
./scripts/play --demo precision  # Treasure-funded Deadly Precision
./scripts/play --demo precision-mana  # the four-mana additional-cost alternative
./scripts/verify-clean-machine   # the clean-machine proof
```

In `decision_surface_view`, visible face-up cards and permanents carry
`definition_key` when their catalog definition has a key. The white and red Monk
Tokens share a label but resolve to different faces, images and credits:

```http
GET /api/card-faces?names=token.monk_1_1_w_prowess&names=token.monk&of=key
GET /api/card-art/art/token.monk_1_1_w_prowess.jpg?of=key
GET /api/card-art/art/token.monk.jpg?of=key
GET /api/card-art/credits?keys=token.monk_1_1_w_prowess&keys=token.monk
```

Faces and credits are indexed by the requested string. A definition without a
printing still returns its face and gives HTTP 204 for art. The battlefield
supplies triggered abilities such as Prowess in `keyword_abilities`.
Deck lists use `of=card`. Objects without a key, including older recordings
and Arena Watch imports, use `of=object`. Face-down permanents omit the key
and make no art request. Default `serialize_observation(obs)` omits the key.

On first view, Academy caches the Scryfall image and credit under
`ACADEMY_CARD_ART_DIR` (default `~/.cache/managym/card-art`) by printing ID.
See [card art](../../docs/academy.md#card-art) for settings and attribution.

The Learn demo opens `/?demo=learn`: click a Lesson in the tray to take it, an
outlined hand card to discard it and draw, or **Decline Learn**. **Start game** repeats
the same prefix. The demo fixes UR Lessons in seat 0 against Random GW Allies;
its [evidence and remaining integration work](https://github.com/loopflowstudio/manabot/blob/cac6fa27d/docs/rules/learn-lesson.md)
are separate from complete-game replay certification.

Live play renders the board (`academy/ui/src/lib/board/`): one window with the
board, both hands as upright 1:1 ribbons on its bottom and top edges (the
opponent's as card backs plus rules-revealed cards, or full face-up cards while
Open hands is on) and a rail holding the stack, the decision and every legal
offer by number. Off-board offers such as Lessons sit in a board-level tray.
`yourHand` says how the bottom hand behaves: `"out"` (Play)
keeps it out all the time, in depth the battlefield reserves under your rows,
and takes drags from it; `"tucked"` (Watch, Review and **See its line**) tucks
both hands over a fixed two-half battlefield, and the active seat's glides in
with its offers and recorded probabilities on those cards. `boardView` places
each offer exactly once in that list and, where it acts on one, on its card or
player, or in the tray for subjects the board does not draw; pass and pay are
the primary button, and the rail's other prompt buttons (declines, combat
answers without another creature) show only while the list is folded. A card with one offer commits it on click; several
open at the card. Pointer drag routes through the same offer and combat-draft
paths: drag playable cards from hand onto the battlefield, pull lines from
sources to legal targets or blockers to attackers, and drag a marquee across
battlefield rows to add drafted attackers. Number keys, Space (primary) and F6
act from the keyboard. Rows size
their cards with `fitRow`, piling identical permanents, keeping a tapped card's
sideways width and wrapping before scrolling. See [playing on the board](../../docs/academy.md#playing-on-the-board).
Priority stops are set on the bottom step bar (off, every time or once)
and in the top bar's Menu; default stops include active combat (**Declare
attackers** and **Declare blockers** while creatures are attacking) and
require a non-mana legal play. See
[priority stops](../../docs/academy.md#choosing-priority-stops) for defaults,
stack responses, **Full control** and F6. Recorded policy/search evidence is attached to the
decision it describes. Public mana pools, spending restrictions and chooser-only inspected
cards come from native observations. Historical frames without those fields say
details were not recorded.

When a rule lets you see cards in the opponent's hand, their faces appear in
the opponent's hand ribbon. While crewing or saddling, the decision rail shows
the creatures you have selected to tap at finish. If two creatures share
a name, their board numbers distinguish them. Select a creature on the rail
to inspect that exact permanent. While ordering spell copies, the rail lists
the committed recipients in resolution order. When changing a spell or
ability's targets, the prompt names the spell, ability, or pending copy. The
rail lists selected targets in slot order. The Keep choice names the target
it keeps, and stack targets use the numbers beside their entries on the stack.
An unavailable target retains its slot. These details return on reconnect for
the player making the choice. A pending copy joins the stack after you finish
choosing.

Academy uses native trivial-decision skipping, like every game runner: the
engine resolves sole legal actions for either seat, so no forced prompt reaches
a person or a policy. Turn off **Auto-pass outside stops** to enter **Full
control** and surface every priority window that offers a real choice
(including empty combat and mana-only floats). Priority stop/F6 automation retains its
Commands and is marked **auto** in the history; traces from before native
skipping keep their recorded forced **Auto** steps. Training defaults,
world identities, tensor inputs and frozen evidence are unchanged.

`decision_surface_view(env, viewer)` projects Academy's viewer-safe board,
`decision_context`, stack entries, schedule, and effective battlefield details.
The board and context come from the native decision view, with no v11
`ContinuationFrame` rows, validated against `LegacyHeroObservation`
(`protocol/experience-v1.schema.json`):

```python
import managym
from managym.experience_projection import decision_surface_view

game = managym.Env(seed=42)
game.reset([
    managym.PlayerConfig("Alice", {"Mountain": 20, "Gray Ogre": 20}),
    managym.PlayerConfig("Bob", {"Forest": 20, "Llanowar Elves": 20}),
])
for _ in range(2):  # keep both opening hands
    game.step(0)

actor = game.current_agent_index()
acting = decision_surface_view(game, actor)
waiting = decision_surface_view(game, 1 - actor)
print(
    acting["turn"]["step"],
    acting["decision_context"]["stage"],
    waiting["opponent"]["hand"],
)
# PRECOMBAT_MAIN_STEP priority []
```

`decision_context_json` summarizes already-observed choices and the engine's
current decision holder and pending programs.
`decision_offer_subjects_json` binds the exact rule entity, incarnation and
board display ID; `Env.decision` carries any viewer-visible folded copies on
`Offer.aliases` (copied to `InteractionOffer.aliases` on the experience wire)
so every copy on the board or in hand stays interactive and sends the canonical
Command. Stack-target offers name the exact spell or
ability entry by its stack ID, including when one permanent has several
abilities on the stack. Keep names
the inherited target by its exact reference or marks it unavailable when
that appearance has left.

`permanent_details_json` attaches effective
battlefield details (Layer 6 keyword abilities, surviving activated abilities
after ability loss, overridden Defender and active
combat/untap restrictions) by public permanent ID. Each keyword ability
instance has a label and an optional `granted` flag, so a creature can carry
two different Ward costs. A granted trigger carries the granting permanent’s
public effective name in `source` or the resolved record’s `effect_timestamp`.
When `abilities_lost` is set, `remaining_activated_abilities` lists every
surviving effective activated ability in the same `KeywordAbilityView` shape
(omitted when empty or when base abilities are intact): for example, **Dark
Depths** under **Magus of the Moon** carries
`{"label": "{T}: Add {R}", "granted": true, "source": "Magus of the Moon"}`.
For evergreen keywords, `keyword_grants` maps each external grant to its
`source`, `effect_timestamp` or `counter: true`. An empty map means the
effective keywords come from the permanent itself, including its conditional
abilities. Each restriction names its `kind` and, for an external static rule,
the permanent imposing it. For example, a creature that Void Winnower
prevents from blocking shows a Can't block badge with Void Winnower as its
source. Inspect combines these sources with recorded effects.
Firebending X keeps its printed X because its trigger
determines the amount on resolution. These provenance and detail fields travel
with `decision_surface_view` without adding them to `Observation` (where
`Permanent.remaining_activated_abilities` carries plain label strings only).
These read-only projections
introduce no legal actions or editable payment transaction. Other viewers
receive only public ownership/kind and committed facts. Earlier recordings
can omit these optional fields.

For Precision, click **Start game**, inspect **Deadly Precision**, then explicitly
choose its cast offer and an Inspector target. In the Treasure demo, reserve that
Inspector as sacrifice, activate Treasure, explicitly choose **Add {B}**, then
finish payment. The context distinguishes the unpaid reservation from the already
sacrificed Treasure. Reload before/after activation or color to recover the actual
pending decision; **Back** cannot refund costs. The mana demo instead offers the
four-mana additional cost while preserving the Inspector until resolution. Both
prefixes use normal Commands from seeded custom stress decks, without scenario
injection. Attempts are marked `automated_validation`, including any later human
continuation, so the authored prefix cannot be counted as human play. They are
runtime fixtures, not curated-deck admission or human usability
evidence. Start game repeats the selected prefix.

Replay labels recorded actions and automated passes separately. Live Play,
Watch and Replay use the same decision renderer.

The rail's **History** lists everything that happened, in order: each move
with what followed from it indented beneath, and the rule that did it ("died ·
lethal damage"). Select a line, or step with ← and →, to see the board as it
was after it; Esc or Space returns to now without acting while the rail's
pending choice stays live. After a move (yours or the opponent's) the board walks its unread board stops
one kept board at a time (lines noted inside one whole-state boundary,
including simultaneous rules events or effects of one resolution, share a stop)
with a caption, pace control and scrubber under the board (plus a breakdown
table for combats with three or more creatures); clicking a tick or resting on
the caption holds, and **Replay turn** replays the turn. Reloaded active games keep the lines with their card names intact
and say **Board not kept for this step** for earlier ones; Play recordings retain
per-line `boards` patches for Review (Watch stores none), and recordings made before moves were
recorded as events read as a flat list. See
[reading the history](../../docs/academy.md#reading-the-history)
for controls, exact-subject inspection and Replay behavior.

Long action lists have an optional **Find an action** filter. See the
[retained choice positions and local walkthrough](../../docs/academy.md#choice-navigation)
for target, discard, Learn, combat and optional-cost coverage.

Development server without the launcher:

```bash
uv run uvicorn managym.academy.server:app --port 8000
```

The [local challenger workflow](../../docs/academy.md#playing-a-trained-challenger)
covers the built same-origin server and read-only SQL.

Play and both Watch seats use the same registered policy picker and
`managym.policy` registry/session lifecycle
([provider and Python contract](../../docs/academy.md#play-and-watch-a-trained-checkpoint)).
Direct factories need no manifest. Optional `PolicySpec` values name installed
providers in `managym.bots`; multiple providers coexist. `serve(policies=...,
sources=...)` scopes sources to the server without rewriting environment variables.
Providers also discover their ambient configuration once per server start; explicit
sources add to that discovery.
The CLI accepts repeatable `--policy <spec.json>` and uses each file stem as an alias.

manabot owns checkpoint/run/Tournament discovery, bound-setup admission and
training metadata; Academy never interprets its run directories. Its Qwen
provider loads local fine-tuned safetensors with the tokenizer and advertises no
search support. Action-only policies retain no fabricated probabilities or value.
One-use decision bindings and complete legal-set validation precede native bound
Commands. The descriptor pins artifact, runner, config and provider identity in
existing recordings; old checkpoint records and finished replays need no loader.
The browser renders provider-authored groups and detail lines and precise unavailable reasons;
missing training counts remain "not recorded". Optional historical import
capabilities are separate from policy loading.

An optional `SearchConfig` per bot composes an admitted policy with the
framework-free `managym.search` owner in Play, Watch and launch APIs
([Search](../../docs/academy.md#search)). Its default budget is one world at
depth one, with a 30-second ceiling. Configure up to 1024 `worlds` per
searched offer or a `rollouts` target per decision, with depth up to 40.
The target rounds up to whole worlds after pruning. Native physical-deal sampling, parallel `VectorEnv`
rollouts (`managym.search.rollout_values`) and bound Commands remain
authoritative; the two-KL numerical update (`regularized_update`) lives beside
them in `managym.search`. Full legal probabilities, compatible signed values and
a batched current-view evaluator (`observation_layout()` returning an
`ObservationLayout` or `DecisionFormat`, and `evaluate(batch)` over the
matching `ObservationBatch` or `DecisionRows`) are mandatory. Actions below the configured prior floor
(0.01 by default) are pruned with
exact zero target weight (playing immediately without rollouts if only one
clears the floor), and receipts retain the searched action set so Watch labels
pruned actions as **not searched**. Larger budgets run in two stages (a probe
stage followed by refinement): a deadline after the probe finishes returns the
last completed stage, while a deadline before the first stage finishes retains
the live decision for an explicit, match/revision-bound pilot retry. Budget
checks bracket synchronous provider calls; an in-flight call returns before its
overdue result is checked. The searched decision, a `BotDecision` subclass in
`managym.search`, carries a `SearchSummary` with prior probabilities, budget,
timing, hexadecimal seed and receipt digest; model outputs stay out of an
opponent's live/viewer export. Completed Play games expose retained actor-view
evidence through Replay's **Inspect bot search** link without loading a
provider.

Replacement admission must keep the old GameSession authority intact until the
new environment resets successfully. Invalid native deck setup can raise
PyO3's `PanicException` (a direct `BaseException`, with no importable Python
class); contain that failure only at disposable-environment construction, while
letting process interrupts escape. Do not broaden gameplay error suppression.

Focused runtime checks: `uv run --extra dev pytest tests/academy/test_policy_runtime.py tests/academy/test_checkpoint_catalog.py tests/academy/test_watch.py -q`.
For shared picker or runtime changes, `npm --prefix academy/ui run test:e2e:policy`
builds the static SPA and checks Play retry/reload, both Watch seats, explicit
runner reselection and replay in both themes. Installed-wheel CI also checks the
provider-free picker; keep its expectations aligned with the shared menu.
The end-to-end browser
proofs (launch, offline reload, accessibility, release prompts) are under
[academy/ui/e2e/](../../academy/ui/e2e/) and documented in
[docs/development.md#clean-machine-play-proof](../../docs/development.md#clean-machine-play-proof) and
[experience proof gate](../../docs/academy.md#experience-proof-gate).

## Watch and recorded bot decisions

Switch to **Watch Bot vs Bot** on the Play setup screen (`/`) to select both
seats, decks and a deal seed; `managym academy watch --player X --player Y`
opens setup in Watch mode with the seats selected and leaves Start to the
person. Trained checkpoints, in one seat or both, and the random, greedy,
heuristic and search anchors use GameSession's normal Command authority. Live
production is separate from recorded playback. The shared replay viewer walks
choices, recorded consequences and result/latest-state positions for human
games, Watch and imported games. At a live Watch's latest position, Continue
requests one decision and Play can continue production. Browsing earlier
positions reads saved data without rerunning a policy. Saved games open from
**History** (`/games`) in the same viewer. See the
[replay guide](../../docs/academy.md#inspect-a-replay) for navigation, speed,
perspective, reload and recovery.

Opening card details or reading earlier history pauses replay. Close the details
when ready, then press **Play** to resume. Returning to **Latest** does not start
playback. A live decision already being produced may finish saving while you read;
your selected board stays put. A pending Search timeout is
retained across reload and shown with its message. At the live edge, **Retry
search** explicitly retries that decision; browsing saved positions never retries
it. The exact selected position remains selected after reload.

`watch.py` admits controllers, managym game records (`import_record`, re-executed
through `managym.replay.walk` with no extension) and retained Command traces
through **Open a game file**; choose a game when a file contains several.
Import verifies the original receipt, Commands and state digests without invoking a player.
The imported Academy replay has its own identity; the source digest is retained
without rewriting the arena evidence. A game's stated source kind is kept
beside it, and Replay is headed **Training game** or **Evaluation game**
accordingly; earlier exported training games
([guide](../../docs/academy.md#watch-a-game-from-your-training-loop)) use the
same Command format and verification. A game that states its
world is refused before replay when that world is not the running one. Missing historical policy outputs are
marked unavailable. Local-update receipts expose only policy/search vectors
and an acting-view belief summary, never private sampled hands or branch audits.

`TraceEvent.bot_decision` records the actual policy/value/search outputs at
choice time. Traces from the removed compound-decision policies may retain
conditional root-sequence factors and values; these remain labeled separately
from native microchoice marginals. Anchors without critics have no value estimate.
Watch defaults
to fixed seats (Seat 1 bottom, Seat 2 top) with **Show both hands** on across
every position. A choice reads that event's `opponent_hand`, a consequence reads
the next event's `opponent_hand`, and the final position reads
`Trace.final_opponent_hand`. `Recording.read(..., reveal=True)` starts from the
redacted position board and merges only the hands by seat (`with_both_hands`),
preserving board orientation and never leaking a later step's `decision_context`
or inspected cards. Older Watch records without `final_opponent_hand` fall back
to the acting view at their last position (`can_reveal` false). Completed played
games (`end_reason == "game_over"`) continue to supply **Show both hands** via
`ReplayedViews`, while unfinished played games never reveal both hands. Ordinary
position reads expose only the acting board. An allowed reveal overlays the
other hand on the board. Bot inputs, decision evidence and acting-view history
retain their acting-view scope.

## Reading a played game

A played game retains the boards, seed, both setups and the action at each
step. `ReplayedViews` re-executes it with `managym.replay.RecordWalker` as far
as a read asks, so opening a long game costs nothing up front and each step
forward adds one or two projections. [Guide](../../docs/academy.md#inspect-a-replay)

Each event stores its pre-decision `Env.state_digest()` in `digest`. Each
save stores the current digest in `final_digest`. Through `record_of`, the
walker verifies these digests and the recorded result. Review checks the
action descriptions and, within the same catalog, the saved boards. Across
catalogs the boards can contain different numeric IDs for the same card.

At the first mismatch, Review falls back to the stored track and reports its
progress in `views_stopped`. If any step predates digest recording, replay
still requires the original `card_digest`. The stored
boards stay the authority for what the person saw; replayed views are never
written back. Narration of the opponent's moves reads the stored track.

A reading from the person's seat contains nothing that seat did not see. The
opponent's view, for **Show both hands**, exists only for an authoritatively
complete game (`end_reason == "game_over"`). Each `TraceEvent` records
`committed_at`, its commit time in UTC; nothing shows it yet.

### Analysis lifecycle

`POST /api/traces/{id}/analyses {"policy": <Policy ID>}` loads a fresh
`PolicyRunner` in the person's seat and walks the game on a daemon thread; `GET`
lists the game's analyses with their decisions so far, reading only their rows,
so Review follows a running analysis with it.
`GET /api/traces/{id}/analyses/policies`, read once when Review opens,
re-executes the game to list the eligible policies, the default (the
opponent's own policy, else the recommended one), why none may run and the events an analysis of the
person's seat reads. Eligible means registered, admitted for the game's decks, with an
artifact and no Search composition: Search plays out from the walk's real
hidden cards. Admission takes seconds with many checkpoints and reads only the
registered policies and each seat's deck, sideboard and world, so
`PolicyAdmissions` admits each (registered policies, setups) once per process,
for every game with those decks, Review and Play alike; loading a runner still
admits it again. Unfinished played games can be analysed on explicit request
(Review does not start analysis automatically while a game is unfinished); one
analysis runs per game per process (`analysis_running`).

At each of the seat's deliberate decisions (automation is skipped) `read_decision`
calls `ask` on the walk's observation and Env, keeping the `BotDecision` as a
`DecisionAnnotation` plus the value semantic and discarding its sampled action.
The walk checks each step's actor and action description, not whole boards.
`offer_estimates` steps each offer on a clone and encodes the next choosers'
observations together for one history-free `evaluate(batch)` call. Opponent
estimates use a world `determinize`d from the analysed seat's view and are
converted back to that seat's perspective; with closed decklists, opponent
estimates are absent. Terminal offers take the actual game result from the
clone.

Wide boards that hit `managym.ObservationCapacity` on a fixed-capacity policy
(such as legacy v11 checkpoints; Scene policies have no permanent limit) are
recorded as unread facts at the grain where they overflow:
- **Offer branch (`offer_estimates`)**: if batched encoding raises
  `ObservationCapacity`, encoding falls back per branch so only overflowing
  offers get `after[i] = None`, while readable offers keep one batched
  `evaluate` call and terminal offers keep their game-over results. A readable
  decision keeps its probabilities for all offers.
- **Decision (`ask` / `read_decision`)**: for stateless policies
  (`not runner.base_descriptor.recurrent`), `ask` returns `False` and
  `read_decision` saves an unread `AnalysedDecision` row
  (`annotation.probabilities = None`, `annotation.value = None`,
  `after = [None] * count`), so `len(decisions) == total` on every `complete`
  analysis and later in-capacity decisions still read. Replay surfaces unread
  rows in a neutral caption (`Read X of Y decisions (Z beyond this policy's
  board capacity)`) and omits marks and **See its line** on those rows. For
  recurrent policies, where a missed step would desynchronize hidden state,
  `ask` raises `AnalysisStop` naming board capacity.
- **Line (`agent_line`)**: if a later play-out step hits `ObservationCapacity`
  from either the analysing runner or the opponent, the line keeps the moves
  played so far and ends with `AgentLine.end = "capacity"` (distinct from
  `"limit"` for `MAX_LINE_STEPS`). Requesting a line on an unread decision
  returns HTTP 409 (`"This decision has no probabilities to follow."`).

Any other runner error or divergence stops the analysis with its reason; saved
decisions stay. A `running` row whose process is gone reads as stopped.

`POST /api/traces/{id}/analyses/{analysis}/line {"event": <analysed event>}`
(`agent_line`) re-executes the game to that decision with a fresh runner of the
analysing policy in the seat and the game's own opponent
(`build_villain_policy`) in the other, plays the analysis's first choice on a
copy and continues with the policy's first choice and the opponent's own
choice to the end of the next turn (`LINE_TURNS`), the end of the game,
`MAX_LINE_STEPS` (`end = "limit"`), or board capacity (`end = "capacity"`). A
recurrent policy is asked at each of its seat's earlier decisions so it has its
history (raising `AnalysisStop` if warmup hits capacity). Each step returns the
seat's own `decision_surface_view`; the opponent's actions are named only for a
complete game. The line is computed per request in the real game's world and
never saved. Key moments are derived in the client from the analysis
(`keyMoments`), never drawing a "moved" moment across an unread row.

### Resuming and playing on from a decision

Resuming an unfinished game (`resume {"game": <id>}`) uses
`replay_stored_steps` to drive `env.step` through the stored events (checking
each step's actor, action and description, and feeding a recurrent opponent's
memory) without re-recording frames or presentation or cloning per-decision
roots. Older SQLite rows saved with `canonical_replay` upgrade in memory on
load in `attempts.py`; the first save after resuming one rewrites the row once
in the compact format, then appends via `append_json` as usual. The server
installs the stored events and presentation tracks unchanged, reopens the row
with `AttemptStore.reopen` (advancing `revision` by 1 so any Command held from
before the rebuild is stale), advances `_next_prompt_id` past every stored
prompt id, and calls `_advance()` (so a game stopped during the bot's turn
receives its reply now), keeping the same game id and a byte-identical stored
prefix. Missing policy load refuses without marking divergence (leaving the
game unfinished); engine divergence refuses with
`"no longer plays as recorded at step N"` and marks `record_diverged`.

`new_game {"played_from": {"trace_id", "event"}}` starts a new Play game from
any of the person's deliberate decisions (`actor` hero, not `auto`) of any
saved played game, finished or unfinished, without in-memory roots. It takes the
source's setup and seed (`setup_draft` plus the seed), replays the opening steps
through the Command path (`_play_recorded_prefix`) so the new game has its own
frames and Command ids, persists the prefix once, and continues against a fresh
opponent policy. Watched games, imported game files and opponent decisions are
not forkable through `played_from`. `Trace.played_from` names the source and
step (written only when set); `GameNumbers.played_from` copies the step and the
recording index returns it with the turn it starts on.

### Swapping sides mid-game

The `swap_sides` request (`SwapSidesMessage`, bound to `match_id`,
`expected_revision` and an idempotent `request_id`) flips seats in place on the
live `GameSession` without restarting the engine or mutating `GameConfig`.
Before mutating session state, `GameSession.swap_sides` builds and admits a
replacement villain policy for the human's old seat; stateless policies observe
the live `Env` directly (decision memory is already captured for both native
seats), while `recurrent=True` policies warm up over `managym.replay.walk` of
the game so far. Any admission or load failure closes the disposable policy and
leaves the live game untouched at the same revision.

On commit, the session flips `human_seat` and `deck_names`, appends
`len(trace.events)` to `Trace.seat_swaps` (omitted from JSON when empty),
refreshes presentation state from the new seat's canonical track, bumps the
protocol revision so in-flight Commands for the old seat are rejected as stale,
updates active `attempt_players` atomically in `AttemptStore.save`, immediately
broadcasts the committed flipped board (with `work.state == "running"` and
active live-analysis policy metadata), then advances if the bot is now to act
and restarts `LiveAnalysis` for the new seat if live analysis was on. Every
reader (`ReplayedViews`, `Recording`, `game_numbers`,
`analyse_game`, `agent_line`, `LiveAnalysis`, and `_play_recorded_prefix`)
resolves the human seat at step `i` through `human_seat_at(trace, i)` in
`trace.py`. `Recording` includes all `DecisionSource.CLIENT` decisions
across both seats and excludes `DecisionSource.POLICY` rows;
`/api/traces/{id}/recording` exposes `seat_swaps` and `starting_human_seat`.
Native mana payment and float modes remain on their starting seats.

### Analysis while you play

The `show_analysis {"shown": true, "policy": <Policy ID or null>}` request
answers `analysis_state` with the policy shown,
the policies that may read the game (`analysing_policies`, from
`PolicyAdmissions`) and why none may. The connection admits them off the game
lock before dispatching the request, so the first Show analysis of a game's
decks never holds play while checkpoints are admitted. Showing starts a `LiveAnalysis` on its own daemon
thread: it loads a fresh runner, walks the game so far with `recorded_steps`
(asking the runner at each earlier deliberate human decision in that seat, plus
any other step in that seat when recurrent, so decision memory matches), then applies each step the game commits and
reads each decision the game publishes to the person (`_publish_current_prompt`)
with `read_decision`. Steps and decisions reach the worker in the game's order
on one queue; the worker never reads the game's Env, so nothing it does holds
the game lock or a frame.

Each reading goes to the active socket as its own
`{"type": "analysis", "policy", "event", "revision", "annotation", "semantic",
"after"}` message (or `{"stopped": reason}`), scheduled on the server loop
without waiting. The client draws it only while its frame's revision matches.
On a stateless policy, an over-capacity earlier decision during warmup adds no
`history` point, and an over-capacity live decision publishes an unread reading
(`annotation.probabilities = None`, `annotation.value = None`,
`after = [None] * count`) for that revision without stopping; a recurrent
policy sends `{"stopped": reason}` instead. Once a read send completes the
event is `shown`, and committing that decision stores `analysis_shown: true` on
its `TraceEvent`; unread sends never mark the event `shown`, so committing at
an over-capacity decision leaves `analysis_shown` unset. The field is written
only when true, so a game played without analysis saves the same row as before.
Frames carry `analysis: {"policy"}` only while it is shown, so a reload reads
the switch. `show_analysis {"shown": false}` closes the worker; a new game or a
closed game closes it too. `GameNumbers.analysis_shown` counts the marked
decisions and the Review position index exposes `analysis_shown` per choice.

### Open hands while you play

`GameConfig.open_hands` (default `False`, omitted from `to_record()` when false)
controls whether the human player sees the bot's hand in Play. During a live
Play session, `set_open_hands {"open": bool}` on `/ws/play` toggles it on the
session and persists the updated `GameConfig` so resume, rematch and swap sides
keep the current setting (refused in Watch; allowed in both open- and
closed-decklist Play games). After game over, `set_open_hands` still answers
with the bot's remaining hand as a peek without modifying the saved trace
config.

Every frame-bearing `/ws/play` reply (`observation`, `game_over` and
`command_outcome`, including cached reconnect recovery) and the toggle's own
`{"type": "open_hands_state"}` reply carry the side-channel field
`open_hand: {"revision": int, "hand": CardState[]} | null` attached in
`_reply` (`OPEN_HAND_REPLIES`), computed directly from the bot seat's
`env.observation_for_player`. A frame-bearing reply is named by its type, not
by a top-level `frame` key: an accepted Command's frame is nested in
`command_outcome.update.frame`. `set_stops` answers an `observation`, so it
carries the hand; `analysis_state` does not. The `open_hands_state` reply also
carries `setup`, like every reply, so Rematch and Swap play/draw read the
setting as last left; the client's saved Play again matchup drops it, and a
game played on from another starts with it off while each prefix event keeps
its source's `open_hands` mark. The client has no separate flag: the switch and the top-bar chip
are on while `gameStore.openHand` is not null, and the opponent's plate then
offers Show hand / Tuck hand over the face-up ribbon (tucked, it shows its
cards' name bars in the depth the top rows always keep clear; turning open hands on again brings it out). Each plate's
toggle acts on its own seat (`RibbonOverrides` in `board/view.ts`); only a live
offer on a hand card holds a ribbon out. The
client draws `open_hand` in place of top-ribbon card backs only at now
(`activeCursor === null`) when `open_hand.revision` matches the current frame
revision; beat playback and history lookback draw that historical board's own
opponent hand and backs. `ExperienceFrame`, `frame_hash`, `RecordedDecision`,
step boards, `/api/traces/{id}/positions/{key}` and the bot's own engine
observation never carry `open_hand`. Each deliberate human decision committed
while on records `TraceEvent.open_hands: true` (omitted when false), and
`GameNumbers.open_hands` counts those decisions for Review.

### Numbers

`game_numbers` walks a played game (finished or unfinished) once with
`Behaviour` and `Totals` (`managym.statistics`), checking each step's actor and
action description as an analysis does, and saves the result in
`attempts.numbers_json`. `AttemptStore.save` clears `numbers_json` whenever new
events are appended on resume so the next read recounts fresh numbers. A failed
count never affects the saved game. `GET /api/traces/{id}/numbers` returns it,
counting a game saved before numbers were on its first read; a game that does
not re-execute here or a Watch game reads `null`. `GET /api/traces` rows carry
`numbers` from the column and never re-execute.


## Elemental roster

The shared deck browser assigns either seat from all ten exact Elemental setups
in the additive `elemental-world-v2` pack, including mirrors. Browse the main
lists and Lesson pools, click card artwork for a printed preview, then
use the assignment buttons to choose each seat. During play, **Choose decks**
prepares the next matchup; only **Start game** replaces the current attempt.
The [local MTG-183 launcher](../../docs/academy.md#playing-a-trained-challenger)
pins the latest published checkpoint for CPU play.
The decks' 40-card main lists, Lesson pools, local treatments and retained card-identity
provenance are in the schema-2 roster manifest at
`managym/academy/packs/elemental-world/v2/manifest.json`. Native compiled setups
validate every row. A roster manifest chooses a default pair from those rows;
it does not define a second setup authority. Earlier schema-1 pair packs remain
separate. Mixing an Elemental name with a setup outside its roster is rejected.

A recorded Elemental game carries explicit compiled pack and asset identity
when rebuilding roots. The ordinary checkpoint catalog exposes its ten exact
setups, and loaded policies retain that roster for cross-pair and mirror
admission. Temporary Avatar grants reach both player projections, the shared
protocol and the card's visible/accessibility label. These changes add no
human-only choice or extra information. See the
[Elemental world contract](https://github.com/loopflowstudio/manabot/blob/cac6fa27d/docs/rules/elemental/world.md) for evidence limits.

Optional resolving costs share typed payment progress and effect continuations.
See [optional payments](../../docs/engine.md#resolution-contracts) for authoring,
commitment and frozen-content boundaries.

## Isolated browser validation

Use unused backend and frontend ports for this checkout. Playwright can reuse an
existing server; another worktree's server is not evidence for this source.

```bash
ACADEMY_API_PORT=8123 ACADEMY_FRONTEND_PORT=5293 \
  npm --prefix academy/ui run test:e2e -- input-recovery.spec.ts
```

For a built SPA, set an absolute `ACADEMY_FRONTEND_BUILD` for build and ASGI,
a separate `ACADEMY_TRACES_DIR`, and
`ACADEMY_PLAY_RECORD_ORIGIN=automated_validation`. Keep existing human-play
stores and sibling servers untouched.
For release-config proofs, set an absolute `ACADEMY_RELEASE_PROOF_DIR` per
subprocess; both browser artifacts and its trace store live below that directory.
Finish frontend generation and builds before starting the proof servers.

Changes to persistence, routes, `/ws/play` message types or recording positions
require presentation, recording, protocol and drift-gate checks
(`tests/academy/test_academy_drift_gates.py`) as well as attempt-store checks.
SQLite is the trace authority; historical JSON is read-only. Test recorder
failure through the WebSocket boundary.

### Ordering simultaneous triggered abilities

When several of your abilities are waiting, choose one ability to put on the
stack next. The shared native label describes that specific ability; inspect its
source for the full card text. Choosing commits its place in the order. If it
needs targets, finish those choices before continuing. Later placements sit above
earlier ones and resolve first if the stack proceeds without responses. The last
remaining position is forced. Reload restores the actual pending order or target
decision, or the current stack if placement has finished. A lost response does not
undo a submitted choice.

For editable file input and development construction rules, see
[decklist import](../../docs/engine.md#decks).
