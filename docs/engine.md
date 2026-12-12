# The rules engine

managym is the rules of Magic as a training environment. It runs many games at
once, decides what is legal at every point, shows each seat only what that seat
may see, and can copy, replay or re-deal a game exactly. It never chooses among
a learner's legal actions. Forced single actions are played automatically, and
every other choice comes from outside, whether from a policy, a search player,
a script or a person; a native opponent (`random`, `heuristic`) is an
explicit opt-in.

This guide is for anyone who needs to trust what the engine guarantees.
Building and testing it is in [managym/README.md](../managym/README.md); the
cross-package contract is in the
[README](../README.md#contracts-the-code-enforces).

- [One decision](#one-decision)
- [Forks, replay and determinization](#forks-replay-and-determinization)
- [Batched games](#batched-games)
- [Per-seat players](#per-seat-players)
- [Built-in heuristic](#built-in-heuristic)
- [Hand snapshots](#hand-snapshots)
- [Encoded observations](#encoded-observations)
- [Cards as programs](#cards-as-programs)
- [Worlds](#worlds)
- [Decks](#decks)
- [What we know](#what-we-know)
- [Where the code lives](#where-the-code-lives)

## One decision

A game is a sequence of decisions. Between them the engine does everything the
rules say happens on its own: turn steps, priority passing, resolving the
stack, state-based actions and triggers.

![The engine advances the game until a seat must choose, publishes the legal actions, builds that seat's observation, receives a chosen action from outside, executes it and returns to advancing. From any state it can fork an exact clone, replay, or determinize hidden cards.](images/engine-decision.svg)

### Forced decisions

With `skip_trivial` enabled, the engine plays singleton actions and keeps
going. A forced choice costs no model forward pass and produces no training
row. [`Game::tick`](../managym/src/flow/tick.rs) also executes automatic mana
payments before publishing the next decision.

- `skip_trivial` is on everywhere by default: training, evaluation, Academy and
  benchmarks. Turning it off is for explicit debugging and the constructed-position
  diagnostic fixtures only.
- Under both `skip_trivial` settings, an empty non-terminal action space or a
  failed forced/automatic action returns `Err(AgentError)` (raising
  `managym.AgentError` from `Env.step`). In isolated vector stepping
  (`step_isolated_into_buffers`), only the failing slot is poisoned while
  sibling slots finish and return normally.
- Before the single-action check, actions that differ only in which of several
  game-indistinguishable objects they name fold into one offer, so a choice
  among identical copies — such as discarding one card from two identical
  unpinned cards in hand — collapses to one action and is skipped as forced
  ([indistinguishable objects](../managym/README.md#indistinguishable-objects)).
- Every decision count in these docs excludes forced choices. Decisions per
  game and learner decisions both mean real choices.
- The readable conformance path surfaces every singleton action so the
  optimized path can be checked against it
  ([`conformance.rs`](../managym/src/conformance.rs)).

### Who chooses

The published decision names its chooser once, from the legal actions
themselves. Nothing downstream remaps it.

From `publish_action_space` in [`managym/src/flow/tick.rs`](../managym/src/flow/tick.rs):

```rust
self.decision_epoch = self
    .decision_epoch
    .checked_add(1)
    .expect("decision epoch exhausted");
action_space.player = action_space
    .actions
    .first()
    .map(|action| action.player())
    .map(|player| self.decision_controller(player));
```

- `Action::player()` (and `Decision::player()`) say whose rules decision it is; `decision_controller`
  resolves who controls that player's choices, which matters for effects that
  grant control.
- The epoch advances on every publication, so a Command decoded from an
  earlier set of offers fails closed instead of acting on a stale decision.
- Env dispatch, observations and Academy all read this chooser directly.

### Observations

The acting seat gets an observation of what it may see: its hand, both
boards, the stack, the pending decision, public history and the legal actions.
The opponent's hand and both library orders are absent, not masked later.

- The engine filters hidden information. No encoder, search player or browser
  re-derives what a viewer may know.
- Legal actions appear only in the chooser's observation.
- `GameSetup.decklists` defaults to open. Closing the lists hides the
  opponent's main deck and sideboard lists from observations. Hidden-card
  samplers refuse the live closed game. To search under a proposed opponent
  deck, branch with [`Env.hypothesize_decklist`](#closed-decklist-hypotheses).
  Both modes deal the same card names in the same order for a given seed.
- States with identical viewer-visible information, including card identities,
  produce byte-identical observations. Changing unseen names can change a
  revealed card's `PublicId` and slot for a particular seed. Across seeds,
  their distribution is independent of the unseen names in a closed list.
- Native `DecisionView` (`Game::try_decision_view`) is the viewer-safe
  structured authority built directly from `Game`: the visible board, typed
  current decision holder (`DecisionHolder`), public pending programs
  (stack-entry answers, delayed triggers, and scheduled turns/phases), and
  legal `ActionOption` offers, without allocating v11 continuation frames or
  history buffers. The built-in heuristic and Academy's decision context and
  surface projection read it; `Observation` wraps that same board and offers
  with v11 continuation and history buffers for `0.3.x` policy inputs, LLM
  decision text and published APIs. An out-of-bounds viewer fails
  closed with an error, a non-acting viewer sees public board state with
  `DecisionHolder::Waiting`, empty offers, and no private continuation details,
  and a terminal game sees `DecisionHolder::GameOver` with empty offers.
- A mechanic that reaches the engine's viewer projection reaches policy inputs,
  LLM text, and Academy in the same change
  ([observations and the policy network](observation-and-model.md)).

Consumers read the encoded arrays by name; see
[encoded observations](#encoded-observations).

#### Recent events and hidden-zone moves

A `CARD_MOVED` row always identifies the source zone, destination zone and
controller. On a move between hidden locations, only the controller and a
player controlling that seat see the physical card slot. Other viewers receive
`(EventEntityKindEnum.NONE, -1, -1)` for `(source_kind, source_id,
source_incarnation)`. This covers draws, London mulligan redraws and bottoming,
and moves from face-down exile or outside the game to hand or library.

A move from a face-up public source or to a face-up public destination normally
keeps the slot. Every viewer sees an empty card reference when a card enters
face down, leaves the battlefield face down for hand or library, or enters hand
from outside the game.

When a face-down permanent moves to hand, library, or face-down exile after
replacement effects, a single `CARD_REVEALED` row precedes `CARD_MOVED` (CR
708.9). It identifies the owner and gives `(DEFINITION, definition_id, -1)` as
its source. For a public destination, `CARD_MOVED` shows the card face up.

For example, when both seats mulligan, seat 1 sees seat 0 bottom one card.

```python
import managym

deck = {"Forest": 20, "Island": 20}
game = managym.Env(seed=42)
game.reset([managym.PlayerConfig(name, deck) for name in ("Alice", "Bob")])
game.step(1)  # Alice mulligans.
game.step(1)  # Bob mulligans. Both redraw.
obs, *_ = game.step(0)  # Alice bottoms a card. Bob chooses next.
(move,) = (e for e in obs.recent_events if e.event_type == managym.EventTypeEnum.CARD_MOVED)
assert (move.from_zone, move.to_zone) == (managym.ZoneEnum.HAND, managym.ZoneEnum.LIBRARY)
print(obs.agent.player_index, move.controller_id, move.source_id)
# 1 0 -1
```

Stepped observations and Academy policy sessions receive the last step's events
projected for their seat. A current-state read with `Env.observation_for_player`
has an empty `recent_events` list.

#### Turn steps and Observation JSON

Rust `StepKind` and the integer values of Python's `managym.StepEnum` follow
rules order. First-strike damage (`COMBAT_FIRST_STRIKE_DAMAGE`, `7`) precedes
regular damage (`COMBAT_DAMAGE`, `8`). Cleanup (`ENDING_CLEANUP`, `12`)
is the last step. `Observation.toJSON()` writes `turn.phase` and `turn.step`
as their public enum names.

```python
import json
import managym

game = managym.Env(seed=42)
obs, _ = game.reset([
    managym.PlayerConfig("Alice", {"Mountain": 20, "Gray Ogre": 20}),
    managym.PlayerConfig("Bob", {"Forest": 20, "Llanowar Elves": 20}),
])
for _ in range(2):  # keep both opening hands
    obs, _, _, _, _ = game.step(0)

wire = json.loads(obs.toJSON())
print(wire["turn"]["phase"], wire["turn"]["step"])
# PRECOMBAT_MAIN PRECOMBAT_MAIN_STEP
print(
    int(managym.StepEnum.COMBAT_FIRST_STRIKE_DAMAGE),
    int(managym.StepEnum.COMBAT_DAMAGE),
)
# 7 8

# 0.2.x captures with integer phase/step codes (including 12 for first strike) still load.
wire["turn"]["phase"], wire["turn"]["step"] = 1, 3
restored = managym.Observation.from_json(json.dumps(wire))
assert restored.toJSON() == obs.toJSON()
```

`Observation.from_json` reads standalone observations. `validate_observation_json`
checks the same turn fields inside a semantic observation's `viewer_state`.
Both accept public enum names and 0.2.x integer codes. Legacy phase codes
range from `0` to `4`. Legacy step codes range from `0` to `12`, with `12`
meaning `COMBAT_FIRST_STRIKE_DAMAGE`. Unknown names, out-of-range integers,
floats, booleans and nulls raise an error.

Live `viewer_state_hash` values reflect the names in canonical observation
JSON. Policy inputs and decision memory keep the stored step indices `0..=11`.
Both damage steps use index `7`, and cleanup uses `11`.

On the stack, `StackObject.effective_mana_value` includes the announced X and
uses the front face's cost for a transforming back face cast with disturb.
The spell's printed mana cost still describes the face being cast. Observation
JSON records `effective_mana_value` on a stack entry when it differs from the
face cost with X. Earlier observations use the cost and X they recorded.

In the text decision, the card, permanent or spell line gives its mana value.
The bound definition gives the printed cost, including `no mana cost` or `{0}`
where applicable. An occurrence with a nonzero cost gives its own symbols
when its definition cannot supply them. A manifest and its face-up Clone copy
show mana value 0 with no cost clause. Drogskol Armaments shows mana value 2 on
the stack and no mana cost on its definition. Exude Toxin shows `{X}{B}{B}` on
the stack because the bound definition is Scavenger Regent.

A permanent's `power_up_activations` counts every use of a power-up ability
on that permanent. With Wonder Man, Hollywood Hero in play, the first use
counts even while the ability can still be activated again. Observation JSON and Academy
omit the count at zero. Semantic text renders a positive count as `power-up abilities activated N`.

If you discard Spider-Islanders to cast Thrill of Possibility, both cards
are in the graveyard after Thrill resolves. Only the discarded copy qualifies for Mayhem.

| Graveyard card | `put_into_graveyard_this_turn` | `discarded_this_turn` |
| --- | --- | --- |
| Spider-Islanders discarded to pay for Thrill | true | true |
| Thrill of Possibility after resolution | true | false |
| Spider-Islanders already there from a prior turn | false | false |

Observation JSON includes `"discarded_this_turn": true` for the discarded copy.
An absent key reads as false, including in older captures. The flag expires at
turn change and belongs to that graveyard appearance (CR 400.7). A discard
redirected to exile never sets it. Semantic text appends `; discarded this turn`
to the arrival clause. Scene emits `DiscardedThisTurn` when a roster card reads
it. Frozen v11 policy inputs omit the flag. Academy's `LegacyCardView` omits
all three graveyard arrival flags. [Scene history gating](#runtime-facts-history-gating-and-coverage)

With Sylvan Library on the battlefield, Alice keeps her opening hand, draws for
the turn, and resolves Sylvan Library to draw two more cards. Only cards drawn
this turn qualify for Sylvan Library's choice, and only a viewer who shares
Alice's information sees which hand cards they are:

| Hand card | Viewer | `drawn_this_turn` | Observation JSON |
| --- | --- | --- | --- |
| Card drawn for the turn or by Sylvan Library | Alice (or turn controller) | `true` | `"drawn_this_turn": true` |
| Opening-hand card, prior-turn draw, or bounced card | Alice | `false` | key omitted |
| Card drawn this turn while Alice's hand is revealed (e.g. Duress) | Bob | `false` | key omitted |
| Card drawn this turn in an open-decklist match with no draw-history reader | Alice | `false` | key omitted |

Unlike `discarded_this_turn`, which records every graveyard arrival
unconditionally, `Card.drawn_this_turn` reports *recorded* draws still in hand
(CR 121.1): always recorded under closed decklists, and under open decklists
only when a card in the match roster reads draw history (such as Sylvan
Library). An absent key in Observation JSON reads as `false`, including in
older captures. The flag expires at turn change and belongs to that hand
appearance (CR 400.7), so leaving hand and returning clears it, and opening
hands or non-draw hand entries never set it. Semantic text appends
`; drawn this turn`. Scene emits `DrawnThisTurn` for the owner when draw
history is recorded
([Scene history gating](#runtime-facts-history-gating-and-coverage)). Frozen
v11 policy inputs omit the flag. Unlike the three graveyard arrival flags,
Experience protocol v1 (`LegacyCardView`) and Academy carry `drawn_this_turn`,
showing `Drawn this turn` in card inspection and accessible card names without
adding a chip to hand cards.

Non-layered permanent status, designations, Class level, and per-permanent
modal history live directly on `Permanent` rather than as `ContinuousEffect`
records. For example, when J. Jonah Jameson suspects your Gray Ogre:

```python
ogre = next(p for p in obs.agent_permanents if p.characteristics.name == "Gray Ogre")
assert ogre.designations == ["suspected"]
assert ogre.phased_out is False
assert ogre.class_level == 0
assert ogre.chosen_modes == []
# Menace and "can't block" are separate Layer 6 continuous effects on ogre.effects,
# so losing all abilities removes both while keeping "suspected" in ogre.designations.
```

| Field on `Permanent` | Meaning | Default (omitted in JSON) | Clears when |
| --- | --- | --- | --- |
| `phased_out` | Phased-out status (CR 110.5, 702.26); card definitions phase permanents out with `Effect::PhaseOut { what }` | `false` | Phases in or leaves the battlefield |
| `designations` | Open list of permanent designations: `"harnessed"` (CR 701.64a), `"suspected"` (CR 701.60a), `"prepared"` (CR 723.3); duration-bounded `"saddled"` stays a continuous effect until end of turn (CR 702.171b) | `[]` | Leaves the battlefield (or unprepared on cast/effect) |
| `class_level` | Class enchantment level (`>= 2`; `0` means level 1 or not a Class, CR 717.2b, 717.2d) | `0` | Leaves the battlefield |
| `chosen_modes` | Zero-based mode indices already chosen for `unchosen` / `unchosen_this_turn` triggers (CR 700.2) | `[]` | Leaves the battlefield (next turn for `unchosen_this_turn`, CR 514.3a) |

None of these values are copiable (a Clone copying a suspected or prepared
permanent starts at defaults), and all reset on zone change (CR 400.7).
Observation JSON (`Observation.toJSON()`) and Experience/Academy omit each key
at its default so unaffected states keep byte-identical JSON and hashes; absent
keys in older captures read as defaults while historical continuous-effect
records remain readable in text and Academy fallbacks. Semantic text renders
these fields from the permanent, Scene encodes them as sparse programs on the
permanent node (`phased_out`, `harnessed`, `suspected`, `prepared`,
`class_level`, `chosen_mode`), and frozen v11 policy inputs omit them.

#### Empty combat steps

When no creature was declared as an attacker or put onto the battlefield
attacking, both players still get priority in `COMBAT_DECLARE_ATTACKERS`
(CR 508.2). Passing on an empty stack takes them directly to `COMBAT_END`.
The blockers and damage steps have no triggers or priority windows (CR 508.8).
Holding a castable Opt makes the remaining windows visible.

```python
import managym

game = managym.Env(seed=42)
obs, _ = game.reset([
    managym.PlayerConfig("Alice", {"Island": 20, "Opt": 20}),
    managym.PlayerConfig("Bob", {"Mountain": 40}),
])
for _ in range(2):  # keep both opening hands
    obs, _, _, _, _ = game.step(0)

def choose(obs, action_type):
    index = next(
        i for i, action in enumerate(obs.action_space.actions)
        if action.action_type == action_type
    )
    return game.step(index)[0]

obs = choose(obs, managym.ActionEnum.PRIORITY_PLAY_LAND)
step = managym.StepEnum
for expected in (
    step.PRECOMBAT_MAIN_STEP, step.COMBAT_BEGIN,
    step.COMBAT_DECLARE_ATTACKERS, step.COMBAT_END,
):
    assert obs.turn.step == expected
    obs = choose(obs, managym.ActionEnum.PRIORITY_PASS_PRIORITY)
assert obs.turn.step == step.POSTCOMBAT_MAIN_STEP
```

If a creature attacked or entered attacking (CR 508.4), blockers and damage
still run even if every attacker leaves combat before blockers. Each additional
combat evaluates the rule independently. End-of-combat triggers and expirations
run in either case.

### Executing an action

Whatever chose the action, the engine checks it again before anything changes.

From `Game::step` in [`managym/src/flow/tick.rs`](../managym/src/flow/tick.rs):

```rust
let selected_action = action_space.actions[action].clone();
if let Err(error) = self.execute_action(&selected_action) {
    self.current_action_space = Some(action_space);
    return Err(error);
}

Ok(self.finish_action_step())
```

- An action is an index into the published decision. Out of range is an error,
  and a failed execution restores the decision rather than leaving the game
  half-stepped.
- `finish_action_step` runs state-based actions and advances to the next real
  decision. Structured Commands, which carry targets and payments in one step,
  share this same boundary.
- The transition is `(revision N, decision N) + Command(expected=N) →
  committed events + revision N+1`. A Command against another revision fails
  closed ([contracts](../README.md#contracts-the-code-enforces)).

## Forks, replay and determinization

Search, replay verification and hidden-information sampling all need the engine
to produce the same game again, or a copy of it, exactly.

**Fork.** A search player clones the whole game and steps the clone. From
`Env::fork` in [`managym/src/agent/env.rs`](../managym/src/agent/env.rs)
(`selected_fork`, which the Python `fork_exact` binding calls, has the same
body):

```rust
/// Independent copy of this env's game for search rollouts.
///
/// Profiling and behavior tracking are disabled on the fork; stepping the
/// fork never mutates the original.
pub fn fork(&self) -> Result<Env, AgentError> {
```

Inside the engine, a branch is cheap because a clone shares what a branch
cannot change. Player decks, sideboards and names, effect records, turn logs,
the published decision and object-candidate bindings are reference-counted and
copied only when a branch writes to them. Three named clones choose what else
carries over:

- `Game::clone` is exact: it keeps pending observation events, candidate
  bindings, viewer history and the published decision.
- `Game::fork_observed` starts a branch whose observations begin at the fork.
  It drops events and candidate bindings from before it. Previews and
  presentation cuts use it.
- `Game::fork_unobserved` also stops recording viewer history. Rollouts, flat
  Monte Carlo and the payment, mana-pricing and attack-completion probes use
  it, so a hypothetical step writes no events, policy history or viewer state.

`cargo run --release --features benchmark --example bench_footprint -- exact`
in `managym/` reports allocation requests and bytes per field for one clone.

Full clone is the only branching strategy. Undo journals and copy-on-write
pages were tried, failed their preregistered thresholds and were kept out of
production; their drivers have since been deleted
([decision record](https://github.com/loopflowstudio/manabot/blob/055dddab1/docs/benchmarks/search-branching-decision-v1.md)). A
search-state witness of rules facts alone checks that a fork left its source
untouched ([`search_state.rs`](../managym/src/search_state.rs)).

**Replay.** Every evaluation game is replayed from its `GameRecord`, and only
games that regenerate the same states score. From `verify_record` in
[`manabot/sim/replay.py`](../manabot/sim/replay.py):

```python
def verify_record(
    record: GameRecord, *, failed: bool, reduction: Reduction | None = None
) -> tuple[ReplayReceipt, CapturedCards]:
    """Re-execute an in-memory record once, capturing cards and feeding `reduction`.

    `failed` says the runner voided the game; its prefix must still replay,
    but it need not end. Statistics admit only passing, complete, unfailed games.
    """
```

Replay pins the deal seed, both players' setups and every chosen action, and
every recorded state digest and the game's ending must match. RNG streams derive from recorded seeds, so thread scheduling can't
select an outcome.

`GameState::deterministic_hash()` hashes the mutable match state as canonical
JSON with BLAKE3. `Env.state_digest()` also includes legal actions, the pending
choice and trivial-skipping settings. `GameSnapshot.state_digest` and
`VectorEnv.state_digests()` return that same digest for each position. Both
hashes use `MATCH_STATE_HASH_VERSION`, stable card keys and the definitions
referenced by the state, including runtime tokens.

Version 26
records each life gain's ordinal when it happens.
Printed ability counts serialize in
`ability_triggers_this_turn` and `ability_resolutions_this_turn`. Acquired
abilities use the optional `acquired_ability_triggers` and
`acquired_ability_resolutions` fields. Both identify the exact source and
ability slot through resolution, even after the source leaves.
The digest also records the winning seat for a card-instructed victory, private
opening progress and simultaneous loss causes. Version 30 adds a
`PermanentUntapped` event to the hashed event ledger for each permanent that
becomes untapped. Version 31 hashes the draw-by-mandatory-loop watch (CR
104.4b) on `PriorityState`. It counts each forced resolution after state-based
actions finish and waiting triggers reach the stack. A win or loss at that
point takes precedence over a loop draw. An empty stabilized stack, a new step, a
successful non-pass priority action, or a decision with several choices ends
the watch and cancels any pending count. After 64 resolutions it fingerprints
the state with life and poison totals, event logs, priority and identity allocation masked
(`GameState::loop_fingerprint`). A repeated fingerprint with no new low of
life or high of poison for a player who can lose ends the game as
`GameOutcome::Draw { mandatory_loop: true }`, and Env reports
`draw_reason: "mandatory_loop"`. A chain that spends counters, cards or
permanents never repeats a fingerprint, so it is never drawn; 10,000
resolutions draw a loop that grows something without bound.
Version 32 includes the last copiable face and casting choices of a departed
spell when a trigger still refers to it. A suspended repeated instruction
records the remaining count in its resolution frame. Version 34 adds
`CombatState.declined_attackers` and `declined_blockers` (for combat symmetry
breaking across indistinguishable creatures) and `TurnState.graveyard_arrivals`.
Version 35 stores pending announced mana activations, and version 36 stores
announced non-mana activated ability definitions and their acquired grant keys
across X selection, targeting and payment.
Version 37 includes the preceding turn's cast records and committed
transformation events. Version 58 moves once-each-turn activated ability uses
onto the shared per-turn `AbilityKey` ledger alongside triggered abilities,
keys per-object spent activations by `(AbilitySet, AbilitySlot)`, drops
`PermanentLki.from_zone`, and folds legacy delayed, source-damage, and
zero-counter trigger shapes into `DelayedEvent::Whenever`,
`DealsDamage { per: Batch }`, and `State(Compare)`.
Destructuring the state without `..` makes every new field an explicit decision
in the hash contract. The digest excludes pointers, capacities, timings and
observation projections. It reads eight draws from a clone of the RNG.
`cargo test --test match_state_hash_tests` in `managym/` proves clone and
allocation independence, mutation sensitivity, catalog-shift invariance and RNG
non-mutation. Consumers compare version and digest together; adding unrelated
cards leaves unaffected digests unchanged, while editing a referenced card or
token, rules behavior, or the hash format moves the digest. In-process search
witnesses and `GameState::loop_fingerprint` keep numeric definition IDs so hot
loops never re-key definitions.

**Determinize.** A search over hidden information redraws what the acting seat
cannot see and keeps everything it can. `Game::determinize` in
[`managym/src/flow/search.rs`](../managym/src/flow/search.rs) requires an open
opponent decklist or a branch created with
[`Env.hypothesize_decklist`](#closed-decklist-hypotheses) for that viewer.

Public hand minima and exact viewer-known library positions reserve distinct
definition witnesses. A library card whose identity is committed to the viewer
by a pending effect keeps its printing and stays in the library. When a
pending move holds an unseen card, it draws a subject from the move's source
zone. A sequential top-of-library move (such as a draw or mill) keeps its
top-prefix rank in the deal.
A pending face-up battlefield entry is visible, including when the card is
leaving face-down exile. A pending face-down entry follows the visibility of
its source zone until it enters. Foretold slots that need a new printing draw
uniformly from cards with foretell. The remaining cards are dealt uniformly to
the other hidden slots, hand and library. Manifested permanents keep their
public identities, and each exile slot keeps its play grants.

When the viewer is inspecting only the opponent's library, the
inspected library stays pinned while the opponent's unseen hand, hidden
face-down exile and hidden manifests still resample. A search that also
inspects the hand keeps it fixed. When the opponent is choosing, their offers are
rebuilt from the new deal and the decision revision always advances, so the
revision never says whether the redraw matched their real hand; commands
issued before the redraw are stale. Hidden selection commitments come only from
what the viewer can see and the rules' obligations, never from unseen cards.
A private look can offer Decline if the sampled cards contain no eligible
choice. When the opponent's choices are private to the viewer, determinization
raises `managym.AgentError` while the opponent is part-way through casting,
activating or foretelling (including paying a discard cost), after the
opponent selects a card during a search for distinct names. Determinization
also rejects an unseen opponent move once replacement evaluation reaches it
if it leaves face-down exile, leaves a privately inspected library prefix (such
as surveil or Manifest Dread), or moves the card face up. If 64 seeded attempts
cannot satisfy retained hidden selection commitments, determinization leaves the
state unchanged.
Python determinization, flat Monte Carlo scoring and rollout-pool creation
raise `managym.SamplingExhausted` (a subclass of `managym.AgentError`) in
that case.
The same position checks apply when constructing or materializing possible worlds.
[Possible worlds](../managym/src/possible_worlds.rs) counts compatible deals as
weights and uses the same sampling measure when materializing a particular hand.

**Snapshot and continuation.** Save a live decision boundary with
`Env::snapshot`. The immutable `GameSnapshot` is `Send + Sync`, so several
workers can restore independent games after the source is dropped.

```rust
use managym::agent::{BranchMode, GameSnapshot, RestoreOptions};

let snapshot = env.snapshot()?;
let branch = snapshot.restore(RestoreOptions {
    mode: BranchMode::ShuffleLibraries { seed: 101 },
    forced_first_action: Some(0),
    ..Default::default()
})?;
let replay = branch.snapshot()?.to_replay_json()?;
let reopened = GameSnapshot::from_replay_json(&replay)?;
```

An exact restore continues the RNG, both decision logs, chooser policies and
issued object bindings. Each restored game has fresh projection caches and
a new capture generation. Choose a branch mode, optionally change decision
memory capture, then optionally commit a first action. Restore checks that
the action still identifies the same choice after sampling.

The private snapshot replay reproduces the original setup, external actions and
ordered interventions. It accepts a replay from another catalog when the restored
`state_digest` matches. Pending mana payments store the announced mana activation
(v35), and pending non-mana activations retain their finalized ability definition
across X selection, targeting and payment (v36). The v37 match-state digest
includes the entry turn in last known battlefield characteristics. Restore earlier
snapshot replays with the engine revision that wrote them.
The [Python snapshot guide](engine-python.md#save-and-restore-game-positions)
covers the mode contracts, replay limits and Academy Watch import.

### Remembered library positions

Native knowledge retains public hand minima and exact card definitions at
library positions counted from the top. Each player has an opponent-visible
and an owner-visible position map. Inspection and chosen ordering record only
what that viewer sees.

Sequential departures from the top of a library — draws, mills (both counted
mills and mill-until effects such as Consuming Aberration), sequential
top-of-library exiles (such as Etali, Primal Storm, exile-until effects, and
the exile step of cascade), and top-of-library casts or plays — shift
remaining remembered positions up by the number of cards removed instead of
clearing library order. For example, if you scry 2 and keep an Island at
position `0` and an Opt at position `1`, then mill one card, Island leaves the
top and Opt shifts from position `1` to position `0` in your `known_library`
while staying hidden from your opponent; a card publicly placed at position
`2` shifts to position `1` for both seats. A known top card drawn into hand
also becomes a hand minimum. Replacement effects that redirect a milled card
to exile still shift known positions, while a replacement that shuffles the
library clears positional order as usual.

Privately inspected top-prefix departures — surveil and Manifest Dread — also
shift remembered positions below the inspected prefix instead of clearing
library order. Before those moves commit, public `known_library` entries inside
the inspected prefix clear (while `known_decklist` retains any previously
revealed printings) so an opponent cannot infer the private choice if a
replacement pauses resolution. For example, if position `0` is publicly known,
position `2` holds a publicly known Mountain, and position `3` holds a privately
known Opt, resolving Manifest Dread clears the public entry at position `0`
(keeping it in `known_decklist`), manifests one of the top two face down, and
puts the other into the graveyard: Mountain shifts to position `0` for both
seats and Opt shifts to position `1` for its owner, regardless of which of the
top two was manifested. With one card left in the library, Manifest Dread moves
that top card face down with no private choice, clearing position `0`.
Replacements that redirect either move still shift remaining positions, while a
shuffle clears positional order as usual.

A card whose printing is public as it enters
a hidden zone likewise keeps that knowledge at its destination: bouncing a
face-up creature or a manifested permanent (CR 708.9) to hand increments its
owner's `known_hand` minimum by one, and putting it into a library records its
placed position in `known_library`. A shuffle or an unspecified private reorder
forgets the affected order while `known_decklist` retains any revealed printing.
Public and private maps independently retain ten
positions: eight nearest the top and two nearest the bottom among known facts.
The owner reads their union, so private retention cannot erase a public fact.

Curator of Destinies lets its controller look at the top five cards and
assign each one to a pile. Either pile can be empty. When the split is
complete, the opponent sees the face-up cards and the size of the face-down
pile. The opponent chooses which pile goes into the controller’s hand. Face-up
cards remain known there and face-down cards stay hidden. The other pile goes into the graveyard, where both players can
see it.

Facts never claim several possible locations. After a secret hand departure,
each independent hand minimum decreases by one (to a minimum of zero). Seeing
A, B and C, then returning two cards privately, therefore preserves no
individual hand fact. Joint deductions belong to the model. This information
loss is deliberate; an observation must never assert something false.

Observations, determinization and exact-world materialization read the same
native facts. Samplers reserve distinct definition witnesses for known library
positions before dealing the remaining hand and library. An unshared sampled
opponent's private position map resets to their public map. Clones preserve
both maps. Closed opposing decklists still refuse hidden-world sampling on the
live game; branch first with [`hypothesize_decklist`](#closed-decklist-hypotheses)
to sample under a proposed opponent deck.

`BranchMode::ShuffleLibraries` works on both open and closed decks without
altering either hand, face-down exile, or future rules RNG. Because the
positional knowledge maps are bounded at ten entries, the engine separately
pins every library object that was inspected, revealed as a visible top, or
placed/repositioned in the library until a genuine rules shuffle clears that
seat's pins (and pins an entire library while a suspended search inspects it).
Only the remaining exchangeable slots permute in place.

### Closed-decklist hypotheses

Use `Env.known_decklist(viewer)` to read what a seat has learned about the
opponent. Supply a full main deck and sideboard to `Env.hypothesize_decklist`
to deal the opponent's hidden cards on a new branch. For example, at the
opening decision, before any opponent cards have been seen:

```python
import managym

players = [
    managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
    for key in ("ur_lessons", "gw_allies")
]
game = managym.Env(seed=42)
game.reset(managym.GameSetup(players, decklists="closed"))

viewer = game.current_agent_index()
known = game.known_decklist(viewer)
deck = managym.Deck({"Plains": known.main_size}, {"Forest": known.sideboard_size})
branch = game.hypothesize_decklist(known, deck, seed=7)
scores, simulations, cap_hits = branch.flat_mc_scores(worlds=8, rollouts=4, seed=1)
fixed_scores, fixed_sims, fixed_caps = branch.flat_mc_scores_fixed_world(
    rollouts=4, seed=1
)
assert branch.observation_for_player(viewer).opponent.main_counts is None
```

The immutable `managym.KnownDecklist` record is bound to the viewer's current
observation. Its `to_dict()` and `from_dict()` methods preserve that identity.

| Field | Meaning |
|---|---|
| `viewer: int` | Native seat (`0` or `1`) whose knowledge this record summarizes |
| `opponent: int` | Opposing native seat (`1 - viewer`) |
| `main_size: int`, `sideboard_size: int` | Opponent's starting main-deck and sideboard roster sizes (public) |
| `known_main: dict[str, int]` | Minimum main-deck copy counts proven to `viewer` so far, keyed by card name |
| `known_sideboard: dict[str, int]` | Opponent sideboard copies taken from outside the game (such as with Learn), keyed by card name |
| `complete: bool` | `True` on an open-decklist game (use the disclosed list on the observation); `False` on a closed game |

`known_main` remembers the largest number of main-deck copies of each name
the viewer could account for at one time. Evidence includes public cards,
reveals, known hand counts and library positions, inspected cards, and live
captures whose printing the viewer knows. A melded pair contributes both
physical cards. Tokens, emblems, spell copies and unknown face-down printings
contribute none. The counts survive shuffles, the end of player control, and
the expiry of permission to look at a face-down card. Seeing one copy again
after a shuffle still proves only one copy.

On a closed game, the branch admits determinization, hand constraints,
possible worlds and their materializers, flat Monte Carlo scoring, rollout
pools, and in-memory determinized snapshot restores for the viewer who
supplied the deck. `flat_mc_scores` re-deals hidden cards for each world before
running playouts; `flat_mc_scores_fixed_world(rollouts, seed, max_steps=2000)`
clones and scores the branch's current deal, including a hand installed with
`materialize_sampled_hand`. Both methods check the acting seat's sampling
authority. A closed game grants that authority only to the viewer who
supplied the branch's deck. Calling `hypothesize_decklist` on an
already-hypothesized branch is refused for either seat. The opponent's
decklist remains closed and its policy input rows stay zero. On an open game
the proposed deck must match the disclosed list exactly.

Use `Env.decision_observation()` to read the chooser's policy observation with
the recent events returned by scalar `reset` or `step`. Use
`Env.decision_memory_enabled()` to check whether the game captures decision
memory, including at the opening decision when its log is empty, and
`Env.decision_memory_include_own()` to check whether that memory also records
the viewing player's own choices.

Either seat can be choosing when you branch, and finished games also admit a
hypothesis. The same [private-choice restrictions](#forks-replay-and-determinization)
apply as for determinization. For the same viewer evidence, deck and seed,
the engine produces the same branch or rejection regardless of the actual
hidden printings. The viewer's state hash stays the same. A viewer choosing
at the root keeps the same decision frame. A terminal root keeps its
observation identity. When the opponent is choosing, the branch advances
the revision and invalidates outstanding Commands.

The branch clears the opponent's decision log and heuristic memory and drops
the original setup. In-memory snapshots preserve the branch's disclosure and
mana settings. Replay export requires the original setup.

| Python exception | Meaning |
|---|---|
| `managym.AgentError` | The environment needs a reset, the viewer is invalid, the knowledge record is stale, the position disallows sampling, or the proposed deck fails admission. Check card names and kinds, roster sizes, proven counts and any disclosed list. |
| `managym.InfeasibleHypothesis` | The deck passes admission but cannot fill the required slots. For example, a foretold card needs a remaining printing with foretell. |
| `managym.SamplingExhausted` | Sixty-four seeded deals missed the retained selection commitments. Retry with a different seed. |

Both specific exceptions subclass `managym.AgentError`. Callers supply their
own deck hypotheses; in manabot, [`DeckBelief` and `closed_flat_mc_scores`](../manabot/README.md#closed-decklist-beliefs-and-search)
build format-legal deck proposals from viewer evidence and pool flat Monte Carlo
scores across hypothesized branches. The ledger is available through
`known_decklist` and stays outside policy observations.

`Env.hidden_slot_classes(viewer)` returns any viewer-safe class requirements
over hidden opponent slots that are not already satisfied by unlocated copies
remembered in `known_decklist(viewer)`. Each `HiddenSlotClass` names its
`kind` (such as `"foretold"`), sorted catalog `candidates`, and the additional
`count` required in the opponent's residual main deck. Non-foretold face-down
exile cards are ignored, and a previously seen bearer that is later hidden and
foretold is credited against `known_main`.

## Batched games

Training and evaluation step many games in lockstep: one array of actions in,
one batch of observations out, so a single forward pass serves every active
game. `VectorEnv` ([`managym/src/agent/vector_env.rs`](../managym/src/agent/vector_env.rs))
owns the games and their reset seeds. Training uses `RecordedVectorEnv` to retain
replay evidence. A finished slot reports its terminal outcome once and parks
until the caller loads a new game or resets the vector. The deprecated Torch
wrapper refills slots automatically through 0.2.x.
By default an observation that exceeds its
declared capacity is an error; the `first-legal` action-overflow policy and
isolated capacity recovery are explicit opt-ins.

Collection was 75–83% of active time across the profiled training runs
([training time](../experiments/reports/training-time.md)), so engine and inference
throughput are the cost levers. CI keeps an
[engine performance budget](development.md#engine-performance-budget): a
change more than 10% slower than the reference, or one that moves the
search/decision digest, fails.

### Per-seat players

Both `managym.Env` and `managym.VectorEnv` accept a two-seat
`player_policies` tuple. Each player policy is `"agent"` (external human, model
or tool), `"random"`, `"heuristic"`, or a capped heuristic `"heuristic:<N>"`
(for example `"heuristic:64"`, restricting selection to the first `N` legal
actions). The default `("agent", "agent")`
surfaces both seats' decisions. The native published chooser selects the seat,
including under control effects; built-ins receive only that chooser's live
viewer observation. Player policies are separate from game/deck configuration
and world identity.

On `VectorEnv`, individual slots can also override the vector's default policy
pair through `reset_each_into_buffers(..., player_policies=...)` and
`SlotLoad.fresh(..., player_policies=...)`, allowing swapped seats such as
`("agent", "heuristic:64")` and `("heuristic:64", "agent")` to run side by side
in one batch ([batched slot loading](engine-python.md#batched-slot-loading-and-snapshots)).
Omitting `player_policies` on a fresh load uses the `VectorEnv`'s default pair,
never the slot's previous occupant; restoring a `GameSnapshot` keeps the
snapshot's own policy pair.

For example, step a batch with an external learner in seat 0 and the built-in
heuristic in seat 1:

```python
import managym

games = managym.VectorEnv(num_envs=2, seed=42, player_policies=("agent", "heuristic"))
players = [
    managym.PlayerConfig(name, {"Forest": 20, "Llanowar Elves": 20})
    for name in ("learner", "heuristic")
]
observations = games.reset_all(players)
# Illustrate the action-index interface with the first legal action in each slot.
transitions = games.step([0, 0])
```

The supplied lists are small development decks. Each reset returns an
`(observation, info)` pair; each step returns an
`(observation, reward, terminated, truncated, info)` tuple per slot. Replace the
zero indices with choices from your learner.

With one external seat, reset and positional step advance built-ins until the
external chooser or a terminal state. Both scalar and native vector terminals
stay parked until explicitly reset or reloaded. Terminal rewards belong to the
external seat, including when a built-in finishes the game. Reset never silently
starts a second game if a built-in wins before an external choice.

With two built-in seats, reset only constructs a game. Call scalar `step()`
(with no action) or vector `step([-1, ...])` to execute exactly one published
built-in decision per game; terminal rewards belong to that decision's chooser.
This makes autonomous games bounded and inspectable.

Command and structured submission methods commit exactly their requested
external action, preserving atomic receipts and stale rejection. If the
resulting chooser is a built-in, call scalar `step()` to continue native play.
Supplying an external index for a built-in chooser raises an error. Native
trivial skipping still applies. Each seat owns independent heuristic memory;
reset clears both, even with the same seed, and forks copy both. Scalar
`Env.reset`, `Env.step` and `Env.state_digest` release the Python GIL so
independent games and record replays run concurrently across worker threads.

The Python training wrapper accepts the same tuple. Supplying an unknown policy
name raises `ValueError`.
Encoding capacity failures remain errors under the configured overflow policy;
they do not switch a player policy to random play.
`"passive"` is unsupported and raises `ValueError`, including
through `RecordedVectorEnv` and Torch. Retained failure evidence keeps its original
policy name; replaying a passive-policy receipt requires its original source.

### Built-in heuristic

The built-in `"heuristic"` player policy, scalar `HeuristicPlayer` adapter and
arena `heuristic` anchor share the native selector. Keep one selector per seat
and reset it between games.

```python
import managym

game = managym.Env(seed=42, player_policies=("agent", "heuristic:64"))
decks = [
    managym.authored_deck_setup("tla-baseline-v1", key)
    for key in ("tla_red", "tla_white")
]
selector = managym.Heuristic(max_actions=64)
obs, _ = game.reset(decks)
action = selector.select_action(obs)  # original legal index in 0..min(len(actions), 64)
obs, reward, terminated, truncated, _ = game.step(action)
selector.reset()  # clear step-local declaration plans before the next game
```

`select_action` returns an index into the live observation's legal offers and
rejects an empty action space. A positive `max_actions=N` restricts the
selector to the first N offers, as does `"heuristic:<N>"` for a built-in seat.
Built-in `"heuristic"` seats step directly from native `DecisionView` without
allocating v11 `Observation` or `ContinuationFrame` buffers. `select_action(obs)`
remains available on `0.3.x` for live `Observation` values returned by `Env`
(which carry their live typed decision holder); passing an observation
reconstructed through `Observation.from_json(...)` raises `ValueError`.
Use `--opponent heuristic` to evaluate a compatible checkpoint.
[Local evaluation](evaluation.md#quick-local-evaluation)

**What the chooser sees.** The selector reads the chooser's native
`DecisionView` — offer focus, typed decision holder, pending programs,
battlefield, stack and turn state.
Closed decklists and control effects follow the chooser's native visibility.
Opponent hand counts and open mana inform combat risk. Public card definitions
supply profiles for the front, Adventure, Omen and back-face casts. Face-down
permanents have no profile. When a permanent loses its abilities (CR 613.1f),
the heuristic counts only its surviving mana abilities for cast planning,
payment and valuation. For example, Dark Depths supplies red under Magus of
the Moon, and a permanent enchanted by Imprisoned in the Moon supplies colorless.

**How `native-v4` chooses.**

- Opening hands are kept or mulliganed by land count, early plays and mulligans
  taken. London bottoming gives up the lowest-ranked cards. Continuation state
  and action flags distinguish these and other prompts that share an action space.
- At priority, the selector estimates whether visible mana can pay for up to two
  casts, counting each flexible source once. It develops a board early, delays
  plays that can wait until after combat, and spends spare mana on abilities
  such as cracking a Clue. Removal can clear a blocker before attackers are
  declared. Counters and protective tricks respond to threats on the stack.
- Attack and block plans compare bounded sets of assignments, including
  planeswalker attacks and multi-blocks. Each lane gets a legal defense when
  one is available before the search tries upgrades. Combat evaluation accounts
  for evasion, protection, first and double strike, lifelink, deathtouch,
  indestructible, trample and marked damage. It weighs trades and lethal damage
  against the return swing, including vigilance, stun and untap restrictions.
  Combat tricks use the same projected exchanges.
- A declaration takes the planned creature's ID first, then an equivalent copy
  if offered. A new combat starts a fresh plan. During damage assignment the
  selector remembers earlier recipients and weighs blocker kills against
  trample damage to the defender.
- Target and mode choices use each clause's target types and effects. Modes
  combine their clause scores. Mixed or unknown effects favor opposing
  permanents within the legal target pool. Scry, Surveil and library ordering
  value the next draw and upcoming land drops. Fixed-source mana payments share
  the engine's pure-arithmetic autotapper chooser (preserving follow-up costs
  and source reluctance); direct taps and choice-output payments tap the
  cheapest eligible object. Untap and Prepare favor useful friendly permanents.
- Card and permanent values use effective power and toughness, keywords,
  printed roles and attachments. These estimates also guide X, damage division,
  Learn, Discard, sacrifice, exile, optional payments, trigger order and legend
  choices. Remaining prompts use a deterministic fallback.

Choices are deterministic for the same visible state and combat decision history.

On held-out TLA trophy decks, `native-v4` scored 33.9% against sampled
`w160l8`. The earlier revision won 82.0% against `native-v3`. See the
[strength and latency results](../experiments/reports/native_heuristic_v4.md).

### Choosing a Python API

The [scalar/batch API audit](python-api-audit.md) records the capability
comparison, source evidence and independent follow-ups.

Install the native API as the [engine-only `managym` distribution](engine-python.md)
and use `import managym`. Installing `manabot` adds training and keeps
`from manabot import managym` as a compatibility alias to the same engine.
The capture wrapper is a separate Python class:

| Need | API |
|---|---|
| One game, explicit reset, readable observations | `managym.Env` (and `manabot.env.env.Env`) |
| A fixed viewer's observation | `Env.observation_for_player(player_index)` |
| Encoded fixed-viewer observations for all or selected slots, including nonchoosing seats | `VectorEnv.observations_for_players` ([fixed-seat observations](#fixed-seat-observations)) |
| Live snapshots and batched slot loading (`GameSnapshot`, `RestoreOptions`, `SlotLoad`) | `Env.snapshot` / `restore`; `VectorEnv.snapshot_slots`, `slot_metadata`, `load_slots_into_buffers` ([Batched slot loading and snapshots](engine-python.md#batched-slot-loading-and-snapshots)) |
| Counterfactual state edits (`GameStateEdit`) | `Env.edit_game_state`; `RestoreOptions.exact(game_state_edits=...)` ([Counterfactual state edits](engine-python.md#counterfactual-state-edits)) |
| Proven opponent cards and closed-decklist search branches (`KnownDecklist`) | `Env.known_decklist` / `Env.hypothesize_decklist` ([Closed-decklist hypotheses](#closed-decklist-hypotheses)) |
| Revision-bound Commands, decision captures, search forks and possible worlds | Scalar `Env`; these are not general `VectorEnv` operations |
| Batched readable observations | `managym.VectorEnv.reset_all` / `step` |
| Native `ObservationBatch` stepping, per-slot setups, sparse slot loading and partial stepping | `VectorEnv.set_observation_layout` with `observation_rows()` / `step_into_buffers`, or `step_observation_batch` |
| Private failure replay inputs around buffered execution | `manabot.env.failures.RecordedVectorEnv` |

The scalar `manabot.env.env.Env` returns a viewer's `managym.Observation` on
reset, step, and semantic step. After a scenario injection, `scenario_refresh()`
returns the refreshed observation. Read legal offers from
`observation.action_space.actions`. A checkpoint player encodes the observation
with its own input layout when it acts. A terminal step waits for an explicit reset.
Native `VectorEnv` and `RecordedVectorEnv` return the terminal observation,
reward, flags and winner, then park that slot with chooser `-1`. Restart
all slots with the matching readable or buffered reset, or use
`load_slots_into_buffers` to replace individual slots.

`RecordedVectorEnv` records both readable and buffered steps and resets. Each
reset or successful slot load starts a new replay prefix, including when the
seed repeats or saturates at its maximum value.

Native buffered stepping and `RecordedVectorEnv.step_into_buffers` accept an
`active` boolean per slot. Inactive games and observation rows stay unchanged;
the Python buffer bindings clear their rewards and done flags to zero/false.
Apply the same mask when collecting transitions.

Strict batch errors can occur after other slots have advanced. Do not retry
the same batch assuming nothing changed. `RecordedVectorEnv` retains private
pre-call replay inputs; explicit `step_isolated_into_buffers` instead reports
individual game failures for replacement. Buffer-integrity failures remain
fatal, and capacity recovery requires its separate opt-in. See
[game failures](training.md#game-failures).

### Hand snapshots

Read authoritative hand contents for explicit native seats at the current
read boundary in scalar or batched games. This is an opt-in hidden-information API:

```python
import managym
from manabot.env.match import Match

games = managym.VectorEnv(num_envs=2, seed=42, player_policies=("agent", "agent"))
observations = games.reset_all(Match().to_rust())
snapshots = games.hand_snapshots([1, 0])

for slot, snapshot in enumerate(snapshots):
    print(slot, snapshot.player, snapshot.cards)
    # snapshot.cards is a name-count mapping, e.g. {"Mountain": 2, ...}.

game = managym.Env(seed=42)
game.reset(Match().to_rust())
hand = game.hand_snapshot(1)  # The same HandSnapshot contract for one game.
print(hand.player, hand.cards)

# These snapshots remain unchanged when the games advance.
```

`hand_snapshots(players: list[int])` returns one `HandSnapshot` per slot, in slot
order; the list index is the slot. Supply exactly one native seat (`0` or `1`)
per slot: `[1, 0]` reads seat 1 in slot 0 and seat 0 in slot 1. There is no implicit opponent. Seats are not
remapped under player-control effects: `current_agent_indices()` names the
chooser, which can differ from the turn or rules-decision owner.

Scalar `Env.hand_snapshot(player: int)` returns the same `HandSnapshot` record
for one native seat. The Gym `manabot.env.env.Env` wrapper exposes it directly.

Each snapshot contains:

| Field | Meaning |
|---|---|
| `player: int` | Requested native seat, unchanged by control effects |
| `game_id: int` | Opaque game generation; fresh for every reset, replacement, fork or materialized world, including identical deals |
| `seed: int` | The originating native reset seed; unchanged by scheduling a reset or reseeding a branch's RNG |
| `revision: int` | The current game's decision revision at the read |
| `cards: dict[str, int]` | Complete hand, by card name with positive counts; `{}` means an empty hand |

Save your collection/run identity with `(game_id, revision, player)` and, for
batches, the list index identifying the slot.
Game IDs are allocated process-wide; they are not portable replay identifiers,
consecutive counters or reproducible values. A seed alone cannot distinguish
repeated resets to the same deal. For replay, retain the match configuration
and runtime identity separately.

`set_seed(s)` schedules the next reset; existing snapshots and subsequent reads
of the live game retain its original reset seed until reset succeeds. Forks and
materialized worlds inherit that originating reset seed and receive distinct
game IDs. The seed passed to possible-world materialization controls that
branch's randomness; it does not replace the snapshot's reset seed. Capture
origin and stale checks still apply independently of these snapshot fields.

Both methods synchronously read authoritative hand zones, with one native call
for the whole batch, without stepping, resetting, consuming randomness or
building viewer observations. Counts are detached snapshots; dictionary edits cannot affect the
game or retained snapshot. `RecordedVectorEnv` exposes the same method and CPU
records. Ordinary reset/step calls do not collect snapshots.

Read before stepping to capture the current hands; each returned
`ObservationBatch` already owns its snapshot across later steps. After a
successful step, snapshots describe the current game states. Scalar games and
native vector slots retain their terminal hands while parked, until reset or
reloaded with `load_slots_into_buffers`. Partial stepping leaves inactive games
unchanged, but snapshots still include every slot: apply the same active mask
when selecting results.

A wrong-length seat list, a seat outside `0..1` or reading before reset raises
an error. After a failed step, discard that call's results and recover or reset
before reading further snapshots. An empty hand never denotes a failure;
observation capacities never truncate snapshots.

Snapshots contain hidden information, including with closed decklists. They
remain separate from policy inputs, viewer-safe observations, shared decision
captures and viewer trace exports. Public `known_hand` counts describe only
revealed knowledge. Reading snapshots does not change deck disclosure or what a
player may observe, and requires no policy-input version or checkpoint migration.

### Fixed-seat observations

Read seat 0 in one game and seat 1 in another, even when those seats are not
choosing, after registering an `ObservationLayout` on the vector environment:

```python
import numpy as np
import managym
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace

space = ObservationSpace()
state = {
    "rewards": np.zeros(2, dtype=np.float64),
    "terminated": np.zeros(2, dtype=np.uint8),
    "truncated": np.zeros(2, dtype=np.uint8),
}
games = managym.VectorEnv(num_envs=2, seed=42, player_policies=("agent", "agent"))
games.set_observation_layout(state, space.layout, space.config.action_overflow)
games.reset_all_into_buffers(Match().to_rust())

players = [0, 1]
reads, batch = games.observations_for_players(players)
# Row i in `batch` describes players[i] in reads[i].slot.
print(batch.batch_size, [(r.slot, r.player) for r in reads])
# 2 [(0, 0), (1, 1)]

# Read the opposite hands at the same boundary, without stepping in between.
hands = games.hand_snapshots([1 - player for player in players])
for slot, (read, hand) in enumerate(zip(reads, hands, strict=True)):
    assert (read.slot, read.game_id, read.revision) == (
        slot, hand.game_id, hand.revision
    )
    assert read.player == 1 - hand.player
```

`observations_for_players(players)` takes one entry per slot using the layout
and `action_overflow` policy registered via `set_observation_layout`. Pass seat
`0` or `1` to read it, or `None` to skip that slot. This permits reads beside
terminal, poisoned or unset slots. The call returns `(reads, batch)`: one
`ObservationRead` per requested slot in ascending slot order, and one immutable
`ObservationBatch` containing those rows in the same order.

| Field | Meaning |
|---|---|
| `slot: int` | The source slot in `VectorEnv` |
| `player: int` | Requested native seat, unchanged by control effects |
| `game_id: int`, `seed: int`, `revision: int` | The same values a `HandSnapshot` of that slot reports at this read boundary |

Pair a read with a hand snapshot at `read.slot` when game ID and
revision agree, selecting matching or opposite seats as needed. Save a
collection/run identity too: `game_id` distinguishes resets within the process,
even to the same seed, but is not a portable replay ID.

The returned `ObservationBatch` carries the same v11 encoding as
`encode_observation_batch([env.observation_for_player(player)], layout)` for
the requested seat. Native visibility rules apply, including closed decklists
and information shared through player-control effects. Requesting a seat does
not remap it to its controller or grant access to hidden information. Only the
published chooser sees legal actions. Hand snapshots are separate privileged
records and must stay out of viewer-safe inputs and exports.

`RecordedVectorEnv` exposes the same `observations_for_players` method. A
fixed-seat read preserves the chooser's observations, legal choices and RNG,
and the returned `ObservationBatch` stays immutable across later steps. A
parked terminal slot describes the finished game until reloaded (or pass `None`
to skip it). The seat list selects rows independently of the preceding step's
active mask. Ordinary steps and resets only encode the chooser's view.
Fixed-seat reads confer no Command or decision-capture authority.

A wrong-length seat list, an invalid seat, calling before
`set_observation_layout` or reset raises an error. Encoding uses the registered
capacities and `action_overflow` policy. Overflow errors by default;
`action_overflow="first-legal"` permits only the existing action-prefix policy,
never truncation of other data. Correct the request or increase capacity before
retrying. After a failed step, recover or reset the games first.

## Encoded observations

One native encoder turns observations into immutable typed CSR batches
(`managym.ObservationBatch`), using policy input v11. Every caller's policy
inputs come from it: a single observation, a batch of search branches, the
vector environment's step rows, and validated offline bytes. manabot reads the
same batch as its policy input (`ObservationConfig.policy_input_version == 11`);
how its network reads it is in
[observations and the policy network](observation-and-model.md#policy-inputs).

### Encoding observations

```python
import numpy as np
import managym
from manabot.env.observation import ObservationSpace

game = managym.Env(seed=42)
observation, info = game.reset([
    managym.PlayerConfig("Alice", {"Mountain": 40, "Lightning Bolt": 20}),
    managym.PlayerConfig("Bob", {"Forest": 40, "Llanowar Elves": 20}),
])

space = ObservationSpace()
batch = managym.encode_observation_batch([observation], space.layout)
_, offsets, _ = batch.tables()["agent_cards"]
starts = np.frombuffer(offsets, dtype=np.int32)
print(int(starts[1] - starts[0]))
# 7

restored = managym.Observation.from_json(observation.toJSON())
del game
restored_batch = managym.encode_observation_batch([restored], space.layout)
_, restored_offsets, _ = restored_batch.tables()["agent_cards"]
restored_starts = np.frombuffer(restored_offsets, dtype=np.int32)
print(int(restored_starts[1] - restored_starts[0]))
# 7
```

`managym.encode_observation_batch(items, layout, action_overflow="error")`
accepts a sequence of `managym.Env` or `managym.Observation` items and returns
an immutable `managym.ObservationBatch`. Each `ObservationBatch` certifies its
v11 layout, CSR row offsets, capacities and native joins. `ObservationSpace`
builds `space.layout` (`managym.ObservationLayout`) from its
`ObservationConfig`, resolving optional history/memory blocks and capacities.
`encode_observation_batch` accepts any `managym.Observation`, including the one
a step returned, a fixed seat's view from `observation_for_player`, or one
restored with `Observation.from_json`. No game needs to be open. A restored
observation retains the public history written by `toJSON()`. Older JSON
without that field loads with empty public history. Semantic `viewer_state`,
decision captures and search witnesses keep the canonical bytes without it; a
capture carries its own bounded `history`.

For direct native encoding without manabot, configure row capacities with
`managym.ObservationLimits` and pass them to `managym.ObservationLayout`:

```python
limits = managym.ObservationLimits(permanents_per_player=96, actions=256)
layout = managym.ObservationLayout(limits=limits, policy_history=True)
batch = managym.encode_observation_batch([observation], layout)

# Persist and reload a validated native batch for offline parity or probes.
raw = batch.to_bytes()
reloaded = managym.ObservationBatch.from_bytes(raw)
assert reloaded.batch_size == batch.batch_size
assert reloaded.action_counts == batch.action_counts
assert reloaded.layout == layout
```

`ObservationLayout(*, policy_input_version=11, policy_history=False, focus_objects=2, limits=None)`
accepts only v11 (any other `policy_input_version` raises `ValueError`).
`limits` defaults to `managym.ObservationLimits()` and is exposed as
`layout.limits`. Layout equality and hashing use the limits, `focus_objects`,
and `policy_history`. `focus_objects` (positive, default `2`) fixes the column
width of `action_focus`. The legacy flat `max_*` keywords on `ObservationLayout`
emit `DeprecationWarning` for removal in `0.4.0`.
`max_focus_objects` forwards to `focus_objects`. Combining a flat
limit keyword with `limits=`, or `max_focus_objects` with `focus_objects`,
raises `ValueError`.

`ObservationBatch.from_bytes(data)` validates the layout, CSR offsets,
capacities and native joins once in Rust on load and raises `ValueError` on
corrupt, truncated, out-of-bounds or non-v11 bytes. The reader requires the same
packed schema and byte order as the writer, with an upcast for the v11 layout
that predates the rules example fields. Format-1 archives keep their flat
`max_*` wire keys and record the batch's action overflow mode. Gathering rows
encoded under either mode records `first-legal` when any selected row came from
a batch encoded with that mode. Archives written before the relation and
shared-effect limits were configurable decode with their historical
64/128/4096/2048 values.

For vector environments, register the layout and per-stream outcome arrays
(`rewards` float64, `terminated` uint8, `truncated` uint8) with
`games.set_observation_layout(state, space.layout, space.config.action_overflow)`
and read `games.observation_rows()` after each reset or step, or call
`games.step_observation_batch(actions, layout, action_overflow="error")`
directly. For `RolloutPool`, pair
`pool.set_observation_layout(layout, action_overflow="error")` with
`pool.encode_active_batch()` and `pool.step_active_batch(actions)`.

An observation that exceeds a configured limit raises
`managym.ObservationCapacity`, a `ValueError` naming the field, the count and
the capacity:

```python
small = managym.ObservationLayout(
    limits=managym.ObservationLimits(cards_per_player=4)
)
try:
    managym.encode_observation_batch([observation], small)
except managym.ObservationCapacity as error:
    print(error)
# observation capacity exceeded: agent_cards plus sideboard 7 > 4
```

With `action_overflow="first-legal"`, the encoder keeps the first legal offers up
to the configured action limit. Live policy serving
(`managym.policy.encode_policy_observations`) encodes the complete offer —
every legal action and the continuation relations those actions join — widening
`actions` and `relations` on demand while keeping every other limit strict. The
`events` limit sets the size of the
recent-event window, which retains the newest available events. A vector
environment's step raises `managym.AgentError` with the same message for an
unrecovered failure (its retained evidence names that class) and records
`ObservationCapacity` as the failure class when it recovers the game. Any other
`ValueError` means the request or serialized batch is invalid, or the position
contains `managym.unrepresentable_state(obs)`.

### Observation limits

`managym.ObservationLimits` is the single definition of all fourteen row
capacities in the v11 policy input. It is a frozen value with equality, hashing,
`repr`, pickling and `as_dict()`:

```python
limits = managym.ObservationLimits(permanents_per_player=96, relations=512)
print(limits.permanents_per_player, limits.relations, limits.facts, limits.stack_objects)
# 96 512 2048 32
print(limits.as_dict()["effects"])
# 128
```

| Field | Default | Tables bounded | Role |
| --- | --- | --- | --- |
| `cards_per_player` | 60 | `agent_cards`, `opponent_cards`, `card_turn_state`, `decklists`, `known_hand`, `semantic_cards` | object stride |
| `permanents_per_player` | 256 | `agent_permanents`, `opponent_permanents` | object stride |
| `stack_objects` | 32 | `stack` | object stride |
| `actions` | 512 | `actions`, `action_focus`, `name_candidates` | row limit |
| `events` | 32 | `events` | row limit |
| `facts` | 2048 | `facts` | row limit |
| `relations` | 1024 | `relations` | row limit |
| `effects` | 128 | `effects` | row limit |
| `effect_details` | 4096 | `effect_details` | row limit |
| `effect_members` | 2048 | `effect_members` | row limit |
| `decision_records` | 0 | `decision_records` | row limit |
| `decision_references` | 0 | `decision_references` | row limit |
| `decision_reference_details` | 0 | `decision_reference_details` | row limit |
| `decision_members` | 0 | `decision_members` | row limit |

Every non-memory limit must be positive. The four `decision_*` limits are either
all `0` (decision-memory tables omitted) or all positive (all four tables
present). `policy_history=True` also caps `events` at `32`. Negative capacities
raise `OverflowError`. A forbidden zero, incomplete memory capacities, or a
history window above 32 raises `ValueError`.

`known_library` has a fixed layout of 20 rows per seat, enough for the ten
public and ten private facts the engine can retain for one library.

Object strides determine the coordinates stored in object joins. The model
requires those strides to match. The other limits bound the rows a run can
encode. [Checkpoint compatibility and padding costs](observation-and-model.md#observation-limits-and-compatibility)

### Reading batch tables by name

To read a permanent's card definition without hard-coding column positions, ask
the native API for the schema and packed record fields:

```python
import numpy as np
import managym

schema = managym.observation_layout()
definition = schema["agent_permanents"]["columns"]["definition"]
print(definition["index"], definition["kind"])
# 24 id
print(definition["encoding"])
# CardDefId + 1; 0 means absent
```

A count or number also says whether the encoder already divided it:

```python
columns = schema["agent_permanents"]["columns"]
print(columns["power"]["kind"], columns["power"]["scale"])
# number 10
print(columns["exhausted_abilities"]["kind"], columns["exhausted_abilities"]["scale"])
# count 1
```

A category says how many values it has: `size` is its largest code. A code
above it is not an error, so a category can grow. In the rows the policy reads
column by column, 0 means absent, except a player's `seat`, where 0 is the
seat on the play:

```python
frame_kind = schema["relations"]["columns"]["frame_kind"]
print(frame_kind["kind"], frame_kind["size"])
# category 14
```

With `batch` from [the example above](#encoding-observations), read only live
permanent rows for item 0 using `batch.layout.csr_fields` and `batch.tables()`
(the first decision can have none):

```python
fields = batch.layout.csr_fields["agent_permanents"]
row_dtype = np.dtype([(name, dtype) for name, dtype, _ in fields])
_, offsets, values = batch.tables()["agent_permanents"]
starts = np.frombuffer(offsets, dtype=np.int32)
permanents = np.frombuffer(values, dtype=row_dtype)[starts[0]:starts[1]]
definition_ids = [int(ref) - 1 for ref in permanents["definition"] if ref != 0]
```

These are definition IDs for catalog joins, not object identities or numeric
features. Do not log-scale them or infer similarity from their magnitude.
Retain the installed world's content identity with saved batches and catalog
references.

`observation_layout(*, policy_history=False, decision_memory=False)` returns a
mapping keyed by the encoder's table names. Each entry describes its logical
`axes`, `shape` and logical `dtype`; a `None` extent in `shape` is a
caller-selected capacity from `ObservationLimits` (including `relations`,
`effects`, `effect_details` and `effect_members`) or `focus_objects`, not a
default. The seat axis is viewer-relative
(agent first, opponent second). Feature tables have a `columns` mapping keyed
by column name. Each column gives its zero-based `index`, `kind`, `encoding`
and `range`. The kind is one of a closed set:

| Kind | The column holds |
| --- | --- |
| `flag` | 0 or 1 |
| `count` | A nonnegative amount, stored divided by `scale` |
| `mana` | Floating mana in a player pool, stored divided by `scale` |
| `number` | A signed amount, stored divided by `scale` |
| `rank` | A one-based order rank; 0 absent |
| `position` | A one-based position in a zone; 0 absent |
| `category` | A code from a small fixed set |
| `selector` | A one-based choice index (a mode, an ability, a frame index a relation row repeats); 0 absent |
| `reference` | A join to a row of another table: the padded object table, a continuation frame an action continues, the naming catalog; the encoding gives the base |
| `id` | An identity, such as a card definition or token value; never a magnitude |
| `tagged` | A value whose meaning depends on its row's kind |

`count`, `mana` and `number` columns also give `scale`, the divisor the encoder
applied: 1 for an unscaled value, otherwise 10, 20 or 60. No other kind has
one. The encoding explains join targets, index bases and absence
sentinels in prose; the range describes stored values, including when no fixed bound
exists. A `tagged` kind needs its row-kind description before preprocessing.
Tagged fact, relation and effect rows describe meanings conditional on their
row kind in `row_kinds` (integer codes mapped to descriptions); `facts` and
`effect_details` also name each kind in `row_kind_names` (`"counter"` → 1), and
`effect_details` maps its program kinds to catalog `TokenKind` codes in
`program_token_kinds`, so a reader looks kinds up by name rather than copying
numbers. Masks and
scalar-valued tables have empty `columns` and describe their `element` meaning
without inventing a feature axis. Shared headers own the detail/member slices.
`policy_history=True` describes the 12-column public history rows of `events`
instead of the 7-column raw events; public history is bounded to 32 rows, even
though its event capacity is selected separately. Turn-state tables
(`player_turn_state` and `card_turn_state`) are always part of the layout.

Read the kind and `scale` before adding preprocessing: permanent damage, power
and toughness are already divided by 10, flags are 0 or 1, and IDs stay exact.
In packed CSR records, fact payloads hold raw integer units — divide by
`layout.csr_fact_divisors[kind]` for their logical numeric values.
Timestamp ranks are stored as ranks. The layout describes the logical values,
not a blanket normalization to apply to every column; the built-in model
chooses its treatment from the kind
([how the network reads a column](observation-and-model.md#how-the-network-reads-a-column)).

The layout comes from the column table the native encoder writes through, so
it cannot drift from the packed batch. Reading it starts no game and imports no
Torch. Row capacities are configured through `ObservationLimits` via
`ObservationLayout` or `ObservationConfig`. Object strides are part of the
model contract, and other row limits can vary between compatible runs.

A later engine release can append columns to the layout. Save the package
version and world identity with collected batches, and look columns up by name
rather than by position.

### Card definition IDs

A `CardDefId` is the definition's position in the installed catalog. The catalog
registers rows in name order, with back faces immediately after their front
faces and meld results at the end. Adding a row can renumber other definitions.
Do not key a saved embedding table or dataset by raw IDs.

`managym.content_pool("world")["definitions"]` and `managym.set_cards` return
`PoolDefinition` rows. Each row records its `kind` and whether it belongs to a
rules fixture. Both faces of a fixture carry the flag.

```python
import managym

defs = managym.content_pool("world")["definitions"]
ragnarok = next(row for row in defs if row["registry_name"] == "Ragnarok, Divine Deliverance")
ragnarok["kind"], ragnarok["fixture"], ragnarok["eligibility"]
# ('meld_result', False, 'unsupported')
```

The five kinds are `"card"`, `"back_face"`, `"meld_result"`, `"token"` and
`"emblem"`. Only non-fixture `"card"` rows are `"eligible"` for deck entry.
Every `"unsupported"` row gives a `reason`.

Each row maps `card_def_id` to its `registry_name`, definition `key` and
`scryfall_id`. Join on `key` when assigned. Tokens can share a printed name
with each other or with a card. For model inputs, `managym.catalog_tokens()`
returns tokenized rules text in `CardDefId` order alongside `keys` and
`registry_names`.

Use `managym.definitions_digest(names)` to bind a position to the definitions
it references. Pass any iterable of card names (either face or a meld result),
stable keys, or token and emblem display names.

```python
digest = managym.definitions_digest(["Mountain", "Gray Ogre", "token.treasure"])
```

The result is a 64-character lowercase BLAKE3 hex digest. Order, duplicates
and unrelated catalog additions leave it unchanged. Either face binds both
faces of a double-faced card. A shared token display name binds every matching
token. Empty input hashes empty bytes, and an unknown reference raises
`ValueError` naming the reference.

### Program-token vocabulary

A catalog policy reads printed rules from `managym.catalog_tokens()`, indexed
by `CardDefId` for cards, tokens and back faces. Runtime projections such as
suspended resolution frames and last-known characteristics can emit additional
symbols. `managym.runtime_tokens()` lists registered `(kind, name, value)`
triples, including symbols that also occur in print. Both sources use the
same token kinds and signed 32-bit values.

```python
import managym

catalog = managym.catalog_tokens()
printed = set(zip(catalog["token_kind"], catalog["token_value"], strict=True))
runtime = {(kind, value) for kind, _, value in managym.runtime_tokens()}
admitted_program_tokens = printed | runtime
```

`Integer` and `Boolean` carry literal values. Every other program token,
including `Null` and `DefinitionRef`, needs an exact pair in this union.
Admission reports missing pairs as `(kind, 0x…)`.

`managym.record_vocabulary()` lists the names fact and shared-effect encoders
hash into the `token`, `name` and `restriction` namespaces. Each entry is a
`(namespace, name, value, token_kind, token_value)` tuple. A name with a token
shares that token's embedding row (for example, granted `flying` shares the
row for printed `Keyword::flying`). Other names get their own rows.

Policies that read decision memory also allocate name rows in the `token`
namespace for the `(name, value)` pairs in `managym.decision_memory_names()`,
such as `DecisionMemory::Priority`. The program vocabulary is the same with
decision memory enabled or disabled.

An expanded naming source can supply a chosen card name outside the installed
catalog. Suspended entries and named exile or search programs encode it as
`Null`, and permanent facts omit its vocabulary row. Rules state and readable
observations keep the chosen spelling.
## Cards as programs

Cards live in per-set authoring JSON files under [`managym/cards/data/`](../managym/cards/data/)
(`<set>.json` for cards, `tokens.json`, `emblems.json`, and `meld_results.json`).
At build time, `managym/cards/build.rs` parses and validates every file and
compiles the catalog into a compact binary blob (`OUT_DIR/cards.bin`) embedded
via `include_bytes!` and decoded once into `OnceLock` as the engine's own
`CardDefinition` values. There is still one card representation: no card text
parser, no card-specific logic, no mirror structs, and no intermediate language.

From [`managym/cards/data/lea.json`](../managym/cards/data/lea.json):

```json
{
  "key": "lea.counterspell",
  "scryfall_id": "0df55e3f-14de-46ef-b6b1-616618724d9e",
  "name": "Counterspell",
  "mana_cost": "{U}{U}",
  "types": ["Instant"],
  "spell_effects": [
    {
      "effect": "Counter",
      "what": {
        "select": "Target",
        "zones": ["Stack"]
      }
    }
  ],
  "text_box": "Counter target spell."
}
```

And a damage effect (such as `lea.lightning_bolt`):

```json
{
  "effect": "DealDamage",
  "amount": 3,
  "what": {
    "select": "Target",
    "players": "AnyPlayer",
    "zones": ["Battlefield"],
    "card_types_any": ["Creature", "Planeswalker", "Battle"]
  }
}
```

The authoring format (`managym/state/src/authoring.rs`, `authoring` feature) is
a strict JSON serialization of `managym-state`'s types:

- **Defaults are omitted.** `None`, `false`, empty collections/strings, and
  type defaults (including `CardPredicate`, `Keywords`, `ZoneSet`, `Whose`, and
  default enum variants) are left out.
- **Tagged enums.** Struct-heavy enums name the variant under a tag key (table
  below). Named-field variants and single-field struct variants merge their
  fields beside the tag (`{"select": "Target", "zones": ["Stack"]}`,
  `{"static": "Restriction", "scope": "This", "kind": "CantBlock"}`,
  `{"cost": "ExileFromHand", "colors_any": ["Blue"]}`). Unit variants and
  variants wrapping an empty `Option` write as bare strings (`"This"`,
  `"YourTurn"`). Non-struct single-field and multi-field tuple variants write
  `{"Variant": payload}` even inside a tagged enum (`{"BlockRestriction": ...}`,
  `{"Not": "YourTurn"}`, `{"Players": "You"}`, `{"Mana": "{2}"}`). `Keyword` and
  `CounterKind` variants use `snake_case` (`"first_strike"`,
  `"plus_one_plus_one"`).
- **Flattened structs.** `PrintedCharacteristics` flattens into each top-level
  card, token, emblem, or meld object; `TargetSpec.objects` (`ObjectClause`) and
  `ObjectClause.predicate` (`CardPredicate`) flatten into their parent.
- **Compact leaves.** `ManaCost` is a string (`"{1}{U}{U}"`, `"{X}{R}"`,
  `"{2/W}"`, `"{W/U}"`, `"{G/P}"`); unrestricted `Mana` is a string (`"{R}{R}"`,
  or `{"mana": "...", "classes": [...]}` when restricted or expiring);
  `CardTypes` is a flat array; `EffectValue::Fixed(n)` is the bare integer `n`;
  `Program::Effects` is a bare effect array.
- **Comments as `notes`.** An optional top-level `notes` array of strings holds
  CR citations and rulings. It never enters `cards.bin`, the content digest, or
  the engine.
- **Strict validation and canonical formatting.** Unknown fields, duplicate
  keys, invalid mana strings, mismatched `<set>.` key prefixes, invalid CDAs,
  and manually duplicated Ward/Vanishing triggers fail `cargo check -p managym-cards`
  with the file, card key, and JSON path. Run `MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog`
  from `managym/` to rewrite edited data files in canonical key and card order.
- **Catalog invariants (`--test catalog`).** [`definitions.rs`](../managym/cards/tests/cards/definitions.rs)
  walks every card, back face, token, emblem, and meld result (including
  attached and granted abilities) and rejects definitions whose fields the
  engine would ignore or classify inconsistently:
  - Every `StaticContinuous` modification must belong to a layer
    (`modification_has_layer`), and every characteristic-defining ability
    (`characteristic_defining: true`) must omit `condition` (CR 604.3a(5)).
  - `Program::Modes` header fields (`min`, `up_to`, `unchosen`,
    `unchosen_this_turn`, `when_kicked`, `costs`) are accepted only where the
    engine honors them: spell `Program::Modes` rejects `unchosen` and
    `unchosen_this_turn`, and triggered `Program::Modes` rejects `when_kicked`
    and `costs`. Single-branch optional "you may" instructions use
    `Effect::May { effects }`, and multi-branch resolution-time choices use
    `Effect::ChooseOne { options }` (neither carries `Modes` header fields; a
    two-option `Effect::ChooseOne` with an empty branch is rejected).
  - `Effect::Move.under` accepts `"Owner"` (`EntersUnder::Owner`) or
    `{"Player": <PlayerSelector>}` (`EntersUnder::Player`) and rejects
    `EntersUnder::Player(You)` (omit `"under"` for the resolving controller).
  - Hand-to-graveyard discards must use `Effect::DiscardCards` (inside
    `SelectCards` or `EachPlayerChooses` from `Hand`) or `Effect::DiscardHand`
    (for whole hands), never `Effect::Move` to `Graveyard`. Inside a `Hand`
    selection's `effects`, `Condition::Moved` and `ObjectSelector::Moved` are
    rejected after `DiscardCards` unless an intervening `Effect::Move` writes
    `Moved`.
  - Every authored activated ability must agree between CR 605.1a
    (`ActivatedAbilityDefinition::is_mana_ability` — no loyalty cost, no target
    requirement, possible mana output on resolution, and no library movement in
    costs or effects) and inline payment support (`pays_inline`).

| Tag key | Rust enum | Source |
| --- | --- | --- |
| `"effect"` | `Effect` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"select"` | `ObjectSelector` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"when"` | `TriggerCondition` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"if"` | `Condition` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"value"` | `EffectValue` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"cost"` | `PaymentCost` | [`ability.rs`](../managym/state/src/ability.rs) |
| `"replace"` | `ReplacementEffect` | [`card.rs`](../managym/state/src/card.rs) |
| `"static"` | `StaticAbility` | [`card.rs`](../managym/state/src/card.rs) |
| `"subject"` | `CostSubject` | [`cost_modification.rs`](../managym/state/src/cost_modification.rs) |
| `"spend"` | `SpendEffect` | [`mana.rs`](../managym/state/src/mana.rs) |
| `"scope"` | `PlayScope` | [`permission.rs`](../managym/state/src/permission.rs) |

Authored renames avoid key collisions with a parent tag or flattened struct,
or keep the card JSON name of a Rust field that was renamed:

| JSON key | Rust field | Why |
| --- | --- | --- |
| `then` | `Effect::Repeat.effect` | Avoids colliding with the `"effect"` tag on `Effect`. |
| `then` | `Effect::OnNthResolutionThisTurn.effect` | Avoids colliding with the `"effect"` tag on `Effect`. |
| `any_clause_of` | `ObjectClause.any_of` | Avoids colliding with `CardPredicate.any_of` flattened into the same object. |
| `SelectCards` | `Effect::SelectObjects.from` | Card JSON keeps `"SelectCards"` for the effect now named `SelectObjects`. |

`PrintedCharacteristics` is what a card and a token share: name, cost, types,
colors, keywords, abilities, text and power/toughness as printed. It is the
input to the layer system; `Game::characteristics(id)` returns the layered
view of a game object after continuous effects. A `CardDefinition` adds the
card’s identity (`key` and a required `scryfall_id`). Double-faced cards
register their `back_face` alongside the front. A front with `modal_back`
offers either printed face when the play permission allows it. Casting Photon
uses Photon’s cost and abilities, then the permanent enters back face up.
Monica's activated ability turns the same permanent over to Photon. The
modal permanent uses the mana value of the face it shows. Moving it to the
graveyard restores Monica Rambeau.

`TriggerCondition::Transforms` can match the permanent's resulting characteristics
through a `CardPredicate`. Huntmaster of the Fells uses one ability for entry
and for transforming back into its named front face. Both Werewolf upkeep
wordings read `EffectValue::TurnHistory` from the same cast records. The front
checks the sum across players, and the back checks the most spells any one
player cast during the preceding turn. The cast record also identifies that
turn's active player, including when an extra turn keeps the same player active.
Volcanic Torrent reads the current controller's casts this turn through the
same value. Its program stores only `who` and `count` because `ThisTurn` and
`Sum` are the serialization defaults.

- An `Effect` is a verb over an `ObjectSelector`: deal damage to a target, tap
  each creature you control, sacrifice this. New behavior is a new rules
  variant with a directed test, never a special case for one card.
- `DrawCards { who, count }` names the players receiving cards. `EachPlayer`
  draws in active-player order. Use `ForPlayer` when an instruction needs a
  different “you”, such as searching another player's library.
- Later instructions can read what an earlier instruction accomplished.
  Fumigate counts the creatures its destruction moved, including a creature
  exiled by a finality counter. Exsanguinate reads `LifeLostThisWay` after
  each opponent loses X life. A player whose life total cannot change
  contributes zero. A selection's child effects have their own results, and
  completing the selection restores the caller's results.
- A trigger is "whenever X does Y": an event over its actor, with the event's
  own parameters as fields. Monastery Swiftspear's prowess
  ([`managym/cards/data/ktk.json`](../managym/cards/data/ktk.json)) is the cast event
  with you as the actor:

  ```json
  {"when": "Casts", "who": "You", "predicate": {"none_of": [{"card_type": "Creature"}]}}
  ```

  Changing `"who"` to `"Opponent"` or `"AnyPlayer"` gives "whenever an opponent
  casts" or "whenever a player casts"; `"nth": 2` gives "your second spell each
  turn". `SpellTargetFilter::TargetsMatching` reads every announced target on
  the cast event and accepts a matching player or permanent. Danitha, Sword
  of Hope uses `AnyOf` for its Equipment and creature-targeting conditions.
  One cast can satisfy both alternatives and still count as one occurrence.
  The same actor and count vocabulary applies to draws (`Draws { who, nth }`), steps
  (`BeginningOf { step, whose }`), keyword actions such as searching, scrying
  or bending (`Performs { who, any_of }`), cards reaching a graveyard
  (`PutIntoGraveyard { whose, predicate }`) and putting counters
  (`PutsCounters { who, kind, on }`). Object events name a `TriggerSubject`
  instead. `{"Matching": {"whose": {"controlled_by": "Opponent"}, "predicate": {"card_type": "Creature"}}}`
  matches a creature an opponent controls. The subject uses the same
  `Whose` restriction as `ObjectClause`, static and entry scopes, and
  damage, graveyard and connive replacements.
  Object events include
  `Dies`, `Sacrificed`, `Attacks { subject, per, attackers }`,
  `Blocks { subject, attacker }`, `BecomesBlocked { subject, by }`,
  `DealsCombatDamage { subject, to, per }` and
  `DealsDamage { kind, source, to, per, min_amount }`, where `per` says whether
  "one or more" creatures trigger once per batch or once each, and `attackers`
  says whether the attack is alone or with at least one other creature.
  Tetsuko Umezawa, Pursuer checks each blocker's effective power and toughness
  after all blocks are declared. Ingris Stingerquill names each attacker as
  the source of its own damage, so the attacker's lifelink applies.
  `DealsDamage` fires once per committed damage event of its `DamageKind` (any,
  combat or noncombat) to a `DamageRecipientFilter` (a player actor, permanent,
  or `Any`) by default (`"per": "Object"`, omitted in JSON). Setting
  `"per": "Batch"` sums all matching simultaneous damage events into a single
  trigger whose `EffectValue::TriggeringAmount` (and optional `min_amount`
  check) is the batch total — for example, Olivia's Attendants
  ([`managym/cards/data/vow.json`](../managym/cards/data/vow.json)) creates
  one batch of Blood tokens when combat damage splits across multiple blockers:

  ```json
  {"when": "DealsDamage", "kind": "Any", "source": "This", "to": "Any", "per": "Batch"}
  ```

  Its source is any object, a spell included, matched as it is
  or last was with its controller ("a source you control" is
  `{"Matching": {"whose": {"controlled_by": "You"}}}`), and the damage
  dealt is "that many". `BecomesTapped` and `BecomesUntapped` fire on a
  transition only: every untap, the untap step's included, goes through
  `Game::untap_permanent`, and a stun counter removed instead is no untapping.
  The ability description and learning tokens use the same template for
  each event.
- Delayed triggers (`Effect::CreateDelayedTrigger`) reuse `TriggerCondition`
  through `DelayedEvent::Whenever` for step, cast, death, and mana-tap events,
  keeping `"Dies"` only for exact-object death watchers on the captured
  permanent (such as Searing Blood). For example, Cityscape Leveler's unearth
  ([`managym/cards/data/bro.json`](../managym/cards/data/bro.json)) watches
  the next end step and exiles the captured object:

  ```json
  {
    "effect": "CreateDelayedTrigger",
    "event": {"Whenever": {"when": "BeginningOf", "step": "End", "whose": "AnyPlayer"}},
    "frequency": "Once",
    "expiry": "Never",
    "remember": "Moved",
    "program": [{"effect": "Move", "what": "Remembered", "to": "Exile"}]
  }
  ```
- Separate **possession gates** from **event-time trigger conditions**:
  - When a permanent only *has* a triggered ability while a condition holds ("as
    long as ..., this permanent has 'Whenever...'", Class levels 2/3, or an
    Equipment's attached trigger grant — CR 113.3d, 717.2b), author it as
    `StaticAbility::Continuous` with `scope: "This"`, `condition`, and
    `Modification::GrantTriggered`. Losing all abilities removes the grant, and
    when the condition is unmet the permanent has no triggered ability for
    copies or trigger doublers to see. For example, Fire Nation Cadets
    ([`managym/cards/data/tla.json`](../managym/cards/data/tla.json)) gains
    Firebending 2 only while a Lesson card is in your graveyard:

    ```jsonc
    {
      "static": "Continuous",
      "scope": "This",
      "condition": {
        "if": "Compare",
        "left": {
          "value": "Objects",
          "of": {
            "select": "Each",
            "clause": {
              "zones": ["Graveyard"],
              "whose": {"owned_by": "You"},
              "subtype": "Lesson"
            }
          }
        },
        "op": "Ge",
        "right": 1
      },
      "modifications": [
        {
          "GrantTriggered": {
            "Triggered": {
              "condition": {"when": "Attacks", "subject": "This", "per": "Object", "attackers": "Any"},
              "program": [{"effect": "AddMana", "mana": "{R}{R}", "until_end_of_combat": true}]
            }
          }
        }
      ]
    }
    ```

  - When the permanent always has the triggered ability and the event itself
    checks a state or time window ("attacks while saddled", "attacks while you
    control a creature with power 4 or greater", "during your turn", or "while
    Fire Lord Azula is attacking" — CR 603.2), wrap the inner event in
    `TriggerCondition::While { holds, condition }`. The ability remains present
    on the permanent, and fails event matching when `holds` is false. For
    example, Fire Lord Azula
    ([`managym/cards/data/tla.json`](../managym/cards/data/tla.json)) uses
    `Condition::SourceAttacking`:

    ```jsonc
    {
      "when": "While",
      "holds": "SourceAttacking",
      "condition": {"when": "Casts", "who": "You"}
    }
    ```

- Every spell (`spell_effects`), triggered ability, delayed trigger
  (`Effect::CreateDelayedTrigger`), and reflexive trigger (`Effect::WhenYouDo`)
  holds a `Program` — either `Program::Effects(Vec<Effect>)` (written as a bare
  effect array) or `Program::Modes(Modes)` — rather than placing CR 700.2 modes
  inside `Effect`. Modes are announced in printed order before targets
  (CR 601.2b, 603.3c, 700.2), so a resolving `EffectFrame` never holds an
  unchosen modal spell or trigger. When `Modes::allow_repeat` permits the same
  bullet more than once (CR 700.2d), each occurrence stays in the ordered list
  of chosen modes; use an explicit `Effect::TargetClause` in each targeted
  bullet so repeated occurrences get independent targets, even if the caster
  chooses the same object twice. Copies keep the chosen modes and retarget the
  existing clauses. For example, Seeker's Folly
  ([`managym/cards/data/fdn.json`](../managym/cards/data/fdn.json)) authors a
  modal spell under `spell_effects`, and Wardens of the Cycle
  ([`managym/cards/data/fdn.json`](../managym/cards/data/fdn.json)) pairs an
  intervening "if" with a modal trigger `Program`:

  ```json
  {
    "key": "fdn.seekers_folly",
    "scryfall_id": "bc359da6-8b7f-45ec-b530-ce159fc35953",
    "name": "Seeker's Folly",
    "mana_cost": "{2}{B}",
    "types": ["Sorcery"],
    "spell_effects": {
      "Modes": {
        "modes": [
          [{"effect": "Discard", "who": {"Target": {"players": "Opponent"}}, "count": 2}],
          [
            {
              "effect": "ApplyContinuous",
              "affected": {
                "select": "Each",
                "clause": {
                  "zones": ["Battlefield"],
                  "whose": {"controlled_by": "Opponent"},
                  "card_type": "Creature"
                }
              },
              "modification": {"ModifyPt": {"power": -1, "toughness": -1}},
              "duration": "EndOfTurn"
            }
          ]
        ]
      }
    },
    "text_box": "Choose one —\n• Target opponent discards two cards.\n• Creatures your opponents control get -1/-1 until end of turn."
  }
  ```

  ```json
  {
    "Triggered": {
      "condition": {"when": "BeginningOf", "step": "End", "whose": "You"},
      "intervening_if": {
        "if": "Compare",
        "left": {"value": "TurnHistory", "who": "EachPlayer", "count": "CreaturesDied"},
        "op": "Ge",
        "right": 1
      },
      "program": {
        "Modes": {
          "modes": [
            [{"effect": "GainLife", "amount": 2}],
            [
              {"effect": "DrawCards", "count": 1},
              {"effect": "LoseLife", "player": "You", "amount": 1}
            ]
          ]
        }
      }
    }
  }
  ```

  Single-branch optional "you may" instructions use `Effect::May { effects }`,
  while multi-branch resolution-time pick-one choices (CR 608.2d, such as
  Vision Quest choosing library or graveyard, or a three-way "you may tap or
  untap" choice) and choice-of-output mana abilities (CR 605.3b) use
  `Effect::ChooseOne { options }` instead of `Program::Modes`. A two-option
  `Effect::ChooseOne` with an empty branch is rejected by `--test catalog`.
  For example, Crawling Infestation's upkeep trigger and a dual-color mana
  ability are authored as:

  ```jsonc
  // Crawling Infestation's upkeep trigger: "You may mill two cards."
  {
    "effect": "May",
    "effects": [{"effect": "MillCards", "count": 2}]
  }

  // A dual-color mana ability: picks the color when activated/resolved (CR 605.3b).
  {
    "effect": "ChooseOne",
    "options": [
      [{"effect": "AddMana", "mana": "{W}"}],
      [{"effect": "AddMana", "mana": "{U}"}]
    ]
  }
  ```

  Both effects suspend on `Decision::ChooseOption` (Scene ask
  `AskTerm::ChooseOne`, wire action `Action::ChooseMode` in
  `ActionSpaceKind::Modal`). A nonempty branch followed by an empty decline
  branch gets stage `optional_effect`. Other choices get `resolution_mode`.

  If a branch starts with `MillCards` and any selected player's library is
  too short, resolution drops that branch and records `MillSkipped` in
  presentation history (CR 701.17b). If only empty branches remain or all
  branches were dropped, resolution continues without asking.

  In learning tokens, every `Program` field (spell `spell_effects` as well as
  triggered, delayed, and reflexive `program`) serializes under the `effects`
  key: `Program::Effects` emits the bare effect sequence so non-modal catalog
  definitions keep their existing tokens byte-for-byte, while `Program::Modes`
  emits `Program::Modes` (mapped from retired `TriggerProgram::Modes` and
  `Effect::TriggerModes` in
  [`token_renames.rs`](../managym/src/cards/token_renames.rs)),
  `Effect::ChooseOne` inherits the learned token of retired `Effect::Modal`,
  and `Effect::May` emits `Effect::May`.
  Projected waiting, placing, stacked, delayed and Scene trigger programs use
  `TriggerRuleBody` (`intervening_if` alongside `program`), emitting a bare
  effect sequence when `intervening_if` is absent and the program is non-modal.
- A numeric quantity is an `EffectValue` composed from reads, arithmetic and
  aggregates — shared across resolving effects, number comparisons
  (`Condition::Compare`), cost modifications
  (`CostModification`) and continuous effects (`StaticContinuous`).
  For example, The Great Henge
  ([`managym/cards/data/eld.json`](../managym/cards/data/eld.json)), Diligent
  Zookeeper ([`managym/cards/data/tla.json`](../managym/cards/data/tla.json)) and
  Elenda, Saint of Dusk
  ([`managym/cards/data/fdn.json`](../managym/cards/data/fdn.json)) all build from
  the same pieces:

  ```jsonc
  // The Great Henge's cost change: costs {X} less, where X is the greatest power
  // among creatures you control, floored at 0.
  {
    "value": "Arithmetic",
    "op": "Max",
    "left": {
      "value": "Property",
      "of": {
        "select": "Each",
        "clause": {
          "zones": ["Battlefield"],
          "whose": {"controlled_by": "You"},
          "card_type": "Creature"
        }
      },
      "property": "Power",
      "aggregate": "Max"
    },
    "right": 0
  }
  
  // Diligent Zookeeper's power and toughness bonus: the affected creature's
  // creature types, to a maximum of 10.
  {
    "value": "Arithmetic",
    "op": "Min",
    "left": {
      "value": "Property",
      "of": "Affected",
      "property": {"Subtypes": "Creature"},
      "aggregate": "Distinct"
    },
    "right": 10
  }
  
  // Elenda, Saint of Dusk's second condition: 10 or more above your starting life.
  {
    "if": "Compare",
    "left": {
      "value": "Arithmetic",
      "op": "Sub",
      "left": {"value": "Player", "who": "You", "quantity": "LifeTotal"},
      "right": {"value": "Player", "who": "You", "quantity": "StartingLife"}
    },
    "op": "Ge",
    "right": 10
  }
  ```

  - **Object reads.** `{"value": "Objects", "of": <selector>}`
    (`EffectValue::Objects`) counts the objects an `ObjectSelector` names
    (`Each`, `Zone`, `Matching`, etc.). To count permanents you own that an
    opponent controls, give the battlefield clause
    `"whose": {"owned_by": "You", "controlled_by": "Opponent"}`
    ([Object clauses](#object-clauses)). Setting `"of": "Moved"` counts
    committed moves. A filtered `Moved` count and a `Moved` property read both
    consider battlefield departures using last known information and other live
    arrivals using their current characteristics. A sacrificed token can
    count even after it ceases to exist, and a departing card and its successor
    count once. A count qualified by `in_zone` checks arrivals still in that
    zone. `{"value": "Property", "of": <selector>, "property": ..., "aggregate": ...}`
    (`EffectValue::Property`, omitting `"aggregate"` for the default `"Sum"`)
    reads a scalar property (`Power`, `Toughness`,
    `ManaValue`, `ManaSpent`, `Counters(kind)`) or set property (`Colors`,
    `BasicLandTypes`, `CardTypes`, `Subtypes(category)`, `Keywords`) and folds
    the selected objects with `Aggregate::{Sum, Max, Min, Distinct, MostCommon}`.
    For a set property, `Sum`, `Max` and `Min` use each object's set size.
    `Distinct` counts different members and `MostCommon` counts the objects
    that share the most common member. Both count Changeling toward every
    creature type per CR 205.3m. An empty selection gives `0`.
    Single-object reads (`"This"`, `{"select": "Target", ...}`, `"Triggering"`,
    `"Attached"`, `{"Paid": ...}`) use the same `EffectValue::Property` path
    with the default `Sum` aggregate.
    Exact source, target, triggering object and payment properties can read
    last known information after departure.
  - **Player and event reads.** `{"value": "Player", "who": ..., "quantity": ...}`
    (`EffectValue::Player`) sums a `PlayerQuantity` (`LifeTotal`,
    `StartingLife`, `CardsInHand`, `CardsInLibrary`, `CardsInGraveyard`,
    `TurnsTaken`, or `Speed`) over the selected players.
    `EffectValue::TurnHistory` aggregates a `TurnCount` (such as cards drawn,
    life gained, noncombat damage taken, or creatures that died) over the
    selected players in the current or preceding turn. Two controller
    turn-history counts read object records directly:
    - `{"value": "AttackedThisTurn"}` (`EffectValue::AttackedThisTurn`, adding
      `CardPredicate` fields such as `"subtype": "Merfolk"` to filter) counts
      distinct creatures you declared as attackers this turn (CR 508.1a, 508.4),
      including attackers that later left the battlefield or phased out. Omit
      predicate fields for every declared attacker (as on Search Party Captain's
      cost reduction and Wedding Announcement's end-step `Compare` check).
    - `{"value": "PermanentsEnteredThisTurn", "predicate": {"card_type": "Creature"}}`
      (`EffectValue::PermanentsEnteredThisTurn`, with optional `"another": true`
      to exclude the source appearance) counts matching permanents that entered
      under your control this turn, including ones that later left. Pair it with
      `Condition::Compare` (`"op": "Ge"`) for thresholds such as Spider-UK's
      end-step trigger.

    Resolution-frame reads
    (`X`, `TargetDivision`, `TriggeringAmount`, `ExcessDamage`,
    `LifeLostThisWay`, `CardsDrawnThisWay`, `StationAmount`, `ManaSpentToCast`,
    `ColorsSpentToCast`, `SpellsCastBeforeTriggering(predicate)`) remain flat
    variants. `TriggeringAmount` binds the amount from damage (including
    `DealsDamage { per: Batch }` totals), life-gain, life-loss, and
    counter-placement triggers (for example, Earth Kingdom General gains
    `TriggeringAmount` life for the +1/+1 counters placed), leaving `X`
    strictly for CR 107.3 X and explicit `CreateDelayedTrigger::x` captures.
    Morbid checks whether `TurnCount::CreaturesDied` summed over
    `EachPlayer` this turn is at least 1.
  - **Arithmetic and clamping.** `{"value": "Arithmetic", "op": ..., "left": ..., "right": ...}`
    (`EffectValue::Arithmetic` with
    `ArithmeticOp::{Add, Sub, Mul, DivDown, DivUp, Min, Max, Pow}`) composes values
    and bare integers (`EffectValue::Fixed`). Evaluation
    uses 64-bit signed arithmetic clamped to `i32`; `DivDown` floors toward
    negative infinity (CR 107.1a), `DivUp` rounds up, and both return `0` when
    the divisor is zero or negative. `Pow` returns `0` for a negative exponent
    and saturates on overflow. Negative intermediate values stay signed
    through arithmetic and comparisons (CR 107.1b); floor at zero explicitly
    with `{"value": "Arithmetic", "op": "Max", "left": ..., "right": 0}` where
    the card or rule requires it.
  - **Evaluation contexts.** One evaluator (`managym/src/flow/value.rs`) serves
    resolution, continuous-effect layers and static/cost checks, while each
    context answers only the reads meaningful there: resolution-only reads
    (`X`, `Target`, `Paid`, etc.) exist during resolution, and
    `ObjectSelector::Affected` reads the modified object inside continuous
    effects only. An off-battlefield characteristic-defining ability can
    read the affected printing while counting objects in the game.
    Spell discounts, damage replacement amounts, replacement `ActiveIf`
    conditions, and `TriggerCondition::While` conditions can read their source.
    Intervening-if conditions can also read the triggering event.
    The catalog test checks the bindings at known value and condition slots
    and reports unclassified composed value slots by JSON pointer. The
    evaluator asserts in debug builds when a binding is unavailable and
    yields zero in release builds. A delayed trigger created after its source
    has already left freezes the departing source's properties to last known
    information. Other terms in the expression still read at resolution, as
    do the source's properties when it stays live. Ability descriptions and
    learning tokens derive compositionally from one template per piece, so
    new combinations need no new variant.
- A state trigger (CR 603.8) tests a condition on its source at committed
  event boundaries (including zero-counter conditions such as Dark Depths via
  `State(Compare)`). It can fire again after its previous occurrence leaves
  the stack. Emperor Crocodile triggers when its controller has no other
  creatures.

  ```json
  {
    "State": {
      "if": "Compare",
      "left": {
        "value": "Objects",
        "of": {
          "select": "Each",
          "clause": {
            "zones": ["Battlefield"],
            "whose": {"controlled_by": "You"},
            "card_type": "Creature"
          },
          "except": "This"
        }
      },
      "op": "Eq",
      "right": 0
    }
  }
  ```

  When Airbender Ascension exiles your only other creature and returns it,
  Crocodile triggers while the creature is in exile. You put the sacrifice
  ability on the stack after the creature returns. The same timing applies to
  granted abilities. Blinking Olivia, Crimson Bride can trigger her reanimated
  creature's exile ability while Olivia is away.
- Learning tokens derive from the same definition
  ([`managym/src/cards/tokens.rs`](../managym/src/cards/tokens.rs)), so the
  policy can read what a card does and a new variant reaches the model without
  a vocabulary edit.
- The world's card pool is every defined card. Known rules bugs are tracked as
  Tasks and don't revoke a card's playability, so playable doesn't mean
  bug-free.
- Each definition lives in the set file of its first printing
  (`managym/cards/data/<set>.json`) and carries that printing's Scryfall id.
  Run `cargo test` in `managym/` to cover the default workspace members.
- Tokens are not cards. A token is a `TokenDefinition` in
  [`managym/cards/data/tokens.json`](../managym/cards/data/tokens.json), in its own
  catalog under `token.*` keys: a key, an optional Scryfall id and the same
  `PrintedCharacteristics`. Effects name the token by key, so tokens that
  share a printed name stay distinct:

  ```json
  {"effect": "CreateToken", "token": "token.spirit", "count": 1}
  ```

  A token carries the Scryfall id of its first token printing, or none when it
  was never printed. Tokens are never deck entries or part of the card pool.
- The engine registers each card, back face and token as one
  `ObjectDefinition`, the row a `CardDefId` names: its identity, its
  `PrintedCharacteristics` and whether it is a token. Token status is not a
  printed characteristic, so copy effects copy `printed` and never token
  status; a token copy of a card is a token because it was created as one.

### Predicates

A card predicate filters candidates for triggers, targets, static effects and
zone queries. All populated fields must match. A nonempty `any_of` requires at
least one matching child. Each child of `none_of` must fail.
[CardPredicate](../managym/state/src/predicate.rs)

```jsonc
// Valkyrie's Call: "nontoken, non-Angel creature"
{
  "none_of": [{"token": true}, {"subtype": "Angel"}],
  "card_type": "Creature"
}

// Compound exclusion: "not a flying creature" -> !(creature && flying)
{
  "none_of": [{"keyword": "flying", "card_type": "Creature"}]
}
```

Common exclusions write `"none_of"` with a single child — `{"card_type": "Land"}`,
`{"card_type": "Creature"}`, `{"token": true}`, `{"supertype": "Basic"}`, or
`{"supertype": "Legendary"}` — and combine with positive fields such as
`"card_type": "Land"` for a nonbasic land. Academy describes simple exclusions
using phrases such as “nontoken” and “without flying” and renders compound
exclusions as “not (…)”.

Namor the Sub-Mariner uses this mana-symbol predicate on noncreature spells.

```json
{
  "has_mana_symbol": "Blue",
  "none_of": [{"card_type": "Creature"}]
}
```

Like `ObjectProperty::ManaSymbols`, this counts blue symbols in the mana cost,
including hybrid and Phyrexian symbols. A colorless spell costing `{1}{U}`
qualifies. A blue spell costing `{1}`, a card without a cost, and a departed
permanent all have a count of zero for this predicate.

`CardPredicate.has_x_in_mana_cost` tests the object's applicable mana cost,
not what was paid or the value chosen for X. A spell cast for X = 0 still
matches, and X in an additional cost does not count. To read the chosen
number from a cast trigger, use `ObjectSelector::Triggering` with
`ObjectProperty::AnnouncedX`. It reads the live spell or, if the spell has
left the stack, its last known X (CR 608.2h).

Use `SourceRelation` to compare a candidate with the asking ability's source.

```jsonc
// Banner of Kinship: "creatures you control of the chosen type"
{"source_relation": "ChosenSubtype", "card_type": "Creature"}

// Phoenix Fleet Airship: "permanents named Phoenix Fleet Airship"
{"source_relation": "Namesake"}
```

Every engine matching verb takes an `Asker` that identifies the source context.

```rust
game.object_matches_predicate(candidate, predicate, Asker::Source(source));
game.permanent_matches_predicate(permanent, predicate, Asker::Frame(frame));
game.object_matches_predicate(candidate, &CardPredicate::creature(), Asker::Rules);
```

- `Source` names the exact source appearance. `Entering` also supplies its
  prospective entry choice. `Frame` reads the exact source of a resolving
  ability and keeps that identity across offers and submission.
- The source's effective name comes from the current layer context or its last
  known information. A live or prospective source can supply an entry choice.
  A source with no choice fails the chosen-value check. An unnamed source fails
  the namesake check.
- `Rules` identifies an engine-built predicate. `SourceNotKept` identifies
  an authored predicate evaluated without a retained source.
  Use `Asker::if_present` when the source may be unavailable during play.
  The catalog audit rejects source relations in slots that can run without it.
  [Catalog audit](../managym/cards/tests/cards/definitions.rs)
- `CardPredicate::matches` checks the whole predicate, including
  `any_of` and `none_of`, before matching. A missing required source triggers a
  debug assertion and fails the entire predicate in release builds.

### Object clauses

An [`ObjectClause`](../managym/state/src/ability.rs) selects card objects by
zone, owner, controller, and `CardPredicate`. An empty clause matches nothing.
The same clause can describe four instructions.

In authoring JSON, `ObjectClause.any_of` is written `any_clause_of`, so it
cannot collide with `CardPredicate.any_of` flattened into the same object.

```jsonc
// Target: ObjectClause flattens beside "select": "Target"
{
  "select": "Target",
  "zones": ["Battlefield"],
  "whose": {"controlled_by": "Opponent"},
  "card_type": "Creature"
}

// Chosen: nested under "clause"
{
  "select": "Chosen",
  "clause": {
    "zones": ["Battlefield"],
    "whose": {"controlled_by": "Opponent"},
    "card_type": "Creature"
  }
}

// Each: nested under "clause"
{
  "select": "Each",
  "clause": {
    "zones": ["Battlefield"],
    "whose": {"controlled_by": "Opponent"},
    "card_type": "Creature"
  }
}

// EntryCopyScope::This: wrapped under "This"
{
  "This": {
    "zones": ["Battlefield"],
    "whose": {"controlled_by": "Opponent"},
    "card_type": "Creature"
  }
}
```

Only `Target` checks hexproof, shroud, and protection from targeting. Choosing
a creature, affecting each creature, or choosing a copy model can include an
opponent's hexproof creature. Only targeting can trigger ward.

Programs omit `whose` when any owner and controller match. `Whose` reads
“you” as the source's controller for targets and replacement effects, the
acting frame's controller for choices and batches, and the entering
permanent's controller for copy models. A single branch can admit several
zones. Use flat alternatives when the restrictions differ, as when a
graveyard card has an owner but no controller (CR 109.4).

```json
{
  "any_clause_of": [
    {"zones": ["Battlefield"], "whose": {"controlled_by": "You"}, "card_type": "Creature"},
    {"zones": ["Graveyard"], "whose": {"owned_by": "You"}, "card_type": "Creature"}
  ]
}
```

`Chosen` and `EntryCopyScope::This` use battlefield clauses (for "choose a
permanent you control", set `"zones": ["Battlefield"]` and
`"whose": {"controlled_by": "You"}`, adding `"except": "This"` for "another").
`Each` can also visit graveyards and exile (for matching cards in a player's
graveyard, set `"zones": ["Graveyard"]` and `"whose": {"owned_by": ...}`).
A `BoundController` narrows the battlefield matches to
permanents controlled by the target player, the chosen player, or a player
dealt combat damage by the source this turn. Cards in graveyards and exile
have no controller and cannot match that restriction.
[Catalog zone checks](../managym/cards/tests/cards/definitions.rs)

### Player selectors in object slots

Use `ObjectSelector::Players(who)` for non-targeted players in
`AddCounterOfEachKind`, `ApplyContinuous`, `DealDamage`, and
`PutCounters`. Painlands use `{"Players": "You"}` in their mana abilities.
Lightning, Army of One uses `Players(TriggeringPlayer)` for its damage
replacement. Fynn, the Fangbearer uses the same selector to put two poison
counters on the player dealt combat damage by a deathtouch creature. An empty
selection affects nobody. Object-only verbs ignore player recipients.
[Lightning definition](../managym/cards/data/fin.json) · [Fynn definition](../managym/cards/data/khm.json)

Use `ObjectSelector::Target` or `ObjectSelector::ClauseTarget(i)` for
targeted players so divided damage and counters read each chosen slot.
A union includes each recipient once. `Condition::CountersPut` records whether
`PutCounters` placed any counters on a permanent or player.

```json
{
  "effect": "DealDamage",
  "amount": 2,
  "what": {
    "Union": [
      {
        "select": "Each",
        "clause": {"zones": ["Battlefield"], "card_type": "Creature"}
      },
      {"Players": "EachPlayer"}
    ]
  }
}
```

Omitting `"by"` on `Effect::DealDamage` lets the resolving source deal the
damage even if it has left the battlefield (CR 608.2h, 113.7a). Set `"by"` when
another object deals the damage, such as the creature that triggered an
Equipment's ability. [Catalog checks](../managym/cards/tests/cards/definitions.rs)

Player-only verbs select their player(s) directly through a `PlayerSelector`
rather than `ObjectSelector` or a bare `TargetSpec` — including `ControlPlayer`,
`Discard`, `DiscardHand`, `DrawCards`, `EachPlayerChooses`, `ExileLinked`,
`LoseLife`, `MillCards`, `NameAndExileFromTargetPlayer`, and
`RevealHandDiscardChosen`. Targeted selectors infer their `TargetRequirement`
automatically, so cards need no `Effect::TargetClause` wrapper for a single
plain player target.

Three discard verbs cover hand-to-graveyard discards:

- `Effect::Discard { who, count }` prompts for plain discards (omit `"who"` for
  `"You"` and `"count"` for `1`).
- `Effect::DiscardCards { what }` discards already-selected cards inside
  `SelectCards` or `EachPlayerChooses` from a hand — optional, filtered,
  up-to-N, random, or revealed-hand choices. Resolution keeps only objects
  currently in a hand (CR 701.9a) and ignores non-hand objects.
- `Effect::DiscardHand { who }` discards every selected player's hand together
  in one simultaneous event.

All three bind their committed discards to `ObjectSelector::CardsThisWay`
(including cards redirected by a graveyard replacement) and never write `Moved`.
Because `SelectCards` skips `effects` when nothing is selected, optional
follow-ups sit directly after `DiscardCards` without an `If(Condition::Moved)`
wrapper, and counted follow-ups read `CardsThisWay`:

```jsonc
// Greasewrench Goblin: discard up to two cards, then draw that many cards.
{
  "effect": "SelectCards",
  "from": {"Zone": "Hand"},
  "max": 2,
  "effects": [
    {"effect": "DiscardCards", "what": "Selected"},
    {"effect": "DrawCards", "count": {"value": "Objects", "of": "CardsThisWay"}}
  ]
}
```

```jsonc
// Dragon Mage: each player discards their hand in one simultaneous event,
// then draws seven cards.
{"effect": "DiscardHand", "who": "EachPlayer"}
{"effect": "DrawCards", "who": "EachPlayer", "count": 7}
```

`Selected` is bound only inside the selecting effect's `effects`; a later sibling
reads nothing. For "do X; if you can't, do Y", branch on the candidates first
(`If` over a `Matching` selector, selecting in `otherwise`), as Borg Cube does.

When `Effect::Move` puts an object onto the battlefield under a specific
player's control, set `"under"` to an `EntersUnder` value (CR 108.3, 110.2):
omit `"under"` for the resolving controller (catalog checks reject
`EntersUnder::Player(You)`), write `"under": "Owner"` (`EntersUnder::Owner`)
for the card's owner, or write `"under": {"Player": <PlayerSelector>}` for
another player:

```jsonc
// Zuko, Conflicted: returns the exiled card under an opponent's control.
{"effect": "Move", "what": "Moved", "to": "Battlefield", "under": {"Player": "EachOpponent"}}
```

```jsonc
// Dispossess: infers one opponent target from `player`; if that target is
// absent on resolution, no card-naming prompt opens and nothing happens.
{
  "effect": "NameAndExileFromTargetPlayer",
  "player": {"Target": {"players": "Opponent"}},
  "artifact_only": true
}
```

Single-player verbs (`RevealHandDiscardChosen`, `ExileLinked`,
`NameAndExileFromTargetPlayer`, `SearchAndExileNamed`, `ShuffleIntoLibrary`,
`GainControl`, and `ExchangeLifeTotals`) act only when the selector resolves to
one player; an empty or multi-player selection does nothing. Multi-player verbs
act in APNAP order: `EachPlayerChooses` takes `PlayerSelector::EachPlayer` for
every player (omitted in serialized tokens) and rotates the controller first
when `starting_with_you` is set. Omit `"player"` on `Effect::MillCards` for
self-mill (`"You"` is the default). For
Overture, the same opponent selector identifies both who mills and whose
library determines the count.
[Dispossess definition](../managym/cards/data/akh.json) · [Overture definition](../managym/cards/data/fin.json)

To read another player's zone or top library cards in an object slot, use
`ObjectSelector::ZoneOf { player, zone }` or
`ObjectSelector::LibraryTopOf { player, count }`. Both follow the same
single-player contract: they resolve only when `player` selects one player (an
absent or multi-player selection selects no cards), infer a `TargetRequirement`
from `PlayerSelector::Target`, and validate `PlayerSelector::TargetClause(i)`
against an earlier clause's player target. Keep `ObjectSelector::Zone(zone)`
and `ObjectSelector::LibraryTop(count)` for the controller's own zones; catalog
checks reject `PlayerSelector::You` inside `ZoneOf` and `LibraryTopOf`.

```jsonc
// Angel of Finality: infers one player target from `player`; on resolution,
// exiles every card in that player's graveyard, or selects nothing if the
// target is absent.
{
  "effect": "Move",
  "what": {
    "select": "ZoneOf",
    "player": {"Target": {"players": "AnyPlayer"}},
    "zone": "Graveyard"
  },
  "to": "Exile"
}
```

[Angel of Finality definition](../managym/cards/data/c13.json) · [Cloak and Dagger, Entwined definition](../managym/cards/data/msh.json)

Historical checkpoints map `ObjectSelector::You` and
`ObjectSelector::TriggeringPlayer` to `ObjectSelector::Players`, and map
`ObjectSelector::TargetPlayersZone` and `ObjectSelector::ClausePlayersZone`
(both variant and structure tokens) to `ObjectSelector::ZoneOf`. The variant
and structure tokens for `Effect::DealDamageToPlayer` map to their
`Effect::DealDamage` counterparts, and those for `Effect::GivePlayerCounters`
map to `Effect::PutCounters`, each preserving a previously learned successor
row. Likewise, `TriggerCondition::ActiveIf` and
`TriggerCondition::WhileSourceAttacking` map to `TriggerCondition::While`,
`Effect::Modal` maps to `Effect::ChooseOne`, `TriggerProgram::Modes` and
`Effect::TriggerModes` map to `Program::Modes`, and `PlayerSelector::Owner`
maps to `EntersUnder::Owner`. [Token renames](../managym/src/cards/token_renames.rs)

### Conditions

| Condition | Rules meaning |
| --- | --- |
| `AttachedTo { attachment, host, predicate }` | At least one selected attachment is attached to a permanent matching both `host` and `predicate`. Set `"attachment": "This"` when the source itself is the attachment. |
| `Compare` over `EffectValue::TurnHistory` | Compare a `TurnHistory` value against a threshold (`"op": "Ge"`) for player totals such as `NoncombatDamageTaken` (omitting `"turn"` for `ThisTurn` and `"aggregate"` for `Sum`). `SourceDealtCombatDamage` tracks the source's battlefield incarnation. `DealtCombatDamageBy` filters this turn's combat hits by their source at the time of damage. |
| `PermanentEnteredThisTurn(predicate)` | Checks whether at least one matching permanent entered under your control this turn. The land-only predicate checks whether it entered as a land; other predicates use its current characteristics or last known information after departure. For a count threshold (such as two or more creatures), use `Condition::Compare` over `EffectValue::PermanentsEnteredThisTurn`. |
| `PermanentLeftThisTurn` and `WarpedThisTurn` | For Void, use `AnyPlayer` on both reads and require a nonland departure or a committed Warp cast. Use last battlefield characteristics for the departure. Phasing doesn't count, and countering a warped spell doesn't undo the cast. Use an intervening condition on end-step triggers a price-lock condition on cost reductions, and a resolution condition on spell effects. |
| `AttackedThisTurn(predicate)` | Checks whether you declared a matching attacker this turn. Write `{"if": "AttackedThisTurn"}` (omitting default predicate fields) for unrestricted raid. For a count threshold (such as two or more attackers), use `Condition::Compare` over `EffectValue::AttackedThisTurn`. |
| `TargetMatches { whose, another, predicate }` | Checks the primary permanent target using its last known information after departure. `another` excludes the exact source object (CR 400.7). Omit `"whose"` or `"predicate"` when only one restriction applies. |

[Condition definitions](../managym/state/src/ability.rs) · [Checkpoint token mappings](../managym/src/cards/token_renames.rs)

### Source identity

Use `ObjectSelector::This` for the source of a spell or ability. Arcanis the
Omnipotent's activated ability returns Arcanis only if that permanent is still
on the battlefield and phased in at resolution (CR 400.7, 702.26b).

A trigger can follow its source to its immediate graveyard or exile arrival.
The matched event determines this when the trigger fires.

| Matched event | When the trigger follows its source |
| --- | --- |
| `Dies`, `LeavesTheBattlefield`, or `Sacrificed` | The source is among the objects that matched this occurrence (CR 400.7e). |
| The same events on `TriggerSubject::Attached` | The source was an Aura. Avatar Destiny can return to hand if it went to the graveyard with its enchanted creature or in the subsequent state-based actions (CR 400.7f, 704.5m). |
| Delayed `Leaves` | The watched object is the source, as with earthbend. |
| Delayed `Whenever` | Its matched condition qualifies under the same rules. |
| Reflexive `WhenYouDo` | The instruction it reacts to moved the source off the battlefield, as with Eden's self-sacrifice (CR 400.7e, 603.12). |

Each occurrence binds its source independently. Cemetery Desecrator's death
trigger excludes its own graveyard arrival with `Except::This`. Its entry
trigger can exile that same card if Desecrator dies in response. Its reflexive
trigger does not inherit the death trigger's binding. A second zone change ends
the link to the first arrival.

Use `Paid` for an exile cost and `Moved` or `Remembered` for an earlier
instruction (CR 400.7j). Reading a property of `This`, such as power, can
still use last known information after departure (CR 608.2h).

### Targets

Every targeting clause declares its [`TargetSpec`](../managym/state/src/ability.rs)
once. A spell or ability with one plain mandatory target declares it on the
first selector that reads it (`{"select": "Target", ...}`) and refers back with
`"Target"`. Any other clause uses `Effect::TargetClause`, and the selectors in
its scope carry no spec.

A `TargetClause` with no `effects` only declares its target. It leaves the
active clause alone, so a program written after its declarations reads the
first clause with bare `"Target"` and the others with `ClauseTarget(i)`
([`fdn.felling_blow`](../managym/cards/data/fdn.json)).

A `TargetSpec` can admit players, card
objects, and stack abilities. An `AbilityTarget` specifies a controller and
optional ability kind. `single_target` admits only spells or abilities with
exactly one target. For example, Consign to Memory can counter either a
triggered ability or a colorless spell.

```json
{
  "zones": ["Stack"],
  "none_of": [{"colors_any": ["White", "Blue", "Black", "Red", "Green"]}],
  "abilities": {"kind": "Triggered"}
}
```

Offers visit players and graveyards in seat order, then the stack newest first,
then permanents in battlefield order. An object matching several branches is
offered once. `not_cast_from_owners_hand` restricts the spell's casting origin.

The engine checks hexproof (CR 702.11), shroud (CR 702.18), and protection
from targeting (CR 702.16b) at announcement, on retargeting, and when
rechecking targets on resolution (CR 608.2b). Ward triggers when an opponent's
spell or ability targets the permanent (CR 702.21). An Aura entering without being cast can attach
to a hexproof or shrouded permanent. Protection still restricts what can
enchant it (CR 303.4, 702.16c).

`TargetRequirement` sets the count, dynamic bounds, division, and relations to
earlier clauses. A minimum of zero offers a decline. Alesha's reanimation
trigger bounds mana value by her power. The engine reads `max_mana_value`
at announcement, copying, retargeting, and resolution, using the bound
`X` and live power, last known battlefield power for a departed source, or
printed power for a pending spell. An arithmetic expression in the bound uses
the same property read. The division total is set at announcement and is not
recalculated at resolution. For a single target moved directly from a graveyard
to the battlefield, the ability description includes the bound in the move
instruction.

```json
{
  "effect": "TargetClause",
  "requirement": {
    "spec": {
      "zones": ["Graveyard"],
      "whose": {"owned_by": "You"},
      "card_type": "Creature"
    },
    "min": 1,
    "max": 1,
    "max_mana_value": {"value": "Property", "of": "This", "property": "Power"}
  },
  "effects": [
    {"effect": "Move", "what": "Target", "to": "Battlefield"}
  ]
}
```

An ability's target clause admits its own source whenever the source matches
`TargetSpec` and `TargetRequirement.another` is `false` (the default; CR 115,
602.2b). Set `"another": true` on `TargetRequirement` when the rules text says
"another target" or "other target". The flag excludes the source permanent or
card—and, when a departure-following trigger's source left the battlefield
(CR 400.7e, f), its immediate graveyard arrival—from priority availability,
target offers, retargeting (CR 115.7), and resolution re-validation (CR 608.2b).

```jsonc
// Deserter's Disciple: "Another target creature you control with power 2 or
// less can't be blocked this turn."
{
  "effect": "TargetClause",
  "requirement": {
    "spec": {
      "zones": ["Battlefield"],
      "whose": {"controlled_by": "You"},
      "card_type": "Creature",
      "max_power": 2
    },
    "min": 1,
    "max": 1,
    "another": true
  },
  "effects": [
    {
      "effect": "ApplyContinuous",
      "affected": "Target",
      "modification": {"Restriction": "CantBeBlocked"},
      "duration": "EndOfTurn"
    }
  ]
}
```

Set `TargetRequirement.division` to the amount a player divides among the
clause's targets (CR 601.2d, 602.2b). Each target receives at least one.
The engine assigns any forced shares before advancing to the next clause or
payment. Copies keep the amounts in slot order through retargeting.
At resolution, `EffectValue::TargetDivision` reads each legal recipient's
share. An illegal target loses its share.

Biogenic Upgrade divides three counters. With two targets, the player assigns
one or two to the first and the second gets the remainder. With one or three
targets, the split is forced. After placing the counters, the spell doubles
the +1/+1 counters on each legal target.
[Biogenic Upgrade definition](../managym/cards/data/rna.json)

| Object selector | Legal announced slots it reads |
| --- | --- |
| `Target` | First in the active clause |
| `Targets` | All in the active clause |
| `ClauseTarget(i)` | All in clause `i` |
| `AllTargets` | All across clauses |

A declined or wholly illegal clause selects nothing. `Except::Target`
excludes every present target of the active clause. Damage and counter
instructions evaluate their amounts per recipient. In those amounts, a
singular `Target` property reads the recipient when it belongs to the active
clause and the clause's first legal slot otherwise.

The `AttachedToEarlier` and `OwnedByEarlier` relations require a legal host
at resolution (CR 608.2b). If Fiery Annihilation's target creature gains
hexproof, its attached Equipment also becomes illegal. Witness the Future
applies the same rule to a player's graveyard cards. Retargeting emits
`PermanentTargeted` once for each permanent newly targeted by the whole
spell or ability (CR 115.7d).

Stack-object verbs select their spell or ability through an explicit
`what: ObjectSelector` field, inferring their target requirement from
`ObjectSelector::Target` so cards need no single-mode `Effect::TargetClause`
wrapper.

```jsonc
// Spell Pierce: infers one noncreature spell target from `what`; on resolution,
// prompts its controller to pay {2} or counters the spell, and does nothing if
// the target is absent or has left the stack.
{
  "effect": "CounterUnlessPays",
  "what": {
    "select": "Target",
    "zones": ["Stack"],
    "none_of": [{"card_type": "Creature"}]
  },
  "cost": {"Mana": "{2}"}
}
```

`Effect::Counter` counters every live stack spell or ability that `what` names
(including a triggering stack ability via `ObjectSelector::Triggering`).
`Effect::CounterUnlessPays`, `Effect::CopySpell`, and `Effect::ChangeTarget`
act only when `what` selects a single stack object; an absent, departed, or
multi-target selection does nothing (with `CopySpell` keeping last known
information when a triggering spell leaves the stack before copying). Ward
(`{"Ward": <cost>}` in `statics`, expanded at registration) uses
`Effect::CounterUnlessPays` with `"what": "Triggering"` rather than falling
back from empty targets, so its triggering-object read is visible to
`Effect::reads()` and a declined optional spell target never falls back to
trigger context.
[Spell Pierce definition](../managym/cards/data/zen.json) · [It'll Quench Ya! definition](../managym/cards/data/tla.json)

The catalog checks these authoring rules. [Catalog audit](../managym/cards/tests/cards/definitions.rs)

- Place `Effect::TargetClause` at the top level of a spell, ability, or selected
  mode. Use explicit clauses for multiple targets (such as
  [`fdn.felling_blow`](../managym/cards/data/fdn.json)), non-default
  requirements, or programs whose first target reader cannot declare inline
  (such as condition-first [`aer.fatal_push`](../managym/cards/data/aer.json),
  `EffectValue`-first programs, `Except::Target`, or
  `TargetController`/`TargetOwner`).
- Declare each clause's `TargetSpec` once per placement scope: no selector
  inside `Effect::TargetClause` may carry `Some(spec)`; an implicit scope
  carries at most one non-empty `TargetSpec` on its first target reader in
  program order (including readers inside `Condition` or `EffectValue`), and an
  Aura's `Attach { attachment: This, what }` carries the declaration. Nested
  `WhenYouDo`, `CreateDelayedTrigger`, `GrantTriggered`, `GrantActivated`,
  `GrantStatic`, and `TakeExtraTurn` start fresh placement scopes.
- `BoundController::TargetPlayer` implicitly declares `TargetSpec::player()`
  only when it is the scope's sole target reader; beside an inline declaration,
  that declaration must be a player spec and come first.
- Use target reads — including spec-less `"Target"`, `"Targets"`,
  `"TargetAndSameName"`, `PlayerSelector::Target(None)`, and
  `OwnerPutsIntoLibrary` without `target` — only in programs with a targeting
  clause in scope. Keep indexed reads within the placed clauses and outside
  `ForEachTarget`.
- At most one mandatory later clause may depend on an earlier one.
  A mandatory `DistinctFromEarlier` clause requires every earlier clause
  to have a minimum of at most one.
- `TargetRequirement.opponent_chooses` works on spells, triggered abilities,
  and activated abilities (CR 601.2c, 603.3d): the opponent chooses the target
  while target legality and "you" stay relative to the spell or ability's
  controller (CR 109.5, 702.11b).

### Static and entry scopes

A static ability's `StaticScope::Matching` selects battlefield permanents
by `CardPredicate` and `Whose`. The `another` flag excludes the source.
For “other Elves you control”, write
`{"Matching": {"whose": {"controlled_by": "You"}, "predicate": {"subtype": "Elf"}, "another": true}}`.
To include creatures you own even when an opponent controls them, write
`{"Matching": {"whose": {"owned_by": "You"}, "predicate": {"card_type": "Creature"}}}`.
Attachment, spell and combat relations have their own variants.
[Scope types](../managym/state/src/card.rs)

Entry replacements check the entering object's prospective controller and
characteristics (CR 614.12). Standalone “enters tapped” or “enters untapped” rules
use `ReplacementEffect::EntersTapped { on: EntryScope }` or
`ReplacementEffect::EntersUntapped { on: EntryScope }` rather than a static
ability:

```jsonc
// Unhallowed Phalanx: modifies its own entry (EntryScope::This).
{"replace": "EntersTapped", "on": "This"}

// Authority of the Consuls: opponents' creatures enter tapped.
{
  "replace": "EntersTapped",
  "on": {
    "Matching": {
      "whose": {"controlled_by": "Opponent"},
      "predicate": {"card_type": "Creature"}
    }
  }
}

// Radiant Restraints: creatures entering under the enchanted player enter tapped (CR 303.4).
{
  "replace": "EntersTapped",
  "on": {"EnchantedPlayer": {"card_type": "Creature"}}
}

// The Wandering Minstrel: lands you control enter untapped.
{
  "replace": "EntersUntapped",
  "on": {
    "Matching": {
      "whose": {"controlled_by": "You"},
      "predicate": {"card_type": "Land"}
    }
  }
}
```

With `"on": "This"` (`EntryScope::This`) the source modifies its own entry.
`ReplacementEffect::EntersAsCopy` takes its `EntryCopyScope` in `"on"` too:
`{"This": <clause>}` chooses a battlefield model matching that
[`ObjectClause`](#object-clauses) without targeting. For example, Copy
Artifact's replacement starts
`{"replace": "EntersAsCopy", "on": {"This": {"zones": ["Battlefield"], "card_type": "Artifact"}}}`.
With `EntryScope::Matching`, `EntryScope::EnchantedPlayer`, or
`EntryCopyScope::Matching`, the source functions only while already on the
battlefield. Orb of Dreams (`{"Matching": {}}`) therefore enters untapped itself
and taps every permanent entering after it, and Radiant Restraints taps only
creatures entering under the player it currently enchants (matching nothing if
unattached). Conditions and counts read “you” as the replacement source's
controller.

Giada, Font of Hope uses
`{"Matching": {"whose": {"controlled_by": "You"}, "predicate": {"subtype": "Angel"}}}`
to put counters on each entering Angel. Giada enters alone with zero counters,
and the next Angel you control enters with one. Essence of the Wild uses
`{"Matching": {"whose": {"controlled_by": "You"}, "predicate": {"card_type": "Creature"}}}`
in `EntersAsCopy` to make each creature entering under your control a copy of
Essence.

Slumbering Trudge uses `EntersWithCounters.tapped_if` to set tap state in the
same replacement, before any later counter modifier. A counter modifier checks
who controls the recipient (`controlled_by`, default `You`) separately from who
places the counters.
[Orb of Dreams](../managym/cards/data/bok.json) ·
[Authority of the Consuls](../managym/cards/data/kld.json) ·
[Radiant Restraints](../managym/cards/data/vow.json) ·
[The Wandering Minstrel](../managym/cards/data/fin.json) ·
[Giada](../managym/cards/data/psnc.json) ·
[Essence of the Wild](../managym/cards/data/isd.json)

### Graveyard replacements

`ReplacementEffect::GraveyardInstead { what: GraveyardMover, to: ReplacementZone }`
redirects objects that would be put into a graveyard (CR 400.6). Use
`GraveyardMover::Matching { whose, predicate, include_tokens }` for
battlefield permanents that redirect other objects — omitting `"include_tokens"`
matches cards only (`false` by default), and setting `"include_tokens": true`
opts tokens in only when the card's Oracle text says "card or token":

```jsonc
// Necrodominance: "If a card or token would be put into your graveyard from anywhere, exile it instead."
{
  "replace": "GraveyardInstead",
  "what": {
    "Matching": {"whose": {"owned_by": "You"}, "include_tokens": true}
  },
  "to": "Exile"
}

// Dryad Militant: "If an instant or sorcery card would be put into a graveyard from anywhere, exile it instead."
{
  "replace": "GraveyardInstead",
  "what": {
    "Matching": {"predicate": {"card_types_any": ["Instant", "Sorcery"]}}
  },
  "to": "Exile"
}
```

With Necrodominance on the battlefield, a card you discard or a token you own
that would go to your graveyard is exiled instead (so your token never dies,
CR 700.4), while an opponent's cards and tokens still reach their graveyard.
With Dryad Militant on the battlefield, an instant or sorcery card resolving,
countered, milled, or discarded is exiled instead, while tokens still die
normally and spell copies still cease to exist rather than being exiled
(CR 707.10a).

- `GraveyardMover::This` watches the source from any zone;
  `GraveyardMover::ThisPermanent` watches only while the source is on the
  battlefield.
- `GraveyardMover::Matching` functions from the battlefield and matches cards
  (`ObjectKind::Card`) by default, adding tokens (`ObjectKind::Token`) only
  when `include_tokens` is true, and always excluding spell copies (CR 707.10a)
  and emblems (CR 114.4).
- Ownership names the destination graveyard (CR 400.3). When `Whose` also
  restricts controller, a card in a zone without a controller (such as a hand
  or library) falls back to its owner (CR 108.4a).

Use `ReplacementEffect::ExileIfWouldDie` for a permanent's printed “would die,
exile it instead” watcher over other permanents (CR 700.4). While the source is
on the battlefield, `whose` checks the dying permanent's owner and controller.
Head of the Hunt uses `"predicate": {"card_type": "Creature"}` to include
opposing creature tokens. Its `then` creates a reflexive trigger only when the
creature reaches exile (CR 603.12). The Darkness Crystal excludes tokens with
`"none_of": [{"token": true}]`, links the exiled card to itself (CR 607.2a), and
grants life during the move (CR 614.6). For a duration-limited “if that
creature would die this turn, exile it instead” effect on the affected
permanent, wrap `{"replace": "GraveyardInstead", "what": "ThisPermanent", "to": "Exile"}`
in `Modification::Replacement`. For a destination-agnostic “if it would leave
the battlefield, exile it instead of putting it anywhere else” replacement
(such as unearth, CR 702.84a), wrap the unit variant
`ReplacementEffect::ExileInstead` in `Modification::Replacement`:

```jsonc
// Cityscape Leveler (unearth): "If it would leave the battlefield, exile it instead of putting it anywhere else."
{
  "effect": "ApplyContinuous",
  "affected": "Moved",
  "modification": {"Replacement": "ExileInstead"},
  "duration": "Indefinite"
}
```

The engine uses the same replacement for finality counters and stack-exit exile
(flashback, escape).

[Necrodominance](../managym/cards/data/mh3.json) · [Dryad Militant](../managym/cards/data/prtr.json) · [The Darkness Crystal](../managym/cards/data/fin.json) · [Head of the Hunt](../managym/cards/data/hob.json) · [Cityscape Leveler](../managym/cards/data/bro.json)

### Damage replacements

`ReplacementEffect::ModifyDamage` filters a proposed damage event by source,
recipient, and `kind` (`DamageKind`: `"Any"` omitted by default, `"Combat"`, or
`"Noncombat"`, matching `TriggerCondition::DealsDamage`) before applying its
transform (CR 614.1, 615.1). Twinflame Tyrant doubles all damage from sources
you control to opponents or their permanents, Diamond Weapon prevents combat
damage to itself, and Crystal Barricade prevents noncombat damage to your other
creatures:

```jsonc
// Twinflame Tyrant: doubles combat and noncombat damage ("kind" omitted = "Any").
{
  "replace": "ModifyDamage",
  "source": {
    "Matching": {"whose": {"controlled_by": "You"}}
  },
  "recipient": {
    "Matching": {
      "players": "Opponent",
      "whose": {"controlled_by": "Opponent"},
      "permanents": {}
    }
  },
  "transform": "Double"
}

// Diamond Weapon: "Prevent all combat damage that would be dealt to Diamond Weapon."
{
  "replace": "ModifyDamage",
  "source": {"Matching": {}},
  "recipient": "This",
  "kind": "Combat",
  "transform": "PreventAll"
}

// Crystal Barricade: "Prevent all noncombat damage that would be dealt to other creatures you control."
{
  "replace": "ModifyDamage",
  "source": {"Matching": {}},
  "recipient": {
    "Matching": {
      "whose": {"controlled_by": "You"},
      "permanents": {"card_type": "Creature"},
      "another": true
    }
  },
  "kind": "Noncombat",
  "transform": "PreventAll"
}
```

`"This"` (`DamageSource::This`) matches the replacement source. `"Attached"`
matches its current host. `DamageSource::Matching`
(`{"Matching": {"whose": ..., "predicate": ...}}`) reads ownership, control and
card characteristics the same way as a damage trigger, including last known
information for a departed permanent and the face a spell was cast as.

For damage recipients, `Actor` selects players and `Whose` independently
selects permanents by owner and controller. `another` excludes the replacement
source from the permanents. Crystal Barricade uses
`{"Matching": {"whose": {"controlled_by": "You"}, "permanents": {"card_type": "Creature"}, "another": true}}`
for other creatures you control. Ancient Adamantoise adds `"players": "You"`
alongside `"permanents": {}` and `"another": true` to include its controller and
other permanents they control. [Crystal Barricade and Twinflame Tyrant](../managym/cards/data/fdn.json) · [Ancient Adamantoise](../managym/cards/data/fin.json)

Player and creature protection both supply a `DamageTransform::PreventAll`
candidate (CR 702.16e). The affected player orders it with other damage
replacements (CR 616.1), including when a spell such as Teferi's Protection
grants protection. If you control Absolute Virtue and Ancient Adamantoise,
you can prevent an opponent's combat damage to you or redirect it to
Adamantoise. If the attacker has lifelink, its controller gains life only when
the damage is redirected. When damage can't be prevented (CR 615.12), Adamantoise redirects
it without a choice between the two abilities. When several `PreventAll`
effects apply, the first represents them in the choice and applies automatically
if it is the only option. [Absolute Virtue and Ancient Adamantoise](../managym/cards/data/fin.json) · [Teferi's Protection](../managym/cards/data/c17.json)

### Skip replacements

`ReplacementEffect::Skip { who, what }` skips a step (`{"Step": <TurnStep>}`),
every combat phase (`"CombatPhases"`), or an extra turn (`"ExtraTurn"`) for a
matching player (CR 614.1b, 614.10, 500.11). Printed skip abilities live in
`replacement_effects`; spell and ability skip effects wrap the same
`ReplacementEffect::Skip` in `Modification::Replacement` on the affected player:

```jsonc
// Necrodominance: "Skip your draw step."
{"replace": "Skip", "who": "You", "what": {"Step": "Draw"}}

// Trouble in Pairs: "If an opponent would begin an extra turn, that player skips that turn instead."
{"replace": "Skip", "who": "Opponent", "what": "ExtraTurn"}

// Empty City Ruse: "Target opponent skips all combat phases of their next turn."
{
  "effect": "ApplyContinuous",
  "affected": {"select": "Target", "players": "Opponent"},
  "modification": {
    "Replacement": {"replace": "Skip", "who": "You", "what": "CombatPhases"}
  },
  "duration": "Indefinite"
}
```

A skipped step, phase, or extra turn never begins: no turn-based actions,
beginning-of-step triggers, or priority windows occur in it (CR 500.11). On turn
1, the starting player's draw step is skipped the same way by rule (CR 103.8a),
so passing on an empty stack in turn 1's upkeep advances directly to the
precombat main phase (`step_after_passes` reports `PRECOMBAT_MAIN_STEP`).

- `who` is evaluated relative to the source's controller on a printed replacement
  and relative to the affected player on a player-attached
  `Modification::Replacement` record (so Empty City Ruse writes `"who": "You"`
  on its target opponent).
- A `Skip { what: CombatPhases, .. }` record retires during the affected
  player's cleanup step, skipping any additional combat phases on that turn as
  well.
- `{"Step": "Combat"}` skips only the beginning-of-combat step; use
  `"CombatPhases"` to skip entire combat phases.

[Necrodominance](../managym/cards/data/mh3.json) · [Trouble in Pairs](../managym/cards/data/mkc.json) · [Empty City Ruse](../managym/cards/data/ptk.json)

### Duplicate replacement folding

When several identical commutative replacements apply to the same proposed event,
the first copy represents the group before `Decision::OrderReplacement` is built.
If only one option remains after folding, it applies automatically and the
remaining copies apply in later rounds while the event still qualifies. Two
Twinflame Tyrants turn 2 damage into 8, two Daunting Defenders reduce 3 damage
to a Cleric you control to 1, two fixed `+1` damage replacements (such as
non-legendary copies of Tomik, Izzet Sparkmage) turn 2 noncombat damage into 4,
two Angels of Vitality turn 2 life gained into 4, two Anointed Processions
create 4 tokens instead of 1, Doubling Season plus The Earth Crystal put
4 +1/+1 counters on a creature from an effect, and two non-legendary copies of
The Water Crystal turn an opponent's mill 2 into mill 10 — all with no prompt.
Genuine non-commuting choices still appear: two Angels of Vitality with The Wind
Crystal offer two initial choices instead of three and preserve all three
outcomes (6, 7, and 8 life from a 2-life gain), two Doubling Seasons with Quina,
Qu Gourmet still prompt between multiplying and adding a Frog token, and two
non-legendary copies of The Water Crystal with a mill doubler (`*2`) offer one
`+4` and one `*2` so the milling player can still choose 12, 16, or 20 milled
cards from a mill 2.

| Event | Folding rule | Pool guard and key |
| --- | --- | --- |
| `ProposedEvent::Damage` | `PreventAll`, `Double`, equal `Prevent(n)`, and equal `DamageTransform::Add(EffectValue::Fixed(n))` (keyed on `n.max(0)`). | Every eligible candidate must be `ModifyDamage`. `PreventAll` folds even when a redirect is available; `Double`, `Prevent(n)`, and fixed `Add` fold only when no unapplied redirect (`RedirectToSource` or `RedirectToAttached`) is in the pool, because changing the recipient can change which effects still apply (folding resumes once the redirect applies). Dynamic `Add(EffectValue::*)` and other damage transforms never fold. |
| `ProposedEvent::LifeChange` | Equal `ModifyLifeGain` candidates. | Every eligible candidate must be `ModifyLifeGain`; keyed on `(multiplier, additional)`. |
| `ProposedEvent::CreateTokens` | Equal `MultiplyTokens` candidates. | Every eligible candidate must be `MultiplyTokens`, `AddTokens`, or a mandatory `ReplaceTokenCreation` naming a registered token; keyed on `multiplier.max(0)`. `AddTokens` and `ReplaceTokenCreation` never fold. |
| `ProposedEvent::CounterChange`, battlefield `ProposedEvent::ZoneMove` | Equal `ModifyCounters` candidates (on entry, after non-counter entry replacements finish per CR 616.1g). | Every eligible candidate must be `ModifyCounters`; keyed on `(multiplier, additional)` when one counter kind is affected. On `CounterChange` from a cost or turn action, round 1 still folds equal `effects_only: false` copies: applying one marks the event replaced so round 2 collects any newly applicable `effects_only: true` replacement (such as Doubling Season) alongside the remaining copy. On a `ZoneMove` placing more than one positive counter kind, `kind: Option<CounterKind>` joins the key so a wildcard modifier (`kind: None`) stays separate from a single-kind modifier (`kind: Some(k)`). |
| `ProposedEvent::Mill` | Equal `ModifyMill` candidates. | Every eligible candidate must be `ModifyMill`; keyed on `(multiplier, additional)`. |

Distinct parameters (such as `+1` with `+2`, or `*2` with `*3`) and all other
replacement variants stay unfolded. Differential conformance inspects every raw
candidate before filtering or folding. [Daunting Defender](../managym/cards/data/ons.json) ·
[Tomik, Izzet Sparkmage](../managym/cards/data/fra.json) · [Angel of Vitality](../managym/cards/data/m20.json) ·
[Anointed Procession](../managym/cards/data/akh.json) · [Doubling Season](../managym/cards/data/rav.json) ·
[The Earth Crystal, The Water Crystal, The Wind Crystal, and Quina, Qu Gourmet](../managym/cards/data/fin.json)

### Continuous restrictions, replacements, and player statics

A temporary restriction or replacement applies from its holder. For Fleeting
Flight, `DamageRecipient::This` is the protected creature, even if it loses
all abilities. For Lightning, Army of One and Empty City Ruse, `Actor::You` is
the player affected by the damage-doubling or skip record.
[Fleeting Flight](../managym/cards/data/fdn.json) · [Lightning, Army of One](../managym/cards/data/fin.json) · [Empty City Ruse](../managym/cards/data/ptk.json)

| Rule kind | Printed / static form | Duration-limited continuous form |
| --- | --- | --- |
| Permanent restriction | `{"static": "Restriction", "scope": ..., "kind": ..., "unless": ...}` (`StaticAbility::Restriction`) | `Modification::Restriction(kind)` |
| Filtered block restriction | `{"BlockRestriction": {"CantBlock" \| "CantBeBlockedBy": <predicate>}}` (`StaticAbility::BlockRestriction`) | `Modification::BlockRestriction(restriction)` |
| Creature rule (defender, damage stat, crew/saddle/station) | `{"static": "CreatureRule", "scope": ..., "rule": ..., "condition": ...}` (`StaticAbility::CreatureRule`) | `Modification::CreatureRule(rule)` on a player |
| Replacement or prevention | Damage, graveyard, tokens, skips, and battlefield entry through `PrintedCharacteristics.replacement_effects` | Damage, graveyard, departure exile (`ExileInstead`), tokens, skips, and own-entry counters through `Modification::Replacement(Box<ReplacementEffect>)` |
| Player rule | `{"static": "PlayerHas", "who": ..., "modification": ..., "condition": ...}` (omit `"who"` for `"You"`) | `Effect::ApplyContinuous` on `ObjectSelector::Players(...)` ([Player selectors](#player-selectors-in-object-slots)) |
| State-based action exemption (`LegendRule`, `ZeroLoyalty`) | `{"static": "Continuous", "scope": ..., "condition": ..., "modifications": [{"StateBasedActionDoesntApply": ...}]}` (Layer 6) | `Modification::StateBasedActionDoesntApply(action)` on a player or permanent |
| Stack-only "can't be countered" (CR 113.6b) | `"CantBeCountered"` (`StaticAbility::CantBeCountered`) | `{"GrantStatic": "CantBeCountered"}` (`Modification::GrantStatic`) |
| Protection (permanent or player, CR 702.16) | `{"Protection": <quality>}` on a permanent, or `PlayerHas` with `{"GrantStatic": {"Protection": <quality>}}` | `{"GrantStatic": {"Protection": <quality>}}` (`Modification::GrantStatic`) on a permanent or player |
| Condition required to cast this spell | `StaticAbility::CastOnlyIf(condition)` | — |

Put an “unless” clause directly in `StaticRestriction.unless`, as on Tiger-Dillo.
For “as long as,” negate the condition. Gutter Skulker's exception is
`"unless": {"Not": "SourceAttackingAlone"}`. A spell's own `CastOnlyIf`
takes a positive condition. Proft counts seven graveyard cards, excluding
itself with `Except::This` when cast from the graveyard. [Gutter Skulker](../managym/cards/data/vow.json) · [Tiger-Dillo](../managym/cards/data/tla.json) · [Proft](../managym/cards/data/fra.json)

Evaluate `PlayerHas.condition` from the source controller's perspective.
The `who` field selects the affected players. Yuriko uses `DuringCombat` with `AnyPlayer`.
Drannith Magistrate and Avatar's Wrath both use `Modification::CastOnlyFromHand`.
The Wrath applies it to `Players(PlayerSelector::EachOpponent)` for
`UntilYourNextTurn`. The player observation's `hand_only_until` names the
controller whose next turn ends that effect. Herald of Eternal Dawn grants
`Modification::CantLoseAndOpponentsCantWin` with
`{"static": "PlayerHas", "modification": "CantLoseAndOpponentsCantWin"}`.
A temporary grant uses the same modification with `Effect::ApplyContinuous` on
a player. Use `StaticAbility::Continuous` for modifications applied
in a layer. [Drannith Magistrate](../managym/cards/data/iko.json) · [Yuriko](../managym/cards/data/fra.json) · [Avatar's Wrath](../managym/cards/data/tla.json) · [Herald of Eternal Dawn](../managym/cards/data/fdn.json)

Player protection reuses `StaticAbility::Protection(SourceQuality)` through
`Modification::GrantStatic` — the same modification that grants protection to a
permanent (CR 702.16b, 702.16e, 702.16j–k):

```jsonc
// Absolute Virtue: "You have protection from each of your opponents."
{"static": "PlayerHas", "modification": {"GrantStatic": {"Protection": "Opponents"}}}

// Teferi's Protection: "Until your next turn, ... you gain protection from everything."
{
  "effect": "ApplyContinuous",
  "affected": {"Players": "You"},
  "modification": {"GrantStatic": {"Protection": "Everything"}},
  "duration": "UntilYourNextTurn"
}
```

Any `SourceQuality` tested against targeting sources (`Everything`, `Opponents`,
`Color`, `CardType`, or `Subtype`) blocks matching targeting, enchanting, and
damage to the protected player.

Functioning static player protection from a battlefield permanent or
command-zone emblem (`StaticAbility::PlayerHas` with
`Modification::GrantStatic(StaticAbility::Protection(_))`) projects into the
affected player's `effects` list (in timestamp order) and `shared_effects`
alongside resolved continuous-effect records. Because a static ability's effect
has no duration of its own (CR 611.3a), the projected entry carries
`duration: "Indefinite"` and the source permanent's or emblem's timestamp
(CR 613.7a). While you control Absolute Virtue (`P1`, definition `D1`),
`player.effects` holds `"GrantStatic"` with
`"You: protection from each opponent"`, Academy shows
`Protection from each opponent` on your player plate (and its accessible label),
and both seats' text observations list it under `SHARED CONTINUOUS EFFECTS` with
no duration prefix:

```text
Effect 1: protection from each opponent (from D1); timestamp rank 1; controller You; exact source P1 (Absolute Virtue); affects You (record 1).
```

The opponent's view prints the same line with `controller Opponent` and
`affects Opponent (record 1).`. Losing abilities (such as Witness Protection),
phasing out, or leaving the battlefield removes the entry; changing control
moves it to the new controller; a copy projects with the copied definition and
the copy permanent as its exact source. Other `StaticAbility::PlayerHas` statics
remain off the continuous-effects list.

Observations and Experience v1 use the inner rule's name as the entry's
`modification` key for `Modification::Restriction` and `Modification::Replacement`
(for example, `CantBeBlocked` or `ModifyDamage`). `Modification::GrantStatic`
entries (both resolved records and static player protection) keep `"GrantStatic"`
as their `modification` key and carry the granted static's tokens in
`effect.program`, so player and permanent protection share one token sequence
while `description` supplies the plain-text label for LLM observations and
Academy (for example, `"You: protection from everything"` or
`"You: protection from each opponent"`). The enum contract guards name
collisions, and the checkpoint vocabulary records historical names.
[Enum contract](../managym/state/src/effect.rs) · [Checkpoint names](../managym/src/cards/token_renames.rs) · [Absolute Virtue](../managym/cards/data/fin.json) · [Teferi's Protection](../managym/cards/data/c17.json)

### Play permissions

A static ability selects cards by scope. A resolving effect grants permission
to exact zone appearances (CR 400.7). Both use `PlayTerms` to describe which
faces qualify and how they can be played. [Permission types](../managym/state/src/permission.rs)

Cemetery Illuminator lets its controller cast one spell each turn from the
top of their library if it shares a card type with a card exiled with the
Illuminator (CR 607.2a).

```json
{
  "static": "PlayPermission",
  "from": {"scope": "LibraryTop", "owner": "You"},
  "who": "You",
  "limit": "OnceEachTurn",
  "terms": {
    "predicate": {"source_relation": "SharesCardTypeWithExiledWithSource"}
  }
}
```

For “you may play that card this turn”, grant permission to the moved object.
The predicate filters spells. Setting `play_lands` also admits land faces.

```json
{
  "effect": "GrantPlay",
  "what": "Moved",
  "until": "ThisTurn",
  "terms": {"play_lands": true}
}
```

- **Owner grants.** `"to_owner": true` on `GrantPlay` permits each card's
  owner instead of the resolving player, and turn-based durations count that
  owner's turns. [Suspend Aggression](../managym/cards/data/sos.json)
- **Selecting cards.** A static can select a zone by owner, the top card,
  cards exiled with a source or counter, or the card itself in a specific
  zone. Quilled Greatwurm uses `ThisCard(Graveyard)` and an additional cost
  of removing six counters from creatures its caster controls.
  `PaymentCost::RemoveCounters { kind: None, .. }` accepts any kind. The
  linked-exile predicate and shared-card-type count both read the distinct
  card types among the linked cards. Use `max_mana_value` for a dynamic
  mana-value cap and `condition` for a condition on the controller.
- **Alternative costs.** `PlayCost` names what replaces the mana cost.
  `PayLifeManaValue` (Inside Information) charges life equal to the face's
  mana value and no mana, so X is zero; additional costs and taxes such as
  Thalia's still apply. Observations mark such a grant `pay_life`.
  Warp uses a separate alternative-cost choice with the ordinary timing rules.
  Timeline Culler adds a life payment to its Warp price and opens that route
  from its graveyard. Tannuk supplies a hand-only choice, which can coexist
  with a card's own Warp price.
  A paid Warp cast schedules exile for the exact permanent it becomes. If that
  trigger exiles the permanent, the card's owner can cast that exile appearance
  on a later turn. The exile permission does not itself set an alternative cost.
- **Overlapping permissions.** For one face, unlimited statics that grant the
  same cost, timing, mana spending and stack departure share an offer. The
  first qualifying static supplies the route. Omnipresence and Omniscience
  together give Lightning Bolt one paid offer and one free offer. Limited
  permissions keep separate offers and track use by source appearance and
  ability slot, including the chosen permanent type for Muldrotha. Announced
  terms still apply if a payment sacrifices the permission's source.
- **Grant duration.** Turn-based grants expire at the applicable cleanup.
  Other grants last while the card remains in its zone or depend on a source
  permanent. Azula uses `ExileLinked` with `WhileControllingSource` to let
  its controller cast the exiled card during their turn with flash and mana
  of any type. Prepared follows the source's current controller.
  `WhileSourceFunctions` also requires a phased-in source with its abilities.
  `FaceDownExile` records who may look at an exiled card. Pair
  `{"effect": "Move", "face_down": true, "to": "Exile", "linked": "WithSource", ...}`
  with `{"effect": "MayLookAtWhileExiled", "what": "Moved", "viewer": ...}` —
  omitting `"viewer"` (default `"You"`) for Jacob Hauken or setting
  `"viewer": "SourceController"` for Hideaway. Hideaway grants
  access to the resolving player and each controller of that source while
  the card is exiled. Each viewer retains access if control changes or the
  source leaves (CR 702.75a, 406.3).
  [Comprehensive Rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)
- **Faces and costs.** `FrontOnly` excludes Adventures, Omens, back faces and
  cleaved or overloaded casts. `TransformedBack` admits the back face of a transforming
  card. Only `PlayCost::Normal` allows another alternative cost, including
  cleave (CR 118.9a). A card without a mana cost needs a payable alternative.
  A hand-only casting restriction still permits non-hand land plays.
- **Flash and land timing.** After Scout's Warning resolves, you can play
  Dryad Arbor whenever you have priority on your turn and a land play left,
  including in the end step or with a spell on the stack. At any timing, this
  special action spends a land play and the flash grant without using the stack
  (CR 702.8a, 305.1–3, 116.2a). Printed `Keyword::Flash` and
  `PlayTerms { play_lands: true, flash: true }` also allow land plays at instant
  timing. `StaticAbility::CastSpellsAsThoughFlash` applies only to spells
  (CR 305.9). [Scout's Warning and Dryad Arbor](../managym/cards/data/fut.json)
- **Printed keywords.** Write printed flashback, disturb, and mayhem as a
  `StaticAbility::PlayPermission` entry with `"from": {"ThisCard": "Graveyard"}`,
  `"who": "You"`, `"keyword"` (`"Flashback"`, `"Disturb"`, or `"Mayhem"`), and
  the full graveyard `PlayTerms` directly in `"terms"`: Flashback sets
  `"face": "FrontOnly"`, `"cost": {"Mana": ...}` (plus optional
  `"additional_costs"`), and `"leave_stack": "Exile"`; Disturb sets
  `"face": "TransformedBack"` and `"cost": {"Mana": ...}`; Mayhem sets
  `"predicate": {"discarded_this_turn": true}` with `"cost": {"Mana": ...}` for
  spells or `"play_lands": true` for lands. Storing the complete play terms in
  the definition exposes conditions such as `discarded_this_turn` to both the
  history reader and card-program tokens; authors supply all fields explicitly,
  as row validation does not enforce keyword-specific terms. [Twinned Vision](../managym/cards/data/fra.json) ·
  [Drogskol Infantry](../managym/cards/data/vow.json) ·
  [Spider-Islanders and Oscorp Industries](../managym/cards/data/spm.json)
- **Beam me up** (CR 702.196) has the same shape: `"keyword": "BeamMeUp"` with
  `"face": "FrontOnly"`, `"cost": {"BeamMeUp": ...}` and `"leave_stack": "Exile"`.
  The cost includes returning a creature you control, which
  `Restriction::CantBeBeamedUp` forbids for that payment only.
  [Marooned and Boarding Action](../managym/cards/data/trk.json)
- **Granted flashback.** Set
  `"terms": {"face": "FrontOnly", "cost": "OwnManaCost", "leave_stack": "Exile"}`
  on `Effect::GrantPlay` to grant flashback at the spell's mana cost. The
  public `flashback` flag on a grant or stack spell records exile on leaving
  the stack.
- **Foretell.** `StaticAbility::Foretell` is a hand special action that grants
  a later cast from exile.
- **Resolution casting.** Casting during resolution uses
  `Effect::MayCast(CastWindow)` with its own timing and `LeaveStack`.
  Use `CastFrom::Objects` for exact cards in exile or a graveyard. Scene and
  execution text read each card's live zone. For linked exile (CR 607),
  `CastFrom::ExiledWithSource { owner }` filters by owner relative to the
  caster. Boiling Rock Rioter uses `Actor::You` for “cards you own.”
  Clive's Hideaway uses `Actor::AnyPlayer`, so a new controller with four
  legendary creatures can play the former controller's card.
  [Boiling Rock Rioter](../managym/cards/data/tla.json) · [Clive's Hideaway](../managym/cards/data/fin.json)

### Spell costs

`PrintedCharacteristics` keeps the three Comprehensive Rules cost categories in
separate fields, all sharing `PaymentCost` for non-mana payment elements.
[Cost types](../managym/state/src/card.rs) · [Payment costs](../managym/state/src/ability.rs)

Force of Negation defines a conditional alternative cost (CR 118.9) that
replaces `{1}{U}{U}` with exiling another blue card from hand on an opponent's
turn; casting it with that alternative never marks the spell kicked, still
composes with taxes or additional costs (CR 118.9d), and excludes Force of
Negation itself from the exile candidates during pre-announcement payability.

```jsonc
// Force of Negation (alternative cost, CR 118.9)
{
  "alternative_costs": [
    {
      "Pay": {
        "cost": {"cost": "ExileFromHand", "colors_any": ["Blue"]},
        "condition": {"Not": "YourTurn"}
      }
    }
  ]
}
```

Leonardo, Leader in Blue uses `AlternativeCost::Sneak` and checks
`Condition::CastWithKeyword(PlayKeyword::Sneak)` on its enters trigger instead
of `Condition::Kicked`. Casting it for its sneak cost during declare blockers
returns an unblocked attacker, puts Leonardo onto the stack with
`cast_with = Sneak` and `kicked = 0`, and resolves it tapped and attacking with
its trigger active — including on stack copies.

```jsonc
// Leonardo, Leader in Blue (keyword alternative + CastWithKeyword)
{
  "alternative_costs": [{"Sneak": "{3}{W}{W}"}],
  "abilities": [
    {
      "Triggered": {
        "condition": {"when": "EntersTheBattlefield", "subject": "This"},
        "intervening_if": {"CastWithKeyword": "Sneak"},
        "program": [
          {
            "effect": "ApplyContinuous",
            "affected": {
              "select": "Each",
              "clause": {
                "zones": ["Battlefield"],
                "whose": {"controlled_by": "You"},
                "card_type": "Creature"
              }
            },
            "modification": {"ModifyPt": {"power": 2, "toughness": 0}},
            "duration": "EndOfTurn"
          }
        ]
      }
    }
  ]
}
```

- **Alternative costs (`alternative_costs: Vec<AlternativeCost>`, CR 118.9).**
  Mutually exclusive replacements for the mana cost:
  `Pay { cost: PaymentCost, condition: Option<Condition> }` (Force of Negation,
  Blasphemous Edict), `Evoke(ManaCost)`, `Sneak(ManaCost)`,
  `WebSlinging(ManaCost)`, `Cleave(ManaCost)`, and `Overload(ManaCost)`. The
  last two also change the spell's text (CR 702.148a, 702.96a): the card
  authors that text as `inset: {"Cleave" | "Overload": ...}`, and the offer
  that selects it takes the cost. Battlefield statics grant
  alternative costs to other spells with
  `StaticAbility::SpellsHaveAlternative { predicate, cost }` (for example,
  Amazing Spider-Man granting `AlternativeCost::WebSlinging({G}{W}{U})` to
  colored legendary spells). Once any alternative is chosen — printed, granted,
  permission (`PlayCost`), `Warp`, `Cleave`, `Overload`, or `Free` — no second alternative
  is offered (CR 118.9a).
- **Mode costs (`Modes.costs`, CR 700.2h).** One additional cost per bullet,
  paid even on a free cast. Tiered chooses exactly one (CR 702.183); spree is
  `min: 1` with `up_to` the bullet count (CR 702.172a). A bullet is offered only
  with a legal target and a payable total.
- **Additional costs (`additional_costs: Vec<AdditionalCost>`, CR 118.8).**
  Additive costs that apply on top of either the mana cost or a chosen
  alternative (CR 118.9d): mandatory `Pay(PaymentCost)`, optional
  `Kicker(PaymentCost)`, `Optional(PaymentCost)` (teamwork, optional
  waterbend), `Bargain`, `Gift(GiftKind)`, `FlashSurcharge(ManaCost)`, and
  `Replicate(ManaCost)`. Only optional additional costs (`Kicker`, `Optional`,
  `Bargain`, `Gift`) set `kicked`; `FlashSurcharge` grants timing without
  setting `kicked`, and `Replicate` counts replications independently of
  announced `{X}` (CR 702.56a).
  `StaticAbility::SpellsHaveCasualty { predicate, power }` grants casualty to
  your spells (Silverquill, the Disputant): each instance is its own optional
  sacrifice, never sets `kicked`, and its copy trigger fires only while the
  granting static still functions (CR 702.153a).
- **Abilities on your spells (CR 604.1, 113.6).** A
  `StaticAbility::TriggeredGrant` scoped to `SpellsYouControl` gives matching
  spells a "when you cast this spell" ability, one trigger per instance
  (cascade from Quandrix, storm from Prismari).
- **Mana payment assists (`mana_assists: ManaPaymentAssists`, CR 601.2h).**
  Zero-allocation bitset over `ManaPaymentAssist::{Convoke, Improvise, Delve}`.
  Battlefield statics grant assists with
  `StaticAbility::SpellsHaveAssist { predicate, assist }` (Teval granting
  `Delve`, Ironheart granting `Improvise`). Assists apply only after the
  spell's total cost is locked (CR 601.2f → 601.2h, 702.51b).

### Cost modifications

A cost modification is one `CostModification` value covering what it applies
to (`subject`), whose cast or activation it affects (`who`), an optional
target requirement (`target`), an optional `condition`, and the `change` to
apply. Wrap a modifier with `"static": "CostModification"` to put it in a card's
`statics` list. An activated ability's own "this ability costs less" text lives
in `ActivatedAbilityDefinition::cost_modifications`.
[Cost modification types](../managym/state/src/cost_modification.rs)

Fungal Colossus and All-Fates Scroll both use
`EffectValue::DistinctPermanentNames` to count distinct, nonempty effective
English names among matching permanents you control. The total
cost locks the value before mana abilities can change the battlefield
(CR 601.2f–g). A resolving draw reads the same value at resolution
(CR 608.2h). Neither use changes a spell's mana value.

Thalia, the Survivor adds `{1}` to noncreature spells cast by opponents.

```json
{
  "static": "CostModification",
  "subject": {
    "subject": "Spells",
    "predicate": {"none_of": [{"card_type": "Creature"}]},
    "origin": "Any"
  },
  "who": "Opponent",
  "change": {"Increase": {"Mana": "{1}"}}
}
```

Training Grounds reduces the cost of activated abilities of creatures you
control by `{2}`, without reducing the mana in that cost below one mana
(`{2}{U}` becomes `{U}` and `{2}` becomes `{1}`). Apply the reduction after
substituting the announced X (CR 602.2b, 601.2b, 601.2f). For `{X}{B}{B}`,
a pool of `{3}{B}{B}` offers X from 0 through 5. Choosing 5 spends all five
mana and the ability resolves with X = 5. For `{X}` alone, X = 0 costs
nothing and X from 1 through 3 costs one mana.

```json
{
  "static": "CostModification",
  "subject": {"subject": "Activated", "source": {"card_type": "Creature"}},
  "change": {"Reduce": {"amount": {"Generic": 2}, "minimum_mana": 1}}
}
```

Warrior's Blades has `Equip {3}` and costs `{1}` less to equip for each
`+1/+1` counter on the targeted creature. It costs `{1}` with two counters
and `{0}` with three or more.

```json
{
  "cost_modifications": [
    {
      "subject": "This",
      "target": {
        "Matching": {
          "predicate": {"card_type": "Creature"},
          "per": {"Counters": "plus_one_plus_one"}
        }
      },
      "change": {"Reduce": {"amount": {"Generic": 1}}}
    }
  ],
  "equip": true,
  "mana_cost": "{3}",
  "restrictions": {"sorcery_timing": true},
  "effects": [
    {
      "effect": "Attach",
      "attachment": "This",
      "what": {
        "select": "Target",
        "zones": ["Battlefield"],
        "whose": {"controlled_by": "You"},
        "card_type": "Creature"
      }
    }
  ]
}
```

- **Subjects and zones.** `"subject": "This"` (`CostSubject::This`) names the
  spell or ability carrying the text. A static on the spell functions in casting
  zones (CR 113.6f); in an activated ability's `cost_modifications` list,
  `"This"` modifies that ability itself. Use `EffectValue` for per-permanent
  counts (`Objects`) or source power (`Property`). `CostSubject::Spells`
  (`{"subject": "Spells", "predicate": ..., "origin": ...}`) and
  `CostSubject::Activated` (`{"subject": "Activated", "source": ...}`, or
  `"ability": "Equip"` for equip abilities) function on the battlefield. `"who"`
  defaults to `"You"` (omitted in JSON), bound to the static's controller; set
  `"who": "Opponent"` or `"AnyPlayer"` for other actors. `CastOrigin` restricts
  a spell modifier by casting zone: `"Any"`, `"OutsideHand"` (Bilbo, Thief in
  the Night), or `"Graveyard"`.
- **Duration-limited spell modifiers.** Temporary player effects wrap a
  `CostModification` in `Modification::SpellCost` (all matching spells until
  expiry) or `Modification::NextSpellCost` (one-shot). Armor Wars chapter II
  discounts the controller's artifact spells by `{1}` for the turn:

  ```json
  {
    "effect": "ApplyContinuous",
    "affected": {"Players": "You"},
    "modification": {
      "SpellCost": {
        "subject": {
          "subject": "Spells",
          "predicate": {"card_type": "Artifact"},
          "origin": "Any"
        },
        "change": {"Reduce": {"amount": {"Generic": 1}}}
      }
    },
    "duration": "EndOfTurn"
  }
  ```

  Both statics and records check the casting zone, spell predicate, and
  `"condition"`. Conditions and dynamic amounts use the effect's
  controller. The engine locks matching one-shot modifiers when it fixes the
  price (CR 601.2f) and spends them when casting completes. Live records
  expose the filter, origin, price change, floor, and condition through
  `ContinuousEffectData.description` and `.program`.
- **Changes.** `CostChange::Increase` and `CostChange::Reduce` take a
  `ManaAmount` — `{"Generic": <value>}` for a number or `EffectValue`, or
  `{"Mana": "{...}"}` for colored and generic pips. Negative values clamp to 0.
  Excess colored reduction spills over to generic mana (CR 118.7c). Set
  `"minimum_mana"` on `Reduce` to cap what that single reduction removes; a cost
  already at or below the floor stays as is. `{"Alternative": "{...}"}`
  (`CostChange::Alternative`) offers the payer a replacement cost on matching
  equip abilities (CR 118.9): Kíli the Resourceful pairs
  `{"subject": "Activated", "ability": "Equip"}` with `{"Alternative": "{0}"}`,
  and its `"condition"` checks for an enduring story and zero
  `TurnCount::EquipActivations`. `{"Loyalty": <delta>}` (`CostChange::Loyalty`)
  adjusts loyalty-ability costs (CR 606.5, Carth the Lion).
- **Targets.** Set `"target"` on `CostModification` for a target-dependent
  reduction.
  `CostTarget::This` matches abilities targeting the static's own permanent
  (Dwarven Mauler's `{2}` equip discount). `CostTarget::Matching { predicate,
  per }`
  matches a chosen target of the spell or ability, earning the change once per
  unit of that object property when present ("each color of the creature it
  targets"). Without it, it also matches
  spells on the stack and card targets in graveyards or exile. Before targets
  are announced, cost previews report that a choice is required and
  castability checks affordability against legal targets. Once targets lock,
  the reduction applies to the chosen target.
- **Pricing order (CR 601.2f / 602.2b).** Castability, target filtering,
  payment preview, characteristic finalization and payment all read one fold:
  every applicable `Increase` first, then reductions — the object's own
  (`CostSubject::This`, including `ActivationRestrictions::power_up`), then
  battlefield reductions (each clamped by its `minimum_mana`), then
  target-dependent reductions once targets are chosen. For battlefield
  activations, untargeted reductions apply to fixed costs during characteristic
  finalization and to `{X}` costs at announcement. With Thalia, Guardian of
  Thraben (`{1}` tax) and Geist of Saint Thalia (`{1}` generic reduction)
  on a `{R}` noncreature spell, `{R}` rises to `{1}{R}` and drops back to
  `{R}`; with Thalia and Aang, Master of Elements (`{W}{U}{B}{R}{G}`
  reduction), `{R}` rises to `{1}{R}` and drops to `{0}` as the unused colors
  spill over to `{1}`. On a creature with 14 power, the ability granted by
  The Dominion Bracelet reduces its own `{15}` cost to `{1}`. Training
  Grounds leaves that cost at `{1}`.
- **Spell cost lock.** Read board-dependent spell modifiers after moving
  the spell to the stack, then lock the total before mana abilities
  (CR 601.2a, f–g). A smaller hand can shrink Maro and turn off Orysa's
  discount. Sacrificing a creature for mana after the discount locks
  cannot take it away. Each Witherbloom contributes its own creature-count
  reduction to a matching spell, without reducing colored mana or changing
  the spell's mana value.
- **Boundaries and validation.** Rules outside CR 601.2f / 602.2b / 606.5
  stay outside `CostModification`: mana-spending permissions
  (`Modification::SpendAnyManaToCast` and `PlayTerms.spending`, CR 601.2h),
  life-for-mana payment substitution (`Modification::PayLifeForMana`, CR
  118.3), attack taxes (`StaticAbility::AttackTax`, CR 508.1d), granted mana
  payment assists (`StaticAbility::SpellsHaveAssist`), granted alternative
  costs (`StaticAbility::SpellsHaveAlternative`), and the once-per-object
  `ActivationRestrictions::power_up` keyword. The catalog definition test
  rejects any `CostModification` combination the pricing fold does not
  evaluate (such as activation increases, target-dependent spell taxes, or
  non-equip alternatives).

### Mana spending restrictions

A `ManaRestriction::Only` admits a payment if any of its spending predicates
matches (CR 106.6). Freya Crescent's mana pays for an Equipment spell or an
equip ability (CR 702.6a).

```json
{
  "Only": [
    {"Spell": {"subtype": "Equipment"}},
    {"Activated": {"equip": true}}
  ]
}
```

Use `{"Activated": {"source": <predicate>}}` for abilities of matching sources.
Row validation
([`rows.rs`](../managym/state/src/authoring/rows.rs)) rejects any
`SpendPredicate::Activated` source predicate that reads fields beyond the card
types and subtypes captured at activation, and rejects an empty
`ManaRestriction::Only` list. Cargo Ship uses `{"card_type": "Artifact"}` for
both `Spell` and `Activated` spending. [Card definitions](../managym/cards/data/fin.json)

For subtype restrictions, list `{"Spell": {"subtype": "Angel"}}` or both
`{"Spell": {"subtype": "Ally"}}` and `{"Activated": {"source": {"subtype": "Ally"}}}`
inside `Only`. The policy's player columns represent four classes exactly
(Lesson spells, Lesson or Shrine spells, Ally spells or abilities, and
Powerstone mana). Other restrictions appear in `pooled_mana_classes` facts.

### Phyrexian mana and life-for-mana substitution

`ManaCost` strings accept monocolored Phyrexian mana symbols (`{W/P}`, `{U/P}`,
`{B/P}`, `{R/P}`, `{G/P}`, CR 107.4f), and `Modification::PayLifeForMana(color)`
(carried by `StaticAbility::PlayerHas`) lets its controller pay 2 life for each mana symbol of that color in
any cost. K'rrik, Son of Yawgmoth ([`managym/cards/data/c19.json`](../managym/cards/data/c19.json))
uses both:

```json
{
  "mana_cost": "{4}{B/P}{B/P}{B/P}",
  "statics": [
    {"static": "PlayerHas", "modification": {"PayLifeForMana": "Black"}}
  ]
}
```

K'rrik has mana value 7, is black, and contributes 3 to devotion to black even
when all three `{B/P}` pips are paid with life (CR 202.2, 202.3, 700.5). With
four Plains, three Swamps and 20 life, its caster can pay `{4}{B}{B}{B}` (0
life), `{4}{B}` plus 4 life, `{4}` plus 6 life, or any mix. Once K'rrik is on
the battlefield, its controller may pay 2 life for any `{B}` pip — or the `{B}`
half of a `{B/R}` or `{2/B}` hybrid cost — across spell casts, activated
abilities, mana abilities, resolution payments (such as ward or turning face
up) and attack taxes; generic `{1}` and colorless `{C}` pips still require mana.

- **Characteristics and serialization.** `ManaCost.phyrexian` holds five counts
  in WUBRG order (`[0, 0, 3, 0, 0]` for K'rrik). Each pip adds 1 to
  `mana_value`, adds its color to the object's colors, counts once toward
  devotion, and can be convoked by a creature of that color. Generic reductions
  never reduce Phyrexian pips (CR 118.7). Observation JSON omits `phyrexian`
  when all counts are zero (and defaults an absent field in historical JSON to
  `[0, 0, 0, 0, 0]`); Python exposes it as `ManaCost.phyrexian: list[int]`.
  `phyrexian_any` counts pips payable with any mana or 2 life and defaults to
  zero. Payment prompts display them as `{P}`.
- **Static rule (`Modification::PayLifeForMana(color)` in `StaticAbility::PlayerHas`).** Functions on the
  battlefield for its controller and obeys Layer 6 ability loss, phasing and
  control changes. Because it changes how a pip may be paid rather than
  modifying the cost (CR 118.3), it does not reduce mana value or interact with
  `CostModification` floors.
- **Timing and life checks.** Paying 2 life for a pip requires at least 2 life
  and a life total that can change (CR 119.4, 119.8); paying down to 0 life is
  legal, with state-based actions checked after the payment completes. Choosing
  `"Pay 2 life for {B/P}"` (or `{B}` / `{B/R}`) removes that pip and adds 2 to
  the payment's deferred life cost without closing mana abilities, then deducts
  the life at completion (CR 601.2h) onto `PaymentReceipt.life` rather than
  `SpentMana`. Sacrificing K'rrik during a CR 601.2g mana ability revokes
  `PayLifeForMana` before completion; sacrificing K'rrik as part of the spell's
  own CR 601.2h cost remains legal.
- **Spending relaxations and scope limits.** Under "spend mana as though it
  were mana of any color/type" grants (`Modification::SpendAnyManaToCast` /
  `PlayTerms.spending`), Phyrexian pips and colors covered by `PayLifeForMana`
  keep their 2-life option alongside any-mana payment. Pricing locks in that
  option for the converted pips, even if K'rrik leaves during mana production.
  Two-color hybrid Phyrexian symbols (`{G/W/P}`, etc.) and colored cost
  reductions over Phyrexian pips are not modeled.

### Maximum hand size

Use `Modification::MaxHandSize` in `StaticAbility::PlayerHas` (omitting `"who"`
for `"You"`) on a permanent, or in `Effect::ApplyContinuous` on a player. The engine applies both in timestamp order
starting at seven. Necrodominance sets the limit to five, Inspired Idea adjusts
a finite limit by −3, and Proft's Eidetic Memory makes it unlimited. A later
setting establishes a new finite limit. The engine clamps the final finite
result at zero.

### Layer 6 keyword timestamps

`Game::characteristics` applies Layer 6 keyword grants, removals and ability
loss in dependency order (CR 613.8), then timestamp order (CR 613.7).
`EffectRecords` retains each resolved effect with its timestamp and duration.
Observations, v11 rows, Scene, text, permanent details and the experience
projection all read the resulting keywords.

| Source | Effective timestamp | Order on a tie |
| --- | --- | --- |
| Resolved effect | Resolution | Record order within the resolution |
| Printed or copied static ability | Later of the permanent's timestamp and acquisition | Acquisition (entry or copy), then definition order |
| Granted static ability | Later of the host permanent's own timestamp and the granting effect's timestamp | Granting effect's timestamp |
| Keyword counter | Most recent placement (CR 613.7c), or `Permanent.id` for an entry counter | Counter kind |

Colossus Hammer removes flying from its equipped creature. A Rune of Flight
that later enchants the Hammer grants it an ability that restores flying.
Emerald Charm can remove flying again until end of turn. At cleanup, only
the Charm's record expires, so the creature flies again.

Reattaching the Hammer renews its timestamp. Its printed removal and the
Rune's grant now share an effective timestamp and keep their acquisition
order (CR 613.7a/e). A grant from a source older than its host likewise
stays ahead of the host's printed abilities. If the host becomes a copy,
the copy timestamp applies only to the abilities acquired by copying.

`Game::attach` currently handles timestamp renewal. Face changes and
transforms (CR 613.7f/g) still need equivalent support. After an
attachment moves, an entry keyword counter still uses its entry timestamp.
v11 ranks the renewed permanent timestamp and explicit counter placements,
so it can omit that entry timestamp from its ranks.

### Activated abilities in Scene

At priority, an activation offer points to its permanent or card and carries its
effective cost and instructions. For Forecasting Fortune Teller’s Clue, the
offer uses the same program as the token’s printed “{2}, Sacrifice this token:
Draw a card.” The Clue leaves the battlefield when its controller pays. The
draw ability stays on the stack until both players pass. If an ability also
taps or exiles the permanent that granted it, the offer points to the
ability, which links its source and grantor.

Canyon Crawler’s Swampcycling offer points to the card in hand and carries
the mana cost, discard cost and search instructions. Paying puts the Crawler
in the graveyard. Its ability then offers each eligible Swamp in the library,
or the choice to finish without finding one.

When Katara, Water Tribe's Hope asks for X, Scene links the prompt to the
announced ability and its source. Spells and abilities use the same X
prompt, with one offer for each legal amount. Katara requires a positive X.
The ability keeps the selected amount through waterbend payment and on the
stack. On resolution, creatures the activating player controls have base
power and toughness X/X until end of turn.

When Boiling Rock Rioter asks which Ally to tap, Scene keeps the ability's
graveyard target in view. Harmonized Trio shows how many creatures still need
to tap and links each reserved creature to the announced ability. The chosen
creatures tap together when the chosen costs commit. The stacked ability keeps
the links to the permanents that paid, and resolving the Trio prepares Brainstorm.

Professor Zei's discard cost offers each card in hand. Solitary Cell's cost
shows the legendary filter and offers only matching cards. The discard
commits before any remaining mana payment. While the card stays visible,
Scene links it to the announced and stacked spell or ability that it paid
for. Zei and the Cell draw when their abilities resolve.

When Kaito, Cunning Infiltrator activates his +1, Scene shows which Kaito
is activating and offers each eligible creature plus the choice to finish
without a target. The stacked ability points to the chosen creature. On
resolution that creature gains “can't be blocked” until end of turn. With
either choice, Kaito's controller draws and then chooses a card from their
hand to discard. For a discard of several cards, Scene marks earlier picks
and shows how many remain. The cards leave the hand together.

### Loyalty abilities

The Theorist, Jace Beleren enters with three loyalty counters. Doubling Season
changes that to six. Activating his [+1] adds one loyalty counter immediately.
The Illusion appears when the ability resolves. Once a player activates a
loyalty ability, every loyalty ability of that permanent is spent for the
turn, even if control changes. The normal activation window is its
controller’s main phase with an empty stack.
An effect can grant instant timing for matching permanents. The turn limit
still applies.

The printed symbol, cost modifiers such as Carth the Lion, and additional
loyalty counters put on or removed from the source combine into a single
signed cost (CR 606.5). That cost determines the legal choices, is fixed
before payment and moves the counters once. A net zero still uses the
permanent's loyalty activation for the turn.

For a [−X] ability, choose X before choosing targets. The offers run from
zero through the loyalty available to pay the cost, including 256 when the
permanent has 256 loyalty. Declining an optional target keeps the announced X.
The ability uses that value on resolution even if paying the cost took the
planeswalker’s last loyalty counter.

| Rule | State on the permanent | What the player does |
| --- | --- | --- |
| Loyalty (CR 306, 606) | Loyalty counters | Pay the signed cost and put an ability on the stack |
| Class (CR 717) | Class level | Pay mana to activate the next level ability at sorcery timing |
| Room (CR 709) | Which doors are unlocked | Pay a door’s mana cost as a special action |

Input v11 exposes the face’s starting value in `printed_loyalty`, the current
loyalty among its counter facts, and the per-turn limit in
`loyalty_activated_this_turn`. Each available loyalty activation names its
cost and effect in the shared offer.

Empower Jace first creates a blue Jace planeswalker token if you control
none. You choose one Jace planeswalker token you control and put the stated
number of loyalty counters on it. A nontoken Jace does not satisfy the
instruction. With Doubling Season, two tokens enter and one receives twice
the stated counters. The other goes to the graveyard when state-based
actions next run. The chosen token has two loyalty abilities, −1 to surveil
1 and −3 to draw a card. Jace’s Machinations lets you activate a Jace’s
loyalty ability on another player’s turn and still uses its one activation
for that turn.

An ultimate that gives you an emblem puts it in your command zone. If paying
the loyalty cost sends Vivien Reid to the graveyard, her ultimate still
resolves. Your creatures get +2/+2, vigilance, trample and indestructible
from the emblem. A second copy gives them another +2/+2. Kaito’s emblem
creates a Ninja for its controller when either player casts a spell. Both
players can inspect each emblem and its rules text under **Emblems** on the
controller’s player plate in Academy.

A Way such as Way of the Wildspeaker gives each planeswalker you control
another loyalty ability, listed after its own. A holder that uses the granted
ability has spent its activation for the turn, and the ability is gone as soon
as the Way leaves the battlefield. Way of the Warlord’s ability has two target
choices: you may skip the creature or planeswalker and still deal 2 damage to
the player. While you control Sanctum Lurker, your planeswalkers stay on the
battlefield with no loyalty counters. Destruction and the legend rule still
remove them.

Each loyalty activation is an event once its cost is paid. Way of the Paradox
and Gideon the Oathless trigger on any activation. Way of the Mind Sculptor
triggers only when the cost removed two or more loyalty counters.
Kiora of Salt and Sand reads how many loyalty abilities you activated this
turn. Input v11 shows that count in the `loyalty_abilities_activated` column
of `player_turn_state`, and the text observation lists it under the player's
turn.

### Attacking a planeswalker

Each attacker can attack the defending player or one of that player’s
planeswalkers. In v11 a planeswalker attack puts the defending permanent in the
action’s second `action_focus` slot, and `attacked_permanent` on an attacking
permanent joins its current defender (a one-based object reference; 0 for a
player attack). The first two ordinary declaration offers still attack the
player and decline, respectively.

Combat damage removes loyalty from the planeswalker. Ordinary trample can
assign excess damage to that planeswalker. If it leaves combat before damage,
the creature stays attacking and can still deal damage to its blockers.
Tomik, Orzhov Lawmage limits declarations to one attacker per planeswalker
its controller controls. A token entering tapped and attacking chooses its
own defender as it enters. This can include a planeswalker already under
attack, and multiple tokens entering together choose independently. Scene
points the entry prompt at the token about to enter, shows whether it enters
tapped, and links each attack offer to its defending player or permanent.
After entry, the token's attack link points to the chosen defender.

### Blocking restrictions

Unconditional blocking rules use `Restriction`, while predicate-filtered
attacker–blocker rules share `BlockRestriction` across both static abilities
(`StaticAbility::BlockRestriction`) and duration-limited continuous effects
(`Modification::BlockRestriction`, CR 509.1b).

```jsonc
// Falkenrath Forebear: "This creature can't block."
{"static": "Restriction", "scope": "This", "kind": "CantBlock"}

// Blood Hypnotist's trigger: "Target creature can't block this turn."
{
  "effect": "ApplyContinuous",
  "affected": {
    "select": "Target",
    "zones": ["Battlefield"],
    "card_type": "Creature"
  },
  "modification": {"Restriction": "CantBlock"},
  "duration": "EndOfTurn"
}

// Wanderlight Spirit: "This creature can block only creatures with flying."
{
  "BlockRestriction": {
    "CantBlock": {"none_of": [{"keyword": "flying"}]}
  }
}

// Speed, Young Avenger: "Target creature with haste can't be blocked this turn except by creatures with haste."
{
  "effect": "ApplyContinuous",
  "affected": "Target",
  "modification": {
    "BlockRestriction": {"CantBeBlockedBy": {"none_of": [{"keyword": "haste"}]}}
  },
  "duration": "EndOfTurn"
}

// Relentless X-ATM092: "This creature can't be blocked except by three or more creatures."
{"static": "Restriction", "scope": "This", "kind": {"MinBlockers": 3}}
```

In this setup, Falkenrath Forebear is excluded from `eligible_blockers` and
reports `PermanentRestriction::CantBlock` (`source: None`, shown as Academy's
`Can't block` chip). Losing its abilities in Layer 6 restores its ability to
block (CR 113.2a). Blood Hypnotist's target cannot block until cleanup and
reports `PermanentRestriction::CantBlock` while the continuous effect lasts.
Wanderlight Spirit remains an eligible blocker, omits the unconditional
`CantBlock` chip, and is rejected only against nonflying attackers. Speed,
Young Avenger's restriction is a continuous effect record, so losing abilities
does not remove it. Relentless X-ATM092 requires at least three blockers.
Academy shows its threshold as `3+ blockers` when the full label would exceed
the card's width.

| Meaning | Authoring form | Eligibility & permanent details |
| --- | --- | --- |
| Unconditional static "can't block" | `{"static": "Restriction", "scope": ..., "kind": "CantBlock"}` (with optional `"unless"`) | Evaluated through the shared restriction evaluator alongside effect records; excludes from `eligible_blockers` and reports `PermanentRestriction::CantBlock` (`source: None` for own static, source name for external statics such as Void Winnower). |
| Duration-limited "can't block [duration]" | `Effect::ApplyContinuous` with `"modification": {"Restriction": "CantBlock"}` | Shares the same `Restriction` type and evaluator until its `EffectDuration` expires; deduplicated per permanent in `permanent_details` so an own static plus a `Modification::Restriction(Restriction::CantBlock)` record emits one own `CantBlock` entry without hiding external sources. |
| Minimum blocker count ("can't be blocked except by N or more creatures") | `{"static": "Restriction", "scope": ..., "kind": {"MinBlockers": n}}` or `"modification": {"Restriction": {"MinBlockers": n}}` | `min_blockers_on` enforces the threshold in combat. `permanent_details` reports `PermanentRestriction::MinBlockers` with `amount: Some(n)` and names external static sources. Own statics and continuous restrictions have `source: None`. The continuous effect record carries its source and duration. Observation, `text_observation`, and Scene expose the printed definition and the active effect record. |
| Filtered pair restriction ("can't block [predicate]" / "can't be blocked by [predicate]") | `{"BlockRestriction": {"CantBlock" \| "CantBeBlockedBy": <predicate>}}` as a static or inside `Effect::ApplyContinuous`'s `modification`, with a nonempty `CardPredicate` | Checked through one shared attacker–blocker pair evaluator; leaves `eligible_blockers` and `PermanentRestriction::CantBlock` unchanged. |

The catalog test rejects an empty `CardPredicate` in both
`BlockRestriction::CantBlock` and `BlockRestriction::CantBeBlockedBy`.
Use `Restriction::CantBlock` or `Restriction::CantBeBlocked` when the rule
applies regardless of the other creature.
[Speed, Young Avenger](../managym/cards/data/msh.json) ·
[Continuous restrictions](#continuous-restrictions-replacements-and-player-statics)

### Block triggers and effect-added blockers

After the blocker declaration completes, effects can change combat through
three engine calls. This example starts with two unblocked attackers.

```rust
assert!(game.make_creature_block(blocker, attacker));
let soldier = game.create_token_blocking("token.soldier", defender, attacker).unwrap();
assert!(game.make_attacker_blocked(other_attacker));
```

Card entries use `ZoneEntry.blocked_attacker` like token entries. The engine
matches triggers on the completed event board and puts them on the stack
before the next player gets priority.

| Trigger condition | Declared or made to block | Enters blocking | Blocked without a blocker |
|---|---|---|---|
| `Blocks { attacker: None }` (509.3a) | Once per newly blocking creature | Never | Never |
| `Blocks { attacker: Some(pred) }` (509.3b) | Once per new pair with a matching attacker | Never | Never |
| `BecomesBlocked { by: None }` (509.3c) | Once per previously unblocked attacker | Same, including simultaneous entries | Same |
| `BecomesBlocked { by: Some(pred) }` (509.3d) | Once per new pair with a matching blocker | Same, even for an already-blocked attacker | Never |

`ObjectSelector::Triggering` binds the creature matched by the predicate,
or the subject itself for the two generic forms. `PlayerSelector::TriggeringPlayer`
binds that creature's controller. Chosen targets resolve alongside these bindings.

All three routes require a live attacker. A blocker must be a creature
controlled by the attacker's defending player. An ineligible entrant enters
without blocking, including when an attacked planeswalker has left combat.
`make_creature_block` accepts tapped creatures and returns `false` if the
blocker already blocks a live attacker. A creature whose attacker left combat
can block another attacker but retains its blocking status (CR 509.1g).
`make_attacker_blocked` returns `false` if the attacker is already blocked.

Effect-added blockers participate in combat damage. An attacker blocked
without a blocker needs trample to deal combat damage to its defender.
Observation and Academy expose `PermanentData.blocked` and the live attacker
in `PermanentData.blocking`. Scene shows the same links. When an attacker
leaves, Scene and decision memory retain its blocker's blocking status.
`BlockersDeclared` records only the declaration.

### Creature rules

`CreatureRule` covers rules exceptions for how a creature attacks, assigns
combat damage, stations permanents, or pays crew and saddle costs. Printed
abilities use `StaticAbility::CreatureRule { scope, rule, condition }`;
duration-limited rules effects attach `Modification::CreatureRule(rule)` to a
player so the rule survives ability loss and covers creatures entering later
(CR 611.2c):

```jsonc
// Cloudspire Captain: "This creature saddles Mounts and crews Vehicles as though its power were 2 greater."
{"static": "CreatureRule", "scope": "This", "rule": {"CrewSaddlePowerBonus": 2}}

// Ancient Lumberknot: creatures you control with toughness > power assign combat damage with toughness.
{
  "static": "CreatureRule",
  "scope": {
    "Matching": {"whose": {"controlled_by": "You"}, "predicate": {"card_type": "Creature"}}
  },
  "rule": "AssignDamageWithToughnessWhenGreater"
}

// The Kingpin of Crime: until end of turn, creatures you control assign combat damage with toughness when greater.
{
  "effect": "ApplyContinuous",
  "affected": {"Players": "You"},
  "modification": {"CreatureRule": "AssignDamageWithToughnessWhenGreater"},
  "duration": "EndOfTurn"
}
```

With Cloudspire Captain (a 2/3) on the battlefield, it contributes 4 power when
crewing a Vehicle or saddling a Mount while still dealing 2 combat damage.
With The Kingpin of Crime's attack trigger paid, a 1/5 you control assigns 5
combat damage that turn even if it loses its abilities or enters after the
trigger resolves. The six `CreatureRule` variants are `AttacksDespiteDefender`,
`AssignDamageWithToughnessWhenGreater`, `AssignDamageWithAbsolutePower`,
`StationWithToughnessWhenGreater`, `CrewSaddleWithToughness`, and
`CrewSaddlePowerBonus(n)` (which stacks across instances).
[Cloudspire Captain](../managym/cards/data/dft.json) · [Ancient Lumberknot](../managym/cards/data/vow.json) · [The Kingpin of Crime](../managym/cards/data/msh.json)

## Objects and zones

The engine's runtime types and their names come from the Comprehensive Rules.
A definition says what something is; a card is the physical card a player
brought to the game (CR 108); an object is one appearance of a card, token or
copy in one zone (CR 109); and a zone says where that object is. An object
that changes zones becomes a new object with no memory of the old one (CR
400.7), so the engine has two ids: `ObjectId` names one appearance and stops
working when the object moves, and `CardId` names the card and follows it for
the whole game.

Flicker a Gray Ogre (exile it, then return it to the battlefield):

```rust
let ogre = game.state.permanents[permanent].as_ref().unwrap().object; // ObjectId
let card = game.state.card_of(ogre).unwrap();                         // CardId

let exiled = game.move_object(ogre, ZoneType::Exile);
let returned = game.move_object(exiled, ZoneType::Battlefield);

// The object that left is gone. Nothing that held its id can follow it.
assert_eq!(game.state.object(ogre).err(), Some(ObjectLookupError::Stale));
assert_eq!(game.lookup_current_permanent(ogre), Err(ObjectLookupError::Stale));
assert_ne!(returned, ogre);

// The card is the same card, and names the object it is now.
assert_eq!(game.state.object_of(card), returned);
assert_eq!(game.state.cards[card].owner, PlayerId(0));

// What the old permanent was is last known information (CR 608.2h, PermanentLki).
assert_eq!(game.object_lki(ogre).unwrap().controller, PlayerId(0));
```

The returned Ogre has no damage, no counters, no Auras and no "until end of
turn" effects, and anything that targeted the old Ogre no longer has a target.
None of that is cleanup code; the new object never had them.

Cecil, Dark Knight transforms on the battlefield. If Cecil deals three damage
while you have 13 life, the trigger remembers three. On resolution you fall to
10, then untap Cecil and turn it over to Cecil, Redeemed Paladin. The same
object keeps its counters, attachments and any spell already targeting it.
If Cecil tramples over a blocker, one trigger counts the damage to both
recipients. You still lose that life if Cecil dies in combat.
When the Paladin attacks, its trigger gives the other attacking creatures
indestructible until end of turn.

Vanille’s first-main trigger offers a payment of {3}{B}{G} when you own
and control her and a creature named Fang, Fearless l'Cie. Paying exiles
both. The original cards form Ragnarok, Divine Deliverance. Both physical
card IDs then refer to the same battlefield object. If Lost Days puts
Ragnarok on the bottom of its owner’s library, the owner chooses which
card to draw first. Ragnarok stays on the battlefield until that choice
commits, then both cards move and the spell creates its Clue. A token
copy of Ragnarok leaves without an ordering choice.

When Manifest Dread resolves, its controller privately inspects the top two library
cards and chooses one to put onto the battlefield face down. The opponent sees a
nameless 2/2 creature and can see the other card in the graveyard. With one card
left, that card enters face down automatically. With an empty library, the spell
finishes resolving. Remembered library positions below the top two shift up by
two once both cards leave, while public `known_library` entries in positions
`0` and `1` clear before the manifest commits (retaining any revealed printings
in `known_decklist`) so pausing on a replacement reveals neither card's role.
While a two-card Manifest Dread is paused on entry or graveyard replacements,
hidden-world sampling (`determinize`, `hypothesize_decklist`, and
`PossibleWorldSpace`) rejects unseen opponent views because the departing card
leaves a privately inspected prefix, while keeping the chosen manifest and
graveyard cards pinned for the controller's view; once both moves finish, or
during a forced one-card manifest from the top, opponent sampling succeeds
normally. Copying the face-down creature creates a face-up, nameless
2/2. It has no back face, even if the manifested card can transform. Copying
that token again preserves those characteristics. With priority, the controller can
show a manifested creature card and pay its mana cost to turn it face up. Both
players learn the printing while its controller chooses how to pay. Its
characteristics stay face down until payment completes. Scene's priority offer
names the permanent and its mana cost, and the payment prompt keeps the link
to the permanent through mana spending. The permanent keeps its counters and
public object reference. Spells already targeting it still target the same
permanent. A subsequent token copy sees the revealed creature, including its
back face when it can transform.

When Unsummon returns a manifested Gray Ogre to hand, both players learn its
printing. The owner's `known_hand` minimum for Gray Ogre increases by one.
The opponent sees no hand slot for it. [Recent events and hidden-zone moves](#recent-events-and-hidden-zone-moves)

At game end, each owner reveals their remaining face-down permanents, including
phased-out ones (CR 708.9). Each emits `CARD_REVEALED` and stays face down.
Hands, libraries, and face-down exile keep their usual visibility.

In the experimental Scene input, the resolving spell links to the inspected
cards in library order. Each offer points to the card that will enter face down
and records that the other card goes to the graveyard. The battlefield node
records `face_down` and effective `power` and `toughness` from the layered view
(and, when `card_frames` is enabled, `is_creature` and public `+1/+1` counters,
while `mana_value`, other card types, `is_legendary`, and evergreen keywords
stay zero while concealed). Only a viewer entitled to see the concealed
printing gets its definition during play. In terminal observations, both viewers
receive its `registry_key` while `face_down` remains true.

Esper Origins illustrates a zone change with a different face up. Cast it from hand
to surveil two and gain two life. Cast it from your graveyard for its flashback
cost and it also exiles itself, then enters as Summon: Esper Maduin with finality
and lore counters. The stack spell, exiled card and Saga each have their own
`ObjectId` and share one `CardId`. The Saga has mana value two and no mana cost.
Its first chapter reveals the top card to both players. A permanent card goes
to hand and any other card stays known on top.
Fiendish Panda’s death trigger compares each eligible graveyard card’s mana
value with the Panda’s power when it died, including its counters. The same
comparison applies when choosing a new target and when resolving the trigger.
Returning the Panda to the battlefield leaves that bound intact. If the chosen
card leaves the graveyard and returns before resolution, it has a new object
ID and stays in the graveyard. Heartfire Immolator likewise deals damage using
its power when sacrificed, including bonuses from prowess.

A token is an object with no card behind it. Take one Spirit token through a
turn:

| Step | What the rules say | What the engine holds |
| --- | --- | --- |
| `Effect::create_tokens("token.spirit", 1)` resolves | A token enters the battlefield under its creator's control (CR 111.2); it is a permanent (CR 110.1) | an object of kind `ObjectKind::Token` from `TokenDefinition` `token.spirit`, with a `Permanent` for its battlefield state |
| The Spirit is destroyed | It is put into its owner's graveyard and dies (CR 700.4); it is still a token | a new token object in the graveyard; death triggers read the battlefield object's last known information |
| State-based actions are checked | A token in a zone other than the battlefield ceases to exist (CR 111.7, 704.5d) | the token leaves every zone; its id is stale and nothing replaces it |

At no point is the Spirit a card. An effect that says "card" (return target
creature card from your graveyard) never sees it, because "card" means only a
Magic card (CR 108.2). The types say the same thing: the Spirit has an
`ObjectId` and `card_of` returns `None` for it.

```rust
// "Return target creature card from your graveyard to your hand."
let Some(card) = game.state.card_of(object) else {
    return; // a token, a copy of a spell, or an object that has since moved
};
let owner = game.state.cards[card].owner;
```

### Objects

Each runtime type takes its name and its contents from the rule that defines
it:

| Rules term | Rule | Engine type | Holds |
| --- | --- | --- | --- |
| Card | CR 108 | `Card` in `GameState::cards`, named by `CardId` | the physical card: owner and definition, for the whole game |
| Object | CR 109 | `Object` (`state::game_object`) in `GameState::objects`, named by `ObjectId` | one appearance in one zone: its characteristics as printed or copied, its copy effect and its `ObjectKind` |
| Token | CR 111 | `Object` with `ObjectKind::Token`, from a `TokenDefinition` or a copy effect | no card |
| Copy of a spell or card | CR 707.10, 723.3c | `Object` with `ObjectKind::Copy`, made on the stack | no card |
| Copy of a card | CR 707.12 | none yet; no defined card casts a copy of a card | no card |
| Permanent | CR 110 | `Permanent`, named by `PermanentId`, beside the object it is | battlefield state: tapped, damage, attachment |
| Spell | CR 112 | `StackObject::Spell`, beside the object it is | cast choices: targets, X, modes, kicker |
| Ability on the stack | CR 113, 602, 603 | `StackObject::ActivatedAbility`, `StackObject::TriggeredAbility` | source, effects and choices; not an `Object` |
| Emblem | CR 114 | `Object` with `ObjectKind::Emblem`, from an `EmblemDefinition` | its own abilities in its controller’s command zone |

`Card` is a small `Copy` value written once at setup: `owner`, `definition`
and the `PublicId` observations show for it. `GameState::cards` holds both
main decks and both sideboards and never grows.

An object's kind is fixed when the object is made. A copy of a permanent spell
resolves into a token (CR 111.12, 608.3f): the permanent is a new object of
kind `Token`, and neither it nor the copy has a `CardId`. The catalog row records the kind of
object it creates.

Cast Sun-Blessed Healer with kicker and its entry trigger lets you choose a
nonland permanent card with mana value two or less in your graveyard. Nullpriest
of Oblivion uses the same trigger to return a creature card of any mana value.
The trigger remembers kicker if the Cleric dies in response. Exiling and
returning the Cleric gives it a fresh entry, so it offers no second target.

A copy of a kicked permanent spell enters with the original kicker choice and
X. A spell copy carries the objects that paid the original cost, so a Fling
copy uses the original sacrifice. Mana spent belongs to the original spell.
A battlefield copy takes its characteristics from the permanent and starts with
its own entry choices. [Zendikar Rising release notes](https://magic.wizards.com/en/news/feature/zendikar-rising-release-notes-2020-09-10)

Fiendish Panda gets one counter each time its controller gains life. When it
dies, its last battlefield power limits which non-Bear creature cards it can
return. A Clone that dies as a 4-power Panda can return Driver of the Dead
(mana value four). It cannot return itself, even though it is a Shapeshifter
in the graveyard. Changing the trigger's target uses the same restrictions.
[Foundations release notes](https://magic.wizards.com/en/news/feature/foundations-release-notes)

Token creation replacements finish before the allocator assigns the token's
viewer id, owner and kind. Draconic Visitor can replace a token's copiable
characteristics while Doubling Season can replace the count. The affected
player chooses the order and every resulting token keeps the entry
instructions. Spell copies use `Object::spell_copy`. The zone
allocator supplies each copy's `ObjectId`.

A Clone is still a card. An entry copy changes its copiable form, and a
duration-limited copy such as Hall of Echoes stores the copied values in a
layer-1 record bound to the same appearance (CR 707.2). Both supply the base
before type, color, ability and power/toughness effects. A copy of Hall uses
the values visible at layer 1 when it copies. At cleanup Hall's record and
the activating player's legend-rule exemption expire together.
[Reality Fracture release notes](https://magic.wizards.com/en/news/feature/reality-fracture-release-notes)

### Identity

| Id | Names | Valid | Get it from |
| --- | --- | --- | --- |
| `ObjectId` | one appearance of a card, token or copy in one zone | until that object changes zones or ceases to exist | a zone list, a permanent, a spell, a target, an event, or the move that made the object |
| `CardId` | a physical card | the whole game | a decklist, sideboard, library or hand entry, or `card_of` |
| `PermanentId` | an object's battlefield state | while it is on the battlefield | the battlefield |
| `PublicId` | the match-unique number observations show for players, objects and abilities, also used to order timestamps | the whole game | `Card::public_id`, or the token or copy |

Two functions connect cards and objects, and both read current state:

```rust
/// The object this card currently is. A card outside the game (a sideboard)
/// is in no zone: this is the id it would enter with.
pub fn object_of(&self, card: CardId) -> ObjectId

/// The card behind this object; `None` for a token, a copy or a stale id.
pub fn card_of(&self, object: ObjectId) -> Option<CardId>
```

`GameState::live(id)` returns the id while it still names an object in a zone,
and `ZoneManager::successor(id)` returns the object `id` became by its one next
zone change while that object is still there (CR 400.7e, j). `GameState::card_id`
reads which card an object is or was without checking that the object still
exists. It serves a card outside the game (a sideboard is no zone), viewer
captures of departed objects and stale cast grants; rules code that acts on a
card uses `card_of`.

Every lookup by `ObjectId` checks that the id is current:

| `ObjectLookupError` | Meaning |
| --- | --- |
| `Stale` | the object changed zones or ceased to exist; ask last known information or the card instead |
| `WrongZone` | the object exists but is not where the caller requires (`lookup_current_permanent` on an object in hand) |
| `Missing` | no object ever had this id |

`state[id]` uses the same check and asserts that the caller has a current
appearance. Raw object storage has no `ObjectId` or `CardId` indexing.
Entry processing can inspect a newly allocated row before placement through
an entry-only accessor that still rejects retired generations.

An ability keeps one source identity through pending triggers, the stack and
child resolution frames. Its captured definition and the retained base
printing supply definition provenance after departure; these reads never
borrow a later appearance's copy or transformed face. Battlefield facts come
from LKI. When an ability creates a token copy of its source, it takes the
source's copiable values at resolution or, after departure, at the moment it
left. A Clone that returns as a different creature keeps its new form while
the earlier ability copies the departed form.

Stack inspection, target changes and resolution use the triggering face captured
at placement. For example, a Clone that copies an Electroduplicate token can
return to hand with its sacrifice ability still on the stack. Both players can
read the ability, and its source reference still names the departed Clone.

Copy exceptions become part of the new token’s copiable characteristics. A Rite
of Replication copy of an Electroduplicate Koma’s Coil inherits haste and its own
end-step sacrifice trigger. A temporary death ability granted to the first Coil
triggers only when that Coil dies. Adding the `Lesson` subtype to a Gray Ogre
copy changes its departure record and therefore the canonical state hash.

When two Boiling Rock Rioter activations target the same graveyard card,
the first to resolve exiles it. The remaining activation still targets the
graveyard appearance and fails to resolve under CR 608.2b.
[Stack target and focus rows](observation-and-model.md#input-v11-one-row-per-game-thing)

A stale id is an ordinary outcome, not a bug: a spell whose target left fizzles
on it, and a delayed trigger watching one creature retires on it. Code picks
the id for what its rules text means:

- **"That creature", a target, an attacker, a source of damage** is an
  `ObjectId`. If the object left, the effect does nothing to its successor.
- **"That card", an owner, a decklist entry, "return it to its owner's hand"
  after it has already moved** is a `CardId`; `object_of` finds where it is.
- **What something was when it left** (power when it died, its controller,
  its counters) is `Game::object_lki(old_id)`. Before a simultaneous batch
  moves its first member, the engine records each departing permanent's
  effective battlefield facts, last shown definition and any copiable values
  the catalog cannot reconstruct. This preserves copy exceptions even if
  another member's departure ends the copy effect.
  `Game::object_mana_value(id)` reads the live or entering object. After
  departure it reads the battlefield value (front face for a transformed
  permanent under CR 712.6d, both cards for meld under CR 713.5c, zero face
  down under CR 708.2), the spell value including announced X, or the retained
  printing's mana cost.

An `ObjectId` is opaque. It cannot be built from a number, and tests take ids
from the game (a permanent's `object`, a zone list, a move's return value)
rather than writing literals. There is no conversion from `CardId` to
`ObjectId` other than `object_of`, because the answer changes during the game.

### Zone changes

`Game::move_object` and the `ProposedEvent::ZoneMove` it submits are the only
way an object comes from another. The move retires the old id, builds the new
object from its base (the card's printing, or a token's or copy's copiable
values) and returns the new `ObjectId`. Everything else about the old object
is dropped: damage, counters, attachments, copy effects, a transformed face,
continuous effects that named it, and every id held elsewhere.
A move that does not happen (the object is already in that zone, or the id is
already stale) changes nothing and returns the id it was given.

What the rules let the new object know arrives in one `CarryOver` value
(`flow/zones.rs`), built by the move from the departing object. A fact
crosses a zone change only as a field of it, with the rule that allows it:

| Rule | What crosses | How |
| --- | --- | --- |
| CR 400.7d | a permanent knows how its spell was cast: that it was cast, the value of X and the mana spent | `CarryOver::cast` |
| CR 400.7e, f | a zone-change trigger (dies, leaves the battlefield, an Aura put into the graveyard) finds the object in the public zone it moved to | `CardMoved.object_id` is the successor and `departed` names its pre-move appearance for LKI; triggers record whether they follow their source's departure at firing so `ObjectSelector::This` follows only qualifying occurrences ([Source identity](#source-identity)) |
| CR 400.7g, h | a permission to cast a card, and the effect that granted it, find the spell on the stack | the grant holds the exact `ObjectId` in its permitted zone; casting returns the spell's `ObjectId`, and the spell records the zone it was cast from (`SpellOnStack.cast_from`) |
| CR 400.7i | an effect that lets a land be played finds the land on the battlefield | the effect frame binds the arrivals when the entry batch completes, including after a replacement choice |
| CR 400.7j | an effect or cost that moves an object to a public zone finds it there ("exile it, then return it", "if you do") | follow the arrival through a result binding (`Moved`, `CreatedThisWay`), an exile link, or `Paid(How::Exiled)` for an exile cost. `ObjectSelector::This` does not follow a move made by its own ability. |
| CR 716.3d | resolving an Adventure can give its caster permission to cast the permanent spell from exile | the selected Adventure replacement grants access to the exact exile successor. Bilbo’s competing exile replacement creates no grant. |
| [Tarkir: Dragonstorm release notes](https://magic.wizards.com/en/news/feature/tarkir-dragonstorm-release-notes) | an Omen uses its own characteristics while casting and on the stack | Vizier permits Twinmaw Stormbrood from the library. Charring Bite resolves into its owner’s library and shuffles it. A counter or loss of its only target sends it to the graveyard. |
| CR 111.12, 608.3f | a copy of a permanent spell becomes a token | the new object's kind |

Yue’s hand permission checks the spell being announced, so it can offer
Spew Flame from Smaug. Solstice Revelations likewise checks Charring Bite’s
mana value when it exiles Twinmaw Stormbrood. During targeting, the caster
sees the chosen spell name in the decision context and its profile in the
continuation. Both viewers see the spell once it reaches the stack.

Omniscience offers the ordinary hand cast and a cast without paying the mana
cost whenever both are payable. Additional copies grant the same choice.
Kicker, bargain, and required sacrifices still apply to the free cast.
High Fae Trickster changes the timing of an otherwise legal cast. Harbinger of
the Tides can supply its own flash permission for two more mana, including
when Omniscience pays its printed cost. If another effect grants flash,
Harbinger also offers the cast without the surcharge.

World War Hulk's chapter I (`Modification::NextSpellFree`) asks whether to
waive the mana cost before announcing X or kicker. Goblin Bushwhacker costs
`{0}` with the waiver or `{R}` without it. Kicking it adds `{R}` to either
price (CR 118.9d). A free cast fixes X at zero and excludes other
alternative costs (CR 107.3b, 118.9a). Declining leaves those alternatives
available. The engine skips forced choices and quotes the priority price
when the remaining announcements leave it fixed.

Amazing Spider-Man grants web-slinging `{G}{W}{U}` to colored legendary
spells. Scarlet Spider, Ben Reilly can pay its printed web-slinging `{R}{G}`,
the granted `{G}{W}{U}`, or its normal `{1}{R}{G}`. The engine offers distinct
payable prices in that order (CR 118.9a, 702.188a). After choosing the granted cost,
the caster can sacrifice Amazing Spider-Man for mana and still finish the
cast at that price (CR 601.2f).

Spells with a printed `{X}` can web-sling only at X = 0 (CR 107.3b). Flash
surcharges, kicker, bargain, and teamwork still apply (CR 118.9d). Declining
web-slinging keeps other alternatives available (CR 118.9a). For example,
Elektra, Daughter of the Hand can choose between web-slinging and sneak during
declare blockers if another effect grants flash and both costs are payable.

Sphinx of Forgotten Lore grants its chosen graveyard card flashback at that
card’s mana cost until cleanup. The permission survives the Sphinx leaving
play. A card with printed flashback keeps both prices. Either flashback cast
exiles the spell when it leaves the stack.

On its controller’s turn, Iroh, Grand Lotus grants graveyard Lessons flashback
for {1} and other instants and sorceries flashback for their mana cost. A
creature with an Adventure in the graveyard still needs another permission to
cast either face.

Casting the top card with Vizier of the Menagerie or Planetarium of Wan Shi
Tong moves each remembered library position up by one. A player who scried
the second card knows the new top. That knowledge stays private.

When Etali, Primal Storm attacks, its controller exiles the top card of each
library. They can cast the eligible spells in either order for free, or stop
and leave the remaining cards in exile. Choosing Charring Bite from an exiled
Twinmaw Stormbrood asks for its target. Once the cast commits, Etali offers
the remaining spell before anyone receives priority. The last spell cast
resolves first.

Scene links each Etali prompt to the resolving trigger and the cards still
in its exile group. Each cast names its card and spell face. Planetarium's
prompt links the resolving trigger to the inspected top card for the chooser.
Passing on that cast keeps the card on top and preserves the use for a later
scry or surveil that turn. Casting uses it for the turn and makes the spell
public when it reaches the stack.

When Yue, the Moon Spirit's activated ability resolves, Scene links the
prompt to Yue and shows the legal free casts from the chooser's hand.
Declining leaves the hand as it was. Solstice Revelations instead shows the
public card it exiled and the mana value bound. Its decline offer points to
that card and gives the hand as its destination. If the chooser casts an
alternate face such as Charring Bite, that face's instructions carry through
target selection and onto the stack.

For a paid cast during resolution, Scene shows the spell face and the mana
price when it is already determined. Chandra, Torch of Defiance's decline
offer shows the two damage dealt to each opponent. Bilbo, Thief in the Night
offers Spew Flame at its reduced price and keeps the exile replacement
visible through targeting, payment, and stacking. Boiling Rock Rioter
offers only eligible Allies owned by its current controller and linked to the
Rioter whose attack triggered the cast, even if another Rioter has exiled its
own Allies or control of the Rioter changed. Declining Bilbo's or
the Rioter's offer leaves the card in the zone it would have been cast from.

Volcanic Torrent’s cascade stops at the first nonland card with mana value
below five. If it finds Scavenger Regent, the chooser can cast Regent, cast
Exude Toxin at X=0, or decline. The resulting spell must also have mana
value below five.

In Scene, both cascade casts point to the same card in exile. Each offer
carries the instructions of the face it casts. A paid Exude Toxin offers
the legal values of X, and the chosen value follows the spell through payment
and onto the stack. An Adventure such as Spew Flame keeps its own instructions
on the target edge. After it resolves, the cast from exile offers Smaug.
A modal back face has its own catalog entry even when both faces have empty
spell instructions, as with Monica Rambeau and Photon, Living Light. Playing
Tidal Haven uses the back land's entry and puts it directly onto the battlefield.

Targeting Scavenger Regent with an opposing spell or ability triggers ward.
The spell or ability’s controller can discard a card of their choice to keep the spell or ability
on the stack. Declining counters it.

Exude Toxin costs {X}{B}{B}. At X=1 its stack mana value is 3. Casting it
without paying its mana cost fixes X at zero, spends no mana, and gives it
stack mana value 2. Both viewers can inspect this value. The v11 stack row
keeps the selected printing’s base value in `mana_value` and reports the
on-stack value in `effective_mana_value`.

Copying a prepare spell preserves `from_prepared`, including when copying a
copy. The copy spends no mana, fires no cast triggers and has no flashback
exit replacement. Both viewers can read `from_prepared` and `flashback` in
the observation and v11 stack rows. Text observations and Academy label the
first flag `prepare spell`.

In the experimental Scene input, a prepared Soul Tether in exile carries its
spell text and links to the permanent that prepared it. Its cast offer focuses
that exile copy. Casting it triggers Codie, Ravenous Codex once. The original
and its copy each create a Heartwood token. If the original was countered
first, Codie copies its last known spell text and prepare-spell identity.

Entry replacements prepare the new object before it enters. Karn, Argent
Defender suppresses triggers from artifact and creature entries after the
whole batch has entered and its entry replacements have applied.

Entry replacements supply instructions for the new object. The entering
permanent's controller orders applicable copy replacements before other
entry replacements (CR 614.12, 616.1c). Each accepted copy updates the
prospective copiable values. The engine uses the resulting face to find
newly applicable replacements and shows its visible characteristics during
the next choice. A later copy supersedes any extra counters from a previous
copy replacement (CR 707.9e).
For example, Essence of the Wild makes Rusted Sentinel enter untapped as a
6/6 Avatar, and Altered Ego can copy Clone and then copy another creature
without its X additional counters. Minting uses the pending entry's final
copy. A manifested card stays face down over the copy, and the two cards
in a meld permanent stay joined. An entry without a copy uses the retained
printing.

A permanent that becomes a copy on the battlefield keeps its object identity
and the noncopy effects already on it (CR 707.4). Unstable Shapeshifter keeps
Giant Growth's bonus, and a Clone copying the Shapeshifter inherits its
retained trigger as a copiable ability. The Ever-Changing 'Dane reads the
sacrificed creature's last known copiable values. Its retained activation
keeps its written cost of {1} and another creature. The announcement keeps
that text alongside the cost payable for this activation. Any reduction on
the next activation is evaluated from the copy's own circumstances (CR 707.9b).

A double-faced permanent keeps the physical face that is up under a copy
effect. Insectile Aberration copying Ravager of the Fells has mana value
zero (CR 202.3b) and keeps the copy effect if it transforms again. A token
created as a copy of Afflicted Deserter inherits both faces and starts with
the source's face up (CR 707.8a). Transform triggers see the resulting face.

When Zhao, the Moon Slayer has a conqueror counter, Dark Depths enters
as a Mountain with zero ice counters. Zhao’s separate ability makes it
enter tapped. If Zhao has also lost all abilities, the Mountain effect
still applies in layer 4 and Dark Depths enters untapped.

When several permanents enter together, the active player makes their entry
choices first, then the other player makes theirs. Each player chooses which
of their entrants to answer first. For example, Brought Back can return
Sorcerous Spyglass and Heraldic Banner together. Their controller can look at
the opponent’s hand and name a card before choosing Banner’s color, or choose
the color first. Both artifacts enter after the last answer. Each viewer can
see the name and color on the battlefield. Only the player using Spyglass
gets the private look.

A copy entering as Adaptive Automaton chooses its own creature type. The
grouped prompt includes all 367 creature types in CR 205.3m. Secluded
Courtyard’s colored mana keeps the chosen type until spent and can pay for an
ability of a creature of that type, including cycling from hand. If Zhao turns
Courtyard or Uncharted Haven into a Mountain as it enters, the land makes no
choice. Removing Zhao restores its printed mana abilities, with no chosen
type or color for that incarnation.

CR 400.7a to c (effects and prevention applied to a permanent spell continuing
on the permanent) carry nothing, because no supported effect applies to a
spell. Madness and stickers (CR 400.7k, m) are not modeled.

Each id handed across is itself an `ObjectId` and goes stale on the next move.
A creature exiled "until this leaves the battlefield" that leaves exile and is
exiled again by something else is a different object, so it stays in exile
when the first source leaves.

Card tests see the same rule. `force_permanent_on_battlefield`, `cast` and
`enter_and_settle` return the id of the object the card is when they return;
after a later move, use the id the move returned. A test that follows one card
through moves the engine made asks the support helpers `now`, `zone_of` and
`permanent_of` (`tests/support/inspect.rs`), which go through the card, and
moves it with `move_card` (`tests/support/game.rs`), which moves whatever
object the card is now and returns the one it becomes.

#### Transition handles

Inside `flow/`, acquire a `LatestAppearance` before moving an object.
Each move consumes the handle. Use the retired appearance for last known
information (CR 608.2h) and the arrival for the next move (CR 400.7).

```rust
let ogre = game.latest_appearance(ogre_id)?;
let exiled = game.move_appearance(ogre, ZoneType::Exile)?;
let lki = exiled.departed?.lki(&game)?; // PermanentLki for the departed battlefield permanent
assert_eq!(lki.object, ogre_id);
let returned = game.move_appearance(exiled.arrival, ZoneType::Battlefield)?;
```

A refused move returns `None`. A new object entering its first zone keeps
its id and has no departure. A meld split also yields the partner in
`meld_arrival`. Revealed library cards can acquire a new appearance within
the library (CR 701.20d). When an object ceases to exist, `cease_object`
records the departure for physical-copy capture.

`LatestAppearance` checks the slot generation when acquired. It admits
objects awaiting their first zone. Stored ids are copyable, so another
move can retire the appearance before use. A suspended event batch
retains ids and validates them at commit. Its result owns the same
`Transition` a direct mover receives.

`ObjectSelector::Paid` reads battlefield LKI when available. For an exile
cost it can follow the paying appearance to its immediate successor in exile
(CR 400.7j). Otherwise it uses the paying appearance while still in a zone.

#### Names

A binding's name says which id it holds:

| Name | Holds | Use it for |
| --- | --- | --- |
| `card`, `card_id`, `cards` | `CardId` | card-only zone readers, decklists, sideboards, ownership, and effects whose text says "card" |
| `object`, `object_id`, `objects` | `ObjectId` | zone lists, spells, permanents, targets, events and last known information |

The parameter type says which of the two a function works on:

```rust
// Works on one object, wherever it is; rejects a stale id.
pub fn zone_of(&self, object: ObjectId) -> Option<ZoneType>

// Works on cards alone: a token or a spell copy cannot be passed.
pub(crate) fn play_land(&mut self, player: PlayerId, card: CardId) -> Result<(), AgentError>
```

A caller holding an `ObjectId` narrows once with `card_of` and passes the
`CardId` on; a caller holding a `CardId` that needs the object asks
`object_of` at the point of use and does not keep the answer across a move.
`Object::is_card()` remains for code that only asks the question.

Names that do not bind runtime ids keep `card`: definitions
(`CardDefinition`, `CardDefId`, `card.rs`, which describe a card rather than
name an object in a game), card-name strings, and the published observation
and Python names (`CardData`, `StackTargetData.card_id`, serialized `card`
fields, `source_incarnation`, `target_incarnation`), which keep their spelling
and values for recorded evidence.

#### Storage and recorded bytes

A new object does not get a new storage row. Each card, token or copy has one
slot in `GameState::objects`, a flat vector, and a zone change rebuilds the
object in that slot and advances the slot's generation. An `ObjectId` is the
slot and the generation it was issued for (8 bytes, `Copy`); the zone manager
owns each slot's generation, and a lookup compares generations and reads the
vector, with no hash map. The store grows only when
a token or copy is created, and a zone change allocates nothing.

The store, zone lists and match-state hash use slots internally. Viewer
events can also report the slot of a visible card move. Cards take the first
slots in setup order, with main decks before sideboards. Each seat's main deck
and sideboard use card-name order when decklists are open and independent
seeded shuffles when closed. Tokens and copies follow in creation order.
A field recorded as a row number writes its slot,
and a field recorded as `{"entity", "incarnation"}` writes slot and generation
under those keys. The match-state hash therefore cannot tell a current id from
a stale one in the fields that used to hold a bare row; a later hash version
writes whole ids. Version 17 adds, with whole ids, the object that produced
each pooled unit of mana and each unit a payment spent. Older closed-decklist
replays can fail digest verification when the same seed rebuilds different
card identities.

### Zones

CR 400.1 names seven zones (ante aside). Each holds only the objects its rule
allows. Library and hand entries record which occupants are cards; the other
lists hold `ObjectId`s, and card-only readers narrow them through
`GameState::zone_cards`:

| Zone | Rule | Holds | Engine list |
| --- | --- | --- | --- |
| Library | CR 401 | cards, transient non-card objects | ordered `CardZoneEntry`: an `ObjectId` and optional checked `CardId` |
| Hand | CR 402 | cards, transient non-card objects | ordered `CardZoneEntry`: an `ObjectId` and optional checked `CardId` |
| Graveyard | CR 404 | cards, transient non-card objects | `ObjectId` |
| Exile | CR 406 | cards, transient non-card objects | `ObjectId` |
| Battlefield | CR 403 | permanents: cards and tokens | `ObjectId` |
| Stack | CR 405 | spells (cards and copies) and abilities | `ObjectId` for spells; `GameState::stack_objects` includes abilities and owns stack order |
| Command | CR 408 | emblems (CR 114.1) and cards placed there by a format (CR 903.6) | `ObjectId` |

Decklists and sideboards are outside the game and hold cards alone.

A continuous library-top reveal keeps one appearance while the same card stays
public, even when an overlapping grant ends. Revealing it again after it was
concealed renews its appearance in place (CR 401.6). Both seats retain any
printing they learned while it was public. A card revealed while in a library
during a resolving spell or ability (such as `Spinner of Souls`, `Reveal`,
`RevealLibraryTop`, `RevealUntil`, face-up pile splits, opponent-chosen reveals,
or `MillUntil`) likewise stays marked as revealed until that resolving spell or
ability completes (CR 701.20a), including across nested payments and
replacement shuffles, and expires as soon as resolution finishes without adding
constraints to hidden-world sampling. While a library reveal is live,
interchangeability keeps revealed and unrevealed copies separate.

Reordering or shuffling a library retires affected revealed appearances in
place while keeping the physical `CardId` in the library (CR 701.20d). For
example, when `Spinner of Souls` reveals a `Forest` on top of a multi-card
library, puts the revealed creature into hand, and puts the `Forest` on the
bottom, the `Forest`'s rank changes so its `ObjectId` and viewer `PublicId`
retire while `known_library` keeps it publicly remembered on the bottom;
putting two or more revealed cards on the bottom in a random order retires
every revealed card placed that way. By contrast, a private look without a
reveal, a declined trigger, a placed revealed card whose rank from its
destination end is unchanged across the whole operation (such as a lone
remaining card placed on the bottom of a one-card library, or two revealed
cards placed back on the bottom in their original order), and an unplaced
revealed card shifted by another card's placement all keep their `ObjectId`. A
rules shuffle retires every revealed appearance in the shuffled set even when
the same physical card lands back at its old rank, and any ensuing top reveal
uses the current object.

"Shuffle and put that card [at an end]" search instructions (CR 701.24b —
`Cruel Tutor`, `Campus Guide`, `Loyal Tutor`, `Old Thrush`) run as one compound
operation (`Effect::ShuffleAndPlace`): only the non-selected library cards are
shuffled (retiring revealed appearances in that remainder), and the selected
card is placed at the requested end before standing top-of-library visibility
refreshes. With `Melek, Izzet Paragon` on the battlefield, resolving `Cruel
Tutor` or `Campus Guide` never exposes or emits `CardRevealed` for an
intermediate random card from the shuffled remainder, leaves rank 1 beneath the
placed card unknown and resampleable, and keeps an already-on-top selected
card's appearance live with no spurious Melek re-reveal. Placing a buried
revealed card on top (such as the basic land revealed by `Campus Guide`)
changes its rank and renews its `ObjectId` before Melek reveals the new top
card; placing an unrevealed buried card on top (as with `Cruel Tutor`) keeps
its `ObjectId` until Melek reveals it.

A controller-only look provides
private knowledge. A cast, activation or special action holds a changed top
out of view until that operation commits (CR 401.5). A mana ability commits
when its costs are paid, before any choice of output. When it pays for an
enclosing spell or activation, that operation keeps the top concealed until
its own costs are paid and it commits. An unknown replacement top stays
eligible for sampling until a viewer learns it.

```rust
for card in game.state.zone_cards(ZoneType::Hand, player) {
    // card: CardId
}
for object in game.state.zones.zone_objects(ZoneType::Graveyard, player).iter() {
    // object: &ObjectId; a token that just died may be here
}
// One card, wherever it is now:
let zone = game.state.zones.zone_of(game.state.object_of(card));
```

A prepared permanent carries `"prepared"` in `Permanent.designations` on its
battlefield appearance rather than a continuous-effect record. Both viewers see
the designation in observations, semantic text, Academy, and Scene (as a sparse
`prepared` program on the permanent node); frozen v11 policy inputs omit it. Its
linked spell copy in exile belongs to whoever controlled the permanent when the
copy was created. Casting permission follows the
permanent’s current controller. Both viewers see the current caster and the
`follows_source_controller` term. If Agent of Treachery takes Blossom-Blessed
Angel, its new controller can pay for the linked Seed Suture and cast it during
their main phase with an empty stack. Emergency Phytomedic’s controller can
still cast its own Seed Suture.

Phasing out removes the copy immediately. The permanent stays prepared. On
phase-in its current controller creates a fresh copy of its current copiable
prepare spell, if it has one. A prepared Goblin Glasswright copying Quill-Blade
Laureate loses Craft with Pride on phase-out and gets Twofold Intent on
phase-in. If it phases in as Gray Ogre, it stays prepared with no copy.

Casting the copy ends preparation when payment commits, even if another
permission supplies an alternative cost or the spell is later countered.
Leaving the battlefield also ends preparation, and the next state-based
check removes the exiled copy. A returning Angel creates a fresh copy.
A Command bound to the departed Angel is stale even at the current decision
revision.

Skycoach Waypoint can target any creature. When its ability resolves, an
unprepared creature with a prepare spell becomes prepared and creates its copy.
Preparing it again has no effect. The three FRA creatures that prepare during
upkeep check their designation both when upkeep begins and when their trigger
resolves. Infinite Coursework taps and unprepares its attached creature when
the Aura’s entry trigger resolves. Only that creature’s copy ceases to exist.

Emeritus of Truce gives the chosen player a flying Inkling before comparing
creature counts. Its trigger can prepare only the battlefield appearance that
triggered it. Its prepared Swords to Plowshares exiles the target creature
and uses its last known power for the life its controller gains.

When Croaking Counterpart's Frog copy of Encouraging Aviator attacks, it
prepares the original blue Jump instant. The copy exceptions for color,
creature types, and power and toughness apply to the Frog.

An ordinary token or copy that leaves the battlefield or stack is briefly in another
zone until state-based actions are checked: a token in any zone but the
battlefield (CR 111.7, 704.5d), a copy of a spell in any zone but the stack, and
a copy of a card in any zone but the stack or battlefield (CR 704.5e). It keeps
its kind there; such a token can't return to the battlefield (CR 111.8), exile
grants skip it, and `flow/sba.rs` removes it by its kind. A selection that
reads a zone or the cards milled or discarded this way (`Effect::SelectObjects`,
authored in card JSON as `"SelectCards"`,
over `Zone`, `ZoneOf`, `LibraryTop`, `LibraryTopOf`, or `CardsThisWay`) offers
cards alone; a selection over other objects, such as the token an effect just
created (`CreatedThisWay`), still offers that token.

Library and hand entries hold an appearance and its optional physical card.
Non-cards awaiting state-based actions have no card association. Keeping both
ids in the entry lets `zone_objects` borrow an appearance without treating a
physical card id as one. The single entry sequence owns membership and order;
there is no parallel list to
synchronize. `GameState::zone_cards` delegates to the borrowed view's `cards`
iterator, which reads stored card ids and skips visitors. Other zones keep
mixed `ObjectId` lists and narrow at that same boundary.

`zone_objects` borrows an ordered view of the underlying object ids without
allocating. Size, top, shuffles, hidden-world reassignment and observations
include visitors at their original positions. Reordering moves the typed entry;
it cannot insert an unchecked id. Every entry serializes as its slot
number, preserving the old zone bytes and match-state hash. Shuffles operate on the
whole entry sequence, preserving RNG consumption. This matters even at decisions:
a Treasure sacrificed for mana remains in the graveyard during its color choice,
before state-based actions run.

Outside the game is not a zone (CR 400.11). Sideboards are fixed rosters held
beside the game (see [Decks](#decks)); a companion starts there and is put into
its owner's hand by a special action (CR 702.139a, 116.2g), becoming a card in that
zone.

### Where the engine departs from the rules

- **Shared zones are stored per player.** Battlefield, stack, exile and command
  are shared zones (CR 400.1); the engine keeps one list per player for each.
  Stack order is `GameState::stack_objects`.
- **Drawing retains the existing mixed-zone behavior.** `Game::draw_cards`
  moves the top library object to hand and increments draw history even when
  that object is a transient token. Card-only selection skips that token, but
  drawing does not skip ahead to another object.
- **Ante is not modeled** (CR 407).
- **Observations keep their names and columns.** The observation API's
  `CardData` rows cover cards, tokens and copies alike, and its `is_token`
  column is set for tokens and for copies of spells. Observations stay
  byte-identical to the layout frozen evidence was recorded with; the column
  reads "not a card", which is what a viewer can tell. The match-state hash
  likewise records a token's or copy's characteristics with `is_token` set.

## Experimental Scene graph

The chooser sees a graph of players, objects, effects, and the turn.
Player nodes carry life, zone counts, opening-hand progress, floating mana
(including combat-expiring, spend-restricted, and spend-effect mana classes),
and how many lands the active player has played this turn (zero for the
non-active player; lands put onto the battlefield by effects do not count),
plus sparse programs for player counters, schedule entries, and turn history
([runtime facts, history gating and coverage](#runtime-facts-history-gating-and-coverage)).

Each object node links to its printing when disclosed and uses one of two
column layouts selected by `SceneConfig.card_frames` (both share the object's
single attention token):

- **Default (`card_frames=False`, 20 columns):** carries zone, rank, ownership,
  control, battlefield `power` and `toughness` (zero off the battlefield),
  damage, combat state, `face_down`, stack/spell metadata (`stack_depth`,
  `is_copy`, `from_prepared`, `kicked`, `x`), `summoning_sick`, `is_token`, and
  `exhausted_abilities`. Native projection skips card-frame extraction and
  packs only these 20 columns; battlefield permanents still carry runtime
  programs for counters, counters put this turn, `entered_this_turn` (when true),
  `power_up_activations` with the activation count (when non-zero), permanent
  status and designations (`phased_out`, `harnessed`, `suspected`, `prepared`),
  `class_level` (when non-zero), `chosen_mode` indices, and effective
  characteristics (so an animated or earthbent land reads as a creature with its
  granted keywords, counters such as `+1/+1` or loyalty are preserved, and
  permanents differing in recent entry, power-up activations, status, or
  designations remain distinguishable without adding node columns).
- **Card frames (`card_frames=True`, 47 columns):** populates `power` and
  `toughness` across all visible zones and appends 27 explicit frame columns —
  `mana_value`, `plus_one_counters`, `outside`, all nine card types,
  `is_legendary`, and v11's 14 evergreen keyword flags in `Keyword::ALL` order.

The source of an object's rules characteristics depends on what the viewer can
see (card-frame columns and off-battlefield `power`/`toughness` apply when
`card_frames=True`):

- **Battlefield permanents** use layered characteristics. With
  `card_frames=True`, a face-down manifest with a public `+1/+1` counter reads
  as a 3/3 creature (`is_creature = 1`, `plus_one_counters = 1`,
  `mana_value = 0`) whichever card is underneath; with `card_frames=False`, it
  reads 3/3 with `face_down = 1` and its runtime programs. The
  effective-characteristics and counter programs carry non-evergreen keywords
  and counters such as loyalty in both layouts.
- **Announced and stacked spells** use the chosen face and X. A pending copy
  uses its copied face, and a stacked spell includes granted keywords.
  Drogskol Armaments takes mana value 2 from its front face when choosing a
  target, paying the cost and reading the spell on the stack. Void Winnower
  therefore forbids it and allows Lanterns' Lift (mana value 1).
- **Visible cards** use their current appearance, including object counters.
  Fire Nation Warship in hand is a 4/4 artifact with reach and mana value 3.
  Cards without power or toughness read zero for the missing stat.
  With two creatures in play, Suki, Kyoshi Warrior reads as a legendary 2/4
  with mana value 4 during scry, at her remembered library rank, at
  announcement and on the stack (CR 604.3).
- **Known card counts** in hand, the disclosed deck pool or a sideboard use the
  printing and its owner to evaluate board-dependent stats. Concealed hand
  and exile cards have zero frame columns. A departed target has
  `zone = 0` (`outside = 0` when `card_frames=True`) and only the
  characteristics its last-known record retained.

Outside-game cards appear in both layouts at `zone = 0` (with `outside = 1`
when `card_frames=True`, distinct from departed-target references at
`zone = 0, outside = 0`). An offered, selected or publicly revealed copy gets
its own node. Scene groups remaining copies by owner and printing when the
viewer knows that owner's decklist and either its main deck or a visible
in-game object can access outside the game. Pop Quiz in the main deck makes
available Lessons visible before casting. Taking a Lesson moves one copy to
hand and reduces the remaining count. A Pop Quiz left in the sideboard cannot
disclose that inventory on its own.

Effects hold text for abilities, continuous rules (including
`NextCreatureCastFlash`, `CantActivatePowerUp`, `CastOnlyFromHand`,
`GraveyardInstead` exile-on-death replacements, and continuous `MinBlockers`),
and resolving instructions, linked to their subject permanent or player by
`Affects` edges. The turn node holds the game clock (turn, phase, step, step
after passes, and remaining count) and carries the active `day_night` program
(`DayNight::Day` or `DayNight::Night`) when day or night is set. Encoding
runtime facts as sparse node programs and standing edges leaves both the
20-column and 47-column layouts unchanged so 0.3.x Scene checkpoints keep
loading, giving newly added program words a zero embedding while preserving
existing weights.

The engine's decision view attaches the current question to a span of its
holder's text. For example, a modal spell's target offer points to the exact
creature and the bullet that asks for it. Once chosen, the same binding is
a committed answer. For an announced payment or combat damage assignment the
holder carries the current balance. Each offer gives the proposed payment
or amount. The next decision shows the new balance.
Flashback offers carry the selected permission's effective mana cost and
additional costs. An announced or stacked spell cast with flashback shows
that it will be exiled on any stack exit. Warp offers carry the Warp keyword
even when the mana price matches the normal cast. A later cast from Warp
exile carries the play grant, not the Warp payment keyword. An exile-from-hand
payment binds each choice to the card its payer can see.

Scene has six edge kinds. Answers bind choices and established context to
text. Source edges connect a spell copy or ability to its origin. Affects
edges connect continuous effects to their subjects. Attached edges identify
the host permanent or player, including when a pending entry specifies its
attachment. Attacks and blocks link combatants and attack targets.

Every legal action has an answer edge with its native slot. A pass or
numeric choice can point back to its holder. A pile choice points to a node
for the pile, with edges to members the chooser can see. Concealed cards
have no join to their exact occurrence. During priority the turn's question
points to the top stack item, if any.

The Scene policy encodes each holder's program longer than two tokens with
either a contextual packed GRU (`encoder="gru"` / `"separate-gru"`) or the
default pre-norm Transformer (`encoder="transformer"`, `program_depth=2` layers
by default), then pools the contextual token states inside each edge's span;
shorter programs bypass the sequence encoder and pool raw token embeddings
directly. The Transformer encoder runs packed variable-length attention with the
same head count as the board blocks (`SceneConfig.heads`), per-head QK RMSNorm,
FP32 rotary position embeddings (requiring an even head width), a feed-forward
layer per block (`2 × width` ReLU on `backbone="layernorm_relu"`, or a
64-aligned parameter-matched `SwiGLU` on `backbone="rmsnorm_swiglu"`), and a
final norm (`LayerNorm`, or `RMSNorm` with `eps=1e-5` on `rmsnorm_swiglu`)
before pooling, without padded length buckets.
That span, the literal, and the committed or offered status contribute
to the edge binding. Each node kind projects its columns through a two-layer
projection and normalizes its printed card content, summed live text, and
column streams separately with `LayerNorm` before combining them; absent streams
remain zero and multiplicity stays on the count path. After attention, every
board block exchanges messages in both directions on committed and offered edges,
followed by a feed-forward block whose expansion multiplier is `SceneConfig.mlp_mult`
(or `SceneConfig.heads` when `mlp_mult` is `None`). Each direction uses separate
incoming degree normalization for the two statuses. The graph keeps the same
attention tokens as the visible position. Fresh policies scale residual output
projections by `1 / sqrt(2 * num_layers)` (`depth` in board blocks,
`program_depth` in program blocks), start edge-message output projections at
zero, and initialize the final critic projection with `gain=0.01`.

To score an offer, the policy reads its two endpoint states, its binding,
and the elementwise product of the holder state and binding through a hidden
`ReLU` (or `SiLU` on `rmsnorm_swiglu`) layer to a scalar logit. The value head
computes a count-weighted mean over live nodes (after a `ReLU`/`SiLU` hidden
projection, accumulated in fp32 so stacked copies match their unstacked
expansion), concatenates it with the chooser's player node and the turn node,
and maps that through a hidden `ReLU`/`SiLU` layer in fp32 to a scalar value.
Both the 20-column (`card_frames=False`) and 47-column (`card_frames=True`)
layouts and both backbones load through the Scene checkpoint reader; checkpoints
written before `card_frames` was recorded infer it from their saved object-node
columns, and checkpoints omitting `program_depth`, `mlp_mult`, or `backbone`
from both `architecture` and `agent_hypers` default to `2`, `None`, and
`"layernorm_relu"`. Checkpoints with `encoder="transformer"`
record `program_encoder: "rope_qk_norm"` in their architecture receipt; earlier
transformer checkpoints without it are refused on load with their writing
revision, while `encoder="gru"` checkpoints keep their existing receipt
unchanged. Serving gives installed words absent from the checkpoint's learned
keys a zero embedding. Private Scene checkpoints with any other architecture or
node layout report their writing revision on load.

Printings have no learned card-ID embedding and no identity dropout: every
card is encoded from its public printed program and rules-derived object
columns. When a printed or runtime instruction references another definition, host preparation expands
the reference transitively to that definition's public printed content,
falling back to the generic reference marker on a cycle (such as Hare
Apparent). Both layouts share the expanded printing programs and their bound
integer rows in the process's host catalog. Card-naming prompts and committed
name choices keep a public name literal so printings with identical rules text
(such as Bear Cub and Runeclaw Bear) stay distinguishable when named. Vector
self-play retains the chooser's native decision with the sampled action and its
behavior probability. Flat
tables hold nodes, answer edges, native action metadata, and interned
programs. Each collection scope, loaded evaluator, scalar player and Academy
session caches card-rules vectors at fixed weights, device and precision.
The encoder processes all cache misses in one pass. Collection discards its
cache before the optimizer step. The learner recomputes the vectors with
gradients. Scene uses no stochastic identity dropout, so at fixed weights and
precision both training and evaluation reproduce collection log-probabilities
and values within batching tolerance.

Scene applies the same action capacity as v11. A first-legal prefix keeps
the engine's original indexes, and the native action kinds determine the
action-type-uniform learning reference. Step outcomes and replay records use
the ordinary vector game path.

### Runtime facts, history gating and coverage

A permanent carries its effective types and keywords in `EffectiveCharacteristics`.
Additional programs record differences from its shown printing in color, subtype
(including Ally, Lesson, and all creature types), name, ward, conditional
hexproof, and protection. For example, Honest Work changes a Gray Ogre's name
to Humble Merchant and its subtype to Citizen. Its color stays red, so there
is no color program. Face-down objects and anonymous tokens have an empty
printed baseline for these comparisons. `AbilitiesLost` clears printed
abilities and `HexproofFromLost` clears printed conditional hexproof. Later
grants appear even when they restore a printed ability.

**History and folding.** Two identical Gray Ogres can fold into one node even
if only one attacked. If a disclosed roster includes Varragoth, Bloodsky Sire,
its boast ability reads that history. The attacker then carries
`AttackedThisTurn` and has its own node. Scene and
[object interchangeability](../managym/README.md#indistinguishable-objects)
use the same history mask over both rosters, sideboards and reachable cards.
Closed decklists enable all history. Source-specific reads also follow the
permanent's effective abilities.

- Player nodes carry positive counts as `[word, n]` and previous-turn counts as
  `[word, LastTurn, n]`. Flags omit the count. Creature deaths use the
  respective player's `CreaturesDied` count.
- Permanent history distinguishes damage taken (`DealtDamageThisTurn`), damage
  dealt (`HasDealtDamageThisTurn`), combat damage, attacking, and becoming
  tapped. `Damaged` and `Crewed` edges identify other live permanents.
  `DealtCombatDamageTo` links a live source to the hit player. The player's
  deduplicated `CombatDamageSource` summaries retain legendary status, types,
  colors and creature types after the source leaves.
- With a graveyard-arrival reader such as Night Nurse, a card that entered the
  graveyard this turn carries `PutIntoGraveyardThisTurn`. A card that arrived
  from the battlefield also carries `FromBattlefieldThisTurn`. With
  Spider-Islanders in the roster, `DiscardedThisTurn` distinguishes the copy
  eligible for Mayhem.
- With a draw-history reader such as Sylvan Library (or under closed
  decklists), a card in hand drawn this turn carries `DrawnThisTurn` for its
  owner (or a turn controller sharing their information), keeping held twins
  distinct when draw history is recorded. Viewers of a revealed opponent
  hand see identical copies fold together when their only difference is
  private draw history. In an open-decklist match with no draw-history reader,
  `DrawnThisTurn` is omitted and identical copies in hand fold together.
- A stacked spell carries its nonempty `ManaSpent` receipt if a roster card
  reads mana or colors spent, the decklists are closed, or the spent mana
  grants entry counters, keywords or copy triggers.
- `EnteredThisTurn` and `CounterPutThisTurn` keep their unconditional 0.3.x
  encoding.

**Current state.** Player nodes carry counters, enduring story, previous-turn
ownership, extra turns, additional combats and additional end steps. Scheduled
turns and combats appear in play order per player, with consecutive identical
entries counted together. Permanents carry transform count, first-strike
participation, loyalty activation, granted firebending, unblockability,
phased-out status, designations (`harnessed`, `suspected`, `prepared`), Class
level, chosen trigger modes, and `[CastWith, <keyword>]` on non-face-down
permanents cast via a keyword alternative or permission (such as `Sneak`,
`Evoke`, or `Warp`). `EntryController` identifies the original controller after
control changes.
Spent graveyard types belong to the granting permanent, with a false boolean
when the other player spent the permission. `UsedAbility`, `AbilityResolved`,
and `AbilityTriggered` identify the ability by its text. Acquired trigger
counts follow the effective grant while it lasts.

**Zone cards.** Each non-`Prepared` play grant on a visible card has its own
program and span alongside the card's counter programs. Tokens and spell copies
set `is_token`. A viewer with permission to see a face-down exile card sees
its identity and `face_down` bit. Other viewers see the concealed exile count.

**Stack objects.** `EffectiveCharacteristics` records keywords that differ
from the printing in either column layout. A physical card cast from outside
the hand carries `[CastFrom, <zone>]`, and a spell cast with a keyword
alternative or permission carries `[CastWith, <keyword>]` (leaving `kicked`
strictly for optional additional costs). Stack objects carry source power when their instructions
read it, including last known power after a sacrifice. Activated abilities
carry the paid amount when their effects read it.
When the source has left the battlefield, its stacked activation carries any
roster-relevant `DealtCombatDamageTo` edges and its stacked trigger carries
the `AbilityResolved` count.

**Coverage.** The inventory checks every field of `TurnData`, `PlayerData`,
`PermanentData`, `CharacteristicsData`, `CardData`, `StackObjectData` and
`SpellData`. Five per-record fields are deliberately omitted: Scene shows live
zones, the unseen pool and the remaining sideboard, so it omits initial main
and sideboard counts; permanent and keyword counter timestamps are inputs to
layer evaluation; and the legacy `CardData.x` field is empty on non-stack
cards.

Scene also intentionally omits v11's flat `recent_events` buffer
(`policy_history`) and legacy `decision_memory`, leaving both the 20-column
(`card_frames=False`) and 47-column (`card_frames=True`) layouts unchanged.
Rules-relevant turn and card history is already carried by `HistoryReads`-gated
Scene node programs and `Answers` edges. Cross-turn opponent inference belongs
to Track 2's viewer-safe public fact log (`public_facts`) and hand-belief
models ([belief and memory](belief-and-memory.md)), avoiding the v11
`recent_events` restriction on exact-quota two-seat batch cuts
([batch boundaries](learning.md)) and legacy `decision_memory`'s
dispatch-dependent pass visibility. That omission rests on the v11
`recent_events=False` null (no Scene event-suffix run has been measured; adding
event nodes later would change Scene checkpoint layouts). Tests check the
admitted vocabulary for every object history bit and project each player
history bit in isolation for both the current and previous turn.
[Scene field inventory](../managym/src/scene/coverage.rs)

When a 0.3.x checkpoint rebinds, a new one-token flag such as
`WasActiveLastTurn` adds a zero embedding to the text sum and preserves logits
and values. Facts that reuse learned words, carry numbers, or add edges can
change scores through the checkpoint's existing weights.

## Resolution contracts

**Pre-priority stabilization.** `Game::stabilize_before_priority` is the sole
authority before priority is published: collect triggers from committed events,
commit one simultaneous batch of state-based actions, repeat until none fire,
put waiting triggers on the stack in APNAP order, and publish priority only
when nothing remains. State-based actions discovered together share one
pre-batch trigger snapshot. A departure's last known information still sees
both kinds of opposing counters removed in that batch (CR 704.8). Departures
commit in `ObjectId` order; a stale id is rejected rather than followed after
a zone change.

A player who casts a spell, activates an ability, or takes a special action
while holding priority keeps it and resets the pass count (CR 117.3c).
A mana ability used during payment leaves the count alone until the enclosing
action or resolution finishes. For example, after the active player passes,
the count stays at one while the other player taps an Island or sacrifices a
Treasure to cast an instant. It returns to zero when the cast completes.
Placing waiting triggers on the stack keeps the holder and restarts the pass
count, since earlier passes were over a smaller stack (CR 117.4, 117.5). The
active player receives priority first in steps that grant priority and after a
spell or non-mana ability resolves (CR 117.3a–b).

Time Stop and Sundial of the Infinite end the turn during resolution. The
engine drops earlier waiting triggers, exiles the stack, and checks state-based
actions while still in the interrupted step. A required legend choice pauses
the procedure there. New triggers wait until cleanup, after the active player
discards and marked damage clears. If a player gets priority in cleanup,
another cleanup step follows (CR 514.3a). "Until end of turn" and "this turn"
continuous effects end at cleanup (CR 514.2), while the turn itself does not
roll over until cleanup finishes without priority — so per-permanent turn
history (`PermanentHistory` flags, `loyalty_activated_this_turn`,
`chosen_modes_this_turn`) and once-each-turn ability uses stay intact across
cleanup priority and clear only when the next turn begins. Combat-only control
ends when combat ends. Turn-long control applies to every cleanup discard that
turn.

When casting Biogenic Upgrade, choose one, two, or three creatures and announce
how the three counters divide among them. Each target gets at least one.
A copy keeps the amount assigned to each slot when its targets change.
If a target becomes illegal, its share is lost. Each legal target receives its
share, then doubles all its +1/+1 counters, including any it already had.

The Dominion Bracelet locks its activation price using the equipped creature’s
power. When several Bracelets grant that ability, each offer identifies the
Bracelet it exiles. The payment receipt retains that object and the mana spent,
even if the ability is countered. Construct a Cosmic Cube puts its sacrifice
trigger on the stack when a placement crosses seven plan counters. A successful
sacrifice puts a separate targeted control trigger on the stack. Once either
card’s control effect resolves, the chooser makes decisions during the targeted
opponent’s next turn using that opponent’s resources.

**Stack residency during resolution (CR 608.2).** A spell or ability resolving
from the stack stays in `GameState::stack_objects` until its final step
(CR 608.2m/n). When Airbender Ascension blinks Clone, the trigger is still
visible in Academy while the player chooses what to copy. An exact snapshot
counts the trigger in `stack_len` and resumes at that choice.

A spell cast during resolution can target the resolving spell or ability
(CR 608.2g). It'll Quench Ya! can target the Solstice Revelations that cast it.
Solstice Revelations finishes resolving first. The counterspell
then has no legal target and leaves the stack (CR 608.2b, 608.2m).
An ability leaves without resolving if all its targets are
illegal (CR 608.2b), its intervening “if” is false (CR 603.4), or it is
countered (CR 701.6b). Ending the turn clears even the resolving ability
(CR 725.1b).

If Ward counters a spell before Teach by Example can copy it, the copy
trigger still needs its final face, choices and targets. When a spell leaves
the stack, all waiting and stacked triggers that refer to it share a
`CopiableSpell` snapshot. Stack copies and reflexive triggers that carry
the same context keep that snapshot. A resolving frame reads it from its
stack entry. The last referring trigger releases it when it leaves, and
`SpellLki` retains the original mana payment.

**Ability identity and use limits (CR 602.5b, 603).** An inherited trigger keeps
the recipient as its source and carries the donor definition (`inherited_from`),
donor slot (`ability_index`) and event through placement, copying and
resolution. Koh, the Face Stealer inheriting Olivia's Attendants shows
Koh's name and controller and reads `trigger_damage` from Olivia's damage
condition. Koh's printed triggers have no donor.

- **Per-turn and per-object limits.** `AbilityKey` identifies a source
  incarnation, an `AbilitySet` (`Printed(face)` or `Acquired(grant)`), and an
  `AbilitySlot` (`Triggered(index)` or `Activated(index)`). Once-each-turn
  triggered and activated abilities share one per-turn ledger on `TurnState`,
  which clears only when the turn rolls over (CR 514.3a). Once-per-object
  activated limits (`once_only`, `exhaust`, `power_up`) record
  `(AbilitySet, AbilitySlot)` on the permanent. Because marks follow ability
  identity instead of a position in the effective ability list, an earlier
  grant expiring or ability loss stripping nonmana abilities never shifts a
  spent mark onto another ability (CR 602.5b). A limited trigger spends its
  use when it fires; an optional once-each-turn instruction spends its use
  when taken. Each recipient of a shared grant has its own allowance, and
  Koh gaining Earth Kingdom General's ability again gets a fresh allowance.
  Only a resolving ability advances its resolution count. Delayed and
  reflexive triggers have no key and report zero resolutions on the stack.
- **Event descriptions.** Printed and inherited triggers name their condition.
  Cityscape Leveler reads “Cityscape Leveler — When you cast this spell: …”.
  Delayed triggers such as Unearth's end-step exile read “delayed ability”
  (CR 603.7). A reflexive trigger shows the source and effects, with its
  intervening condition when present (CR 603.12).

**Event boundaries.** `Game::settle_event_boundary` reconciles day and night
and checks state triggers after a whole event batch commits, before each frame
instruction, and before frame completion. A wipe that removes Emperor
Crocodile and its companion together exposes only the final board. Discarding
a hand and drawing in separate instructions can trigger an empty-hand ability.
Maro survives because the draw restores its toughness before the next
state-based check (CR 704.4).

Captured abilities wait in `pending_triggers` through choices, snapshot
restore, and loss of the source ability (CR 113.7a). Payment rollback restores
the pre-payment state. Viewers first see a waiting ability at placement during
pre-priority stabilization. A printed or granted state trigger cannot fire again
while its occurrence waits for placement or remains on the stack, including
during resolution (CR 603.8). Once it leaves, a condition that still holds
triggers again at pre-priority stabilization.

A single instruction can make several changes between checks. The untap step
also has no mid-step check.

**Proposed events.** Damage, life change, mill, destruction, counter change and
zone movement are submitted as a typed `ProposedEvent` before any state mutates.
State-based destruction for lethal damage or damage from a source with
deathtouch (CR 704.5g–h) submits `ProposedEvent::Destroy` with
`EventCause::StateBasedAction`, sharing the single `Keyword::Indestructible`
check with spell and ability destruction. A destruction stays a proposed
`Destroy` while something can replace it: a regeneration shield (an
until-end-of-turn `ReplacementEffect::Regenerate` record, CR 701.19a) or a
shield counter (CR 122.1c, `EventCause::Effect` only). Otherwise it becomes the
graveyard move, which has replacements of its own.
The affected player or object's controller chooses among competing applicable
replacements (CR 616.1). The engine retains the batch and its caller through
each choice, rechecks applicability, then commits the results together. When
both players have choices for the same batch, the active player chooses first
(CR 101.4). If a board wipe also sends a nonactive player's melded permanent to
the graveyard, that player orders its two cards (CR 713.8a) after the active
player finishes choosing replacements. Manifest Dread finishes the face-down
entry and its replacement choices before processing the other card's
graveyard move.
Triggers and observations see the committed events. For example, a player
chooses whether Crystal Barricade prevents a Bolt on another of their creatures
before a damage doubler applies. Lifelink uses the damage actually dealt by
each source. Angels of Vitality replace that source's gain before the damage
batch commits.

Permanents instructed to connive together finish one at a time (CR 701.50c).
The first player in turn order, starting with the active player, who controls
a remaining permanent chooses which one connives next. If it has left the
battlefield, use its last controller and never put its counter on a new
appearance. Draw replacements and discard choices finish before the next
permanent connives. No one receives priority in between.

`ReplacementEffect::ConniveInstead` checks the conniver's owner, its current
or last controller, and the card predicate. Its effects run under the
replacement source's controller with the conniver remembered. Leader,
Super-Genius makes you draw before your creature connives. The same replacement
can apply only once to that event (CR 614.5). [Leader, Super-Genius](../managym/cards/data/msh.json)

At a damage or counter replacement choice, Scene points the prompt at the
recipient. It shows the proposed amount and the source the chooser can see.
Damage records whether it is combat damage. Counter placement records the
counter kind, who places it, its original cause (effect, cost or turn action),
and whether an earlier replacement has modified it. Each offer points to the
permanent supplying or carrying the replacement and gives its rule. For
example, an opponent facing a Lightning Bolt, Twinflame Tyrant and Fated
Firepower with one fire counter can choose which rule applies first. Doubling
first deals seven damage. Adding one first deals eight.

For a pending zone move, Scene shows the source and destination zones and
identifies the moving card when the chooser can see it. When Seize the Spoils
discards Lightning Bolt as a cost, the prompt points to the Bolt in hand and
names Seize the Spoils as the source. Each Dryad Militant offers its own exile
replacement.

For token creation, the prompt points to the player creating the tokens. It
shows how many they would create, the token printing or copiable values, and
entry terms such as tapped. With one creature card in the graveyard, Revenge of
the Rats proposes one tapped Rat. Two Doubling Seasons make that four tapped
Rats in either order. For a life change, the prompt points to the player whose
life would change. Each lifelink gain names its own damage source and amount
after prevention. The damage and all the gains commit once the last player
has chosen a replacement order.

For a mill (`Effect::MillCards`), the prompt points to the milling player and
shows the proposed count and resolving source (`EventWord::Mill`). Zero-count
mills and mills from an empty library enter no proposal, so mill replacements
never apply or prompt on them (CR 701.17b, 614.7). With both The Water Crystal
(`+4`) and a mill doubler (`*2`) affecting a mill 2, the milling player chooses
between milling 12 (`(2 + 4) * 2`) and milling 8 (`2 * 2 + 4`). Every seat's
mill replacements finish across the batch before the engine reads any library
cards or expands the surviving counts into library-to-graveyard `ZoneMove`s
(CR 616.1g), so graveyard replacements such as Dryad Militant still apply to
the moved cards without exposing unseen library cards during the mill choice.
`Effect::MillUntil` ("reveal until") is not keyword mill and goes straight to
graveyard moves.

A mode chosen during resolution carries the instructions that choosing it will
execute. For example, when Uncharted Voyage targets an opponent’s Gray Ogre,
the Ogre’s owner chooses the top or bottom of their library. Scene links the
resolving Voyage to that Ogre and shows the caster’s remaining surveil
instruction. A resolving effect can also point to a selected object or to
the next subjects of a repeated instruction. A pending scry or surveil
completion identifies the event and its player. If a remaining instruction
uses a departed source’s power, the resolving node carries the power the
rules will use.

When Bushwhack resolves its search mode, Scene shows the chooser their
library in printing order. Each basic land has a legal offer pointing to its
card and carrying the instructions to reveal it, put it into hand and shuffle.
Declining also shuffles the library. In a search for several cards, such as
Springbloom Druid’s, the prompt marks the cards
already chosen and gives the remaining minimum and maximum. Finishing with
one card runs the selected branch.

For Elemental Teachings, Scene marks earlier search picks and shows how
many more names the search can take. Each offered land has a new name.
The opponent's split shows the revealed lands and how many still go to
the graveyard. The first pick stays revealed and marked until the split
commits. Then the chosen lands go to the graveyard and the unchosen lands
enter tapped.

When Yuyan Archers enters, Scene shows that the chooser is selecting from
their own hand. Each offered card carries the discard and draw instructions.
Declining leaves their hand and library as they were.

When Dai Li Indoctrination resolves its reveal mode, Scene links the discard
prompt to the opponent and shows the nonland permanent filter. The reveal
adds every printing in that hand to the opponent’s known hand counts. Each
legal offer points to the card the opponent will discard.

When Perforating Artist's raid trigger reaches the sacrifice choice, Scene
links the prompt to the resolving ability and to the player selecting a
permanent. Each legal sacrifice offer points to the exact nonland permanent
and carries the sacrifice instruction. Declining skips that instruction and
the rest of the resolving ability makes the player lose 3 life.

At a legend-rule choice, each keep offer points to an exact permanent in
the current group. If another group still needs a choice, the prompt marks
the permanents already chosen to stay. After the last choice, unchosen
permanents in those groups move to their owners' graveyards together.

When Clone is about to enter, Scene points the prompt at Clone. Each copy
offer points to the exact creature and carries the entry replacement rule.
The copy uses the chosen creature's applicable entry rules, so a copy of
Wolf Cove Villager enters tapped. Altered Ego's copy offers also carry its
paid X for the additional counters. Declining leaves the entrant as itself.

Scene links Uncharted Haven's entry prompt to the land and gives each color
its own offer. Adaptive Automaton's creature-type offers first name the
bounds of each group. Choosing a group opens its individual types, and only
choosing a type commits the entry. Choosing Elf gives Llanowar Elves +1/+1.
An entry choice of opponent points to that player's row.

When Doubling Season makes Rite of Replication create two copies of Voice of
All, each order offer points to one pending copy. Scene shows the chosen
copy at its color prompt and marks the earlier copy with its chosen color.
Both copies enter together after both colors are chosen, and each gains
protection from its own color.

When Sorcerous Spyglass and Heraldic Banner return together, the hand
inspection updates Scene's known hand counts when Spyglass's question
opens. Card naming offers first show the endpoints of each native group,
then one name per leaf offer. Choosing a group only narrows the prompt.
The chosen name stays on its entrant through the rest of the draft and on
the permanent after entry. When Dispossess resolves, the offer groups cover
only artifact names and Scene links the pending search to the targeted
player. Choosing a name opens the search, with each exile offer pointing
to an eligible copy.

For Squad Rallier’s ability, Scene shows the four inspected cards in
library order to the chooser. Only creatures with power 2 or less get
selection offers. Taking one reveals it and puts it into hand. Declining
puts all four on the bottom in a random order. When Accumulate Wisdom
requires a card to be taken, Scene offers the remaining cards for bottom
placement and marks the order chosen so far. The other player sees none
of those private library choices.

When Gather the White Lotus resolves, Scene shows the inspecting player
the cards in their original library order. Each remaining card has a top
offer and a bottom offer. A draft marks the destination and draw order of
each pick. The first top pick stays above later top picks, and the
first bottom pick goes deepest. The library moves only after the final pick.
The inspection and draft are private to the chooser.

When Wary Thespian triggers, Scene shows the inspected top card to its
controller and offers to put it into the graveyard or keep it on top.
When several cards are inspected, Scene marks the cards already chosen
for the graveyard while they are still in the library. Finishing commits
those moves and opens a library ordering choice if several cards remain.
The resolving node shows who completes the surveil after any ordering.

When several triggers from the same placement group are waiting, Scene gives
each occurrence its own node with its instructions and a link to its visible
source. A `TriggeredBy` edge points to the visible event subject when the
trigger carries one, such as the spell that targeted a warded permanent. The
edge stays with the occurrence during placement and on the stack. If the
subject leaves and the engine retains its public printing, Scene uses that
printing for the departed subject. Each order offer places one occurrence
next. If that trigger asks for a mode or target, the prompt points to it
while the others still wait. The first placed trigger sits below the next one
on the stack.

When Azula, Cunning Usurper enters, the targeted opponent chooses a nontoken
creature they control to exile and then a nonland card from their graveyard.
Each prompt identifies the zone, its player and the player who may cast the
card. In exile, the card shows its casting terms and points to the Azula that
grants them. On the caster’s turn the offer carries those terms, including
flash timing and permission to spend mana of any type. If Azula leaves, the
cards stay in exile and her permission ends.

Scene keeps priority cast offers in native order and points each to the
physical card. A route with different terms shows its mana price, additional
costs and what happens when the spell leaves the stack. The announced spell
and the spell on the stack retain that last term. Iroh can give Inspiration
from Beyond a second flashback price, while equivalent routes for Revenge of
the Rats appear as one offer. A payment that exiles a card from hand points to
each eligible payment card for the chooser.

**Optional payments.** A resolving optional cost is `Effect::OptionalPayment`
with a `PaymentCost` (mana, waterbend taps against a generic obligation, or
life) and `if_paid` / `if_declined` effect lists. `PaymentProgress` owns the payer, the
`CostComponent` still owed and a `PaymentReceipt` of what has paid, the same
two records a cast or activation keeps: `CostComponent::resolving` is the one
place the definition's cost becomes what is owed, and a waterbend tap or a
life payment is the step an announced cost takes. Completion
prepends exactly one branch to the effect frame; counter-unless-paid uses the
same progress with the spell's controller as payer. A mana ability activated
during payment stays committed if the payment is then declined, and waterbend
taps are cost payment, never tapping for mana. A life cost ("Ward—Pay 7
life.") is one action: Pay is offered only to a player whose life total is at
least the amount (CR 119.4) and loses the life at once, under manual and
automatic payment alike; no mana ability is offered for it. People and policies see the same
native offers (pay or not, waterbend, modal colors, discard), with no
human-only payment flow.

Scene shows the casting terms when Burst Lightning asks about kicker.
The pay and decline offers each give the mana cost preview before targets
are chosen. With five Mountains and no modifiers these are {4}{R} and {R}.
The announced spell and the spell on the stack both show whether it was
kicked, so the responding player can distinguish four damage from two.
When a temporary free-cast grant covers a spell with kicker (such as World War
Hulk with Goblin Bushwhacker), Scene first shows the free-cast choice pricing
`{0}` against the spell's mana cost, then follows with the kicker choice priced
from that selection. Alternative-cost prompts (printed or granted web-slinging,
sneak, evoke, or conditional alternatives) use `alternative_costs`
(`AskTerm::AlternativeCosts`), while additional-cost prompts use
`additional_costs` (`AskTerm::AdditionalCosts`); both preserve the
`"additional_cost"` wire stage. An answer that forces a follow-up cost shows
the resulting price. If another choice remains, Scene quotes the current route
only if payable. A sneaked spell and the permanent it becomes carry `cast_with = Sneak`
with `kicked = 0` across Scene, `Experience`, and text observations, so an
opponent reading only the observation can still tell
a sneaked Leonardo, Leader in Blue from a hard-cast one while its enters
trigger is on the stack.

Scene keeps the full unspent cost in the question, including at a spend
choice. A separate `remaining` program on the payer's node shows the pips
not covered by eligible floating mana beside the whole pool. The balance
never spends mana or removes offers. A direct payment tap points to the
permanent and shows the payment method and the pip it can pay. If several pips
are eligible for the same tap, as with a white creature convoking a spell
that owes both {W} and {1}, Scene shows each possibility. The next prompt
keeps the tapped permanent in view and offers the choice of which pip it pays.

Before White Lotus Hideout adds unrestricted mana, Scene points to the
announced activation and shows its {1} fee. The native offers can pay the
fee or tap another source. When two pooled colors can pay it, the spending
prompt keeps the same activation in view. Supportive Parents instead asks
which creatures to tap. The prompt gives the required kind and number still
owed, and each offer points to one eligible creature.

When a source asks which mana to add, it holds the question. Each offer
carries the mana it will add with its spending restrictions or riders.
A triggered mana choice also links to the permanent that caused it and
shows the mana that permanent already produced. If the choice interrupts a
payment, the spell or ability that owes the cost keeps its remaining balance
in view.

Each Foretell offer points to the card in hand and gives the {2} price.
While choosing which mana to spend, the player still sees the card in hand.
After payment, the opponent sees a card back in exile, and the owner sees
the printing and its permission to cast for the foretell cost on a later
turn. The later cast offer carries that same permission.

For Deadly Precision, Scene shows the choice of an added {4} or a sacrifice
before the caster chooses a target. If the caster chooses the sacrifice cost,
the payment prompt points to each eligible artifact or creature. The chosen
permanent stays reserved on the battlefield until the casting cost is paid.
Return-to-hand costs reserve chosen permanents on the battlefield the same way.
When a sacrifice or return-to-hand cost requires more than one permanent, Scene
and text payment views report how many remain (`sacrifices remaining` /
`returns remaining`) and link each reserved permanent to the announced spell or
ability (`sacrificed` / `returned`) until the payment completes; once returned,
hidden cards in hand are not linked on the stack.

For Countersculpt, Scene shows the choice of beholding a Jace or paying
{1} before targeting. The behold prompt distinguishes choosing a Jace on
the battlefield from revealing one in hand and shows the mana still owed.
The paid card stays linked to Countersculpt through payment and on the
stack. While the spell is on the stack, the opponent sees the exact hand
card revealed for it. After the spell leaves the stack, the opponent sees
only the remembered printing and minimum hand count.

During resolution the prompt shows the remaining payment, and each offer
carries the instructions its branch will execute. For The Fire Nation Drill,
accepting taps the Drill and creates a reflexive trigger. The controller
then chooses a creature with power 4 or less, and either player can respond
to that trigger. Declining leaves the Drill untapped. For a ward payment,
the decline offer points to the spell or ability that will be countered.

When Wildborn Preserver's trigger resolves, Scene links the resolving ability
to the Preserver. Each payable value of X carries the instructions for the
reflexive trigger. Choosing a value opens the payment prompt for that amount.
After payment, the reflexive trigger on the stack shows the chosen X.
Declining skips the payment and the reflexive trigger.

Crew and saddle prompts show the power still owed, and the resulting ability
points to each creature tapped to pay it. A triggered ability on the stack
points to its source permanent, like an activated one.

## Worlds

The engine has no world label. `managym.world_identity()`
([`world.rs`](../managym/src/world.rs)) names the installed cards by their
digest; checkpoints, recordings and evaluation records written before the
label was removed still carry one, which nothing compares
([history](../WORLDS.md)). Which checkpoints load is
[compatibility](observation-and-model.md#running-a-checkpoint-on-a-later-revision);
which measurements line up is
[evaluation](evaluation.md#comparing-measurements-across-revisions).

## Decks

A deck is a managym value: `managym.Deck` holds main and sideboard counts, and
`managym.Decklist` one submitted file with its source, filename, entries and
line issues. Academy and manabot share the engine's parser, name resolution
and deck admission. The installed world admits each registered, printed
front-face card regardless of set. Use `managym.set_cards` to filter by
printing set when choosing cards for a deck. The `development-v1` construction
rules require a nonempty main deck, positive counts and at most 1,000 cards
per player. They impose no tournament size or copy limits and make no
tournament legality claim.

Files are UTF-8 text under 64 KiB, one `count name` per line, with optional
`Main`/`Deck`/`Sideboard` headings and `#` comments. Names match
case-insensitively after Unicode normalization; a double-faced card takes its
full or front name, never the back alone. Unknown or unsupported names are
reported by line and never substituted.

```python
import managym
from manabot.infra.config import MatchConfig

hero, villain = managym.admit_decklists(
    [("hero", managym.Decklist.read("hero.txt")),
     ("villain", managym.Decklist.read("villain.txt"))]
)
match = MatchConfig.from_import(hero, villain)
```

Failure raises `managym.DeckImportError` with each failing seat's line issues.
A serialized match keeps each seat's admitted source privately as provenance
and re-admits it on load, so a world that no longer admits the list rejects
the record. `managym.check_decks(decks)` is the cheap check without a game.

Training does not take deck files; it takes a **deck source** in the
self-play settings (`SelfPlay.deck_source`, with no `match`). `UniformDecks`
(`uniform-distinct-v1`) draws two different decks per game uniformly over
ordered pairs from that game's native seed, so a seed reproduces decks and
seats; the TLA pilot's source is the frozen trophy corpus
([training](training.md#self-play-settings)). Every deck a source lists is
admitted when the settings validate, and again natively at each game root.
`UniformDecks(decklists="closed")` closes every game the source deals; each
game has one setting shared by both seats. Use `decklists="mixed"` for a
seeded, balanced per-game open/closed draw. A checkpoint from such a run binds nothing about the decks, so it
plays any deck the pool admits, including ones it never saw and cards added
after it was trained. Checkpoints bound
to an authored setup refuse imported decks even when shapes agree
(`manabot.model.world.validate_agent_setup`). Academy imports a pair through
**Import decklist files**; the CLI takes `--hero-deck-file` and
`--villain-deck-file` ([Academy](academy.md)).

### TLA decks with TLE bonus-sheet cards

TLA play boosters include a bonus sheet of 61 Avatar: The Last Airbender
Eternal (TLE) cards, collector numbers 1–61. TLA Limited decks use the same
importer, with no extra pack or flag. The engine defines all 61:

```python
import managym

decklist = managym.Decklist(
    "1 Avatar Enthusiasts\n1 Scout's Warning\n17 Plains\n",
    filename="tla-with-bonus-sheet.txt",
)
admitted, = managym.admit_decklists([("hero", decklist)])
print(managym.check_decks([admitted.deck]))
# [[]] — no admission issues
```

Every defined non-token card belongs to the world pool. This small example
checks `development-v1` admission, not Limited construction or booster
contents; use a complete deck for play.

All bonus-sheet cards now have definitions, including Heartbeat of Spring,
Release to Memory and Lita, Mechanical Engineer. Re-admitting the first 1,000
TLA PremierDraft trophy decks in the retained MTG-213 corpus admits all 1,000.
This check reparses each retained deck's original source against the current
world, preserving the corpus and its historical diagnostics.

Two bonus-sheet cards create tokens that need care when reading a board.
Release to Memory makes plain 1/1 colorless Spirits, which block and are
blocked normally; TLA's own Spirit token shares the name and can't block or be
blocked by non-Spirit creatures. The two are separate token definitions, and
observations and learning tokens tell them apart. Lita, Mechanical Engineer
makes a 5/5 colorless Zeppelin Vehicle with flying and crew 3, a token with no
printing and so no Scryfall id.

Bloodchief Ascension, Brought Back and Cityscape Leveler read turn-level state
that policy input v11 carries in `player_turn_state` and `card_turn_state`:
life lost this turn, cards put into a graveyard from the battlefield this turn,
and Powerstone mana that can't be spent on nonartifact spells
([policy inputs](observation-and-model.md#input-v11-one-row-per-game-thing)).

`managym.set_cards(["tla", "tle"])` selects installed definitions printed in
either set, including earlier-key reprints from the bonus sheet. Use
`managym.format.Limited.of_boosters(["tla"])` for the TLA Play Booster
card list, including its TLE Source Material cards.

`managym.format.Limited.of_boosters(["fdn"])` includes 276 cards with
Foundations Play Booster printings and the 10 Foundations Special Guests (SPG
collector numbers 74–83). Starter Collection and Beginner Box exclusives are
outside this pool. `managym.format.Constructed.of_sets(["fdn"])` uses FDN
printings, so SPG printings alone do not grant membership.

`managym.format.Constructed.of_sets(["fra"])` includes all 285 Reality Fracture
main-set cards. `managym.format.Limited.of_boosters(["fra"])` adds the 10
Special Guests (SPG collector numbers 159–168, released `2026-10-02`).

For unknown names in `DeckImportError`, check spelling and the installed
engine's definitions. A checkpoint loads when the engine still supplies its recorded input
contract ([what a checkpoint is bound to](observation-and-model.md#what-a-checkpoint-is-bound-to));
keep frozen runs on their recorded revision. New card support does not expand
saved training corpora or change their split assignments.

## Resolution from the stack

Sphinx's Approach draws two cards before offering its optional exile. With at
least four other copies in your graveyard, you can select exactly four. They
stay in the graveyard and the resolving spell stays on the stack until the
selection commits. All five move together, then you may find a Sphinx creature
in your library. The printed copy-limit exception applies to Constructed
deck submission. Limited pools retain their supplied copy counts.

If opponents take combat damage during your turn, Fblthp, Impossibly Lost
triggers once per damage step. It draws two cards and checks for an empty
library before the game checks for a loss from an attempted empty draw.
If the game continues, its owner shuffles that battlefield appearance into
their library. If Fblthp left before the ability resolved, its owner still
shuffles.

## What we know

- **Replay holds.** Evaluation cohorts replay exactly in practice. In the
  filter-scope screen all 3,600 monitoring and final games replayed
  ([technique screen](../experiments/reports/ataraxos-technique-screen.md)).
- **The encoding hides no decision.** The learnability search found no clean
  input collisions, and the fixed suite runs on relevant PR updates
  ([learnability](../experiments/reports/learnability-search.md)).
- **Collection dominates cost.** 75–83% of active training time across the
  profiled runs, 82.5% in the L4 run
  ([training time](../experiments/reports/training-time.md)).
- **Hidden-pool ordering once leaked.** Reordering a hidden zone changed search
  evidence between viewer-equivalent states. Viewer equivalence, replay and
  leakage checks are now hard gates ([research program](../manabot/RESEARCH.md#earlier-the-search-era)).

## Where the code lives

| Part | Code |
| --- | --- |
| Turn, priority, stack, combat | [`managym/src/flow/`](../managym/src/flow/) |
| Decisions and forced play | `Game::tick`, `publish_action_space` in [`flow/tick.rs`](../managym/src/flow/tick.rs) |
| Decision view | `Game::try_decision_view` in [`decision_view.rs`](../managym/src/decision_view.rs) |
| Observations | `Observation::for_player` in [`agent/observation.rs`](../managym/src/agent/observation.rs) |
| Env, fork, determinize | [`agent/env.rs`](../managym/src/agent/env.rs), [`flow/search.rs`](../managym/src/flow/search.rs) |
| Batched games | [`agent/vector_env.rs`](../managym/src/agent/vector_env.rs), [`manabot/env/failures.py`](../manabot/env/failures.py) |
| Replay verification and records | [`managym/recording.py`](../managym/recording.py), [`managym/replay.py`](../managym/replay.py), [`manabot/sim/replay.py`](../manabot/sim/replay.py) |
| Possible worlds | [`possible_worlds.rs`](../managym/src/possible_worlds.rs) |
| Cards and rules types | [`managym/cards/data/`](../managym/cards/data/), [`managym/state/`](../managym/state/) |
| Worlds | [`world.rs`](../managym/src/world.rs), [WORLDS.md](../WORLDS.md) |
| Python bindings | [`managym/src/python/`](../managym/src/python/), `manabot.managym` |
