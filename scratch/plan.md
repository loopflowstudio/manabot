# MTG-505 — `create_token` and `move_to_battlefield` on `GameStateEdit`

Follow-up to MTG-502 (PR #637, `23212c88f5`), which added `GameStateEdit`
(`move_permanent`, `set_tapped`, `set_damage`, `set_counters`, `set_life`).
Those edits can only remove or adjust what is already on the board. This
change adds the other direction: put a permanent onto a live battlefield at
the same decision, without wiping policy history, decision memory or replay
provenance (which `scenario_force_battlefield` does).

## User-visible outcome

At a Priority, DeclareAttacker or DeclareBlocker decision, a Python caller
asks "what if this were on the board?" and gets the same decision back,
refreshed:

```python
edits = [
    managym.GameStateEdit.create_token("token.spirit", obs.agent.player_index),
    managym.GameStateEdit.move_to_battlefield(obs.agent.player_index, "Gray Ogre", zone="hand"),
    managym.GameStateEdit.move_to_battlefield(1, "Gray Ogre", zone="library", ready=False),
    managym.GameStateEdit.move_to_battlefield(
        obs.agent.player_index, "Pacifism", zone="hand", attached_to=ogre.id
    ),
]
obs = probe.edit_game_state(edits)
branch = game.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=edits))
```

The new permanents appear in the returned observation with fresh
`Permanent.id`s, their static abilities apply, a ready creature added during
DeclareAttacker joins the remaining prompts, and the batch journals as one
`game_state_edits` intervention that cold replay reapplies.

## API (decided in ship-review, 2026-11-28)

Jack Heart selected Option A in `ship-review` (see `scratch/ship-review-notes.md`):
two new constructors total (`create_token` + `move_to_battlefield`), replacing
both `add_to_battlefield(card)` and `add_from_library(player, name)`.

```python
GameStateEdit.create_token(
    key: str, controller: int, *, ready: bool = True, tapped: bool = False
) -> GameStateEdit
GameStateEdit.move_to_battlefield(
    player: int,
    name: str,
    zone: Literal["library", "hand", "graveyard", "exile", "hand_or_library"] = "library",
    *,
    controller: int | None = None,
    ready: bool = True,
    tapped: bool = False,
    attached_to: int | None = None,
) -> GameStateEdit
```

Rust (`managym/src/flow/state_edit.rs`), flat like the existing variants
(`tag = "kind"`, snake_case, `deny_unknown_fields`); mirrors
`PermanentDestination` with a `SourceZone` enum (`Library`, `Hand`,
`Graveyard`, `Exile`, `HandOrLibrary`):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceZone {
    Library,
    Hand,
    Graveyard,
    Exile,
    HandOrLibrary,
}

CreateToken {
    key: String,
    controller: usize,
    ready: bool,
    tapped: bool,
}
MoveToBattlefield {
    player: usize,
    name: String,
    zone: SourceZone,
    controller: Option<usize>,
    ready: bool,
    tapped: bool,
    attached_to: Option<i32>,
}
```

`GameStateEdit` stops being `Copy` (it already sits behind
`Arc<[GameStateEdit]>`); the `for &edit in edits` loops iterate by reference.

Choices:

- **Two constructors (`create_token` + `move_to_battlefield`), mirroring
  `move_permanent(permanent, to=...)`.** `move_to_battlefield(player, name,
  zone="library", ...)` makes deck-card conservation explicit and handles all
  four off-battlefield source zones (`"library"`, `"hand"`, `"graveyard"`,
  `"exile"`) and the combined `"hand_or_library"` selection in one flat JSON
  variant (`move_to_battlefield`).
- **Deterministic copy selection per zone** (always skipping copies already
  consumed earlier in the batch, matching `retained_base().0 == definition`):
  - `"library"`: bottom-most copy that is neither pinned nor covered by
    `known_library.public`/`own` nor visible via `looks_at_library_top` at
    position 0, falling back to the bottom-most copy.
  - `"exile"`: prefer a copy without an exile link, play grant or object
    counters, falling back to the first unconsumed copy. Moving a linked copy
    prunes its exile link.
  - `"hand"` / `"graveyard"`: first unconsumed copy in zone order.
  - `"hand_or_library"`: try `"library"` first (same unpinned/unknown
    preference); if none is in `library`, pull an unconsumed copy from `"hand"`
    and quietly replace it in `player`'s hand with a random card from
    `player`'s remaining library (preferring unpinned, unknown library cards
    and sampling with the game RNG so cold replay is deterministic; if
    all positions are marked, sample the whole library; if it is empty, skip
    the replacement). Replacement updates departure
    knowledge (`forget_zone_departure` with `inspected_library_departure = true`),
    expires live `policy_history` links, mints the new hand appearance, and
    records `capture_object_move` without draw triggers or `cards_drawn_this_turn`
    changes. A publicly known replacement retains its definition as a known
    hand minimum.
  - Missing copy error: `"game state edits: no {name:?} in player {player}'s {zone}"`
    (for `"hand_or_library"`, `"hand or library"`).
- **Tokens by key**, never printed name (four tokens share "Spirit"). One per
  edit; no `count`.
- **Auras take `attached_to`** (an observed `Permanent.id`), checked after
  the batch by the real state-based rule; refusing Auras would make "what if
  this creature were Pacified?" unaskable.
- **A batch that strands an added Aura is refused**, including
  `[move_to_battlefield(0, "Pacifism", zone="hand", attached_to=ogre.id), move_permanent(ogre.id)]`.
  Error message names the Aura card (e.g. `added Aura "Pacifism" has an illegal attachment`).
- **A permanent added in a batch cannot be edited later in the same batch**
  (its id is unknown to the caller); use a second batch.

## Entry behavior

Both battlefield additions are quiet, like `move_permanent`. They skip
replacement effects and `CardMoved`/`CountersPut` events, preserving the
policy-history rows and turn history without firing ETB, landfall or
constellation triggers. Other state-based actions (legend rule, 0 toughness)
wait for the next ordinary check.

| Aspect | Behavior |
|---|---|
| Timestamp | `Permanent::new` takes `id_gen.next_id()` for `id` and `timestamp`, so each added permanent is the newest, in batch order. |
| `ready` | `True` (default): already on board before this turn: `summoning_sick = false`, `entry_turn = 0` (the `Permanent::new` default, as `scenario_force_battlefield` leaves it), so `entered_this_turn` is false. `False`: entered this turn: summoning-sick, `entry_turn = turn_number`. |
| `tapped` | Sets tap state directly. |
| Controller | Token: required seat. Card: its owner unless `controller` is given. |
| Face | Printed front face; no back face. A face-down exiled card enters face up. |
| Instant / sorcery | Refused (`battlefield_entry_face` is `None`, CR 304.4/307.4). |
| Planeswalker | Printed loyalty (intrinsic to the face, `proposed_event.rs:2010`). |
| Saga | One lore counter (`zone_move_proposal`); chapter I does not trigger. |
| Aura | Requires `attached_to`; after the whole batch, `aura_attachment_illegal` (`sba.rs:440`, made `pub(super)`) must be false on the layered board, so an accepted Aura never falls off at the next check. `attached_to` on a non-Aura is refused. |
| Equipment | Enters unattached. |
| Clone, "enters with counters / tapped", "as … enters, choose" | Not applied: printed, no choice. A Clone is a 0/0 that dies at the next check. |
| Combat | Never attacking or blocking; declaration eligibility is recomputed by `refresh_declaration`. |

## Source of truth

`GameStateEdit` in `managym/src/flow/state_edit.rs` and
`Game::edit_game_state`. Everything else derives from it: the
`Intervention::GameStateEdits` journal (`agent/env/provenance.rs:59`), PyO3
`PyGameStateEdit` (`python/bindings.rs:68`), the pydantic mirror in
`managym/recording.py:199`, and the stub in `managym/__init__.pyi`.

## Mechanism

**One transaction for every decision.** `edit_game_state` edits
`let mut edited = self.rollback_snapshot()` at Priority too (today only
declarations do, `state_edit.rs:86`): apply the batch, `refresh_control()`,
check each added Aura with `aura_attachment_illegal`,
`assert_library_knowledge()`, refresh priority or the declaration, and swap
`*self = edited` only on `Ok`. Atomicity no longer depends on validation
predicting post-batch rules state.

**One pass through the edits.** Resolve input ids and library preferences
from the original position. Apply each edit to the rollback copy after
checking that its target is still available. Check Aura legality on the
edited board after the batch. Refusals leave state and journal untouched:

- unknown token key (a card key or a printed name included; checked before
  `prepare_token`, which `debug_assert!`s); unknown card name, invalid seat
  or invalid `zone`
- no copy of `name` left in `player`'s `zone`, counting earlier claims in the
  same batch
- instant or sorcery; Aura without `attached_to`; `attached_to` on a
  non-Aura or an unknown/phased-out host; after the batch, an illegal
  attachment

The Python constructors validate token key, card name, permanent type, Aura
arguments, zone and seat before the edit is applied. Native application
shares the catalog checks for edits loaded from a journal.

**Reshape `commit_zone_move` (`flow/zones.rs:883`) first**, no behavior
change to real moves:

1. *Departure knowledge* (`zones.rs:896–923`): library pin removal and
   `known_library` update, `forget_hand_card` for a hand departure.
2. *Permanent installation* (the `entered_permanent` closure,
   `zones.rs:1052–1081`): face, `Permanent::new`, controller, `entry_turn`,
   tapped, counters, `attached_to`, the `permanents` push and
   `object_to_permanent` link. An attacking entry registers its defender in
   combat at installation. `land_entered` and `prepare_inset` stay in
   `commit_zone_move`.

`scenario_force_battlefield` (`flow/scenario.rs:155`) keeps its contract
(it resets history on purpose) but builds its permanent through the shared
installation instead of its own copy (`scenario.rs:183–199`).

**Quiet card entry:** `move_to_battlefield(player, name, zone=...)` resolves an
unconsumed copy of `name` in `player`'s `zone`: for `"library"`, the bottom-most
copy that is neither pinned nor covered by `known_library.public`/`own` nor
visible via `looks_at_library_top` at position 0, falling back to the
bottom-most copy, so scry and `move_permanent(..., "library_bottom")` facts
survive; for `"exile"`, preferring a copy without an exile link, play grant
or counters; for `"hand"` and `"graveyard"`, the first unconsumed copy in zone
order. Then the departure-knowledge function (a library departure calls
`known_library.remove_position`, `state/knowledge.rs:39`; a hand departure
`forget_hand_card`), `policy_history::expire_links(game, object.id, None)`
(`agent/policy_history.rs:126`), `mint_appearance(..., Battlefield, false)`,
and the shared installation.

**Quiet token:** `prepare_token(key, controller)`, `mint_appearance`, and
shared installation. All quiet zone changes use `capture_object_move`, which
also retains the original token definition for resolution attribution. Capture
records both meld components and departing tokens. Exile departure clears
links to the old appearance.

## Risks answered

- *Public id across the move:* `policy_history::record` reads
  `game.state[arrival].id` (`policy_history.rs:160`); `Object.id` names the
  card across zones and the permanent gets its own `Permanent.id`.
- *Removing a library card:* `remove_position` shifts both knowledge views;
  `assert_library_knowledge` (debug) checks every fact.
- *Old journals:* additive variants; `protocol/*.schema.json` does not
  mention the type.
- *Academy:* reads only the branch kind (`recording.ts:54`,
  `replay.ts:260`); no frontend change.

## Risks the first pass must settle

- **Engine budget.** The extracted functions must leave
  `bench_search`/`bench_steps` digests and timings unchanged (`#[inline]` if
  needed). Priority edits now clone the game; that path is not benchmarked.
- **Cached views.** Debug recomputes every cached view on read; run the Rust
  tests in debug.

## Acceptance check

```bash
cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 state_edit
# rebuild the extension from the repository root (CLAUDE.md), then
uv run python -m pytest tests/env/test_game_state_edits.py tests/academy/test_game_records.py -q
uv run python scripts/public_api.py check
```

One Python scenario carries the whole path: at a DeclareAttacker decision,
a batch creates a `token.spirit`, moves a creature from the hand
(`move_to_battlefield(..., zone="hand")`) and one from the opponent's library
with `ready=False` (`move_to_battlefield(..., zone="library", ready=False)`);
the returned observation shows
all three with the requested tap and readiness, the hand and library counts
drop by one each, the spirit is offered as an attacker and the unready
creature is not; `snapshot().to_replay_json()` round-trips through
`GameSnapshot.from_replay_json` to the same `state_digest`; the same edits
through `RestoreOptions.determinize` and `SlotLoad.snapshot` produce a
playable game; `repr` reads as the constructor call.

## Tests (what would be noticed if broken)

Rust, `flow/state_edit/tests.rs` and `agent/env/state_edit_tests.rs`, debug:

- token: enters with the newest timestamp, no ETB trigger from a watching
  permanent, policy history keeps its rows; a card key and a printed name
  are refused without a panic; with statistics on, a quiet Treasure's later
  sacrifice ability resolves attributed to its definition
- `ready=True` leaves `entered_this_turn` false; `ready=False` sets it and
  summoning sickness
- hand source lowers a `known_hand` minimum; library source keeps a known
  top fact true and skips a pinned known bottom copy for an unknown one;
  graveyard and exile sources work (exile prefers plain copies and clears
  `exile_links` when moving a linked copy, with separate coverage for play
  grants and stash counters); moving two copies of the same name in one batch
  works and requesting more copies than exist fails atomically
- history rows that linked the departed card lose their live link
- Liliana enters with printed loyalty and survives the next state-based
  check; Pacifism with `attached_to` stays attached and stops the attack;
  Pacifism without it, Pacifism whose host a later edit moves, an instant, and
  an exhausted zone copy count are refused at Priority and at a declaration
  and leave the state digest unchanged
- cold replay of a journal containing both kinds reproduces the digest

Python, `tests/env/test_game_state_edits.py`: the acceptance scenario,
error cases through `managym.AgentError` (including invalid zone, card name,
type and Aura arguments at construction). Pydantic `GameStateEdits` accepts
`create_token` and `move_to_battlefield` and rejects untyped payloads or removed
kinds.

## Affected surfaces

| Surface | Change |
|---|---|
| `managym/src/flow/state_edit.rs` (+ `tests.rs`) | `SourceZone`, `CreateToken` and `MoveToBattlefield` variants, one transaction for both decisions, validation, quiet entry |
| `managym/src/flow/zones.rs`, `scenario.rs`, `sba.rs`, `card_capture.rs` | two extracted functions; scenario uses the shared installation; `aura_attachment_illegal` visible to `state_edit` |
| `managym/src/python/bindings.rs` | `create_token` and `move_to_battlefield` constructors, `repr`, eager token, card, seat and zone validation |
| `managym/__init__.pyi`, `tests/public_api.json` | additive relative to `main`; `uv run python scripts/public_api.py record` |
| `managym/recording.py` | `CreateToken`, `MoveToBattlefield` models in the union |
| `docs/engine-python.md`, `.lf/qa/engine.md` | constructors, quiet entry, `managym.token_definitions()`, and hidden-zone edits under `determinize` |
| Academy UI, `trace.py`, `protocol/` | none |

## Exclusions

- Choosing a back face, a copy target, entry counters or an "as enters"
  choice at creation.
- Entering attacking or blocking.
- Token copies of a permanent, emblems, cards from the sideboard or stack.
- Editing a just-added permanent inside the same batch.
- Recording a mid-game edit on a `ScalarCapture`-tracked scalar `Env`
  (unchanged limit from MTG-502).

## What goes

- The hand-rolled permanent construction in `scenario_force_battlefield`
  (`scenario.rs:183–199`), replaced by the shared installation. Its
  signature, history reset and callers stay.
- `Copy` on `GameStateEdit`.
- The in-place Priority branch of `edit_game_state` (`state_edit.rs:99–103`).

- The token-only capture registration and the separate batch validation
  passes. The existing edit kinds keep their journal spelling.

## Passes

1. **Engine complete** (`4e2a85351`). 14 focused debug tests passed.
2. **Python surface complete** (`fddd9a4d8`). 20 focused Python/Academy tests and `public_api.py check` passed.
3. **Review fixes complete** (`853464096`). 15 native tests, 21 Python/Academy tests and the public API check passed. Edited replay yields complete card facts, live and retained statistics agree, and rejected batches preserve state and capture.
4. **Ship-review API consolidation complete** (`5af235dfe`). One card move covers four zones in the engine, Python API and replay journal. 15 focused native cases, 15 Python/Academy cases on the debug extension and the public API check passed.

5. **Exile selection and eager card validation complete** (`ba5ded4bf4`). 16 focused native tests, 31 Python and Academy tests on the rebuilt debug extension, and the public API check passed.

6. **Front-face validation** (concept review after pass 5). `validate_edit_card`
   refuses DFC back faces and meld results ("not a front-face card"); 16 native
   state_edit tests and 33 Python/Academy tests on the rebuilt debug extension passed.

7. **Hidden-zone edits and token catalog discovery complete** (`6d8b700052`). 18 native tests, 35 Python and Academy tests on the rebuilt debug extension, and the additive public API check passed.

8. **Batch-order hand refill (next).** Concept review after pass 7 (f1):
   `apply_game_state_edit` runs `replace_hand_card(player)` inside the edit
   loop, so a later edit can no longer find a pre-batch library card the refill
   drew (reproduced: seed 1, player 1 with one "Aang, at the Crossroads" in hand
   and one "Arcane Amphisbaena" in library, batch
   `[move_to_battlefield(1, "Aang, at the Crossroads", "hand_or_library"), move_to_battlefield(1, "Arcane Amphisbaena", "hand_or_library")]`
   raises `no "Arcane Amphisbaena" in player 1's hand or library`; success is
   RNG-dependent), and with an empty pre-batch library the fallback pulls a card
   just placed by `move_permanent(..., "library_bottom")` back into hand.
   Fix (adopted for review, option 1a): in `flow/state_edit.rs` queue each seat
   that took from hand under `HandOrLibrary` during the loop, then call
   `edited.replace_hand_card(self, player)` after all edits; restrict both
   candidate and fallback cards to pre-batch library objects
   (`original.state.zones.zone_of(obj) == Some(ZoneType::Library)`). Single-edit
   batches keep identical RNG draws and digests. Tests (Rust debug + Python):
   the two-edit repro (also with the second edit `zone="library"`, and the
   1-card-hand + 1-card-library case), and `move_permanent(..., "library_bottom")`
   + `hand_or_library` from an empty pre-batch library in both orders. Update the
   `docs/engine-python.md` sentence on hand replacement to say it happens after
   the batch, from cards in the library before the batch. Passed over: letting
   `edit_source_card` search the refilled hand (still fails for
   `zone="library"`); refusing several `hand_or_library` edits per batch (adds a
   precondition).

Synced with MTG-500 (`606e79e90a`). The native performance budget and full
suites are deferred to CI.

## Docs written

- `docs/engine-python.md` (`### Counterfactual state edits`) documents
  `zone="hand_or_library"`, hand replacement, and `managym.token_definitions()`.

## Done when

A Python caller can discover catalog tokens with their stats/colors/keywords/text,
add a token and move cards from hand, library, graveyard, exile, or
`hand_or_library` (replacing a card taken from hand with a random library card)
onto the battlefield at a live decision in one batch using `create_token` and
`move_to_battlefield`, read them in the returned observation, keep playing, and
replay the branch cold to the same digest; an invalid batch raises
`managym.AgentError` and changes nothing.

## Concept reviews — disposition

- Pre-build: all findings adopted above as choices made for review.
- Post-build (`20d7b59d18`): pass 3 addressed capture continuity, exile
  links, and the one-pass transaction. Quiet moves use plain
  `capture_object_move` with the existing capture cause and replay keys.
  Token-catalog discovery and the hidden-hand limit are deferred below.
- Post-fix (`e9d68bb7a5`): no fix-here findings.
- Ship-review (`de1aae07bf`, 2026-11-28): Jack Heart chose Option A
  (`create_token` + `move_to_battlefield(player, name, zone="library", ...)`),
  sending MTG-505 back to `build` for pass 4.
- Post-pass-4 (`a8f19b61a9`, `scratch/concept-review.html`): exile selection
  ignoring grants/counters and lazy card-name validation were fixed in pass 5.
- Post-pass-5 (`9624094baa`, `scratch/concept-review.html`): f1 (back faces and
  meld results) fixed in pass 6.
- Ship-review round 2 (`d0d6035ecc`, 2026-11-28): Jack Heart confirmed quiet
  entry defaults (`1a`), chose **Fix here** for `f1` (`"hand_or_library"` with
  random library replacement when taking from hand) and `f2` (Python token
  catalog discovery), and **Drop** for `f3` (Academy History rail truncation).
  Sending MTG-505 back to `build` for pass 7.
- Post-pass-7 (`f7d0fb502f`, `scratch/concept-review.html`): f1 (mid-batch
  hand refill breaks the pre-batch copy rule) becomes pass 8 with option 1a
  adopted for review. Question 2 (freeze the replay wire schema:
  `create_token`, `move_to_battlefield`, `SourceZone` spellings including
  `"hand_or_library"`, and `token_definitions()`) is for `ship-review`.

## Deferred findings

Ship-review round 2 dropped the Academy History truncation finding (`f3`).
