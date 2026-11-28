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
    zone: Literal["library", "hand", "graveyard", "exile"] = "library",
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
`Graveyard`, `Exile`):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceZone {
    Library,
    Hand,
    Graveyard,
    Exile,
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
  `"exile"`) in one flat JSON variant (`move_to_battlefield`).
- **Deterministic copy selection per zone** (always skipping copies already
  consumed earlier in the batch, matching `retained_base().0 == definition`):
  - `"library"`: bottom-most copy that is neither pinned nor covered by
    `known_library.public`/`own` nor visible via `looks_at_library_top` at
    position 0, falling back to the bottom-most copy.
  - `"exile"`: prefer a copy not referenced by `state.exile_links`
    (`!exile_links.iter().any(|l| l.exiled_object == object)`), falling back
    to any unconsumed copy (and pruning `exile_links` when moving a linked copy).
  - `"hand"` / `"graveyard"`: first unconsumed copy in zone order.
  - Missing copy error: `"game state edits: no {name:?} in player {player}'s {zone}"`.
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
  `prepare_token`, which `debug_assert!`s); invalid seat or invalid `zone`
- no copy of `name` left in `player`'s `zone`, counting earlier claims in the
  same batch
- instant or sorcery; Aura without `attached_to`; `attached_to` on a
  non-Aura or an unknown/phased-out host; after the batch, an illegal
  attachment

The Python constructors reject what they can see without a game (unknown
token key, invalid `zone`, seat outside 0/1), as `set_counters` rejects an
unknown counter and `move_permanent` rejects an unknown `to`.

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
survive; for `"exile"`, preferring a copy with no `exile_link`; for `"hand"`
and `"graveyard"`, the first unconsumed copy in zone order. Then the
departure-knowledge function (a library departure calls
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
  graveyard and exile sources work (exile prefers unlinked copies and clears
  `exile_links` when moving a linked copy); moving two copies of the same name
  in one batch works and requesting more copies than exist fails atomically
- history rows that linked the departed card lose their live link
- Liliana enters with printed loyalty and survives the next state-based
  check; Pacifism with `attached_to` stays attached and stops the attack;
  Pacifism without it, Pacifism whose host a later edit moves, an instant, and
  an exhausted zone copy count are refused at Priority and at a declaration
  and leave the state digest unchanged
- cold replay of a journal containing both kinds reproduces the digest

Python, `tests/env/test_game_state_edits.py`: the acceptance scenario,
error cases through `managym.AgentError` (including invalid `zone` at
construction), pydantic `GameStateEdits` accepts `create_token` and
`move_to_battlefield` and still rejects untyped payloads or removed kinds.

## Affected surfaces

| Surface | Change |
|---|---|
| `managym/src/flow/state_edit.rs` (+ `tests.rs`) | `SourceZone`, `CreateToken` and `MoveToBattlefield` variants, one transaction for both decisions, validation, quiet entry |
| `managym/src/flow/zones.rs`, `scenario.rs`, `sba.rs`, `card_capture.rs` | two extracted functions; scenario uses the shared installation; `aura_attachment_illegal` visible to `state_edit` |
| `managym/src/python/bindings.rs` | `create_token` and `move_to_battlefield` constructors, `repr`, eager token/seat/zone validation |
| `managym/__init__.pyi`, `tests/public_api.json` | additive relative to `main`; `uv run python scripts/public_api.py record` |
| `managym/recording.py` | `CreateToken`, `MoveToBattlefield` models in the union |
| `docs/engine-python.md`, `.lf/qa/engine.md` | constructor table rows, entry-behavior paragraph, refusal list, token keys from `managym.content_pool("world")`, the hidden-zone limit under `determinize` |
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

5. **Review fixes: exile selection and eager card validation** (remaining,
   from the post-pass-4 concept review at `a8f19b61a9`):
   - *Exile copy selection.* In `edit_source_card` (`flow/state_edit.rs`,
     `SourceZone::Exile` arm) prefer a copy with no `exile_links` entry,
     no active `PlayGrant` naming it (`grants_naming(object)`,
     `flow/cast_permission.rs`, covering face-down foretell/flameshape,
     airbend, adventure and impulse permissions) and no `object_counters`
     entry (stash counters); fall back to any unconsumed copy. Debug test in
     `flow/state_edit/tests.rs`: with a foretold (face-down) copy and a plain
     face-up copy exiled, `move_to_battlefield(..., zone="exile")` takes the
     plain one and the foretell grant survives. Update the exile sentence in
     `docs/engine-python.md` (`### Counterfactual state edits`).
   - *Eager card validation.* Add `validate_edit_card(name, attached_to) ->
     Result<CardDefId, AgentError>` beside `validate_edit_token`: unknown name,
     catalog key or token name → `game state edits: unknown card {name:?}`;
     instant/sorcery → `{name:?} cannot enter the battlefield`; Aura without
     `attached_to` / `attached_to` on a non-Aura → the existing messages. Call
     it from `PyGameStateEdit::move_to_battlefield` (`python/bindings.rs`) and
     from apply (`edit_source_card` takes its `CardDefId`), deleting the
     duplicate checks in `quiet_move_to_battlefield`. Python tests: a catalog
     key (`"lea.gray_ogre"`), a typo and `"Lightning Bolt"` fail at
     construction with `managym.AgentError` (or the binding's error type).
     The repr test (`tests/env/test_game_state_edits.py`, `Kyoshi's\u2003Battlefield\n`)
     needs a real catalog name with an apostrophe; keep quote escaping covered.
   - Done when: the focused native `state_edit` tests in debug, the rebuilt
     extension's `tests/env/test_game_state_edits.py` and
     `tests/academy/test_game_records.py`, and `public_api.py check` pass. No
     wire-schema or public-API shape change.

Synced with MTG-500 (`606e79e90a`). The native performance budget and full
suites are deferred to CI.

## Docs written

- `docs/engine-python.md` (`### Counterfactual state edits`) shows both
  constructors, deterministic copy selection and the snapshot source-zone limit.

## Done when

A Python caller can add a token and move cards from hand, library, graveyard,
or exile (including an attached Aura) onto the battlefield at a live decision
in one batch using `create_token` and `move_to_battlefield`, read them in the
returned observation, keep playing, and replay the branch cold to the same
digest; an invalid batch raises `managym.AgentError` and changes nothing.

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
  ignoring grants/counters and lazy card-name validation go to pass 5. Its
  question 1 (freeze the `create_token`/`move_to_battlefield` wire shape) is
  answered by Jack Heart's Option A. Hidden-zone determinize ordering and
  token discovery stay deferred below; whether to file them is ship-review's
  question.

## Deferred findings

- **Counterfactual card the opponent holds in an unknown hidden zone under
  `determinize`.** `RestoreOptions` applies `game_state_edits` before
  `determinize` (`agent/env/snapshot.rs:167–180`). While `zone="hand"` now
  allows moving a card from a player's hand when the caller asks for hand,
  `zone="library"` still refuses when every remaining copy sits in the
  opponent's true hidden hand (and reveals that fact). Supporting
  zone-agnostic hidden counterfactuals needs either post-determinize edit
  ordering or a non-conserving catalog conjure edit. Separate Task if needed;
  this change documents the limit.
- **Token discovery.** `content_pool("world")["definitions"]` gives key and
  name only ("Spirit" x4), so `token.spirit` and `token.plain_spirit` cannot
  be told apart without reading Rust. Expose token P/T, colors, keywords and
  text in Python catalog discovery; separate small Task.
