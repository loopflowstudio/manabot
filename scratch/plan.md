# MTG-511: closed decklists allocate cards in a seeded order

## Outcome

In a closed-decklist game, a card's `PublicId` and storage slot say nothing
about the unseen cards in its owner's list. The original `Game::construct`
allocated each main deck by walking `config.deck.main` in name order, so an
opposing Mountain shown with id 60 exposed how many of that player's cards
sorted before "Mountain". Every viewer surface (observation `object_id`/`id`,
action focus, Academy frames, LLM text, traces) carries that id.

Open-decklist games are untouched: same ids, slots, deals, state hashes, replay
digests and engine-budget digests.

## Design (one mechanism)

Under `DecklistDisclosure::Closed`, `construct` allocates each player's main
deck, and then each player's sideboard, in a seeded shuffled order.
Each `(seat, section)` gets its own stream:
`ChaCha8Rng::seed_from_u64(seed ^ 0x63617264736c6f74)` ("cardslot") with
`set_stream(k)`, `k` = 0 main 0, 1 main 1, 2 sideboard 0, 3 sideboard 1. The
`seed ^ tag` convention matches the disclosure coin (`state/player.rs:172`)
and deck-pair sampler (`agent/vector_env.rs:91`). Independent streams keep one
seat's permutation independent of the other seat's sizes; the layout is fixed
once closed games are retained, so it is chosen now. The main game RNG is not
touched.

- Ids and slots both follow allocation order, so `ObjectId`'s "slot orders ids
  as creation did" still holds, each player's block stays contiguous, and card
  ids stay below every later id (they are also timestamps).
- `Player.deck` / `Player.sideboard` stay in canonical name order: each
  allocated `CardId` is written into `roster[orig_idx]`. Their readers are
  order-sensitive (`observation.rs:1586` builds the viewer's own
  `agent_sideboard`, hence O1/O2 labels and encoder slots;
  `decision.rs:2492` orders `LearnTakeLesson` offers), and the closed
  opponent never reads them. The existing library loop (`setup.rs:131-136`)
  then deals the same names as an open game with no extra list.
- `allocate_roster` consumes canonical names and returns IDs in that order.
  Open games stream names directly. Closed games shuffle indexed copies and
  write each resulting ID back at its canonical index.
- Deterministic in (setup, seed, resolved disclosure), which snapshot
  provenance already records (`agent/env/provenance.rs:88`), so cold replay of
  a closed game rebuilds the same ids. Mixed resolves through
  `seed ^ 0x646973636c6f7365`, distinct from this tag.

### Choices made for review

- **Seeded shuffle, not ids on first reveal.** Reveal-time ids would leak draw
  timing unless every card had a private and public id; `PublicId` is also the
  timestamp clock. Gives seed-marginal independence, not same-seed byte
  equality after a reveal.
- **Closed deals the same names as open for a seed** (canonical roster order).
- **Per-player contiguous blocks.** Block starts state sizes only; deck and
  sideboard counts are public. Pooling sideboards would not hide sizes anyway:
  the first turn-1 permanent id is `2 + N0 + N1 + S0 + S1`. Settled; no Task.

### Why the test is statistical

No same-seed coupling can show this. With dense ids the map dealt position →
id is already name-independent in both old and new code; the leak is that the
old id *is* the name rank. The viewer does not know the seed, so the property
is: over seeds, a revealed card's id offset in its owner's block is distributed
the same whatever the unseen names are. Fixed seeds make the check
deterministic.

## Acceptance check

`managym/tests/rules/decklist_disclosure.rs`, new tests:

1. `closed_card_ids_do_not_rank_the_unseen_list` — opponent decks
   A `{Bear×20, Forest×20}`-shaped (unseen names sort before Forest) and
   B `{Forest×20, Island×20}`-shaped (after), both closed, real card names,
   seeds `0..64`. For the opponent's Forests, by `PublicId` offset and by
   `ObjectId::slot()` offset within that player's block:
   - in no game are the Forests one contiguous run;
   - the share in the lower half of the block is within 0.45–0.55 in A and in
     B (old code: 0.0 and 1.0);
   - each player's ids are exactly its contiguous block.
   One case goes through the viewer: the opponent puts a Forest onto the
   battlefield and the id read from `Observation::for_player(viewer)` is the
   one checked.
   Open control in the same test: A's Forests are all in the upper half and
   B's in the lower, which shows the test can see the leak.
2. `closed_allocation_preserves_the_deal_and_sideboard_order` — for several seeds, hand and library
   name sequences of both players are equal between an open and a closed game.
3. A sideboard case: closed sideboard card ids are not in name order across
   seeds; open ones are.
4. The viewer's own `agent_sideboard` names, in order, are equal between an
   open and a closed game for the same seed (guards the canonical roster).
5. Test 1's viewer case also reads the Forest's `CardMoved` slot from
   `Observation.recent_events` (`EventEntity::Card`, `observation.rs:2588`),
   which exposes `ObjectId::slot()` directly.

```
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests decklist_disclosure --test-threads 2
```

Expected: all pass in debug. With the shuffle removed, test 1 fails on the
share bounds.

Also run, since they pin open identities or cross the Python wire:
`--test match_state_hash_tests --test canonical_replay_tests`, and after
rebuilding the extension (root `CLAUDE.md` build line),
`uv run --extra dev pytest tests/env/test_decklist_disclosure.py tests/academy/test_played_replay.py -q`.
`cargo fmt --manifest-path managym/Cargo.toml --all`.

## Findings

- No stored fixture, perf baseline or pinned pilot records a closed game
  (`tests/fixtures`, `managym/perf`, Academy fixtures searched), so nothing is
  re-recorded and `scripts/engine_budget.py record` is not needed.
- Tests that set `state.disclosure = Closed` after construction (`dka.rs`,
  `fin.rs`, `tla.rs`) built an open game; they are unaffected.
- `tests/env/test_decklist_disclosure.py::test_unseen_opponent_list_does_not_change_observation_or_prepared`
  uses one-name 40-card decks of equal size: allocation order and deal are the
  same in both games, so byte equality still holds.
- Closed opponents refuse determinization (`require_open_decklist`);
  `BranchMode::ShuffleLibraries` reorders libraries without allocating.
  `shuffle_canonical` sorts by slot before a seeded shuffle, hero-side only.
- A closed game recorded before this change replays with different ids, like
  any engine behavior change; closed play shipped in `230b2f563b`/`c035d5566a`
  and no retained evidence depends on its ids.

## Surfaces

- `managym/src/flow/setup.rs` — the only allocation site.
- `managym/src/agent/env.rs` and `managym/tests/learn_setup_tests.rs` —
  reset checks sideboard names against the catalog's card index and reports
  the offending name for invalid entries.
- `managym/tests/rules/decklist_disclosure.rs` — tests above.
- `docs/engine.md` (updated in `### Observations` and `#### Storage and
  recorded bytes`): documents seeded per-section card id and slot allocation
  under closed decklists, preserves same-seed name deals, and qualifies
  viewer-equivalent byte identity across seeds after opposing reveals.
- No protocol schema, observation layout, policy input or Python change.

## Exclusions

- Hiding deck or sideboard sizes from block starts.
- Reveal-time or per-viewer ids.
- Any change to open games.

## Passes

- `71cdd77c7a` documents the closed-decklist allocation contract.
- `6e8e100ff3` implements it. The regression reproduced the ranking leak
  before the fix. All 27 focused Rust tests passed afterward. State digests
  and observation bytes matched in three 64-position open-game traces.
- The rebuilt CPython 3.13 extension passed all 35 tests in
  `tests/env/test_decklist_disclosure.py` and
  `tests/academy/test_played_replay.py`.

## Review (post-implementation concept review of `74d7df5187`)

No defect in MTG-511 itself: canonical roster order, independent
`set_stream(0..4)` streams, viewer-slot and sideboard tests and the doc
qualification are all in place. Nothing remains to implement.

## Deferred findings

- Hand→Library moves leak raw slots in viewer events (pre-existing, separate
  Task). `Observation::event_data` (`managym/src/agent/observation.rs:2362-2390`)
  masks Library→Hand draws, None→Hand takes and face-down moves, but not
  Hand→Library (London mulligan redraw, bottoming at `opening.rs:108,184`), so
  `EventEntity::Card(object.slot())` reaches the opponent's `recent_events` /
  `Table::Events`. In open games the slot is the name rank, so it names the
  bottomed cards; in closed games it links that copy when later drawn. Fix:
  mask `CardMoved` source when `!shares_information(viewer, controller)` and
  both endpoints are hidden (Hand/Library/outside-game), test that an
  opponent's mulligan bottom emits `EventEntityKind::None` (`source_id = -1`),
  and check pinned pilots/fixtures for mulliganed open games. Separate because
  it changes open-game observation bytes.

- Viewer-scoped / reveal-time card identity: only if same-seed byte equality
  after reveals or bounce unlinkability is ever required. Would split
  `PublicId` from the `IdGenerator` clock, mint per-viewer ids on first
  visibility, and replace raw slots in `EventEntity::Card`
  (`observation.rs:2588`) and `DecisionObjectView.entity_id`
  (`decision_context.rs:39`).

## Done when

Two closed games whose unseen opposing names sort before or after a revealed
Forest give that Forest ids and slots with the same distribution, the same seed
deals the same names open or closed, and every open-game digest is unchanged.
