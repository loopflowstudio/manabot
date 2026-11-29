# MTG-510: `known_decklist` and `hypothesize_decklist`

## Outcome

A searcher on a closed-decklist game can ask the engine what it has proven
about the opponent's deck, propose a whole deck (main + sideboard) consistent
with that, and get back a branch `Env` whose opponent hidden cards are dealt
from the proposed deck. Every existing sampler (`determinize`, hand
constraints, possible worlds, `flat_mc_scores`, `RolloutPool`) runs on that
branch. Rollout policies on it still see a closed opponent: zero `decklists`
rows, `main_counts is None`. On the real closed game the samplers keep
refusing.

```python
known = env.known_decklist(viewer)               # KnownDecklist record, revision-bound
branch = env.hypothesize_decklist(known, deck, seed)          # -> Env
branch.flat_mc_scores(worlds=8, rollouts=4, seed=1)            # now admitted
```

Engine primitive only. Nothing in `manabot/` proposes decks or calls this yet.

## Acceptance check

```
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --manifest-path managym/Cargo.toml \
  --test-threads 2 -E 'test(hypothesize) | test(known_decklist) | test(decklist_disclosure)'
uv run python -m pytest tests/env/test_decklist_disclosure.py tests/env/test_hypothesize_decklist.py -q
uv run python scripts/public_api.py check
```

The scenario that decides it (Rust, `managym/tests/rules/hypothesize_decklist.rs`):
a closed `ur_lessons` vs `gw_allies` game played by legal actions to a mid-game
decision; clone it; in the clone overwrite every opponent printing the viewer
has not seen with a disjoint deck (same object ids, same public history);
`hypothesize_decklist(known, deck, seed)` on both gives branches whose
whole state is equal. A negative control, a test-only variant that sorts the
pool by the old definition id, must make the same comparison fail; without it
the test proves nothing.

"Whole state" = `state_digest`, `format!("{:?}")` of `GameState` (covers the
roster, `library_order_pins` and the ledger, which the digest skips), both
`DecisionLog`s, `reset_setup`, published decision, and the next 8 rng words.

## What exists (findings)

- `Game::determinize` (`managym/src/flow/search.rs:133`) resamples the
  opponent's hand ∪ library ∪ hidden face-down exile ∪ hidden manifests from
  the *true* objects in those zones; that is why `GameState::sampling_viewer`
  (`search.rs:437`) refuses closed games. One gate, read by
  `require_open_decklist`, `Env::construct_possible_world_space`,
  `hidden_hand_constraints`, `flat_mc_scores*`, `RolloutPool` (`rollout_pool.rs:72`),
  `GameSnapshot::restore` and `Intervention::Determinize`.
- `Game::decklist_known` (`search.rs:301`) has three readers: the observation
  (`agent/observation.rs:1430`, must stay disclosure-only) and two sampler
  asserts (`search.rs:176`, `possible_worlds.rs:432`, must move to sampling
  authority).
- The contract to copy is `HiddenHandConstraints` (`possible_worlds.rs:390`):
  a serialized viewer projection carrying `source_observation`, checked by
  whole-struct equality against `for_viewer` on use (`StaleSource`), and
  `Env::materialize_sampled_hand(viewer, constraints_json, hand, seed) -> Env`
  (`agent/env.rs:1211`) returning `branch_from_game`.
- Physical rosters are `Player.deck` / `Player.sideboard: Vec<CardId>`
  (`state/player.rs:105`); a sideboard card outside the game is in no zone.
  Sizes are their lengths. Printings are rewritten with
  `CardVec::assign_printing` + `Object::assign_hidden_printing`
  (`selection_sampling.rs:312`).
- Existing viewer knowledge is not monotone: `Player.known_hand` is a
  definition minimum that drops on hand departures, `LibraryKnowledge` forgets
  on shuffle. Neither names physical copies ("Never pins the physical copy
  that was revealed", `search.rs:311`). Reveals are also committed events
  (`flow/event.rs:63`, "Public definition reveal").
- `inspects_library` (`flow/decision.rs:1391`) is true for a library-only
  `SelectCards`, and `determinize_zones` then keeps the opponent's hand *and*
  library as they are (`search.rs:180`); `HiddenHandConstraints::for_viewer`
  reports the whole true hand as `known_hand` (`possible_worlds.rs:449`). With
  an open list that is deduction (deck − library − public = hand). With a
  closed list it hands the viewer the hand. Only `searches_private_zones`
  (`SearchNamed`, which really searches graveyard, hand and library) fixes the
  hand.
- `discard_replacement_predicate` (`selection_sampling.rs:574`) builds a name
  list from the source's `unseen_objects`, i.e. the true pool, and
  `hidden_commitments` is read from the root before any reassignment.
- `determinize` reports exhaustion of its 64 attempts as a plain `AgentError`
  string (`search.rs:160`).
- State digest: `CanonicalMatchState::new` (`state/hash.rs:263`) destructures
  `GameState` exhaustively and already skips `library_order_pins` as sampling
  history; `flow/interchangeable.rs:236` is the second exhaustive site.
  `Player` is hashed whole, so nothing new goes on `Player`.

## Design

Concept review (`scratch/concept-review.html`, 2026-11-28, pre-implementation)
is folded in below; its four questions took the recommended answers, each
marked **[review]** with the alternative.

### 1. The seen ledger: counts by name, never physical copies

`GameState.seen: Option<Arc<[SeenLedger; 2]>>`, indexed by owner, copy-on-write
(allocate on the first fold that strictly raises a count; a search clone is a
refcount bump). Skipped by the digest and `interchangeable` exactly like
`library_order_pins`, carried by clones and in-memory `GameSnapshot`s, rebuilt
by replay for cold restores. (Review: `Box<[SeenLedger; 2]>` would deep-clone
four `BTreeMap`s on every `Game::clone` on the Engine Budget path.)

```rust
pub struct SeenLedger {
    /// Running maximum, per card name, of main-deck copies the opponent has
    /// been able to account for at one moment.
    main: BTreeMap<CardDefId, u32>,
    /// Cards taken from outside the game (Learn); each is a distinct
    /// physical sideboard card. Recorded in `LearnTakeLesson` itself.
    sideboard: BTreeMap<CardDefId, u32>,
}
```

`visible(D)` = distinct opponent cards named D the viewer can account for now,
**deduplicated per zone**: public face-up real cards (never tokens, emblems,
spell copies; melded pairs count two; a card counts under its own printing,
`retained_base`); hand = `max(known_hand[D], hand objects an active decision
or pending_public_entries shows)`; library = library facts deduplicated against
inspected library `ObjectId`s, as `Observation::unseen_counts` does
(`agent/observation.rs:1396-1405`). Hidden face-down exile and hidden
manifests count nothing. `main[D] = max(main[D], visible(D) − sideboard[D])`.
(Review: summing `known_hand`/library facts with decision objects counted one
card twice and would reject the true deck.)

Per-`CardId` bits were rejected: reveal-shuffle-recast would read as two
proven copies or one depending on hidden identity. The running maximum is
lossy and never wrong.

Fold sites: a move from an identified appearance to a hidden zone in the one
zone-move path, `known_hand` decrements, library-fact forgetting, the end of a
revealing decision, and **every reveal site directly** (`reveal_object_to_hand`,
`reveal_hand`, `Effect::Reveal { what: Selected }`, `RevealUntil`), folding the
revealed batch as a temporary visible set. Not inside `emit(CardRevealed)`:
that event fires before `known_hand` updates and `Effect::Reveal`/`RevealUntil`
never touch `known_hand`/`known_library`, so reveal-then-shuffle in one
resolution would be missed. `known_decklist` reads `max(ledger, visible now)`
without mutating. A missed fold site under-reports and cannot leak.

```rust
pub struct KnownDecklist {
    pub viewer: PlayerId,
    pub opponent: PlayerId,
    pub source_observation: ObservationIdentity,
    pub main_size: u32,          // roster lengths, public (MTR 3.16)
    pub sideboard_size: u32,
    pub known_main: BTreeMap<String, u32>,
    pub known_sideboard: BTreeMap<String, u32>,
    pub complete: bool,          // disclosure.is_open()
}
```

New `managym/src/known_decklist.rs` beside `possible_worlds.rs`. On an open
game `known_*` is still the ledger; `complete` says the disclosed list is
authoritative.

### 2. Sampling authority is not disclosure

`GameState.hypothesized_for: [bool; 2]`: this branch's opponent cards were
dealt from the viewer's own hypothesis. Skipped by the digest, viewer hash and
serialized snapshots; kept by clones and in-memory snapshots.

- `sampling_viewer(v)` admits when `disclosure.is_open() || hypothesized_for[v]`.
- `Game::may_sample(viewer) -> bool` replaces the two `decklist_known` sampler
  asserts; `Game::require_open_decklist` is renamed
  `Game::require_sampling_authority` at its 7 sites (it would lie on a
  hypothesized closed branch). `decklist_known` keeps one reader, the
  observation; `disclosure` stays `Closed` on the branch.

### 3. One owner for "what the viewer has pinned"

`pinned_objects(viewer)` (`selection_sampling.rs:457`) gains the objects of an
active or suspended `Decision::SelectCards { player, from: Some(Library) }`
over an opponent's library when `shares_information(viewer, player)`.
`Game::inspects_library` is deleted; its four arms (`search.rs:180`,
`possible_worlds.rs:450`, `:571`, `:647`) become `searches_private_zones`.
The searched library stays pinned; hand ∪ hidden exile ∪ hidden manifests
resample. (Review: deleting the arms without the pin shuffles the inspected
library into the hand.) This changes open-game deals under a library-only
opponent search, an existing leak; record the Engine Budget digest only if a
bench position hits it, with that reason.

### 4. `hypothesize_decklist(known, deck, seed) -> Env`

**[review] Typed record, not a JSON string.** Python gets a `json_record!`
`KnownDecklist` (as `Deck` in `python/deck_bindings.rs`):
`env.known_decklist(viewer) -> KnownDecklist`,
`env.hypothesize_decklist(known, deck, seed) -> Env` (viewer read from
`known`). Alternative passed over: `known_decklist_json(viewer) -> str` plus
`hypothesize_decklist(viewer, known_json, ...)`, mirroring
`materialize_sampled_hand`; it makes every caller parse and repeats `viewer`.

**[review] Admits every post-reset state**, terminal and opponent-acting
included. Alternative: restrict to acting-viewer roots like
`materialize_sampled_hand`; simpler but blocks off-turn belief rollouts.

```rust
pub enum HypothesisError {
    StaleSource,                 // known != KnownDecklist::for_viewer(now)
    InvalidDeck(String),         // unknown name, token, wrong size, known ⊄ deck,
                                 // or open game and deck != disclosed deck
    InfeasibleHypothesis,        // no deal of this deck fits what the viewer knows
    SamplingExhausted,           // 64 determinize attempts failed; deck may be fine
}
```

**[review] Exceptions:** `managym.InfeasibleHypothesis` and
`managym.SamplingExhausted` subclass `managym.AgentError`, so existing
`Env.determinize` callers catching `AgentError` stay patch-clean.
`Game::determinize`'s only typed failure is `SamplingExhausted` (it cannot
prove infeasibility). Stale and invalid raise as `materialize_sampled_hand`
does. Alternative: `ValueError` bases as first planned; it breaks determinize
callers and is fixed forever once published.

**[review] Feasibility:** fast counting pre-check, plus exact matching via
`selection_sampling::complete_assignment` only when
`commitments.constrains()` (overlapping constraints such as a foretold slot
plus library creature minima pass each count alone). Alternative: counting
only, documenting that rare infeasibility surfaces as `SamplingExhausted`.

Open game: validate `deck ==` the disclosed deck, then steps 1–6 as on a
closed game (roster rewrite is a no-op on the true deck) **[review2]**.

Closed game, on a clone, in this order:

1. **Commitments first.** Read `hidden_commitments` from the *source* before
   any rewrite, from viewer-visible state only. **[review3 Q1a]** An unseen
   opponent hand discard mid-batch is refused (below), not constrained:
   `DiscardReplacements` and `ReplacementCandidate::rebind_source` go.
2. **Rosters.** Outside-game sideboard cards get
   `deck.sideboard − known_sideboard` in card-id order. In-game opponent cards
   the viewer does not currently see (hand, library, hidden face-down exile,
   hidden manifests, minus pins) get `deck.main + known_sideboard − visible`,
   shuffled by `seed` over slots sorted by slot only, never by old definition
   (as `determinize_zones`' manifest branch does, `search.rs:196`).
3. **Roster membership is re-derived** (choice in `questions.md`): in-game
   membership of `Player.deck`/`Player.sideboard` reassigned canonically
   (lowest slots of each name, `known_sideboard[D]` of them).
   `fill_manifest_slots` swaps roster membership whenever a printing swap
   crosses rosters, so `determinize` cannot undo this; that also fixes the
   open-game Learn + manifest roster corruption.
4. **Scrub, one helper.** Opponent `DecisionLog` blanked, viewer's kept;
   `reset_setup` dropped (`player_configs()` empty); `Env.reset_seed` and
   `Env.seed` set to `seed`; `heuristic_events`, `heuristics[opponent]` and `payment_cache` cleared;
   `semantic_object_candidates` cleared except current-epoch viewer entries
   when the viewer acts; rules rng reseeded; opponent library knowledge
   rebuilt by `refresh_sampled_library_knowledge`.
5. **Deal.** Set `hypothesized_for[viewer]`, run `determinize(viewer, mix(seed))`
   with the step-1 commitments.
6. **Postconditions, release builds** (`assert!`/typed error): viewer
   `semantic_observation` identity equals source, `library_knowledge_holds`,
   hand minima satisfiable; `semantic_decision_frame` equal only when the
   source's chooser is the viewer. Check an opponent mid-cast
   `PendingChoice`: `refresh_sampled_decision` does not refresh
   `pending_choice_action_space`.

`.pyi` gains `KnownDecklist`, both methods, both exceptions;
`scripts/public_api.py record` (additions only), then `check`.

### User docs (drafted)

- `docs/engine.md` ("Observations", "Determinize", "Remembered library positions", new "Closed-decklist hypotheses", "Choosing a Python API")
- `docs/engine-python.md` (`RestoreOptions.determinize` row)

## Absent and error states

- Before reset: `AgentError`, as the neighbours.
- Viewer out of range: error, never a panic.
- Terminal game: `known_decklist` answers; `hypothesize_decklist` works (a
  branch of a finished game), matching `materialize_sampled_hand`.
- Opponent mid-cast/mid-activation/mid-foretell (any continuation, not only
  `PendingChoice`) or an unseen opponent hand discard mid-batch:
  `hypothesize_decklist` and `determinize` raise `AgentError` **[review3]**.
- Decision memory off: logs are empty either way; the test runs both settings.
- A hypothesized branch asked to sample for the *opponent* seat still refuses.
- Rejection must not leak: every `InvalidDeck`/`InfeasibleHypothesis` verdict
  is computed from `KnownDecklist` and viewer-visible state only. The
  metamorphic test also compares the error for a deliberately infeasible deck
  across the two truths.

## Security and privacy

The whole change is an information boundary: hidden truth must not reach the
branch state, the error, or the timing class (`Infeasible` vs `Exhausted`).
No credentials, network or deployment surface; `lf security-review` is not
needed.

## Exclusions

- No deck proposer, prior, or manabot search integration; `require_open_decklists`
  in `manabot/sim/registration.py` is untouched.
- No policy-input, observation, LLM-text or learning-token change: the ledger
  is not observed. (A later Task can surface it; it would then need all three.)
- No partial hypotheses (a hand argument, a main-only deck).
- No change to open-game sampling results or digests, except deals under a
  library-only opponent search (§3, an existing leak) and Learn + manifest
  roster membership (§4 step 3).

## What goes

- The `decklist_known` asserts in `determinize_zones` and
  `HiddenHandConstraints::for_viewer` (replaced by `may_sample`).
- The string error at the end of `Game::determinize` (replaced by the typed one).
- The name-list body of `discard_replacement_predicate`.
- `DiscardReplacements` and `ReplacementCandidate::rebind_source` (review 3).
- `Game::inspects_library` and its four arms (replaced by the pin in §3).
- `Game::require_open_decklist` (renamed `require_sampling_authority`).
- The definition-id sort in `determinize_zones`' manifest branch, if the
  slot-only order keeps `tests/semantic/test_manifest_two_roots.py` and
  `possible_worlds_tests.rs` green; otherwise it stays for open games and the
  hypothesis path uses its own order.

Must survive unchanged: every other open-game seeded deal, `state_digest` of
existing fixtures, `tests/env/test_decklist_disclosure.py`, and
`managym/tests/rules/decklist_disclosure.rs` (closed games still refuse).

## Passes

1. **Native rewrite and leak test** — `3ee8061a70` implemented viewer-scoped sampling, roster replacement and scrubbing, and whole-state equivalence at viewer, opponent and terminal roots.
2. **The monotone ledger** — `626dc1002` keeps proven main-deck minima through reveals, temporary inspections and forgetting, with Learn counts tracked separately.
3. **Sampler corrections** — `7acf11035` pins inspected zones, rebinds retained selections and discard replacements, and matches deal feasibility before sampling. All 68 focused debug checks passed across two runs.
4. **Python surface** — `61d84c7ca` exports the viewer-bound record, branch methods and typed errors, and records the additive public API.
5. **Visibility and sampleable-root boundary** (next) — review 3 findings
   1–4 in one pass: shared exposed-hand helper, continuation refusal with
   `DiscardReplacements` deleted, branch settings read from `Game`, typed
   snapshot exhaustion. Teaches whether the refusal set disturbs any open-game
   test or bench digest. Then rerun the acceptance check (debug nextest
   filter, Python files, `public_api.py check`; record only if `.pyi` grows).

## Settled review rules (reviews 1–2, implemented)

Off-turn branches always advance the revision; opponent mid-cast refuses; no
unpinned predicate matching in `hidden_commitments`; one scrub (heuristics
included) for open and closed games; `source_observation` opaque in Python.
Postconditions: `viewer_state_hash` equal always; full `ObservationIdentity`
and `DecisionFrame` equal on viewer-acting roots; `ObservationIdentity` equal
on terminal roots; on opponent-acting roots revision = source + 1 and a source
Command is `StaleRevision`.

## Concept review 3 (2026-11-28 16:43) — pass 5 work

`scratch/concept-review.html` reviewed the built area against main
`0954092a62`. Ledger, COW `Arc`, library-only pin, unified scrub: aligned.
Four live defects, all in scope:

1. **Four opponent-visibility predicates disagree.** `Observation::for_player`
   (`agent/observation.rs:1703-1713`) shows opponent hand cards under
   `SelectCards(Hand)` and `DiscardFromRevealedHand`, but
   `semantic_viewer_input` (`decision.rs:394-403`) raises
   `ViewerSafetyViolation` there, so `known_decklist` fails at Duress/
   Thoughtseize. `visible_reference` (`agent/continuation.rs:382-394`) and
   `pinned_objects` (`flow/selection_sampling.rs:551-618`) omit
   `DiscardFromRevealedHand`, so resampling swaps the exposed hand id, bumps
   `decision_epoch` on a viewer-acting root, and the true deck is rejected as
   `InfeasibleHypothesis`. `pinned_objects` also pins
   `FrameCompletion::DiscardPayment`'s unrevealed spell, which
   `VisibleDeck::read` passes into `DeckEvidence::read`
   (`known_decklist.rs:201`): a leak. Fix: one `Game` helper (exposed opponent
   hand objects: `shares_information`, `searches_private_zones`,
   `inspects_opponent_zone(_, Hand)`, `pending_public_entries`,
   `DiscardFromRevealedHand` revealed objects when
   `shares_information(viewer, decision.player())`), read by all three; drop
   `DiscardPayment` from `pinned_objects`. Tests: `known_decklist` +
   `hypothesize_decklist` (true deck accepted, revision stable) at
   `SelectCards(opponent Hand)` and `DiscardFromRevealedHand`.
2. **Sampleable-root gate misses continuations; discard replacements leak.**
   `require_sampleable_prompt` (`flow/search.rs:350-359`) checks only
   `pending_choice`; `DiscardPayment` (`payment.rs:1172`),
   `SpendCompletion::Announced`, `FrameCompletion::Paid`/`Activated {
   source_after_cost: Some(in_hand) }` (`payment.rs:1389`) and
   `SpendCompletion::Foretell` (`cast_permission.rs:263`, also nested under
   `ManaUpfront`/`ManaChoice`/`ManaOutput`) clear it with the secret card in
   hand. `DiscardReplacements` (`selection_sampling.rs:753-806`,
   `proposed_event.rs:556-607`) reads hidden `pending.applied` and
   `OrderReplacement.candidates`; `resolution_tests.rs:2482` pins that leak
   (rejects Hill Giant with empty `known_main`). **Decided 1a (recommended,
   reversible until published):** walk `suspended_decision.continuation()` in
   `require_sampleable_prompt(viewer)` and refuse every opponent mid-cast,
   mid-activation, mid-foretell continuation and every suspended `EventBatch`
   with an evaluated or replacement-paused unpinned opponent hand discard
   (public-entrant `OrderReplacement` stays admitted), for both
   `hypothesize_decklist` and `determinize`. Delete `DiscardReplacements` and
   `rebind_source`; replace the leaky test with refusal tests per
   continuation. Alternative 1b (refuse only in `hypothesize_decklist`, keep
   the open-game constraint) passed over: two contracts and the open-game
   leak stays. Open-game `determinize` at those positions now refuses; check
   no existing test or Engine Budget bench samples there. Docs updated.
3. **Branch settings under two owners.** `hypothesize_decklist` sets
   `reset_setup = None` (`agent/env.rs:1295`); `Env::decklists()`,
   `mana_payment()`, `mana_floats()` (`agent/env.rs:585-603`) read it and
   return Open / Manual / Off on a closed branch, corrupting
   `VectorEnv.current_decklists()`/`current_player_configs()` after loading a
   hypothesized snapshot. Fix: read `self.game` (defaults only before reset).
   Test: branch `decklists()` is closed and mana modes survive, also through
   a `VectorEnv` slot load if cheap.
4. **Snapshot restore downgrades `SamplingExhausted`.**
   `GameSnapshot.restore(RestoreOptions.determinize(...))`
   (`agent/env/snapshot.rs:176-182`, `python/snapshot_bindings.rs:30-35`)
   maps `DeterminizeError::Exhausted` to `AgentError`. Fix: internal
   `restore_checked -> Result<Env, DeterminizeError>`, public Rust signature
   unchanged; Python maps to `SamplingExhausted` (and any VectorEnv load that
   forwards `RestoreOptions.determinize`).

## Pass 4 verification

- The CPython 3.13 release wheel built and the public API snapshot check passed.
  Focused Python checks covered both disclosure modes, memory on and off,
  search on the hypothesis, replay journaling, invalid decks and typed
  infeasibility. The original run passed 35 cases. The updated v11 deck row
  check and the direct determinization replay case passed in a 10-case rerun.
- The 24 debug checks in the acceptance filter passed. The native exhaustion
  fixture verifies the typed determinization path restores the original state.
- The release Engine Budget candidate matched the committed step digest
  `9897414478134187774` across 119,453 steps in 512 games. Its three search
  digests also matched: `16432375288198849020`, `12945150739141146268` and
  `200128212830785895`. The paired timing comparison remains a CI check.
- The control that sorts by old printing needs two proposed unseen printings.
  Its first run used only Island, so both assignments produced one deal even
  when the slot order depended on the real deck.

## Done when

- On a closed game, `known_decklist` lists what the viewer has proven and
  keeps listing a card after it returns to a hidden zone.
- `hypothesize_decklist` returns a branch that search runs on, identical
  whatever the opponent's unseen cards really were.
- A deck that contradicts what was seen, has the wrong size, or names a token
  is rejected with a typed error; an unlucky seed is distinguishable from a
  bad deck.
- The real closed game still refuses every sampler, and open games deal
  exactly as before.
