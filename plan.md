# Plan: Avoid leaking opponent `drawn_this_turn` through revealed-hand action folding

## Outcome & demo

When an opponent controls a draw-history reader (such as Sylvan Library) and holds both a held copy and a drawn-this-turn copy of the same card in a revealed hand (e.g., Telepathy or Duress), a chooser who does not share the opponent's information sees **one** folded offer with one alias rather than two separate offers — matching `Observation`, `Scene`, and the no-draw-history state. Owner choices and controller-shared choices (`shares_information(chooser, owner) == true`) keep drawn and held copies distinct, and rules-level `Game::interchangeable` stays full-census (`viewer = None`).

**Headless acceptance check:**

```bash
cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --test interchangeable -E 'test(revealed_hand_folding_hides_opponent_drawn_this_turn)' \
  && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --lib -E 'test(drawn_this_turn)'
```

Full diff verification before publishing:

```bash
cd managym && CARGO_BUILD_JOBS=2 cargo check -p managym --features python
uv run --no-sync python scripts/verify_plan.py run
```

## Source of truth & affected surfaces

**Canonical authority:** `ReferenceCensus::walk_turn_state` in `managym/src/flow/interchangeable.rs` already gates `TurnState::drawn_this_turn` on `self.viewer.is_none_or(|viewer| zone == Hand && shares_information(viewer, owner))`. Chooser resolution is `space.actions.first().map(|a| self.decision_controller(a.player()))` before publish (`ActionSpace.player` after publish).

**Changes:**

1. **Single chooser helper (`managym/src/flow/identity.rs`, `flow/tick.rs`):**
   Add `Game::action_space_chooser(&self, space: &ActionSpace) -> Option<PlayerId>` returning `space.actions.first().map(|action| self.decision_controller(action.player()))`. Reuse it in `publish_folded_action_space` (`flow/tick.rs`) so pre-publish folding and publish resolve the chooser identically without ever remapping `ActionSpace.player`. `refresh_sampled_decision` (`flow/search.rs`) resolves no chooser itself (it compares rules owner `a.player()` and reads the published `current.player`); leave it untouched.
2. **Viewer-scoped action folding (`managym/src/flow/interchangeable.rs`):**
   In `fold_action_space`, compute `let viewer = self.action_space_chooser(&space);` (with a `debug_assert!` that all actions in `space.actions` share that chooser) and pass `viewer` to `find_interchangeable_reps` instead of `None`.
   - **Fold meaning changes:** a fold may now join objects the rules distinguish (`game.interchangeable(held, drawn) == false`). Two properties make that safe and must be tested: (a) the survivor is first in emission order regardless of draw history, so offers, survivor identity, and post-discard state equal a `drawn_this_turn`-cleared clone; (b) a command naming the folded copy lowers through `resolve_action_index` onto the survivor, which is the object that leaves the hand.
   - **One spelling of the boundary:** in `ReferenceCensus::walk_turn_state`, replace the inline `shares_information` test with `self.game.drawn_this_turn(viewer, object)` (`flow/statics.rs`), keeping the `zone == Hand` check.
   - When `space.actions.len() < 2`, `fold_action_space` already returns `(space, None)` before calling `find_interchangeable_reps`.
   - Passing `space.player` directly was rejected because `fold_action_space` runs before `publish_folded_action_space` resolves `space.player` from rules owner to chooser (e.g., under player-control effects, `owner` controlling `viewer` during Duress must resolve chooser = `owner`).
   - Narrowing `drawn_this_turn_matters()` to "can still trigger this turn" was rejected because it would still leak while a Sylvan Library trigger is on the stack or for any future instant/activated `ObjectSelector::DrawnThisTurn` card.
3. **Viewer-scoped target folding (`managym/src/flow/interchangeable.rs`, `agent/decision_surface.rs`):**
   Change `deduplicate_interchangeable_targets(&self, targets: Vec<Target>, viewer: PlayerId)` to pass `Some(viewer)` to `find_interchangeable_reps`. Pass the already-resolved `space.player?` from `try_object_candidate_bindings` -> `priority_candidate_bindings` (its sole caller). Today `Target` only folds battlefield permanents and graveyard cards, which cannot be in `drawn_this_turn` (CR 400.7), so this changes no behavior today and gets no outcome test. It stays because this function mirrors the engine's own target offers, which now fold through chooser-scoped `fold_action_space`; both must take the same viewer.
4. **Rules-level queries stay `viewer = None`:**
   `Game::interchangeable`, `Game::all_interchangeable`, `Game::interchangeable_permanents`, `Game::object_references`, and battlefield-only permanent folding (`interchangeable_permanent_reps`, `interchangeable_with_any_permanent`) keep `viewer = None`.
5. **Downstream surfaces verified without schema changes:**
   - `tick()` (`skip_trivial`): auto-skips when only drawn+held twins match (matching two held copies).
   - `Game::action_aliases()` & `Game::resolve_action_index`: record `(0, folded_copy)` so alias lowering works for either copy.
   - `Game::decision_offer_aliases(viewer)` / Academy `InteractionOffer.aliases`: exposes the folded copy under offer 0 so clicking either card in a revealed hand selects the canonical offer.
   - `Observation::for_player` & `Scene` (`stack_objects`, both `card_frames` layouts): offer edge binds the surviving copy; folded copy stays unbound with no `DrawnThisTurn` fact, matching a cleared-`drawn_this_turn` clone.
   - `refresh_sampled_decision` (`flow/search.rs`): calls `fold_action_space`, automatically gaining viewer-scoped folding.
6. **Docs (`managym/README.md`, `docs/engine.md`):**
   Add one sentence noting that action and target folding apply the chooser's `shares_information` boundary to `drawn_this_turn`, and qualify "game-indistinguishable" in `#indistinguishable-objects`: for an opponent's hidden draw history the fold is chooser-indistinguishable, the first-emitted copy is the one acted on, and `Game::interchangeable` still reports the copies distinct.

## Boundaries & security

- **Latency / allocation:** Zero added allocations or scans — `action_space_chooser` is O(1) (`actions.first()` + `decision_controller`), and `ReferenceCensus::walk_turn_state` already contains the `viewer` branch.
- **API / wire compatibility:** `ActionSpace`, `Observation`, `Experience v1`, `Scene`, `tests/public_api.json`, and frozen `v11` policy inputs are unchanged; no checked-in replay fixture combines Sylvan Library with opponent revealed-hand selection. No compatibility shim needed.
- **Security review:** Not needed (pure in-process rules/projection boundary; no auth, secrets, outbound data, or untrusted input).

## What goes

- Nothing deleted. No exclusions — both `fold_action_space` and `deduplicate_interchangeable_targets` move to viewer-scoped `ReferenceCensus` in the same change.

## Passes

### Pass 1: Viewer-scoped action & target folding, tests, and docs

1. Add `Game::action_space_chooser` in `managym/src/flow/identity.rs`; call it in `flow/tick.rs` (`publish_folded_action_space`) and `flow/interchangeable.rs` (`fold_action_space`). Have the census call `Game::drawn_this_turn(viewer, object)`.
2. Thread `viewer: PlayerId` into `deduplicate_interchangeable_targets` from `agent/decision_surface.rs` (`try_object_candidate_bindings` -> `priority_candidate_bindings`).
3. Add tests in `managym/tests/interchangeable.rs` and `managym/src/scene/tests.rs` covering:
   - Duress (`DiscardFromRevealedHand`) against an opponent controlling Sylvan Library (+ Telepathy) holding a held copy and a drawn-this-turn copy of `Fancy Footwork`:
     - `skip_trivial = false`: folds to 1 `SelectCard` offer + 1 alias, `decision_offer_aliases(viewer)` includes the folded copy, `game.interchangeable(held, drawn)` remains `false`, and `Observation` + `Scene` (both `card_frames` layouts) match a clone with `drawn_this_turn` cleared.
     - Named alias: a recorded object-bound `Command` naming the folded (drawn) copy, replayed through cold snapshot restore, resolves to offer 0 and discards the survivor; the resulting state equals the cleared-clone run.
     - `skip_trivial = true`: auto-skips when only the twins match; offers 2 (not 3) when a distinct noncreature spell is also in hand.
     - Player control: both copies stay 2 offers when `viewer` controls `owner`, AND when `owner` controls `viewer` during `viewer`'s Duress.
     - Owner's own hand choice (e.g., own discard / priority cast with Sylvan Library on battlefield): drawn and held copies stay 2 offers.
4. Docs written before implementation: `managym/README.md` (`#indistinguishable-objects`) and `docs/engine.md` (`#forced-decisions`, `#turn-steps-and-observation-json`).
5. Run the headless acceptance check, `cargo check -p managym --features python`, and `uv run --no-sync python scripts/verify_plan.py run`.

## Open question (reversible)

- Named-copy execution: the plan always acts on the first-emitted copy. Honoring the copy the chooser named would need aliases to carry executable actions (`ActionAliases`, `resolve_action_index`, `skip_trivial`). Default: keep first-survivor. See `.lf/scratch/questions.md`.
