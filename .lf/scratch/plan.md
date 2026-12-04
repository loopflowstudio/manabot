# MTG-683: Keep resolving abilities on the stack until their final step (CR 608.2)

## User-visible outcome

Activated and triggered abilities remain on the stack (`GameState::stack_objects`) through every instruction and suspended mid-resolution choice until their final step (CR 608.2m/n), matching how spells already behave. While an ability is suspended mid-resolution (for example, choosing a target/card/mode, scrying, choosing copy/replacement, or casting a spell during resolution under CR 608.2g), rules checks, `Observation.stack_objects`, `Observation.continuation`, v11 policy inputs, Scene graphs, Academy's stack panel, and exact `GameSnapshot` state digests all reflect the resolving ability on the stack. `GameState::resolving_state_trigger` is removed because `GameState::stack_objects` directly supplies the CR 603.8 duplicate-suppression identity.

**Done when:**
- Directed tests show both an activated ability and a triggered ability that suspend for a choice remain visible on `GameState::stack_objects`, `Observation.stack_objects`, `Observation.continuation`, v11 encoded `stack`/`relations`/`facts` tensors, and `Scene`, and exact `GameSnapshot` restore resumes the same instruction and removes the ability at its final step.
- Stack exit behavior is preserved for normal completion (including when a CR 608.2g spell is cast on top of the resolving ability), CR 608.2b all-targets-illegal fizzles, CR 603.4 intervening-if failures, CR 701.6b countered abilities, and CR 725.1b `EndTheTurn`.
- Printed (Emperor Crocodile, empty hand) and Olivia-granted CR 603.8 state-trigger duplicate guards suppress repeats while waiting, on the stack, and throughout suspended resolution and exact restore without `GameState::resolving_state_trigger`, and allow re-triggering at pre-priority stabilization once the ability leaves the stack if the condition still holds.
- Same-host paired release measurements compare `bench_steps`, `bench_search` (`total_s` and `worst_s`), and `bench_footprint` (inline sizes, heap allocation, and clone cost, plus suspended-ability clone cost) against base commit `8936514ea`, confirming Engine Budget tolerance and reporting whether any Engine Budget digest, conformance receipt, or pinned v11 pilot recording changes.
- `tests/model/test_pinned_pilot.py` and the affected Rust (debug profile) and Python test suites pass, with any baseline or pinned-pilot update brought back with full evidence for decision.

## Acceptance check

```bash
# 1. Debug Rust rules, resolution, snapshot, state-trigger, and conformance checks
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 \
  -E 'test(cr_608) | test(emperor_crocodile) | test(olivia) | test(resolution_) | test(semantic_conformance)'

# 2. Same-host paired release Engine Budget + footprint comparison (expected peak RSS < 256 MiB)
cargo run --release --manifest-path managym/Cargo.toml --example bench_steps
cargo run --release --manifest-path managym/Cargo.toml --example bench_search
cargo run --release --manifest-path managym/Cargo.toml --example bench_footprint -- exact

# 3. Rebuild native extension and run pinned v11 pilot + public API check
(cd managym && uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels)
# Atomically install matching _managym.cpython-313-darwin.so into managym/
uv run python -m pytest tests/model/test_pinned_pilot.py
uv run python scripts/public_api.py check
```

Expected result: all directed CR 608.2 / CR 603.8 / exact-restore tests pass in debug; paired release `bench_steps` and `bench_search` stay within 10% of the reference on this host with any digest delta explicitly accounted for; `bench_footprint exact` confirms `GameState` shrinks by 8 bytes and non-suspended clone traffic does not regress; `test_pinned_pilot.py` and `public_api.py check` pass.

## Source of truth

`GameState::stack_objects: Vec<StackObject>` (`managym/src/flow/game.rs:127`) is the single authority for what spells and abilities are currently on the stack, paired with `FrameCompletion::Ability(PublicId)` (`managym/src/flow/decision.rs:105`) on the resolving ability's root `EffectFrame` to remove that exact ability on its final step.

### Design and de-risked mechanism

1. **`FrameCompletion::Ability(PublicId)` for root resolving abilities.**
   - `managym/src/flow/decision.rs`: add `Ability(PublicId)` to `FrameCompletion`. Keep `FrameCompletion::Priority` for standalone/unit-test `EffectFrame::new` calls that are not backed by a stack entry, and rewrite its doc comment (today "A completed root ability restarts the priority round", `decision.rs:106`) to say it is the completion of a root frame with no stack object behind it; `Ability`'s comment takes the old meaning. Do not convert the 62 `resolution_tests.rs` call sites.
   - `FrameCompletion` already holds larger variants (`Activated`, `Paid`, `Spell`), so `Ability(PublicId)` adds 0 bytes to `size_of::<FrameCompletion>()`. Deleting `GameState::resolving_state_trigger: Option<Box<TriggeredAbilityOnStack>>` reduces `size_of::<GameState>()` by 8 bytes.
   - In `Game::run_payment_frame` (`managym/src/flow/decision.rs:1748-2006`), `self.settle_event_boundary()` runs *before* dispatching `frame.completion`, so every mid-resolution and end-of-last-instruction event boundary sees the resolving ability still on `stack_objects`. When the queue empties and hits `FrameCompletion::Ability(id)`:
     1. `self.remove_stack_ability(id)` removes the ability from `stack_objects`.
     2. `self.capture_resolution(&frame)` records resolution statistics/exposure.
     3. `self.restart_priority_round()` resets priority (shared tail at line 2004).
     4. Returns to `tick_priority` / `execute_decision_action`, which next runs `stabilize_before_priority()` — where the ability is now off the stack, so a still-true state trigger can fire again (CR 603.8).

2. **`Game::remove_stack_ability(id: PublicId) -> Option<StackObject>` is the one way an ability leaves the stack except `exile_stack` (`managym/src/flow/zones.rs`).**
   - Finds the ability by searching from the top (`rposition` on `Target::StackAbility(id)`), so the common case (resolving ability on top) is found first with one code path; no separate top-of-stack fast path. Works when a CR 608.2g spell or a copy sits above the resolving ability.
   - Callers: the final step (`FrameCompletion::Ability`), the CR 603.4 false intervening "if", the CR 608.2b fizzle, and `counter_ability` (`resolution.rs:1118`), which calls it and then emits `AbilityCountered` instead of keeping its own index-and-remove. `EndTheTurn` keeps `exile_stack`.
   - A no-op returning `None` if the ability is already gone.

3. **Clone the resolving ability the way spells are cloned today, then measure (`Game::resolve_top_of_stack`, `managym/src/flow/resolution.rs:1041`).** *(Recommended direction taken headless; marked for `ship-review`.)*
   - Today spells stay on the stack by cloning the top object (`spell.clone()`) while abilities are popped (`self.pop_stack()`). The rules change is one arm: clone an ability the same way instead of popping it, and remove it at the final step through `remove_stack_ability`. Leave the spell path and the presentation code untouched.
   - Extra cost is small: a triggered ability's effects are already copied out of its rule (`.into_owned()`), and the activated arm would clone `effects` either way; the clone adds the target/binding vectors and LKI.
   - Pass 1 takes paired release measurements of this clone version. If inside the 10% Engine Budget, stop there. If not, add a borrow for **abilities only**, measured against the clone version.
   - *Passed over:* the earlier zero-clone borrow rewrite of all three variants (including removing the existing spell clone and adding a second presentation entry point). It is a speed change to the spell path made before any measurement asked for it, and it would make a moved `bench_search` timing unattributable. Removing the spell clone is a separate `engine-performance` outcome.

4. **CR 603.8 state triggers without `resolving_state_trigger` (`managym/src/flow/triggers.rs:2290-2337`).**
   - `state_trigger_waiting` checks `self.unplaced_triggers()` and `self.state.stack_objects` only. Because the resolving triggered ability remains in `stack_objects` through every `settle_event_boundary()` call and every suspended decision until `FrameCompletion::Ability(id)` runs, both printed (`TriggerAbility::Printed`) and Olivia-granted (`TriggerAbility::Granted` with `acquired`) state triggers suppress duplicates identically to before, without any separate `GameState` field or `stabilize_before_priority` clear.

5. **Token vocabulary stability and `MATCH_STATE_HASH_VERSION` (choices made for review).**
   - **Emit `"finish ability"` plus a stack reference (review question 1, recommended 1a taken headless; marked for `ship-review`):** in `managym/src/agent/effect_execution.rs` `completion()` (`:737`), add `FrameCompletion::Ability(id) => { self.field("return", &"finish ability"); self.target("ability", Target::StackAbility(*id)); }` beside the `"finish spell"` arm (`:800`), register `"finish ability"` in the `effect_execution.rs` name list (`:225`) and `managym/src/cards/token_renames.rs` (`:948`, beside `(Text, "finish spell")`), and give Scene's completion match (`managym/src/scene/execution.rs`, today `_ => {}`) the same arm. `target()` (`:627`) writes a reference slot, not a raw `PublicId`, so the "no raw ids in learning tokens" rule holds. This names which stack row is resolving when a CR 608.2g spell sits above it or two triggers from one source are on the stack — the same fact a resolving spell already gives. *Passed over:* no token (1b) — the resolving frame would not say which stack row it belongs to; pointing the root `RESOLUTION` frame's `parent` at the stack frame — changes spell tensors everywhere and `parent` already means the caller chain. If the new name moves the pinned v11 pilot, bring that diff to a person at `ship-review` (option 1c) rather than re-recording quietly.
   - **Keep `MATCH_STATE_HASH_VERSION = 41` and reword its comment (review question 2, recommended 2a; marked for `ship-review`):** reword the comment at `managym/src/state/hash.rs:25-28` to say a field removal whose encoding is byte-identical for every state that never held it does not bump the version, so the next reader need not rely on PR #724 as precedent. removing `resolving_state_trigger` (which used `#[serde(skip_serializing_if = "Option::is_none")]` and was added in PR #724 without bumping version 41) leaves every state outside ability resolution bit-for-bit identical. Only positions suspended during ability resolution change their canonical JSON (`stack_objects` now includes the resolving ability and `suspended_decision.frame.completion` is `Ability(id)`). *Passed over:* bumping `MATCH_STATE_HASH_VERSION` to `42`, which would churn every semantic conformance receipt, authored-match receipt, and Academy opening fixture regardless of whether it ever suspends during ability resolution.

6. **Coordination with MTG-625 (backlog, unstarted).**
   - MTG-625 will reshape triggered-ability identity/provenance (`TriggeredAbilityOnStack`, modal trigger programs, event labels). MTG-683 does not alter `TriggeredAbilityOnStack`'s fields or `state_trigger_waiting`'s identity comparison, and `FrameCompletion::Ability(PublicId)` depends only on `PublicId`. Deleting `GameState::resolving_state_trigger` removes a duplicated copy of `TriggeredAbilityOnStack` that MTG-625 would otherwise have to keep in sync.

## Affected surfaces and consumers

| Surface / Consumer | File(s) | Effect of change |
|---|---|---|
| Stack resolution & completion | `managym/src/flow/resolution.rs`, `decision.rs`, `zones.rs` | Keep resolving abilities on `stack_objects` by cloning the top ability (as spells do) + `FrameCompletion::Ability(PublicId)`; every exit except `exile_stack` goes through `remove_stack_ability`. |
| Game state & stabilization | `managym/src/flow/game.rs`, `setup.rs`, `stabilization.rs`, `triggers.rs` | Delete `GameState::resolving_state_trigger` and `resolving_state_trigger_mut`; `state_trigger_waiting` reads `unplaced_triggers()` and `stack_objects` only. |
| Interchangeability & hashing | `managym/src/flow/interchangeable.rs`, `managym/src/state/hash.rs` | Reword the `MATCH_STATE_HASH_VERSION` comment; handle `FrameCompletion::Ability(_)` in `walk_frame_completion`; delete `resolving_state_trigger` from both. The Academy run found a later payment-offer change caused by retaining a countered spell's copy data during ward resolution. |
| Observations & v11 policy input | `managym/src/agent/observation.rs`, `continuation.rs`, `effect_execution.rs`, `observation_encoder.rs` | Outside suspended ability resolution: **no change**. At suspended choices during ability resolution: (1) `Table::Stack` (`obs.stack_objects`) gains the resolving ability row (`ActivatedAbility` or `TriggeredAbility`); (2) `Table::Relations` (`obs.continuation`) gains the resolving ability's `kind::ACTIVATED_ABILITY`/`kind::TRIGGERED_ABILITY` frame before `RESOLUTION`/`OBLIGATION`, shifting subsequent 1-based `FRAME`/`PARENT` indices by +1; (3) `Table::Facts` gains any stack-frame facts and shifts `RESOLUTION`/`OBLIGATION` continuation frame indices by +1. `player.zone_counts[Stack]` (`stack_count`) is unchanged (counts card/spell objects in `ZoneManager`). `effect_execution` adds one hashed name, `"finish ability"`, plus a stack reference on the resolving ability's root frame. |
| Scene graph | `managym/src/scene/mod.rs`, `scene/execution.rs` | Suspended ability-resolution choices include the resolving ability's `stack_node` and `stack_links`, and the completion match gains the `Ability` arm naming its stack row (declare any new word in `scene/words.rs`). |
| Academy / DecisionContext / Snapshots | `managym/src/decision_context.rs`, `experience.rs`, `agent/env/snapshot.rs` | `LegacyHeroObservation.stack_objects`, `decision_context`, and `SnapshotMetadata` (`stack_len`, `active_card_defs`) now reflect the resolving ability during suspended choices; cold/exact `GameSnapshot` restore resumes the exact same instruction with the ability still on the stack. |
| Heuristic & Search | `managym/src/agent/heuristic/impact.rs`, `priority.rs`, `flow/search.rs`, `flow/selection_sampling.rs` | `priority.rs` only runs at priority (no resolving ability); `selection_sampling::trigger_bindings_mut` already rebinds `remembered` on `stack_objects` alongside `EffectFrame`; `impact.rs` reads `stack_objects` on counter/airbend/stack-target heuristics — Pass 1 checks empirically whether any `bench_search` digest moves. |
| Pinned v11 pilot | `tests/fixtures/pinned_pilot/v11/game.json`, `tests/model/test_pinned_pilot.py` | Decks are Gray Ogre + Mountain vs. Badgermole Cub + Forest (Badgermole Cub's ETB targets at placement and does not suspend mid-resolution), so the pilot is expected to stay green without re-recording; Pass 1 verifies empirically. |
| Conformance & existing tests | `conformance/`, `managym/cards/tests/cards/uds.rs:63`, `managym/tests/rules/cr_608_resolution.rs` | `uds.rs:63` (`emperor_crocodile_capture_survives_clone_entry_choice_and_exact_restore`) currently asserts `stack_objects.is_empty()` during Airbender Ascension's suspended `EnterAsCopy` and must be updated to assert the resolving Airbender Ascension triggered ability is on `stack_objects`. Pass 1 checks whether any semantic conformance or authored-match trace suspends during ability resolution. |
| Documentation | `docs/engine.md`, `docs/observation-and-model.md` | Updated in place before implementation: replaced popped-ability / `resolving_state_trigger` prose with CR 608.2 stack residency, examples (Airbender Ascension + Clone, CR 608.2g spell cast during resolution, CR 603.8 state triggers), and the v11 `"finish ability"` / Scene stack-entry link contract. |

## Absent and error states

- **Empty stack (`stack_objects.is_empty()`):** `resolve_top_of_stack` returns immediately.
- **All targets illegal (CR 608.2b):** ability is removed through `remove_stack_ability` before `presentation_ability_fizzled` and never enters `run_frame`.
- **Intervening-if false (CR 603.4):** `resolve_triggered_ability` calls `remove_stack_ability(id)` and returns without incrementing `ability_resolutions_this_turn` or calling `capture_resolution`.
- **Countered ability (CR 701.6b):** `counter_ability` removes the ability through `remove_stack_ability` and emits `GameEvent::AbilityCountered`. A spell cast during the ability's resolution (CR 608.2g) can now target it, as it can a resolving spell.
- **`EndTheTurn` (CR 725.1b) inside a resolving ability:** `Effect::EndTheTurn` calls `exile_stack()` (which strips all abilities from `stack_objects`) and replaces the frame with `FrameCompletion::EndTurn`, so `FrameCompletion::Ability` never runs afterward.
- **Game over mid-resolution:** `run_payment_frame` exits its `while !self.is_game_over()` loop early (matching `FrameCompletion::Spell`).
- **Missing stack entry at `FrameCompletion::Ability(id)`:** `remove_stack_ability(id)` returns `None` without panicking.
- **Departed source during suspended choice:** `Observation::stack_object_data`, `continuation::stack_frame`, `effect_execution::project_stack_object`, and `scene::stack_links` already read `object_lki` / `source_lki` / `source_definition_id` safely when the source permanent has left the battlefield.

## Operational boundary

- **Engine Budget (`managym/perf/baseline.json`):** release `bench_steps` throughput and `bench_search` `total_s` / `worst_s` must stay within the 10% tolerance against the reference on the same runner.
- **Inline footprint (`managym/src/flow/game.rs:1361-1373`):** `Object <= 40`, `Permanent <= 168`, `GameState <= 4096` (shrinks by 8 bytes), `TrackedState <= 4136`, `Game <= 5248`, `DerivedCache <= 112`.
- **Local host memory (laptop measurement):** single-process release `bench_steps`, `bench_search`, and `bench_footprint exact` each stay under 256 MiB peak RSS; run one measurement process at a time and never run `bench_footprint --bank-mib` without verifying available RAM.
- **Debug CI test timeout:** run focused debug nextest suites with `CARGO_BUILD_JOBS=2 --test-threads 2 --profile ci --ignore-default-filter`.

## Exclusions

- Triggered-ability provenance, acquired definition/slot tracking, event label recovery, and modal trigger programs (tracked by MTG-625).
- Spell stack residency (`FrameCompletion::Spell` already keeps spells on the stack through resolution).
- Mana abilities (CR 605.3b: do not use the stack).
- New v11 observation columns or public Python API changes (one new hashed name, `"finish ability"`, is in scope).
- Removing the existing spell clone in `resolve_top_of_stack` (a separate `engine-performance` outcome).

## What goes

- `GameState::resolving_state_trigger` (`managym/src/flow/game.rs:138`) and `Game::resolving_state_trigger_mut` (`managym/src/flow/game.rs:889`).
- All `resolving_state_trigger` wiring in `setup.rs:161`, `resolution.rs:1330,1394-1396`, `stabilization.rs:21`, `triggers.rs:2332-2336`, `interchangeable.rs:260,436-438`, and `state/hash.rs:261,309,382`.
- Pre-resolution ability popping in `resolve_top_of_stack` (`resolution.rs:1047`) and `counter_ability`'s own index-and-remove (`resolution.rs:1119-1122`).
- Outdated prose describing popped abilities / `resolving_state_trigger` in `docs/engine.md:2499-2501` and the comment at `managym/src/flow/resolution.rs:1042-1043`.
- Pre-608.2 assertion `assert!(s.game().state.stack_objects.is_empty());` during suspended `EnterAsCopy` in `managym/cards/tests/cards/uds.rs:63` (replaced with an assertion that the resolving Airbender Ascension triggered ability is on the stack).

## Passes

### Pass 1 — Core CR 608.2 residency and measurements

Completed in `6f6049dbb6` with the clone implementation, one exact stack removal path, v11 and Scene links, and shared rebinding of remembered cards on the stack and in suspended callers.

- The diff verifier against pass start `4234bc9e8` passed 2,697 Rust and 292 Python checks in 249.24 s after building the CPython 3.13 dev extension. All 151 directed engine tests passed in 2.91 s, and 19 directed card checks passed in 8.49 s. The pinned v11 pilot passed in 2.32 s and the public API check in 1.31 s.
- The paired release run on Apple M4 Max compared `8936514ea` with `6f6049dbb6` in candidate/reference/reference/candidate order. Steps were 48,976 → 48,682/s and total search was 42.675 → 42.039 s. Worst reply rose from 1.082 to 1.305 s (+20.7%), above the 1.190 s limit. Peak RSS stayed below 40 MiB.
- The abilities-only borrow reproduced the clone's step count and all four digests. In its paired run, total search was 43.162 → 43.596 s and worst reply was 1.265 → 1.458 s (+15.3%). The step comparison was affected by a 5.960 s clone sample with 2.950 s of user CPU time and 5,471 involuntary context switches, versus 2.421 s wall and 401 switches for the other clone sample. Keep the clone. The borrow patch and raw samples are in `.cache/mtg683/receipts/`.
- The reference reproduced the committed Engine Budget digests. The candidate changed the step count (117,146 → 116,219), the step digest (`14376018159429316568` → `16058576415505462546`), and the search digests for seeds 1–3 (`10922039126271956452` → `7386505912605581006`, `8584956419611041454` → `9026070873353183817`, `2451713630975542384` → `5688294875691223032`). Bring the new workloads and worst-reply overage to ship review before adopting a baseline.
- `GameState` shrank from 3,536 to 3,528 bytes. Exact clone traffic stayed at 27 allocations and 12,371 bytes for the midgame fixture, and 72 allocations and 51,392 bytes for the heavy fixture. At Mazemind Tome's scry choice, retaining the ability added 2 allocations and 1,416 bytes (27 → 29 allocations, 21,684 → 23,100 bytes).
- The base reproduced all 14 frozen semantic traces. The candidate changed only the state hash at 64 suspended choice checkpoints across 11 traces. All commands, legal action and pending choice digests, event counts, and initial and final checkpoints matched. Pass 3 should reconcile the versioned conformance evidence. The per-case differences are in `.cache/mtg683/receipts/conformance-diff.json`.

### Pass 2 — Directed rules, observability, exact-restore, and CR 603.8 tests

Completed in `02eb129d86` with directed tests for stack exits, v11 and Scene links, exact restore, nested-cast rebinding and fizzle, and printed and granted state-trigger recurrence.

The directed debug selection passed all 33 tests in 0.836 s, or 176.37 s including compilation. The verifier against pass start `e3813b2af9` passed 2,640 Rust and 268 Python checks in 676.734 s including the dev extension build. The log is in `.cache/mtg683/receipts/verify-plan-pass-2.log`. The new tests check the v11 rows during resolution. The pinned pilot and paired semantic traces from Pass 1 cover the earlier boundary evidence. The wider reference-to-candidate v11 tensor comparison remains open.

### Pass 3 — Documentation verification, evidence reconciliation, and full verification

- Semantic receipt and docs committed in `78005039b1` from pass start
  `b74a772dcd`. The staged recorder regenerated 14 cases,
  2,810 commands and 15 Phase rows in 7.72 s. The archived reference
  `8936514ea` matched the preceding receipt and the earlier candidate matched
  the new one. The full trace diff changed exactly 64 v41 checkpoint hashes
  in 11 cases: 37 LookAndSelect, 10 Modal, nine Scry, six Learn and two Discard.
  Every command, action space and pending-choice digest, event boundary,
  initial checkpoint and terminal checkpoint matched. The consumer pins
  `conformance/semantic-kernel-w17-v6/evidence-ability-resolution.json`.
- Compared default packed v11 offsets and bytes at 192 corpus boundaries and three
  Mazemind Tome boundaries, from both seats. All 260 viewer observations
  at the 130 equal-state controls matched across every table. At each of
  the 65 suspended choices the stack gained exactly one resolving row (34
  triggered, 31 activated) and the acting viewer's completion named that
  row. Only `stack`, `relations` and viewer-visible `facts` changed. The other
  viewer's facts changed in 28 of 65 cases. Per-checkpoint hashes, packed
  table digests and the comparison are in `.cache/mtg683/receipts/`.
- **Counterexample for realignment.** The Academy authority reference at
  `8936514ea` reproduces the checked 174-command receipt byte for byte using
  the current server. The candidate runs 175 commands. The first four hash
  changes (after zero-based commands 52, 65, 70 and 89) converge after the
  next choice. At command 112 Dragonfly Swarm's ward counters Allies at Last
  and the state hash stops converging. `flow/zones.rs` saves a
  `SpellLki.copiable` snapshot for a trigger on the stack whose context names
  the departing spell. Ward now matches that condition during its own
  resolution. `flow/interchangeable.rs` counts the mana-source references
  in the retained snapshot's payment receipt. The later South Pole Voyager
  payment at revision 138 gains a separate Forest tap offer. The Invasion
  Reinforcements cast at revision 146 gains an explicit payment command at
  revision 147. Removing that one command aligns every selected offer label
  and actor. Seat 1 still wins. The terminal digest changes from
  `4bd1f083b2b857b161a7763d0a8365c2a0e43be9f572044b0664945e82103b70`
  to `d6096f41bb4c6585c88f230587077ef34aa7ad50b0073c3c38da2d9433bc87f3`.
  Keep the frozen Academy receipts and realign spell capture before adopting
  a successor. Exercise ward alongside a pending trigger that can still copy
  the same departed spell. `flow/retarget.rs` already strips mana from
  `spell.spent` when copying. `SpellLki` separately records the original
  spell's total and colors. The paired authority receipts, viewer frames
  and passing candidate-only replay proof are under
  `.cache/mtg683/receipts/authored-*`.
- Move the revised Engine Budget step and search digests and the 20.7%
  worst-reply increase to ship review. The 1.305 s candidate exceeds the
  1.190 s ceiling measured against the 1.082 s reference. The borrow produced
  the same digests and a slower worst reply. The pinned v11 pilot passed.
- The verifier against `b74a772dcd` passed 365 Rust checks, including all 20
  semantic-kernel checks, and 231 Python checks in 81.375 s including the
  dev extension build. Formatting, the Python binding check and the public
  API check passed. The directed Python run passed 15 tests, including the
  pinned v11 pilot, stack targets and entry and retarget replay. The two
  frozen Academy authority and parity checks failed in that 29.81 s run.
  The bounded fuzz job and broader suites remain with CI.

## Review targets

For the next `concept-review` (after Pass 1–2 code exists):
- A resolving ability's root frame names its stack row: `effect_execution` emits `return: "finish ability"` plus a `Target::StackAbility` reference, and Scene's completion match has the same arm; a test with a CR 608.2g spell above the resolving ability shows the reference picks the lower row.
- Every ability exit except `EndTheTurn`'s `exile_stack` (final step, CR 603.4 false "if", CR 608.2b fizzle, CR 701.6b counter) goes through `remove_stack_ability`; `counter_ability` has no index-and-remove of its own; no top-of-stack fast path.
- `resolve_top_of_stack` clones the resolving ability as it clones a spell; the spell path is unchanged; any borrow exists only if a recorded paired measurement of the clone version exceeded the 10% budget.
- `FrameCompletion::Priority`'s doc comment describes a root frame with no stack object; `MATCH_STATE_HASH_VERSION`'s comment states why removing an always-absent field keeps 41.
- `GameState::resolving_state_trigger` is gone, and the CR 603.8 tests (printed and Olivia-granted) pass through suspended resolution and exact restore.
- A test shows a spell cast during an ability's resolution can target that ability, and its target is gone after the ability finishes.

## Shared mechanisms

**Stack residency during resolution (CR 608.2m/n).** A spell or ability stays in `GameState::stack_objects` until its final step; the root frame's completion (`Spell { object }` / `Ability(id)`) removes exactly that object. Spells already did this; PR #724's `resolving_state_trigger` was the workaround for abilities not doing it, and this Task deletes it. MTG-625 (triggered-ability provenance) loses a second `TriggeredAbilityOnStack` copy to keep in step. Prior art, from the review's memory and not re-read: Forge's `MagicStack.resolveStack` peeks the top and removes it in `finishResolving`; XMage's `SpellStack.resolve` peeks and `StackAbility.resolve` removes itself after resolving. Phase not checked. Directed scenario: Pass 2 items 1–2.

## Review notes (concept review 1, plan only)

- Verdict: direction right and shrinks the engine; three plan choices worked against it — all now taken into Pass 1 (token naming the resolving row, clone-then-measure, single exit owner).
- The frame and the stack object both hold the resolving ability's bindings, as for spells; `selection_sampling::trigger_bindings_mut` already updates both. A writer that updates only the frame would be a real divergence for this Task (Pass 1 item 1).
- An ability removed mid-resolution by another effect: final-step removal finds nothing and does nothing. Checkpoints trained earlier see one more stack row at suspended ability choices; that is the true board, no action.

## Deferred findings

- **Removing the existing spell clone in `resolve_top_of_stack`** — File Task (`engine-performance` graph): a speed change with its own before/after, not part of the CR 608.2 rules change.
- **Converting the 62 `resolution_tests.rs` `EffectFrame::new` sites to back each frame with a real stack ability** — Drop: churn with no behavior behind it; the `Priority` comment rewrite covers the meaning.
