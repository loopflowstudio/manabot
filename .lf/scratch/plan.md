# MTG-683: Keep resolving abilities on the stack until their final step (CR 608.2)

The combined catalog includes MTG-706's second Hobbit batch and MTG-726's
shared play permissions under match-state hash version 42. The active
semantic receipt is `evidence-hob-2-play-permissions-ability-resolution.json`.
Compared with main at `5f44ebdc48`, the same 11 cases as in the MTG-726 sync
have new trace digests. Per-case command counts (2,810 total), outcomes and
terminal state hashes match main's receipt.
Earlier comparisons describe their respective builds. Pass 5 bounds retained
spell copy data. Pass 6 covers decision memory as a stack reader and uses the
synchronized engine to re-record the Academy receipts.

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
| Decision memory | `managym/src/agent/decision_memory.rs:1076-1090`, `docs/observation-and-model.md#whole-game-decision-memory` | `DecisionRecord.response` lists every stack object's source and targets when a choice commits, so a choice made while an ability resolves now names that ability, as it already named a resolving spell. Permanent history: a viewer's live digest differs from the first such record to game end. |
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

Done in `6f6049dbb6`: clone implementation, single `remove_stack_ability` exit, v11/Scene links, shared remembered-card rebinding. Paired release run on Apple M4 Max (`8936514ea` → `6f6049dbb6`): steps 48,976 → 48,682/s, total search 42.675 → 42.039 s, worst reply 1.082 → 1.305 s (+20.7%, over the 1.190 s limit), peak RSS < 40 MiB. The abilities-only borrow reproduced the same digests with a slower worst reply (1.265 → 1.458 s), so it was dropped; patch and samples in `.cache/mtg683/receipts/`. Candidate moved the step count (117,146 → 116,219), the step digest (`14376018159429316568` → `16058576415505462546`) and search digests for seeds 1–3 (`10922039126271956452` → `7386505912605581006`, `8584956419611041454` → `9026070873353183817`, `2451713630975542384` → `5688294875691223032`). `GameState` 3,536 → 3,528 bytes; exact clone traffic unchanged except +2 allocations / +1,416 bytes at Mazemind Tome's suspended scry.

### Pass 2 — Directed rules, observability, exact-restore, CR 603.8 tests

Done in `02eb129d86`; 33 directed tests passed, verifier 2,640 Rust + 268 Python checks (`.cache/mtg683/receipts/verify-plan-pass-2.log`).

### Pass 3 — Docs, evidence reconciliation, verification

Done in `78005039b1`/`72792831a8`. Semantic receipt regenerated: exactly 64 v41 checkpoint hashes in 11 cases changed (all suspended ability choices); every command, action-space digest, event boundary and terminal checkpoint matched; consumer pins `conformance/semantic-kernel-w17-v6/evidence-ability-resolution.json`. Packed v11 comparison at 195 boundaries: all 130 equal-state controls matched; each of the 65 suspended choices gained exactly one resolving stack row named by the acting viewer's completion. Verifier at `b74a772dcd` passed 365 Rust + 231 Python checks; the two frozen Academy authority/parity checks failed (finding 1 below).

The uncorrected candidate ran 175 Academy Commands versus 174 at `8936514ea`. At command 112 Dragonfly Swarm's ward countered Allies at Last; the retained copy snapshot included the mana receipt, so later payments treated the Forest that had paid for the spell as a separate source. The South Pole Voyager payment at revision 138 gained an offer and the Invasion Reinforcements cast at revision 146 gained a payment Command. Pass 4 restored the original choices.

### Pass 4 — Retained spell copies omit original mana

Done in `3d94c7758f`: `SpellLki.copiable` drops the mana receipt; directed ward-copy tests, semantic conformance, pinned pilot and public API passed. Its Academy and Engine Budget comparisons still moved because the copy record outlived the stack (diagnostics under `.cache/mtg683/receipts/{ward-capture,resolving-ward,authored-pass-4}-*`), which Pass 5 fixed.

### Pass 5 — Copy data ends with the last trigger that names the spell

Done in `55a451fdfc` (attribution `2212213ae7`): `trigger_names_spell` is the
one capture/release predicate; `remove_stack_ability` and `exile_stack`
release. Directed checks (Ward alone, Teach by Example copy, equal Forests,
Sundial), pinned pilot, public API and the verifier at `eb49e458ae` (2,652
Rust + 232 Python, `.cache/mtg683/receipts/verify-plan-pass-5.log`) passed.

**Academy.** Rules state, all 174 Commands, offers, events, viewer 1 and the
terminal witness (`5fd5bab8…1bb8b`) match the base except at the four
suspended choices (revisions 53, 66, 71, 90) and two inventory rows (Rallier
at 66, Healer at 71). Live viewer 0 digests also differ at all 122 checkpoints
from revision 53 to terminal: decision-memory records 23, 27, 32 and 39 gain
the resolving ability as `response` context. Removing those four references
reproduces the frozen digests at all 118 non-suspended revisions
(`authored-pass-5-live-memory.txt`). Staged receipts
`authored-authority-pass-5-staged.json` and `authored-parity-pass-5.json`
pass against the new engine; the frozen pins in
`tests/academy/test_authored_match_{authority,parity}.py` fail until
re-recorded.

**Engine Budget.** Paired C/R/R/C on the M4 Max against `8936514ea`: steps/s
48,677 → 48,767, total search 40.870 → 41.685 s, worst reply 0.993 → 1.029 s
(all within 10%), peak RSS 35.9 MiB. Steps 117,146 → 117,147; step digest
`14376018159429316568` → `1676816197134017414`; search seeds 1–3 →
`5672197869059552103`, `18223045793411486107`, `9481023092729342986`. One
cause: on the base an expired copy record stayed forever, and the payment
census treated the lands that paid and the permanents it targeted as
distinguished. The base plus "ignore expired copy records in the census"
reproduces all 512 step games and all three search digests; mana alone covers
step seed 30 and search seed 1, seeds 2–3 also need its nonland targets
(`engine-budget-pass-5/attribution*.txt`). The baseline reference has since
moved to `7b6a7834c4` on main; adoption uses this PR's own CI run.

### Pass 6 — Decision memory as a stack reader; re-record Academy

Done in `73928d5872`, started at `1c86156c02`.

The Mazemind Tome test reads the committed opponent record after accepting the
scry choice in the live game and its exact restore. The observation docs
describe the source reference in `response`.

The staged Pass 5 Academy receipts predate the Hobbit sync (1,888 definitions
versus 1,935). Regeneration against the synced catalog agreed with the three
changes established in Pass 5 when compared with the synced baseline at
`5f44ebdc48`. Include these changes in the PR body.

- Rules witnesses and current observation digests move at suspended choices
  53, 66, 71 and 90.
- The program inventory gains Water Tribe Rallier's activation at revision
  66 and Compassionate Healer's trigger at revision 71.
- Decision-memory records 23, 27, 32 and 39 add the resolving ability's
  source, affecting viewer 0's two live digests from revision 53 to terminal.
  Removing those four references reproduces both frozen live digests at all
  118 later non-suspended checkpoints.

The 174 Commands, offers, events and terminal rules witness
`da49eebd…26b9f` match the synced baseline. The comparisons are in
`.cache/mtg683/receipts/authored-pass-6-{comparison,live-memory}.txt`.

The scoped diff verifier passed 347 Rust and 269 Python tests in 132.777 s.
The Academy receipt tests passed 8 in 31.78 s, and the pinned v11 pilot passed
in 2.27 s. The directed Mazemind Tome test passed in 0.07 s and failed at
the new assertion when the reader temporarily skipped the resolving ability.
`cargo fmt --check` flagged an existing wrap in `GameSnapshot::compatible`.
The transcripts and verifier receipt are in `.cache/mtg683/receipts/`.

At publish, download the PR's `engine-budget` artifact and run
`uv run scripts/engine_budget.py record --reason "expired spell copy records no longer distinguish their payments and targets"`.
Cite the CI run's deltas in the PR body. Receipt adoption and the baseline
decision are marked for `ship-review` in `questions.md`.

## Compress verification

The shared continuation and trigger readers passed 54 directed rules,
card, snapshot, sampling and semantic conformance tests, including all 14
frozen cases. The card catalog type-check passed.

## Review targets

Pass 6 met the post-review-4 targets (decision-memory reader test in
`managym/src/agent/env/snapshot/resolving_ability_tests.rs` Mazemind Tome test; docs at
`docs/observation-and-model.md:1455`; Academy receipts re-recorded and the
three accepted changes listed in `conformance/README.md:32-40`; Engine Budget
adoption scheduled at publish). The Done-when bar holds on recorded evidence.
What remains for `ship-review`/publish:
- Run `engine-budget` in the PR's CI, then record the baseline with the reason above. The run's timings must be within 10%.
- Decide the headless choices in `questions.md`: receipt adoption (Q1 1a), baseline adoption (Q2 2a), `"finish ability"` token (1a), hash version kept at 41/42 contract, clone over borrow.
- Prior targets stay met: finish-ability token, single exit verb with the `trigger_names_spell` release, clone, comments, no `resolving_state_trigger`, nested-cast targeting and mana-free copy.

## Shared mechanisms

**Stack residency during resolution (CR 608.2m/n).** A spell or ability stays in `GameState::stack_objects` until its final step; the root frame's completion (`Spell { object }` / `Ability(id)`) removes exactly that object. Spells already did this; PR #724's `resolving_state_trigger` was the workaround for abilities not doing it, and this Task deletes it. MTG-625 (triggered-ability provenance) loses a second `TriggeredAbilityOnStack` copy to keep in step. Prior art read from source in concept review 2: Forge `MagicStack.resolveStack` peeks the top and removes it in `finishResolving`; XMage `SpellStack.resolve` peeks and `StackAbility.resolve` removes itself after resolving and on fizzle — both match this branch. Phase (`crates/engine/src/game/stack.rs`) pops into `resolving_stack_entry` with a family of side fields (`resolving_stack_object`, `resolving_trigger_firing`, …) cleared in `finish_resolving_stack_entry` — the shape `resolving_state_trigger` began, and a reason to prefer this one. Directed scenario: Pass 2 items 1–2.

## Review notes (concept review 4, built code at `2212213ae7`)

- Rules and code concepts line up; targets 1 and 4 met. `SpellLki.copiable` lifetime now matches the rules (was No in review 3); equal-land census walks only live copy data.
- Finding 1 (decision memory is an unlisted stack reader) → Pass 6 items 1–3.
- Finding 2 (Engine Budget cause is expired copy records, both mana and targets) → Pass 5 record + Pass 6 item 4.
- Finding 3 (trigger owns its copy data) → already in MTG-625's brief; see Deferred.
- Note: a targeted/modal trigger discarded in `flush_triggers` before placement never passes `remove_stack_ability`; if it named a departed spell, that copy data stays for the game, as on the base. No known card; finding 3 removes it by construction.
- Scene and v11 find the resolving ability by two walks; add one `Game` query if a third reader appears.

## Deferred findings

- **Removing the existing spell clone in `resolve_top_of_stack`** — File Task (`engine-performance` graph): a speed change with its own before/after, not part of the CR 608.2 rules change.
- **Converting the 62 `resolution_tests.rs` `EffectFrame::new` sites to back each frame with a real stack ability** — Drop: churn with no behavior behind it; the `Priority` comment rewrite covers the meaning.
- **Capture `SpellLki.copiable` only for a trigger that can copy the spell (review 2 option 1b)** — Drop (concept review 3): a copy trigger's data would still need a release; with Pass 5's release the broader capture costs one `Arc` for a ward resolution.
- **Move `Arc<CopiableSpell>` onto `TriggeredAbilityOnStack`/`PendingTrigger`** — Added to MTG-625's brief: the trigger's lifetime becomes the data's by construction, deleting Pass 5's release, the capture stack scan and `SpellLki.copiable`; needs both readers (`retarget.rs`, `effect_execution.rs`) moved and a canonical-form change, and touches the type MTG-625 reshapes.
- **`spell_lki` grows one entry per departed spell and is in every clone and hash** — Drop here; an `engine-performance` question if a footprint run points at it.

## MTG-520 EMA export

Self-play warmup is opt-in. The shared loop uses completed outer updates, and
Etude saves the flag in the learning record. The prerequisite landed as
`8348fa79f1` in [PR #762](https://github.com/loopflowstudio/manabot/pull/762). Main retired
MLX training in `8dff6fcdab` during review. Torch/MLX continuation checks
passed at `3d96b7b1d2`. All ten selected Torch resume tests passed after sync.

The design and scoring plan are in `experiments/reports/tla_ema_warmup.md`.
One local two-stream smoke with the pinned teacher took a single CPU update,
peaked at 4.94 GiB RSS and wrote distinct raw and EMA records with matching
clocks (269 learner decisions). Both loaded for bf16 MLX evaluation.
Both holdouts resolved all 384 four-leg deals
per seed against the local pair in a declaration check.

The run step launches both MEDIUM seeds within the aggregate USD 12 limit,
then scores the completed pairs on mini-r2 and verifies all scheduled
outcomes. Neither Colab quote rented a machine. The launcher 0.5.3 here
required an explicit source for the quote, scoped to the experiment.
Etude admitted both seeds at `68f6cc57a634b62614b0996185b5650548e8f5ae`.
Colab refused G4 and L4 allocation. The shared Etude scheduler retains both
run IDs in the L4 queue. Resume from those IDs in the report. When an update-800
pair arrives, run Etude evaluation on mini-r2 and check all 6,144 games across
both seeds before publication. Production scoring and the export decision are pending.

The report step confirmed both runs remain queued with 0 updates and 0 of 6,144
games scored while three other experiments occupy active Colab L4 sessions.
`experiments/reports/tla_ema_warmup.md` now records the pending state in the
standard report layout (preserving the pre-scoring finding opening and dated
change log, moving run state and hashes to the appendix), `experiments/ledger.tsv`
remains unchanged (no verdict for an unrun protocol), and `tla_ema_warmup` is
registered in `tests/eval/test_experiment_files.py`.

Publication review synced `879aee0a374f` from `main` and kept the EMA
handoff after upstream's scratch notes. The 61 experiment-file tests, the
EMA resume test, `etude check` and Ruff passed. At 02:30 UTC on December 5,
Etude still reported Colab L4 allocation refusals on both queued seeds.
Ready publication requires both update-800 pairs and all 6,144 scheduled
games scored on `mini-r2`. The existing Etude queue retains both frozen runs.
