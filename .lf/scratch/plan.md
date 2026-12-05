# Count Valakut's five other Mountains after the entering Mountain leaves (MTG-768)

- **Base revision:** `24015d7cc967b1fe5d25d52d46b671a59e805af7`
- **Wave:** `coverage` (Verification slot — witnessed divergence from #778 / MTG-758)
- **Rules authority:** CR 603.4 (intervening-if checked on trigger and resolution), CR 603.6a (enters-the-battlefield triggers), CR 400.7 (zone-changed object is a new object)

## Outcome & demo

*Valakut, the Molten Pinnacle* counts Mountains you control **other than the triggering Mountain** at both trigger time and resolution (`>= 5`), rather than counting `>= 6` total Mountains. When a sixth Mountain enters and leaves the battlefield before Valakut's trigger resolves, the five remaining Mountains still satisfy "at least five other Mountains" and Valakut deals 3 damage; conversely, if one of the *other* five Mountains leaves while the entering Mountain remains, only four other Mountains remain and the trigger does nothing on resolution. Valakut also triggers on `"Whenever a Mountain you control enters"` (`TriggerSubject::you_control`), matching its Oracle text, `fra::roiling_canopy`, XMage and Forge. That subject change has no reachable difference in today's catalog (see Deferred findings).

**Headless acceptance check:**
```sh
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml -p managym-cards --test s_z -E 'test(zen::valakut_)'
```
`zen::valakut_resolves_after_the_entering_mountain_leaves` is no longer `#[ignore]` and passes (player 1 life goes from 20 to 17), alongside the existing Valakut tests and new inverse, Energybending and simultaneous-departure witnesses, while `rules_tests -E 'test(external_scenarios)'` keeps the `ValakutTheMoltenPinnacleTest::enteringMountainLeavesBeforeResolution` row green.

## Source of truth & affected surfaces

**Key probe finding:** No new `managym-state` variant or engine change is required. `Except::Triggering` (`managym/state/src/ability.rs:2223`) already exists and is already wired end-to-end across trigger collection, intervening-if evaluation, resolution, interchangeability folding, ability descriptions, and catalog tokens—and is already used by `fra::roiling_canopy` (`managym/cards/src/fra.rs:6365-6400`), whose green Forest trigger has the exact same template.

Verified engine path for `ObjectSelector::Each { of: Scope::controlled_by(Actor::You), predicate: mountain, except: Some(Except::Triggering), max_mana_value: None, exact_mana_value: None }`:

1. **Context binding (`managym/state/src/ability.rs`, `managym/src/flow/triggers.rs`):**
   - `ObjectSelector::needs()` (`ability.rs:3823`) returns `ValueNeeds::TRIGGERING`, satisfying `check_intervening_if`'s `ValueNeeds::SOURCE | ValueNeeds::TRIGGERING` assertion (`managym/src/flow/statics.rs:2288`).
   - `ObjectSelector::reads()` (`ability.rs:3910-3911`) returns `true` for `ContextRead::TriggeringObject`, propagating through `EffectValue::reads` (`ability.rs:5270`) -> `Condition::reads` (`ability.rs:991`) -> `TriggerRule::reads` (`ability.rs:261-262`).
   - `Game::trigger_context()` (`triggers.rs:1726-1733`) binds `GameEvent::CardMoved { object_id, to: ZoneType::Battlefield, .. }` to `Some(Target::Permanent(perm_id))` when `reads_triggering` is true.
2. **Trigger-time and resolution-time counting (`managym/src/flow/resolution.rs:415-456`):**
   - At trigger time (`frame.is_none()`), `GameValueEnv::visit_selector` resolves `self.triggering` via `game.target_object(target)` (`game.permanent_object(perm_id)`) and skips that exact entering object while counting controlled Mountains.
   - At resolution time (`frame.is_some()`), `game.excluded_objects(Some(&Except::Triggering), frame)` (`resolution.rs:4718`) resolves `frame.context` via `game.target_object(target)` -> `game.permanent_object(perm_id)`.
   - **Absent / departed state:** Once the entering Mountain leaves the battlefield, `game.permanent_object(perm_id)` returns `None`, so no live battlefield permanent is excluded and all remaining controlled Mountains count. Because `PermanentId` is monotonically allocated (`zones.rs:1227`), a flickered Mountain gets a fresh `PermanentId` / `ObjectId` (CR 400.7) and is rightly not excluded by the old trigger's `context`.
3. **Interchangeability (`managym/src/flow/interchangeable.rs:744,818`):**
   - `walk_triggered_ability_on_stack` and `walk_pending_trigger` walk `trigger.context`, keeping the entering Mountain distinct from the other five Mountains in response choices (e.g., bouncing the entering Mountain vs. bouncing one of the other five).
4. **Descriptions & learning tokens (`managym/src/agent/ability_description.rs:1635`, `managym/cards/tests/cards/observability.rs:680,3069`):**
   - `Except::Triggering` already renders as `"other Mountains you control"` and is already in `catalog_tokens()` via `fra.roiling_canopy`. No vocabulary change, no `token_renames.rs` entry, and no checkpoint shim are needed.
5. **Catalog audit:**
   - Audited all `intervening_if: Some(` definitions and `"other <Subtypes>"` cards under `managym/cards/src/`. `fra.roiling_canopy` already uses `Except::Triggering` (`>= 5`) with `TriggerSubject::you_control`. Other `"another"` cards (`ori`, `vow`, `hob`) exclude `This` via `each_other_you_control` as their text requires. No other catalog card shares Valakut's bug.

**Affected files:**
- **Card definition:** `managym/cards/src/zen.rs` (`valakut_the_molten_pinnacle`) — replace `Condition::at_least(ObjectSelector::each_you_control(...).count(), 6)` with `Condition::at_least(other_mountains.count(), 5)` using `Except::Triggering`, and switch `TriggerSubject::another_you_control` to `TriggerSubject::you_control`.
- **Card tests:** `managym/cards/tests/cards/zen.rs` — un-ignore `valakut_resolves_after_the_entering_mountain_leaves` and add directed tests for the inverse departure, Valakut-as-Mountain, and simultaneous-entry partial departure cases.
- **External scenario ledger:** `managym/tests/fixtures/external_scenarios.jsonl` line 204 already maps `ValakutTheMoltenPinnacleTest::enteringMountainLeavesBeforeResolution` to `cards::zen::valakut_resolves_after_the_entering_mountain_leaves` with `"status":"tested"` — no ledger edit required; verify with `external_scenarios_ledger`.
- **Downstream content-digest artifacts:** Editing `managym/cards/src/zen.rs` changes `default_content_pack().content_digest()`, which match-state hash v42 includes (and does not shift definition IDs or policy vocabulary):
  - Native extension rebuilt and atomically installed into `managym/` (`_managym.cpython-313-darwin.so`).
  - Five Academy opening fixtures refreshed via `uv run --extra dev python scripts/refresh_academy_fixtures.py` (offer labels verified unchanged, digests updated only):
    - `managym/academy/fixtures/choice-navigation-opening-v1.json`
    - `managym/academy/fixtures/convoke-demo-opening-v1.json`
    - `managym/academy/fixtures/learn-demo-opening-v1.json`
    - `managym/academy/fixtures/precision-demo-opening-v1.json`
    - `managym/academy/fixtures/precision-mana-demo-opening-v1.json`
  - New semantic conformance evidence recorded at `conformance/semantic-kernel-w17-v6/evidence-valakut-other-mountains.json` (prior receipts stay frozen) and wired into `managym/tests/semantic_conformance_tests.rs`.
  - New authored-match authority and parity receipts recorded with the `valakut-other-mountains` suffix (`conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0-valakut-other-mountains.json` and `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0-valakut-other-mountains.json`), wired into `conformance/authored_match_receipt.py`, `conformance/authored_match_parity.py`, and documented in `conformance/README.md`.

## Boundaries & security

- **Performance / footprint:** Zero changes to `managym/state/` or `managym/src/`. Valakut is not in any `bench_steps` / `bench_search` fixture deck, and card count/ordering are unchanged, so `managym/perf/baseline.json` digests and timings stay untouched.
- **Public API & vocabulary:** No published `manabot` or `managym` API change, no protocol schema change, and no catalog token vocabulary change (`Except::Triggering` is already emitted by `fra.roiling_canopy`).
- **Security:** No auth, secrets, network, or untrusted input paths touched. `lf security-review` is not needed.

## What goes

- Delete the `#[ignore = "MTG-768: Valakut counts six Mountains, not five others"]` attribute on `valakut_resolves_after_the_entering_mountain_leaves` and the stale `// The entering Mountain and at least five others.` comment in `managym/cards/src/zen.rs`.
- **Exclusions:** Do not add a new `Condition` variant or `ObjectSelector` helper in `managym/state/`. Catalog cards write `except: Some(Except::…)` literals for every variant, and the one named helper (`each_other_you_control`) means `Except::This`; a second "other" helper for `Triggering` would put two meanings behind one word. do not touch `managym/src/`; do not edit or delete frozen historical conformance receipts.

## Passes

### Pass 1: Fix Valakut's trigger and intervening-if, un-ignore repro, add edge-case tests

1. Edit `managym/cards/src/zen.rs::valakut_the_molten_pinnacle`:
   - Define `let mountain = CardPredicate::subtype("Mountain");` and:
     ```rust
     let other_mountains = ObjectSelector::Each {
         of: Scope::controlled_by(Actor::You),
         predicate: mountain.clone(),
         except: Some(Except::Triggering),
         max_mana_value: None,
         exact_mana_value: None,
     };
     ```
   - Use `intervening_if: Some(Condition::at_least(other_mountains.count(), 5))` and `condition: TriggerCondition::EntersTheBattlefield { subject: TriggerSubject::you_control(mountain) }`.
2. Edit `managym/cards/tests/cards/zen.rs`:
   - Remove `#[ignore = "MTG-768: ..."]` on `valakut_resolves_after_the_entering_mountain_leaves`.
   - Add directed tests in `zen.rs` covering:
     - **Other Mountain leaves before resolution:** Valakut + 5 Mountains, 6th Mountain enters and triggers targeting player 1, one of the *original* 5 Mountains leaves to hand while the 6th stays -> intervening-if fails on resolution, player 1 stays at 20 life.
     - **Simultaneous entry with one departure before resolution:** 6 Mountains enter together beside Valakut (6 triggers stack targeting player 1), then one of those 6 Mountains returns to hand before resolution -> only the departed Mountain's trigger still sees 5 other Mountains (deals 3); the other 5 triggers each exclude themselves and see only 4 others (deal 0); player 1 ends at 17 life.
     - **Valakut itself is a Mountain, by a catalog card:** Valakut + 4 Mountains, cast and resolve `tla.energybending` ("Lands you control gain all basic land types until end of turn"; it shares TLA boosters with Valakut), then a Mountain enters -> Valakut is the fifth other Mountain and the trigger deals 3. Use the real card, not a forced `Modification::AddSubtypes`.
   - Do not test "Valakut enters as a Mountain and triggers for itself": Energybending fixes its set of lands on resolution (CR 611.2c), so no catalog card reaches it. Ledger row `ValakutTheMoltenPinnacleTest::withPrismaticOmen` stays `needs: ["prismatic-omen"]` and brings that test.
3. Verify in debug:
   ```sh
   cargo check --manifest-path managym/Cargo.toml -p managym-cards
   CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
     --manifest-path managym/Cargo.toml -p managym-cards --test s_z -E 'test(zen::)'
   CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
     --manifest-path managym/Cargo.toml -p managym-cards --test catalog --test observability
   CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
     --manifest-path managym/Cargo.toml -p managym --test rules_tests -E 'test(external_scenarios)'
   ```

### Pass 2: Rebuild extension, refresh Academy fixtures & conformance receipts, run verifier

1. Rebuild the native extension from `managym/` and install the `.so` atomically:
   ```sh
   (cd managym && uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels)
   ```
   Extract `_managym.cpython-313-darwin.so` to a temporary file in `managym/` and rename atomically into place.
2. Refresh the 5 Academy opening fixtures (confirming offer labels are unchanged):
   ```sh
   uv run --extra dev python scripts/refresh_academy_fixtures.py
   ```
3. Record new semantic conformance evidence (leaving prior receipts frozen), update `managym/tests/semantic_conformance_tests.rs` to load `evidence-valakut-other-mountains.json`, verify all 14 cases preserve their 2,810 commands and outcomes, and run `semantic_conformance_tests`:
   ```sh
   CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
     --manifest-path managym/Cargo.toml -p managym --test semantic_conformance_tests
   ```
4. Update `AUTHORITY_RECEIPT_PATH` in `conformance/authored_match_receipt.py` and `RECEIPT_PATH` in `conformance/authored_match_parity.py` to the `-valakut-other-mountains.json` filenames, generate the authority receipt (`uv run --extra dev python scripts/generate_authored_match_receipt.py`), bind its `AUTHORITY_SHA256` and `TERMINAL_STATE` in `conformance/authored_match_parity.py`, write and verify the parity receipt (`uv run --extra dev python -m conformance.authored_match_parity write` and `verify`), and document the receipt in `conformance/README.md`.
5. Run formatting, catalog guard, and focused diff verification:
   ```sh
   cargo fmt --manifest-path managym/Cargo.toml --all --check
   uv run --no-project python scripts/card_tests.py
   uv run --no-sync python scripts/verify_plan.py run
   ```

## Reference engines

- **XMage** `ValakutTheMoltenPinnacle.java`: one `OtherThanEnteringPredicate` filter, `OR_GREATER 5`, as the intervening "if" at both checks; trigger filter is "a Mountain" you control. Same model as this plan.
- **Forge** `valakut_the_molten_pinnacle.txt`: `Mountain.YouCtrl GE6` at trigger time with `NoResolvingCheck`, then `Mountain.YouCtrl+!TriggeredCard GE5` on resolution. Same outcomes from two encodings; managym evaluates one selector twice instead.

## Deferred findings

- **Subject change is untested by design.** `TriggerSubject::you_control` differs from `another_you_control` only when Valakut is a Mountain as it enters, which needs a static land-type granter (Prismatic Omen) the catalog lacks. The ledger row above owns the test.
- **Receipt chain grows by hand.** Each content-digest change adds a named evidence file and two authored-match receipts and repoints three constants. This diff follows the mechanism without editing it; simplifying it is a separate outcome.
- **Note:** the departure tests move cards directly, so they do not witness that response targets "entering Mountain" and "another Mountain" stay unfolded in `interchangeable.rs`.
