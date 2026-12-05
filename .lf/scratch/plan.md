# Mine XMage, Forge and Phase tests for rules scenarios (MTG-754 / 8cfbd7)

- **Base revision:** `145eab78b01072ed184797bfd0dc5500199b0e67`
- **Wave:** `coverage` (Verification slot 2; replaces deleted MTG-591)
- **External engine pins (checked accessible via `gh api` on 2026-12-04):**
  - **XMage** (`magefree/mage`): `2fa03deedc0950efa2a41563ea01c86823962524`
  - **Forge** (`Card-Forge/forge`): `068513f95dba4820cd02d9c7c96581559f364fda`
  - **Phase** (`phase-rs/phase`): `9afbeabdbb819761a01ea3b4b3267247befe4f8d`
- **Rules authority:** Wizards Comprehensive Rules effective `2026-11-06` (the
  edition `cr_examples_ledger.rs` pins) and Oracle rulings. External suites
  supply scenarios; the Comprehensive Rules decide every expected outcome
  (for example CR 510.1c free damage distribution supersedes older
  blocker-order tests).

## Done when

From `.lf/wave/coverage/GOAL.md` ("Play the intended rules", "Keep one exact
authority") and the brief:

1. `managym/tests/fixtures/external_scenarios.jsonl`, checked by
   `rules::external_scenarios_ledger::external_scenarios_ledger_is_valid`,
   records 60–85 **tested** scenarios mined from XMage, Forge and Phase, with
   every engine represented, started from the mechanics the catalog uses most.
2. Each tested row names a rules test filed in the `cr_NNN_*.rs` module of its
   rule and named for rule and behavior, like its neighbours. When managym
   already tests the scenario, the row names the existing test; several rows
   may name one test.
3. Every real divergence found is either fixed here (cheap, localized
   `managym/src/flow/` fix, no schema/API/catalog churn; listed in the PR body)
   or filed as a `coverage` Task and kept as a faithful failing test carrying
   `#[ignore = "MTG-<n>: <reason>"]`. No scenario is weakened to pass.
4. A wanted scenario blocked by an unmodeled mechanic or unauthored card is a
   `needs` row with kebab-case slugs. No row means "not chosen"; that is not a
   claim of coverage.
5. `managym/README.md` documents the ledger beside the CR example ledger: row
   schema, pinned revisions as tree links, and the commands below.

## Acceptance check

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test-threads 2
jq -r '[(.rule|split(".")[0]), .engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c
git grep -n 'ignore = "MTG-' -- managym/tests/rules
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --run-ignored only --test-threads 2
```

- `rules_tests` passes whole (`0 failed`), including both ledger guards.
- Every engine has tested rows; the PR body reports counts by rule section in
  catalog-frequency order.
- Each `MTG-` ignore names a filed `coverage` Task and fails under
  `--run-ignored only` for the stated reason.
- `uv run --no-sync python scripts/verify_plan.py run` and
  `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` pass.

## Ledger

One JSON object per line, sorted by `(rule, engine, source_file,
source_test)` with numeric rule order (`rule_number`).

```json
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/combat/FirstStrikeTest.java","source_test":"firstStrikeLostMidCombat","rule":"702.7c","status":"tested","test":"rules::cr_702_keywords::cr_702_7c_losing_first_strike_after_first_damage_step_skips_regular_damage","summary":"A creature that loses first strike after dealing first-strike damage deals no regular combat damage."}
{"engine":"forge","source_file":"forge-gui-desktop/src/test/java/forge/gamesimulationtests/priority/CastDuringResolutionPriorityTest.java","source_test":"<method name copied from the fetched file>","rule":"608.2g","status":"needs","needs":["storm"],"summary":"Storm copies placed during resolution still hand priority to the active player first."}
```

- `engine` ∈ `xmage | forge | phase`; `(engine, source_file, source_test)`
  unique. Copy `source_test` from the fetched file at the pin, never from
  memory (the guard cannot check it offline).
- `status`: `tested { test }` or `needs { needs }`, the CR ledger's enum
  minus `out-of-scope`. Known bugs live only on the test's `#[ignore]`.
- `summary` describes the rule behavior, not the external card, so a
  scenario-local stand-in never reads as coverage of that card.
- Pins live only in the README section, as links to each tree at the commit.

## Shared mechanisms

- **One ledger-guard helper** (`managym/tests/rules/ledger_guard.rs` or
  similar, not a duplicate basename): `rule_number`, `text_attribute`,
  `is_bug_reason`, `unconditional`, `registered_modules`, `referenced_test`,
  the slug check and the shared `Status` enum move out of
  `cr_examples_ledger.rs` (~120 of its 207 lines). Each guard keeps only its
  row type, ordering and count checks. The bug-ID grammar stays `MTG-<n>`;
  run `lf task sync` before committing an ignore that cites a new Task.
- **Rules tests by rule:** existing modules (`cr_510_combat_damage.rs`,
  `cr_702_keywords.rs`, `cr_603_triggers.rs`, `cr_704_sba.rs`,
  `cr_613_continuous_effects.rs`, `cr_614_replacement.rs`, `cr_601_casting.rs`
  …). Add a `cr_NNN_*.rs` module only for a section with none (for example
  707 copying, 115 targets), mounted in `rules/mod.rs`. 615–616 go in
  `cr_614_replacement.rs`.
- **Before writing a test, read the module where it would live**; point the
  row at an existing test when it already covers the scenario.
- **Stand-ins:** use the catalog card when it exists (Doubling Season, Clone);
  otherwise scenario-local mutations as `cr_614_replacement.rs` does. No
  `managym/cards/src/` additions, no state/schema/observation changes.
- **Cheap-fix bar:** localized single-owner `managym/src/flow/` fix (~≤100
  LOC), no `managym-state`, schema, API or catalog change; otherwise file a
  `coverage` Task (`lf task create --wave coverage`). If a fix moves curated
  outcomes, check `bench_steps`/`bench_search` digests via
  `scripts/engine_budget.py`.

## Catalog mechanic frequency (base `145eab78b0`, all 148 files in `managym/cards/src/`)

| Rank | Family | Usage | Rule sections |
|---|---|---|---|
| 1 | Combat & keywords | 939 keyword uses + BlockRestriction 14, CombatRule 9, Protection 5 | 506–511, 702 |
| 2 | Triggers, LKI, SBAs, priority | 776 `TriggerCondition` uses | 117, 603, 608, 704 |
| 3 | Continuous effects, layers, copy, attachments | 616 `Modification` + 443 `StaticAbility` + EntersAsCopy 9 | 613, 301/303, 707 |
| 4 | Casting, costs, targeting, modes, ward, permissions | TargetClause 210, Modal 64, AdditionalCost 52, OptionalPayment 41, cost changes 37, PlayPermission 34, Ward 25 | 115, 601–602, 700.2 |
| 5 | Replacements & simultaneous entry | 104 `ReplacementEffect` uses | 614–616 |

## Passes (in catalog-frequency order)

Each pass: fetch the listed files at the pin, choose scenarios, check the
target module for existing coverage, write tests or rows, triage divergences
(fix cheap / file Task + ignore), run `rules_tests`. Targets count tested rows.

1. **Shared guard + combat & keywords (14–18 tested).** Extract the helper,
   repoint `cr_examples_ledger.rs` at it (still green), add the ledger and its
   guard. Sources — XMage `combat/{FirstStrikeTest,DamageDistributionTest,LifelinkInCombatTest,BecomesBlockedTest,RemoveFromCombatTest,AttackBlockRestrictionsTest,PowerToughnessCalculationAfterCombatDamageTest}.java`,
   `cards/protection/ProtectionTest.java`; Forge `game/combat/PlayerMustAttackTest.java`;
   Phase `tests/integration/{block_trigger_cardinality,before_combat_step_windows,attack_target_latch}.rs`,
   `src/game/turns_declare_attackers_wedge_tests.rs`. Teaches: how faithfully
   external scenarios translate onto catalog cards, and the divergence rate.
2. **Triggers, LKI, SBAs, priority (14–18).** Forge
   `gamesimulationtests/priority/*PriorityTest.java`, `UntapStepCastTest`,
   `game/trigger/{SimultaneousEntryTriggerTest,LeavesBattlefieldByUnlessCostTest}.java`;
   XMage `lki/LastKnownInformationTest.java`, `cards/triggers/{AbilityOwnershipTest,DelayedTriggerTest,BecomesTargetTriggerTest,CardsLeaveGraveyardTriggeredAbilityTest}.java`,
   `cards/rules/{SacrificeSourceTriggeredAbilityTest,DoThisOnlyOnceEachTurnTest,ManaAbilityActivationTriggersTest}.java`;
   Phase `src/game/{sba_choice_batch_isolation_tests,trigger_index_zone_guard_tests,triggers_dedup_regression_tests,triggers_ordering_parity_tests,engine_exile_return_tests}.rs`,
   `tests/integration/{activated_self_reference_new_object,ajani_nacatl_pariah_co_departure_6427,batched_trigger_subject_count}.rs`.
3. **Layers, copy, attachments (12–16).** XMage `cards/replacement/HumilityTest.java`,
   `cards/continuous/{BecomesCreatureTest,AddCardSubtypeAllEffectTest,ChangelingTest,BoostAllTest}.java`,
   `cards/copy/{CloneTest,CopyOfDoubleFacedCardTest,CopySpellTest}.java`,
   `cards/rules/{AttachmentTest,AuraEnterAttachedTimingTest,LegendRuleTest}.java`;
   Forge `game/card/CardCopyServiceTest.java`; Phase
   `tests/integration/{aura_explicit_host_entry_legality,aura_on_player,all_creatures_chosen_type_static_9566,artifact_type_replacement,ability_block_display_clone_gate}.rs`.
4. **Casting, costs, targeting (12–16).** Forge `game/spellability/{CastFromOwnZoneTest,GrantedCastTest}.java`,
   `game/mana/ManaCostBeingPaidTest.java`; XMage `cards/rules/{AdditionalCostRuleTest,AlternativeCostRuleTest,CantBeTargetTest,CantCastTest}.java`,
   `cards/targets/{TargetsSelectionBaseTest,TargetsSelectionOnResolveTest,HexproofPlayerTest,TargetRestrictionsTest}.java`,
   `cards/cost/{kicker,adventure,modification}/`, `cards/modal/`; Phase
   `src/game/{casting_tests,retarget_completion_tests}.rs`,
   `tests/integration/{adventure_offer_castable_faces,adventure_graveyard_death_grant,atarkas_command_sequential_mode_after_decline,atomic_mana_payment,cant_be_countered_this_turn}.rs`.
5. **Replacements + docs + final checks (12–16).** Forge
   `game/replacement/SimultaneousEntryReplacementTest.java`,
   `gamesimulationtests/ReplacementHandlerTest.java`; XMage
   `cards/replacement/{DamageEffectsTest,DrawEffectsTest,DiscardEffectsTest,DoublingSeasonTest,PillarOfFlameTest,FinalityCounterTest}.java`,
   `cards/rules/{EnterWithCharacteristicsTimingTest,EnterWithCountersCleanupTest}.java`;
   Phase `tests/integration/{anger_of_the_gods_die_exile,appended_token_batch_replacement_order,abundance_optional_draw_replacement}.rs`,
   `src/game/enters_with_unless_runtime_tests.rs`. Then the README section
   (`### External-engine rules scenarios ledger` after `### Comprehensive
   Rules example ledger`), fmt, clippy, full `rules_tests`, `verify_plan.py
   run`, `public_api.py check`, and the ignored-witness reproduction.

If engine fixes push the diff past ~5k lines, publish at a pass boundary.

## Exclusions

- No new cards, definition-ID shifts, Academy fixture churn, `managym-state`
  variants, observation columns or protocol changes.
- No building or running XMage, Forge or Phase; read sources via `gh api` at
  the pins. No network at test time.
- No bulk translation; no multiplayer/Commander-only scenarios.
- `cr_examples.jsonl` keeps its schema; frozen
  `conformance/semantic-kernel-w17-v*/phase-overlap.json` and
  `PHASE_REVISION` in `managym/src/conformance.rs` stay as they are.
- Native `skip_trivial`, constructed positions only, each test < 1s debug.

## Design choices made for review

Taken headless from the concept review's recommendations (2026-12-04,
`.lf/scratch/concept-review.page.html`); each is reversible until shipped.

1. **Statuses `tested`/`needs`; bugs only on `#[ignore]`.** Passed over:
   `fail` + `task` + `why` (+ `repaired`) in rows, which makes every later bug
   fix a second edit and two vocabularies in one directory. "Which fail and
   why" = `git grep 'ignore = "MTG-'` plus `--run-ignored only`.
2. **Tests filed by rule in `cr_NNN_*.rs`, no `external_*` modules or engine
   name prefixes.** Passed over: origin-named modules, which split one rule
   across two homes and cannot express two engines testing one scenario.
3. **One shared guard helper for both ledgers.** Passed over: a mirrored copy.
4. **No `mechanic` field; sort and summarize by rule section.** Passed over:
   a closed five-slug enum and the 3-engines × 5-families quota. (Question 1.)
5. **`MTG-<n>` only; sync before committing an ignore.** Passed over:
   accepting six-hex Loopflow IDs. (Question 3.)
6. **60–85 counts tested rows only.** (Question 4.)
7. **Pins only in the README, as tree links.**
8. **Passes in catalog-frequency order**, combat first, so a cut-short run
   leaves the top family done.

## Review targets

The next concept review passes when:

- The branch has no `external_*.rs` test modules, no row fields `mechanic`,
  `fail`, `task`, `why` or `repaired`, and no `_REV` constants.
- `cr_examples_ledger.rs` and `external_scenarios_ledger.rs` share one
  helper; neither repeats `rule_number`, `is_bug_reason` or
  `registered_modules`.
- Deleting an `MTG-` ignore from a fixed witness needs no ledger edit.
- At least one row names a pre-existing test, or the PR body says none of the
  chosen scenarios were already covered.
- Combat (pass 1) has 14–18 tested rows across at least two engines and every
  `source_test` matches a method at the pinned file.

## Deferred findings

- **Drop — per-engine pass/fail table printed by the guard.** Can be added
  from the attributes the guard already parses if someone asks.
- **Drop — optional per-row `rev`.** Only needed if a later pass re-pins.
- **Drop — audited-file records with method counts.** Machinery for a
  completeness claim nobody uses.
- **File Task — `#[ignore = "audit proposal: …"]` in `cr_608_resolution.rs`**
  has no Task; it will show up beside new witnesses under
  `--run-ignored only`. Outside this work.

## Docs

- `managym/README.md` (`### External-engine rules scenarios ledger`, lines 583–671):
  written before implementation with the pinned tree links, row schema, guard
  invocation and output, coverage/ignored-witness commands, and contributor
  rules. Settled while writing:
  - `(rule, engine, source_file, source_test)` sorts numerically on `rule` and
    lexically on `engine` (`forge`, `phase`, `xmage`), `source_file`, and
    `source_test`.
  - The guard checks engine representation (each engine has at least one tested
    row) rather than a hardcoded total row count so future scenarios can be
    added without bumping a constant.
  - `tested` rows may reference an existing `cards::<set>::<fn>` test via the
    shared `referenced_test` helper when a card test already covers the
    scenario; new tests for mined scenarios still go in
    `tests/rules/cr_<section>_*.rs`.
  - Pass 5 only needs to verify the README section still matches the
    implemented guard and example rows.
