# Mine XMage, Forge and Phase tests for rules scenarios (MTG-754 / 8cfbd7)

- **Base revision:** `145eab78b01072ed184797bfd0dc5500199b0e67`
- **Wave:** `coverage` (Verification slot 2; replaces deleted MTG-591)
- **External engine pins (inspected and verified accessible via `gh api` on 2026-12-04):**
  - **XMage** (`magefree/mage`): `2fa03deedc0950efa2a41563ea01c86823962524`
  - **Forge** (`Card-Forge/forge`): `068513f95dba4820cd02d9c7c96581559f364fda`
  - **Phase** (`phase-rs/phase`): `9afbeabdbb819761a01ea3b4b3267247befe4f8d`
- **Rules authority:** Wizards Comprehensive Rules effective `2026-11-06` (same edition pinned by `managym/tests/rules/cr_examples_ledger.rs`) and Oracle/Gatherer rulings. External test suites supply scenarios; Wizards' rules always determine expected outcomes.

## User-visible outcome and "Done when"

Derived from `.lf/wave/coverage/GOAL.md` ("Play the intended rules" and "Keep one exact authority") and the Task brief:

1. Maintainers and verification runs have a machine-checked **External-Engine Rules Scenarios Ledger** (`managym/tests/fixtures/external_scenarios.jsonl`) guarded by `managym/tests/rules/external_scenarios_ledger.rs`, covering **60–85 high-signal rules scenarios** mined from XMage, Forge and Phase across the five mechanic families `managym/cards/src/` uses most.
2. Every passing mined scenario runs unconditionally in default debug `cargo nextest` under `managym/tests/rules/external_*.rs` with zero network access and zero catalog-ID churn.
3. Every genuine engine divergence uncovered during mining is either:
   - **fixed cleanly here** (localized single-owner `managym/src/flow/` bug, no schema/API/catalog churn), with its scenario passing in default CI and recorded with `repaired` in the ledger; or
   - **filed as a bug Task** in Wave `coverage` (`lf task create --wave coverage ...`), kept as a faithful failing Rust test annotated with `#[ignore = "<TASK-ID>: <reason>"]`, and recorded as `status: "fail"` with `task` and `why` in the ledger.
4. No mined scenario is weakened to make it pass; any method inside an audited external test file that depends on an unmodeled mechanic is honestly classified `status: "needs"` with kebab-case mechanic slugs rather than silently omitted.
5. `managym/README.md` documents the ledger schema, pinned revisions, and commands to run scenarios, run ignored bug witnesses, and summarize pass/fail/needs counts by mechanic and engine.

## Acceptance check and demo

Headless verification command from the repository root:

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(external_)' --test-threads 2
jq -r '[.mechanic, .engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c
jq -r 'select(.status=="fail") | "\(.task)\t\(.engine)\t\(.rule)\t\(.source_test)\t\(.why)"' \
  managym/tests/fixtures/external_scenarios.jsonl
```

Expected result:
- `rules::external_scenarios_ledger::external_scenarios_ledger_is_valid` and every non-ignored `rules::external_*` test pass in debug nextest (`0 failed`).
- The summary command prints non-zero coverage for all three engines (`forge`, `phase`, `xmage`) across all five top catalog mechanic families (`combat-keywords`, `layers-attachments-copy`, `replacements`, `triggers-lki-priority`, `casting-costs-targeting`).
- Every `status == "fail"` row lists a real filed Task ID, CR citation, source test, and exact divergence reason; running `cargo nextest run --manifest-path managym/Cargo.toml --test rules_tests --run-ignored only -E 'test(external_)'` reproduces those exact failures against current `managym`.
- `uv run --no-sync python scripts/verify_plan.py run` and `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` pass cleanly.

## Source of truth

- **Ledger:** `managym/tests/fixtures/external_scenarios.jsonl` (one JSON object per line, sorted by `(mechanic, engine, source_file, source_test)`).
- **Guard:** `managym/tests/rules/external_scenarios_ledger.rs` (mirrors `managym/tests/rules/cr_examples_ledger.rs`, using existing `syn`, `serde`, `serde_json` dev-dependencies).
- **Pinned revisions:** `XMAGE_REV`, `FORGE_REV`, `PHASE_REV` constants in `external_scenarios_ledger.rs` (and mirrored in `managym/README.md`).

### Ledger row schema

```json
{"engine":"forge","source_file":"forge-gui-desktop/src/test/java/forge/game/replacement/SimultaneousEntryReplacementTest.java","source_test":"checkLandDoesNotSeeAnIslandEnteringWithIt","mechanic":"replacements","rule":"614.12","status":"pass","test":"rules::external_replacements::forge_check_land_ignores_simultaneous_island","summary":"A checkland entering with an Island does not see the Island as already on the battlefield and enters tapped."}
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/combat/FirstStrikeTest.java","source_test":"loseFirstStrikeAfterFirstDamageStep","mechanic":"combat-keywords","rule":"702.7b","status":"pass","test":"rules::external_combat::xmage_losing_first_strike_after_first_step_skips_regular_damage","repaired":"Example note only when fixed in this Task.","summary":"A creature that loses first strike after dealing first-strike damage does not deal regular combat damage."}
{"engine":"phase","source_file":"crates/engine/src/game/sba_choice_batch_isolation_tests.rs","source_test":"mixed_sba_choice_orders_sba_triggers_together","mechanic":"triggers-lki-priority","rule":"704.3","status":"fail","test":"rules::external_triggers_priority::phase_sba_choice_batch_isolation","task":"MTG-999","why":"Legend-rule choice flushes deferred triggers before simultaneous SBA dies triggers join the ordering window.","summary":"Triggers from a simultaneous SBA check join the same ordering window after a legend-rule choice."}
{"engine":"forge","source_file":"forge-gui-desktop/src/test/java/forge/gamesimulationtests/priority/CastDuringResolutionPriorityTest.java","source_test":"stormCopiesOnOpponentsTurn","mechanic":"triggers-lki-priority","rule":"608.2g","status":"needs","needs":["storm"],"summary":"Storm copies placed on the stack during resolution still hand priority to the active player first."}
```

Guard invariants enforced by `external_scenarios_ledger_is_valid`:
1. `engine` is one of `"xmage"`, `"forge"`, `"phase"`; `source_file` and `source_test` are non-empty, unique, and rows are strictly sorted by `(mechanic, engine, source_file, source_test)`.
2. `mechanic` is one of the 5 closed domain slugs (`combat-keywords`, `layers-attachments-copy`, `replacements`, `triggers-lki-priority`, `casting-costs-targeting`).
3. `rule` passes numeric CR rule-number validation (same format as `cr_examples_ledger.rs`, supporting single rule like `"614.12"` or comma-free primary rule citation).
4. `summary` is a non-empty single-line paraphrase.
5. `status`:
   - `"pass"`: `test` resolves to an unconditional `#[test]` in `managym/tests/rules/external_*.rs` with **no** `#[ignore]` attribute. Optional non-empty `repaired` string records a cheap fix landed in this Task.
   - `"fail"`: `test` resolves to an unconditional `#[test]` carrying `#[ignore = "<task>: <reason>"]` whose prefix matches `task` (`MTG-<digits>` or 6-hex Loopflow ID if Linear sync is unavailable), plus non-empty `why`.
   - `"needs"`: nonempty `needs` array of lowercase kebab-case slugs; no `test` field.

## Affected surfaces and consumers

- **New test fixtures & rules modules:**
  - `managym/tests/fixtures/external_scenarios.jsonl`
  - `managym/tests/rules/external_scenarios_ledger.rs`
  - `managym/tests/rules/external_replacements.rs`
  - `managym/tests/rules/external_combat.rs`
  - `managym/tests/rules/external_triggers_priority.rs`
  - `managym/tests/rules/external_layers_copy.rs`
  - `managym/tests/rules/external_casting_costs.rs`
  - `managym/tests/rules/mod.rs` (mount the 6 new modules)
- **Engine rules code (only for cheap, localized fixes discovered during mining):**
  - Targeted edits in `managym/src/flow/` when a bug is small and self-contained.
  - If `managym/src/` is touched: `scripts/verify_plan.py run` automatically selects the full affected Rust and Python checks (and rebuilds the dev extension as needed). Also check `managym/perf/baseline.json` / `bench_steps` & `bench_search` digests if any fix changes curated game outcomes (note: `scripts/engine_budget.py` handles accepted digest changes).
- **Docs:** `managym/README.md` (add `### External-engine rules scenarios ledger` directly after `### Comprehensive Rules example ledger`).
- **Task tracker:** Any unfixed real divergence gets a new Task via `lf task create --wave coverage --title "..." --notes "..."` citing the exact CR rule, external source test, and ignored `managym` test path.
- **Consumers that must stay untouched:**
  - `managym/cards/src/` (no new card definitions, zero definition-ID shifts, zero Academy fixture churn).
  - `managym/state/` and v11/Scene observation schemas (`tests/public_api.json` unchanged).
  - `managym/tests/fixtures/cr_examples.jsonl` and `cr_examples_ledger.rs` (remains independent and green).

## Absent and error states

- **Ledger/test drift:** Missing module, missing `#[test]`, `#[cfg(...)]`-gated test, `pass` test with `#[ignore]`, or `fail` test missing matching `#[ignore = "<task>: <reason>"]` fails `external_scenarios_ledger_is_valid` immediately in debug CI.
- **External engine disagrees with Wizards CR 2026-11-06:** Wizards' CR wins (for example, post-Foundations CR 510.1c free combat damage distribution supersedes older XMage/Forge blocker-order tests). Assert the 2026-11-06 CR outcome and note the external rule drift in `summary`.
- **External test relies on an unmodeled mechanic:** When auditing a cohesive external test file (e.g. `CastDuringResolutionPriorityTest.java`), record any unrunnable method as `status: "needs"` with exact mechanic slugs (e.g. `["storm"]`) rather than weakening the scenario or pretending the file was fully covered.
- **Offline / test-time execution:** Zero external network calls or external repo checkouts are needed to run `rules_tests`. GitHub API fetches happen only at authoring time during the build passes.
- **Task creation unavailable / offline Linear:** If `lf task create` returns a local 6-char hex ID instead of `MTG-<n>`, the guard accepts either `MTG-<digits>` or `<6-hex>` so failure tracking never blocks offline.

## Operational boundary

- **Runtime:** Each mined scenario test must finish in `< 1s` in debug mode (well under CI's 5-minute nextest timeout in `managym/.config/nextest.toml`). Total `external_*` suite under ~10s with `--test-threads 2`.
- **Build discipline:** Always run `CARGO_BUILD_JOBS=2` and `--test-threads 2` for `cargo nextest` on shared hosts (`managym/AGENTS.md`). Adding tests under `managym/tests/rules/` recompiles only `rules_tests` (incremental ~2–4s; cold `rules_tests` verified at 15.9s in debug).
- **No forced-decision bypass:** All scenarios use native `skip_trivial` (default on), per `AGENTS.md`.
- **No artificial load:** Constructed `Scenario` positions only; never spawn fuzz loops or load generators.

## Exclusions

- No new card definitions in `managym/cards/src/` (use existing catalog cards plus scenario-local COW mutations on `s.game_mut().state[object]` when testing engine rules whose exact printing is not yet authored, matching `managym/tests/rules/cr_614_replacement.rs`).
- No new `managym-state` enum variants, observation columns, learning tokens, or protocol schema changes.
- No building or executing XMage (Java), Forge (Java), or Phase (Rust) locally — read source tests via `gh api` at the pinned commits.
- No bulk mechanical translation of all 30,000+ XMage/Forge card tests; focus strictly on high-signal rules interactions ordered by catalog mechanic frequency.
- No multiplayer/Commander-only rules (e.g., command-zone SBA tests in Forge's `StateBasedActionLastStateTest.java` are outside 2-player competitive scope and skipped/excluded).

## What goes

- Replaces `.lf/scratch/plan.md` (which carried main's merged MTG-707 Hobbit plan).
- No production files, symbols, or existing tests are deleted up front. Any cheap engine bug fixed during Passes 1–5 removes its faulty special-case branch rather than layering a guard over it.

## Design choices made for review

1. **JSONL ledger + `syn` AST guard in `rules_tests` (mirroring `cr_examples_ledger.rs`)** — instead of a Markdown-only report or a Python script. Passed over: Markdown ledger (drifts from code without CI enforcement) and a new Cargo test binary (extra link target when `rules_tests` is already wired into `scripts/verify_plan.py`).
2. **Engine-rules tests in `managym/tests/rules/external_*.rs` using catalog cards + scenario-local COW drivers, with zero `managym/cards/src/` additions** — instead of authoring missing XMage/Forge/Phase test cards into the catalog. Passed over: authoring new cards (shifts definition IDs, churns Academy fixtures, mixes card authoring into a verification slot).
3. **Three timeless ledger statuses (`pass` with optional `repaired`, `fail` with `task` + `why`, and `needs`)** — instead of a separate `"fixed"` status. Passed over: `"fixed"` status (creates two passing states that rot over time as filed Tasks later turn `"fail"` into `"pass"`).
4. **Cheap-fix bar: localized single-owner `managym/src/flow/` fix (~≤100 LOC, zero `managym-state`/schema/API changes); anything broader is filed as a Wave `coverage` Task with `#[ignore = "<TASK-ID>: <reason>"]`.** Passed over: fixing everything inline (risks sprawling multi-subsystem refactors in a verification Task) or filing everything without fixing trivial bugs (contradicts "fix the cheap ones here").
5. **Pin all three repos to their 2026-12-04 HEAD SHAs (`2fa03deedc`, `068513f95d`, `9afbeabdbb`) and audit 60–85 targeted scenarios across the top 5 catalog mechanic families.** Passed over: writing an automated scraper/transpiler (Java/Rust engine DSLs differ fundamentally from managym's sequential decision model and would generate brittle or rules-unfaithful tests).

## Catalog mechanic frequency basis

Measured directly across all 148 files in `managym/cards/src/` on base `145eab78b0`:

| Rank | Mechanic domain | Empirical usage in `managym/cards/src/` | Target scenarios |
|---|---|---|---|
| 1 | **Combat, keywords & damage assignment** (`combat-keywords`) | 939 keyword uses (Flying 275, Trample 105, Vigilance 78, Haste 72, Lifelink 56, Flash 52, Menace 48, Deathtouch 46, FirstStrike 45, Reach 44, Indestructible 35, Hexproof 31, DoubleStrike 27, Defender 19) + BlockRestriction 14, CombatRule 9, Protection 5 | 14–18 |
| 2 | **Triggers, LKI, SBAs & priority windows** (`triggers-lki-priority`) | 776 `TriggerCondition` uses (ETB 187, Attacks 126, BeginningOf 111, Dies 82, Casts 77, DealsCombatDamage 29, OnceEachTurn 17, Draws 13, Sacrificed 11, Intervening-If `ActiveIf` 10, Transforms 6) | 14–18 |
| 3 | **Continuous effects, layers, copying & attachments** (`layers-attachments-copy`) | 616 `Modification` uses (pump/ModifyPt 256, AddKeywords 157, SetBasePt 38, BecomeCreature 19, AddSubtypes 19, LoseAllAbilities 7, Grant* 28) + 443 `StaticAbility` uses + EntersAsCopy 9 + Auras/Equipment | 12–16 |
| 4 | **Casting, costs, targeting, modal, ward & play permissions** (`casting-costs-targeting`) | TargetClause 210, Modal `choose_one` 64, OptionalPayment 41, SpellsCostLess/CostsLess 37, PlayPermission/Flashback 34, Restriction 26, Ward 25, AdditionalCost 52 (Kicker 15, Convoke 4, Waterbend 3, Replicate 2, Improvise 2, Delve/Cleave/Bargain), CantBeCountered 10 | 12–16 |
| 5 | **Replacement effects & simultaneous entry/zone moves** (`replacements`) | 104 `ReplacementEffect` uses (EntersTapped/Unless 30, EntersWithCounters 21, AsEntersChoose 13, EntersAsCopy 9, ModifyDamage 9, GraveyardInstead/ExileIfWouldDie 8, MultiplyTokens/ReplaceTokenCreation 4, ModifyCounters 3, DrawInstead 2, ModifyLifeGain 2) | 12–16 |

## Passes

### Pass 1 (De-risking pass): Ledger guard + Replacements & Simultaneous Entry (`external_replacements.rs`)

**Why first:** Proves the complete end-to-end verification architecture (JSONL schema, `syn` AST guard enforcing `pass`/`fail`/`needs`, `#[ignore = "<TASK-ID>: <reason>"]` bug-tracking workflow, cheap-fix triage) against one of the highest-yield divergence surfaces in all three engines.

**What it builds and verifies:**
- `managym/tests/fixtures/external_scenarios.jsonl` + `managym/tests/rules/external_scenarios_ledger.rs` (mounted in `managym/tests/rules/mod.rs`).
- `managym/tests/rules/external_replacements.rs` mining **12–16 scenarios** from:
  - **Forge:** `forge-gui-desktop/src/test/java/forge/game/replacement/SimultaneousEntryReplacementTest.java` (all 4 tests: checkland + Island simultaneous entry CR 614.12; counters with simultaneous ability-loss/counter-prevention; Clone with simultaneous animated land), `forge-gui-desktop/src/test/java/forge/gamesimulationtests/ReplacementHandlerTest.java` (affected-player ordering, chaining/re-evaluation, self-replacement first CR 616.1a).
  - **XMage:** `cards/replacement/{DamageEffectsTest,DrawEffectsTest,DiscardEffectsTest,DoublingSeasonTest,PillarOfFlameTest,FinalityCounterTest}.java`, `cards/rules/{EnterWithCharacteristicsTimingTest,EnterWithCountersCleanupTest}.java`.
  - **Phase:** `crates/engine/tests/integration/{anger_of_the_gods_die_exile,appended_token_batch_replacement_order,abundance_optional_draw_replacement}.rs`, `crates/engine/src/game/enters_with_unless_runtime_tests.rs`.
- Triage every failure: fix cheap localized `managym/src/flow/` bugs inline; file non-trivial divergences as Wave `coverage` Tasks and mark their faithful tests `#[ignore = "<TASK-ID>: ..."]`.
- **Proof:** `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test rules_tests -E 'test(external_)' --test-threads 2` passes with all 3 engines represented and the ledger guard strictly validating every row.

### Pass 2: Combat, Keywords & Damage Assignment (`external_combat.rs`)

Mines **14–18 scenarios** from the highest-frequency catalog domain:
- **XMage:** `combat/FirstStrikeTest.java` (mid-combat gain/loss of first strike & double strike CR 702.7b–c/702.4b–c), `combat/DamageDistributionTest.java` (deathtouch + trample + indestructible, multi-blocker trample, damage doubling/prevention with trample CR 702.19b/702.2c), `combat/LifelinkInCombatTest.java` (simultaneous lifelink saving a player at ≤0 life CR 510.3/702.15), `combat/BecomesBlockedTest.java`, `combat/RemoveFromCombatTest.java`, `combat/AttackBlockRestrictionsTest.java` (menace + flying/reach + cant-block), `combat/PowerToughnessCalculationAfterCombatDamageTest.java` (lethal damage vs post-combat P/T change), `cards/protection/ProtectionTest.java` (DEBT: damage prevention, blocking, aura falloff, non-targeted sweepers still destroy).
- **Forge:** `game/combat/PlayerMustAttackTest.java`.
- **Phase:** `crates/engine/tests/integration/{block_trigger_cardinality,before_combat_step_windows,attack_target_latch}.rs` and `crates/engine/src/game/turns_declare_attackers_wedge_tests.rs` (plus trample/deathtouch/lifelink/indestructible integration tests).
- Triage divergences (fix cheap ones, file Tasks for larger ones), update ledger, run `rules_tests` + affected checks.

### Pass 3: Triggers, LKI, SBAs & Priority / Resolution Windows (`external_triggers_priority.rs`)

Mines **14–18 scenarios** from the second-highest catalog domain:
- **Forge:** `gamesimulationtests/priority/{CastDuringResolutionPriorityTest,CancelledCastDuringResolutionTest,CopyOrderOnStackTest,EndTurnCleanupPriorityTest,ManaAbilityCastPriorityTest,StateBasedActionCastPriorityTest,TurnBasedActionCastPriorityTest,UntapStepCastTest}.java` (CR 117.3b, 514.3a, 608.2g, 704.3, 605.3), `game/trigger/{SimultaneousEntryTriggerTest,LeavesBattlefieldByUnlessCostTest}.java`.
- **XMage:** `lki/LastKnownInformationTest.java` (CR 608.2h LKI when source/subject leaves before trigger resolves; CR 400.7 blinked object identity), `cards/triggers/{AbilityOwnershipTest,DelayedTriggerTest,BecomesTargetTriggerTest,CardsLeaveGraveyardTriggeredAbilityTest}.java`, `cards/rules/{SacrificeSourceTriggeredAbilityTest,DoThisOnlyOnceEachTurnTest,ManaAbilityActivationTriggersTest}.java`.
- **Phase:** `crates/engine/src/game/{sba_choice_batch_isolation_tests,trigger_index_zone_guard_tests,triggers_dedup_regression_tests,triggers_ordering_parity_tests,engine_exile_return_tests}.rs`, `crates/engine/tests/integration/{activated_self_reference_new_object,ajani_nacatl_pariah_co_departure_6427,batched_trigger_subject_count}.rs`.
- Triage divergences, update ledger, run `rules_tests` + affected checks.

### Pass 4: Continuous Effects, Layers, Copying & Attachments (`external_layers_copy.rs`)

Mines **12–16 scenarios** from the third-highest catalog domain:
- **XMage:** `cards/replacement/HumilityTest.java` (Layer 6 ability loss + Layer 7b base P/T + timestamps + Layer 7c counters/pumps), `cards/continuous/{BecomesCreatureTest,AddCardSubtypeAllEffectTest,ChangelingTest,BoostAllTest}.java`, `cards/copy/{CloneTest,CopyOfDoubleFacedCardTest,CopySpellTest}.java` (CR 707.2 copiable values, copy of copy, copy of transformed DFC), `cards/rules/{AttachmentTest,AuraEnterAttachedTimingTest,LegendRuleTest}.java`.
- **Forge:** `game/card/CardCopyServiceTest.java`.
- **Phase:** `crates/engine/tests/integration/{aura_explicit_host_entry_legality,aura_on_player,all_creatures_chosen_type_static_9566,artifact_type_replacement,ability_block_display_clone_gate}.rs`.
- Triage divergences, update ledger, run `rules_tests` + affected checks.

### Pass 5: Casting, Costs, Targeting, Modal, Ward & Play Permissions (`external_casting_costs.rs`) + Final Docs & Verification

Mines **12–16 scenarios** covering the remaining top catalog mechanics, then completes documentation and full verification:
- **Forge:** `game/spellability/{CastFromOwnZoneTest,GrantedCastTest}.java`, `game/mana/ManaCostBeingPaidTest.java`.
- **XMage:** `cards/rules/{AdditionalCostRuleTest,AlternativeCostRuleTest,CantBeTargetTest,CantCastTest}.java`, `cards/targets/{TargetsSelectionBaseTest,TargetsSelectionOnResolveTest,HexproofPlayerTest,TargetRestrictionsTest}.java`, `cards/cost/{kicker,adventure,modification}/`, `cards/modal/`.
- **Phase:** `crates/engine/src/game/casting_tests.rs`, `crates/engine/tests/integration/{adventure_offer_castable_faces,adventure_graveyard_death_grant,atarkas_command_sequential_mode_after_decline,atomic_mana_payment,cant_be_countered_this_turn}.rs`, `crates/engine/src/game/retarget_completion_tests.rs`.
- Document the ledger in `managym/README.md` right after `### Comprehensive Rules example ledger`.
- Run full final checks:
  - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
  - `cargo clippy --manifest-path managym/Cargo.toml --all-targets -- -D warnings`
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test rules_tests --test-threads 2`
  - `uv run --no-sync python scripts/verify_plan.py run`
  - `uv run --no-sync python scripts/public_api.py check`
  - Verify every `status == "fail"` row's filed Task exists in Wave `coverage` and reproduces when run with `--run-ignored only`.
