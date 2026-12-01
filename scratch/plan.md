# MTG-589 plan: Comprehensive Rules examples as tests (continuous effects, replacement, keywords, and remaining sections)

**Status (2026-12-01).** Kickoff complete; ready for Pass 1. Stacked on MTG-588 (`pr_d1befb560f484c4694197b233a173959`, which lands first).

## User-visible outcome

Engine developers, rules authors, and players get:

1. **Zero `unreviewed` rows across the entire 278-example Comprehensive Rules ledger** (`managym/tests/fixtures/cr_examples.jsonl`, Wizards edition effective 2026-11-06): all 144 rows left `unreviewed` by MTG-588 — Parts 2 & 3 (`201`, `202`, `205`, `208`, `302`, `305`), `609–616`, `700`, `701`, `702`, and `707–728` — are resolved into `tested`, `bug`, or `needs`, and `managym/tests/rules/cr_examples_ledger.rs` enforces zero `unreviewed` entries across all 278 rows. No rules text is vendored into the repository.
2. **Executable rules tests for 93 newly reviewed scenarios** across `managym/tests/rules/cr_<section>_*.rs` and `managym/cards/tests/cards/<set>.rs`, exercising Wizards' exact written examples without weakening any scenario. Any first-run failure is fixed here when small and general, or left `#[ignore = "MTG-<n>: …"]` with a filed bug Task (`status: "bug"`).
3. **Up to 60 newly playable real card definitions** (59 real cards + 1 meld result `Chittering Host`, plus 2 tokens `token.wolf` and `token.soldier_haste`) in their first-printing set modules (adding 5 new set modules: `all.rs`, `bok.rs`, `dmc.rs`, `j25.rs`, `uds.rs`) so examples name and run against their actual Oracle-faithful cards in `managym`, Python, and Academy.
4. **One complete report** (`scratch/report.md` and final summary) giving status counts across all 278 rows and across MTG-589's 144 rows, every first-run failure with its fix or filed bug Task, and every missing keyword mechanic or subsystem in `needs` with the exact ledger rows each unlocks, grouped into ~3 mechanics per proposed follow-on Task (proposed only — neither implemented nor filed here).

## Direction and decisions

Settled direction from the updated MTG-589 Task brief and Jack Heart's steer comment:

- Jack Heart (2026-12-01, steer `553b4a1e-8d28-4b5a-9e0f-a087bbaf224e`):
  > Brief updated: also covers part 2, part 3 and rule 700; define missing cards the examples name, as MTG-588 did
- Task brief (`task_5a204b78e4dd41648818e9c4a27c0805`, 2026-12-01):
  > Work through the remaining ledger rows that the engine can express: 609-616 (effects, continuous effects and layers, replacement and prevention, interaction of effects), 701 keyword actions, 702 keyword abilities, and 707-730 (copies, face-down, double-faced, and the other additional rules the engine implements). Also take the rows MTG-588 left unreviewed outside those sections: part 2 (parts of a card), part 3 (card types) and rule 700, so that no ledger row stays unreviewed when this Task lands. When an example names a card the engine lacks, define that card as a real card in the set file of its first printing (as MTG-588 did) and test the example with it. A card that needs a whole keyword mechanic the engine lacks stays a needs row naming that mechanic; the report lists those mechanics with the rows each unlocks, grouped about three per follow-on Task, without filing them.

### Choices made for review (headless kickoff; reversible assumptions also in `scratch/questions.md`)

1. **Extend `REVIEWED` in `cr_examples_ledger.rs` to cover all remaining CR sections (0 `unreviewed` allowed across all 278 rows).** When Pass 4 completes, `cr_examples_ledger_is_valid` rejects any `Status::Unreviewed` row anywhere in the 278-entry ledger. *Passed over*: leaving `REVIEWED` as a partial section allowlist after every section is reviewed.
2. **Full-card fidelity gate carried forward from MTG-588.** Every newly defined card must implement its complete Scryfall Oracle text (`conformance_tests`, `cards::scryfall`, `cards::observability`). Cards that have *any* ability requiring a whole unimplemented keyword mechanic or major subsystem — e.g. `Guile` (counter-spell replacement), `Wheel of Sun and Moon` (enchant player), `Yixlid Jailer` (graveyard continuous effects), `Ashiok, Wicked Manipulator` (life-payment replacement), `Sutured Ghoul` (as-enters graveyard exile + exiled-cards P/T CDA), `Duplicant` (imprint characteristic CDA), `Cytoshape` (temporary layer-1 copy effects), `Vesuvan Doppelganger` (color-retaining copy exception) — stay `needs` rows rather than authoring partial cards. *Passed over*: stubbing unmodeled abilities or substituting proxy cards for named-card examples.
3. **Indefinite `Effect::BecomeCopy` in Pass 3; temporary layer-1 copy effects stay `needs`.** `Object::become_copy_of` (`managym/state/src/game_object.rs:760`) already implements indefinite copy replacement and preserves `CopyEffect` chains. Exposing `Effect::BecomeCopy` + `CopyException::GrantActivated` cleanly unlocks 5 CR examples (`201.5b #3` The Ever-Changing 'Dane, `202.3b #3` transformed Delver copying Ravager, `707.4 #1` Unstable Shapeshifter + Giant Growth, `707.9a #1` Unstable Shapeshifter + Quirion Elves + Clone, `707.11 #1` Unstable Shapeshifter + Olivia Voldaren). Temporary duration copy effects (`701.27d #2` Cytoshape) require Layer 1 continuous effect records and stay `needs: ["temporary-copy-effects"]`. *Passed over*: leaving all 5 indefinite become-copy examples in `needs`, or rewriting Layer 1 copy records here.
4. **Innistrad Werewolf transform condition in Pass 3.** Adding last-turn spell count on `TurnState` (`spells_cast_last_turn`, `max_player_spells_last_turn`) + `TriggerCondition::Transforms` unlocks 5 DFC examples (`202.3b #1`, `202.3b #2` Huntmaster of the Fells, `701.27c #1` Village Ironsmith, `701.27d #1` Instigator Gang, `707.8a #1` Afflicted Deserter). *Passed over*: leaving all Werewolf DFC examples in `needs` despite full `TransformingFaces` support already existing in the engine.
5. **Generic `701.12a #1` (exchange control) stays `needs: ["exchange-control"]`.** `cards::observability` requires every `Effect` variant to be printed by a registered card; CR 701.12a #1 names no card and no registered card uses `ExchangeControl`. *Passed over*: adding an unrequested card purely to satisfy observability.
6. **Reuse MTG-588 `needs` slugs verbatim wherever mechanics overlap** (`bestow`, `damage-prevention-shields`, `draw-replacement`, `flip-cards`, `morph`, `non-mana-cumulative-upkeep`, `phyrexian-mana`, `regeneration`, `temporary-ability-copying`), and leave MTG-588's 83 already-reviewed rows untouched.
7. **Risk held on Pass 3 primitives (same discipline as MTG-588).** If any Pass 3 primitive expands into an unforeseen subsystem or exceeds inline `Game` size limits cleanly without reasonable refactor, its example stays a `needs` row with a clear slug and its card waits; the ledger never blocks on it.

## Done when

Derived from `.lf/wave/coverage/GOAL.md` (faithful rules, one exact authority, observable choices, viewer privacy, real consumers) and the MTG-589 brief:

- Every one of the 278 rows in `managym/tests/fixtures/cr_examples.jsonl` is classified as `tested`, `bug`, `needs`, or `out-of-scope` (**zero `unreviewed` rows** remain), and `cr_examples_ledger_is_valid` enforces zero `unreviewed` rows across the entire ledger.
- All targeted MTG-589 scenarios (up to 93 rows across Passes 1–3) have faithful tests in `managym/tests/rules/cr_<section>_*.rs` or `managym/cards/tests/cards/<set>.rs`; each passes in debug nextest, or has a small general fix landed here, or is `#[ignore = "MTG-<n>: …"]` with a filed bug Task (`status: "bug"`).
- Every newly authored card passes Scryfall shell conformance (`conformance_tests`), offline Scryfall/printing checks (`cards::scryfall`), and observability / viewer-safety guards (`cards::observability`).
- Rebuilt Python extension, refreshed printings (`reprints.tsv`, `boosters.tsv`), `scryfall_cards.json`, Academy opening fixtures, and active semantic conformance receipts agree with zero regressions in `tests/model/test_pinned_pilot.py`, `tests/academy/test_play_demo.py`, and `scripts/public_api.py check`.
- `scratch/report.md` records status counts (all 278 rows and MTG-589's 144 rows), every first-run failure with fix or filed bug Task, and every missing mechanic in `needs` with the ledger rows it unlocks, grouped into ~3 mechanics per proposed follow-on Task (not filed).

## Acceptance check

```bash
# 1. Ledger guard + all rules tests + card shell conformance + card tests (debug, 2 jobs, 2 threads)
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test conformance_tests --test semantic_conformance_tests \
  -p managym-cards --test cards --test-threads 2

# 2. Focused ledger guard demo (proves 0 unreviewed across all 278 CR examples)
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_examples)' --test-threads 2

# 3. Formatting and lint across all three workspace crates
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
CARGO_BUILD_JOBS=2 cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings

# 4. Python extension + cross-consumer checks (after rebuilding cp313 extension in Pass 4)
uv run --no-sync python scripts/public_api.py check
uv run --no-sync --extra dev pytest tests/model/test_pinned_pilot.py tests/academy/test_play_demo.py -q
```

Expected result: every command exits 0; `cr_examples_ledger_is_valid` passes with all 278 rows resolved (`0 unreviewed`, `0` missing/mis-marked test references); `conformance_tests`, `scryfall`, `observability`, `semantic_conformance_tests`, `test_pinned_pilot.py`, `test_play_demo.py`, and `public_api.py check` pass.

## Source of truth

- **CR example index**: `managym/tests/fixtures/cr_examples.jsonl` (278 entries matching Wizards Comprehensive Rules effective 2026-11-06; `/tmp/MagicCompRules_20261106.txt` used offline during authoring and never committed).
- **Verified debut printings**: `/tmp/mtg589-debut-printings.json` (extracted from `/tmp/default-cards.jsonl.gz` excluding promo/showcase/etched variants; all 60 planned definitions verified).
- **Card & token definitions**: `managym/cards/src/<first_printing_set>.rs` and `managym/cards/src/tokens.rs`, exposed only through `managym_cards::catalog()` and `token_catalog()`.
- **Rules & card tests**: `managym/tests/rules/cr_<section>_*.rs` (generic and multi-card rules scenarios) and `managym/cards/tests/cards/<set>.rs` (single-card examples and directed card witnesses).

## De-risking findings (verified against the codebase)

1. **Exact 144-row bijection verified** against `managym/tests/fixtures/cr_examples.jsonl` and `/tmp/MagicCompRules_20261106.txt`:
   - Sections remaining: `201` (6), `202` (8), `205` (6), `208` (2), `302` (1), `305` (1), `609` (3), `610` (1), `611` (6), `613` (12), `614` (7), `615` (3), `616` (4), `700` (5), `701` (15), `702` (26), `707` (23), `709` (2), `710` (1), `713` (6), `723` (1), `724` (4), `728` (1) = **144 rows**.
   - Breakdown: **39** existing-card / generic (Pass 1) + **21** existing-types new cards (Pass 2) + **33** small shared primitives + new cards (Pass 3) + **51** `needs` = **144 rows**.
2. **Real engine bugs already identified during kickoff code inspection** (both small, general fixes):
   - **CR 707.10 #3 (`managym/src/flow/retarget.rs:341-351`)**: `copy_stack_object` clones `SpellOnStack` including `spell.spent: PaymentReceipt` without clearing the spent mana units. A spell copy therefore inherits mana spent on the original spell, while `PaymentReceipt::contributions` (`How::Sacrificed` for Fling, CR 707.10 #2) *must* be preserved. Fix: add `PaymentReceipt::without_mana(&self)` (keeping `contributions` for Fling, clearing `mana` and `life` so `mana_spent` is empty on spell copies).
   - **CR 707.9d #1 (`managym/state/src/effect.rs:332-335`)**: `CopyException::SetBasePt::apply` sets `definition.power` / `definition.toughness` without removing characteristic-defining abilities that define power/toughness from `definition.statics` (so Quicksilver Gargantuan copying Tarmogoyf would keep Tarmogoyf's CDA). Fix: retain only statics that are not P/T-setting CDAs when `SetBasePt` sets power/toughness.
3. **Engine capabilities verified already present** (avoiding false `needs` classifications):
   - `Effect::ControlPlayer` (`managym/src/flow/resolution.rs:1809`, `turn.rs:331`, `identity.rs:290`) — unlocks all 4 CR 724 examples (`724.4 #1`, `724.5 #1`, `724.5 #2`, `724.5a #1`) immediately in Pass 1.
   - `Effect::ExileMeldPair` + `Effect::MeldExiled` + `ZoneState::join_melded_card` / `separate_melded_card` (`fin.rs`, `zones.rs:1299`) — unlocks 5 meld examples (`701.42c #1`, `713.8 #1`, `713.8c #1–#3`) in Pass 2 using `Midnight Scavengers` + `Graf Rats` -> `Chittering Host` (`emn.rs`).
   - `Modification::PhasedOut` (`effects.rs:74`, `c17.rs`) — unlocks `702.26b #1`, `702.26b #2` in Pass 1.
   - `Modification::SwitchPt` (`layers.rs:2839`) — unlocks `613.4d #1–#3` in Pass 1.
   - `Effect::CumulativeUpkeep { each: ManaCost }` (`resolution.rs:2061`) with `{W/U}` hybrid (`mana.rs:819`) — unlocks `702.24a #1` in Pass 1.
   - `Effect::exile_until_source_leaves` (`ability.rs:3378`) — unlocks `610.3d #1` (`Banisher Priest`) in Pass 2.
   - `Effect::GrantPlay { flashback: true }` (`resolution.rs:1932`) + existing `Black Sun's Zenith` (`mbs.rs:94`) — unlocks `701.24c #2` (`Recoup`) in Pass 2.
   - `Condition::ControlsAtLeast { distinct_names: true }` (`ability.rs:451`) + `ManifestDread` — unlocks `201.2b #1` (`Liliana's Contract`) in Pass 2 (verify nameless face-down creatures are excluded from distinct-name count!).
   - `Effect::Move { with_counter: Some(...) }` (`ability.rs:1611`) — unlocks `713.8c #1` (`Otherworldly Journey`) in Pass 2.
   - `TriggerCondition::Expend(4)` (`ability.rs:165`), `AdditionalCost::Convoke` (`card.rs:733`), `AdditionalCost::RequiredWaterbend` (`tla.rs`), `ReplacementEffect::ModifyDamage { transform: Prevent(1) | Double }` (`card.rs:633`), `ReplacementEffect::GraveyardInstead`, `ReplacementEffect::MultiplyTokens`, `StaticAbility::EntersTapped`, `ObjectSelector::Paid(How::Sacrificed)`, `InsetSpell::Prepared` (`sos.rs` `Encouraging Aviator`), modal DFC `modal_back` (`msh.rs`), `TransformingFaces` (`fin.rs`), `ActivatedAbilityDefinition.station` (`eoe.rs`), `ActivatedAbilityDefinition.exhaust` (`permanent.rs:284`).
4. **Confirmed engine boundaries (genuine `needs` — 51 rows)**:
   - `Permanent.attached_to: Option<ObjectId>` (`permanent.rs:279`) attaches Auras only to permanents, not players -> `713.8d #1` (`Wheel of Sun and Moon`) is `needs: ["enchant-player"]`.
   - `ManaCost::parse` (`mana.rs:820`) supports only two-color hybrid, not `{2/B}` or `{W/P}` -> `202.3f #2` (`monocolored-hybrid-mana`), `202.3g #1` (`phyrexian-mana`).
   - Layers evaluate battlefield permanents only -> `614.12 #2` (`Yixlid Jailer`) is `needs: ["graveyard-continuous-effects"]`.
   - `ProposedEvent` has no `Draw`, `Search`, `Counter`, or `PayLife` replacement hooks, and no consumable next-N-damage prevention shields -> `611.2c #2`, `615.4 #1`, `615.11 #1` (`damage-prevention-shields`), `614.13b #1` (`life-payment-replacement`), `616.2 #1` (`draw-replacement`, `life-gain-replacement`), `701.23f #1` (`search-replacement`), `701.24c #1` (`counter-replacement`).
   - `CombatState` (`combat.rs:55`) has no multi-blocking creature (`can block an additional creature`) or trample-over-planeswalkers -> `702.19b #1` (`multi-blocking`), `702.19c #1` (`trample-over-planeswalkers`).
   - Unimplemented keywords/card types/subsystems (0 hits in `managym-state`): `devotion` (`700.5a #1`), `splice` (`201.5b #2`, `702.47a #1`, `702.47c #1`), `split-cards` (`702.1b #2`, `709.4b #1–#2`), `flip-cards` (`707.3 #2`, `710.2 #1`), `morph` (`707.2 #2`, `707.3 #3–#4`), `bestow` (`702.103d #1–#2`), `regeneration` (`201.5b #1`, `614.4 #1`, `702.1a #1`), `infect` (`201.5b #1`), `scavenge` (`702.1a #1`), `echo` (`702.1b #1`), `fear` (`702.1c #1`), `landwalk` (`702.1c #1`, `702.14d #1`, `702.22h #1`), `snow` (`702.14d #1`, `707.9f #1`), `banding` (`702.22h #1`), `non-mana-cumulative-upkeep` (`702.24a #2`, `702.24b #1`), `modular` + `sunburst` (`702.44c #1`), `aura-swap` (`702.65b #1–#2`), `toxic` (`702.164b #1`), `fading` (`707.5 #1`), `daybound-nightbound` + `battles` (`701.27j #1`), `companion` (`709.4b #2`), `restart-game` + `outside-game-wish` (`728.2 #1`), plus targeted subsystems `creator-linked-token-cda` (`201.5a #1`), `opponent-graveyard-as-own` (`609.4a #1`), `as-enters-graveyard-exile` (`614.13a #1`), `exchange-control` (`701.12a #1`), `temporary-copy-effects` (`701.27d #2`), `color-retaining-copy-exception` (`707.3 #1`), `conditional-copy-exceptions` (`707.9f #1`), `imprint-characteristic-cda` (`713.8b #1`), `keyword-sharing-upkeep` (`702.1c #1`).
5. **`Rune of Flight` (`613.7a #1`) requires `Condition::AttachedMatches(CardPredicate)`**: `Condition::SourceMatches` checks the Aura itself, not the enchanted permanent (`statics.rs:1973`). Placed in Pass 3 with `Condition::AttachedMatches` + `Colossus Hammer` (`m20.rs`).
6. **`Decision::SearchNamed` (`decision.rs:2010`) currently offers `Decline` unconditionally**, even when matching cards are in public zones (graveyard). `Splinter` (`701.23b #1`) will verify/fix mandatory public-zone finds while keeping hidden-zone finds optional.
7. **Observability guard constraint** (`managym/cards/tests/cards/observability.rs:3109`): every new `Effect`, `StaticAbility`, `AdditionalCost`, `TriggerCondition`, `Condition`, `ReplacementEffect`, or `CopyException` variant added in Pass 3 must be printed by a registered card and have a named directed behavior test in `managym/cards/tests/cards/<set>.rs`. Every Pass 3 primitive is tied to its real CR card(s).
8. **Downstream fixtures shifted by new cards**: adding up to 60 card definitions shifts name-ordered `CardDefId`s in `default_content_pack()`. Pass 4 refreshes `scryfall_cards.json`, `reprints.tsv`, `boosters.tsv`, Academy opening fixtures, active semantic conformance receipts, and rebuilds the CPython 3.13 extension, then verifies `test_pinned_pilot.py`, `test_play_demo.py`, and `scripts/public_api.py check`.

## Affected surfaces and consumers

- `managym/tests/fixtures/cr_examples.jsonl` (all 144 remaining `unreviewed` rows resolved)
- `managym/tests/rules/cr_examples_ledger.rs` (extended reviewed sections / zero `unreviewed` invariant)
- `managym/tests/rules/` (new and updated `cr_<section>_*.rs` modules registered in `mod.rs`: `cr_202_mana_cost.rs`, `cr_205_types.rs`, `cr_305_lands.rs`, `cr_609_effects.rs`, `cr_611_continuous_effects.rs`, `cr_613_continuous_effects.rs`, `cr_614_replacement.rs`, `cr_700_general.rs`, `cr_701_keyword_actions.rs`, `cr_702_keywords.rs`, `cr_707_copy.rs`, `cr_713_meld.rs`, `cr_724_control_player.rs`)
- `managym/state/src/` (`ability.rs`, `card.rs`, `effect.rs`, `payment.rs`, `permanent.rs`) and `managym/src/flow/` (`retarget.rs`, `resolution.rs`, `decision.rs`, `proposed_event.rs`, `triggers.rs`, `statics.rs`, `turn.rs`, `play.rs`, `combat_actions.rs`, `zones.rs`, `knowledge.rs`) + `managym/src/agent/` (`ability_description.rs`, `observation.rs`, `observation_encoder.rs`, `record_vocabulary.rs`) for Pass 3 primitives and small bug fixes
- `managym/cards/src/` (5 new set modules `all.rs`, `bok.rs`, `dmc.rs`, `j25.rs`, `uds.rs`; ~36 existing set modules; `tokens.rs`; `lib.rs`; `reprints.tsv`; `boosters.tsv`)
- `managym/cards/tests/` (`cards.rs`, `cards/<set>.rs`, `cards/observability.rs`)
- `managym/tests/fixtures/scryfall_cards.json`, `managym/academy/fixtures/*-opening-v1.json`, `conformance/semantic-kernel-w17-v6/`, `conformance/authored_match_parity.py`
- Python extension (`managym/_managym.*.so`), verified via `test_pinned_pilot.py`, `test_play_demo.py`, and `scripts/public_api.py check`

## Absent and error states

- **Ledger guard (`cr_examples_ledger.rs`)**: fails with exact `(rule, n)` if any row is `unreviewed`, has duplicate/out-of-order `(rule, n)`, total count != 278, vendored CR text, missing/ignored `tested` reference, missing or improperly attributed `#[ignore = "MTG-<n>: …"]` on a `bug` reference, or empty/malformed `needs` slugs.
- **Card definitions**: missing Scryfall fixture row fails `conformance_tests`; duplicate/invalid Scryfall UUID or unsorted `reprints.tsv`/`boosters.tsv` fails `cards::scryfall`; unmapped rules-type variant or missing directed card test fails `cards::observability`.
- **`OpponentsRevealHands` (`Telepathy`)**: empty opponent hand reveals nothing; non-empty opponent hand is visible to `Telepathy`'s controller (and hidden-world samplers pin those known cards instead of resampling), while keeping the `Telepathy` controller's own hand private from the opponent.
- **`ControlPlayer` (CR 724.4)**: only while the control effect is active does the controlling player's observation include the controlled player's hand and face-down permanents; once the controlled turn ends, normal viewer privacy resumes.

## Operational boundary

- **Build & test limits**: always validate in debug with `CARGO_BUILD_JOBS=2` and `--test-threads 2`. Every new test must complete in < 1s.
- **Offline CI**: all tests and the ledger guard run strictly offline; `/tmp/MagicCompRules_20261106.txt`, `/tmp/default-cards.jsonl.gz`, and `/tmp/mtg589-debut-printings.json` stay in `/tmp/` and are never committed or read by tests.
- **Memory/perf ceilings**: keep `Game`/`GameState` within existing inline `size_of` assertions in `managym/src/flow/game.rs`; no hot-path regressions on boards without the new static abilities.

## Security and privacy

- No auth, credentials, secrets, telemetry, or untrusted input paths change; `lf security-review` is not required.
- Viewer-safety invariant: `StaticAbility::OpponentsRevealHands` (`Telepathy`) reveals only opponents' hands to its controller (never libraries or face-down permanents), and `ControlPlayer` reveals private information only while the turn control effect is active; both verified by tests and `cards::observability` viewer-safety checks.

## Exclusions

- **Missing keyword mechanics and major subsystems (51 rows in `needs`)**: neither implemented nor filed as Tasks here; documented in `scratch/report.md` with exact unlocked ledger rows and proposed groups of ~3 per follow-on Task.
- **Task 3 (set release notes / card rulings)**: separate serial Task after MTG-589 lands.
- **MTG-588's 83 already-reviewed rows**: preserved intact (no re-classification unless directly needed for consistency).

## What goes

- Nothing is removed; all existing tests, MTG-588's 46 tests, frozen conformance corpora, existing token names, and published API contracts survive intact.

## Passes

### Pass 1 — Generic & existing-card scenarios (39 examples) + 51 `needs` classifications

*Proves the engine's existing coverage across continuous effects, layers, replacement, phasing, cumulative upkeep, trample, waterbend, copy, and `ControlPlayer`, and surfaces real engine bugs immediately before authoring any new cards.*

- Write faithful tests for all **39** existing-card and generic examples:
  - Parts 2 & 3 (11): `202.2a #1`, `202.3 #1`, `202.3f #1`, `205.1b #1–#2`, `205.3b #1`, `205.3c #1` (`Dryad Arbor`), `205.3e #1`, `205.4b #1`, `302.3 #1`, `305.5 #1`.
  - Sections 609–616 (15): `609.2 #1`, `609.3 #1`, `611.2c #1`, `611.3b #1`, `611.3c #1`, `613.4d #1–#3`, `613.5 #2` (`Gray Ogre`), `613.6 #1`, `613.6 #3`, `613.9 #1–#2`, `614.5 #1`, `616.1f #1`.
  - Rules 700–702 (7): `700.7 #1`, `701.67b #1` (`Spirit Water Revival`), `702.15e #1` (`Ajani's Pridemate`), `702.19b #2`, `702.24a #1`, `702.26b #1–#2`.
  - Rules 707 & 724 (6): `707.6 #1` (`Clone` + `Adaptive Automaton`), `707.8a #2` (`Clone` + transforming DFC), `724.4 #1`, `724.5 #1`, `724.5 #2`, `724.5a #1`.
- Classify all **51** confirmed `needs` rows in `cr_examples.jsonl` and update the 39 Pass 1 rows (`tested` or `bug`).
- Extend `REVIEWED` in `cr_examples_ledger.rs` with every section already 100% resolved by Pass 1 (`205`, `302`, `305`, `609`, `709`, `710`, `724`, `728`).
- Fix any small general bugs surfaced on first run (or leave `#[ignore = "MTG-<n>: …"]` with a filed bug Task), record first-run findings in `scratch/report.md`, and verify in debug nextest (`--test rules_tests` and targeted `-p managym-cards --test cards`).

### Pass 2 — New cards using existing rules types (23 card definitions, 21 examples)

*Exercises named-card scenarios across continuous effects, layers, replacement, meld, flashback, convoke, expend, and copy without adding new engine rules-type variants.*

- Define **23** new card definitions (22 real cards + meld result `Chittering Host`) in their verified debut sets (`/tmp/mtg589-debut-printings.json`), creating 2 new set modules (`all.rs`, `bok.rs`):
  - `Liliana's Contract` (`m19`, `201.2b #1`), `Banisher Priest` (`m14`, `610.3d #1`), `Master Thief` (`m12`, `611.2b #1`), `Honor of the Pure` (`m10`, `613.5 #1`), `Act of Treason` (`m10`, `613.6 #2`), `Svogthos, the Restless Tomb` (`rav`, `613.6 #4`), `Orb of Dreams` (`bok`, `614.12 #3`), `Daunting Defender` (`ons`, `615.10 #1`), `Bark-Knuckle Boxer` (`blb`) + `Divination` (`m10`, `700.14 #1`), `Recoup` (`ody`, `701.24c #2`), `Midnight Scavengers` + `Graf Rats` + `Chittering Host` (`emn`, `701.42c #1`, `713.8 #1`, `713.8c #3`), `Heartless Summoning` (`isd`) + `Siege Wurm` (`rav`, `702.51b #1`), `Chimeric Staff` (`usg`, `707.2 #1`), `Wall of Omens` (`roe`, `707.5 #2`), `Quicksilver Gargantuan` (`som`, `707.9d #1`), `Glasspool Mimic // Glasspool Shore` (`znr`, `707.9d #2`), `Fling` (`sth`, `707.10 #2`), `Otherworldly Journey` (`chk`, `713.8c #1`), `False Demise` (`all`, `713.8c #2`).
- Land the small CR 707.9d fix in `CopyException::SetBasePt::apply` (strip P/T CDAs when setting fixed base P/T), plus any small general fixes surfaced by first runs (e.g. `ControlsAtLeast { distinct_names: true }` excluding nameless permanents, `Master Thief` CR 611.2b control loss before resolution, `Black Sun's Zenith` flashback shuffle, melded card return on `Otherworldly Journey` / `False Demise` / `Mimic Vat`).
- Update `cr_examples.jsonl` for all 21 examples, extend `REVIEWED` (`610`, `615`, `713`), refresh `scryfall_cards.json` for Pass 2 cards, record first-run findings in `scratch/report.md`, and run focused debug nextest (`rules_tests`, `conformance_tests`, `cards::scryfall`, `cards::observability`, and new set card tests).

### Pass 3 — Small shared primitives + remaining real cards (37 cards, 2 tokens, 33 examples)

*Closes the remaining 33 expressible examples using compact, general engine primitives shared across cards (with risk held: if any primitive stalls into a major subsystem, its row moves cleanly to `needs`).*

- Shared primitives (each printed by a real card below and covered by directed card + observability tests):
  1. **Copy & spell-copy primitives**: `CopyException::{AddTypes, SetColors, SetCreatureTypes, GrantActivated}`, `Effect::BecomeCopy { of, exceptions }`, `Effect::CopyTargetSpell { exceptions }`, `SpellTargetFilter::OnlySingleCreatureYouControl` + `Effect::CopyTriggeringSpellOnto`, `Condition::ManaColorSpent(Color)` + `PaymentReceipt::without_mana` in `copy_stack_object` (CR 707.10 #3 fix), `EntersAsCopy` other-creatures scope (`Essence of the Wild`) + additional entry counters / chained entry copy (`Altered Ego`).
     - Cards: `The Ever-Changing 'Dane` (`dmc`, `201.5b #3`), `Unstable Shapeshifter` (`tmp`, `707.4 #1`, `707.9a #1`, `707.11 #1`), `Quirion Elves` (`mir`, `707.9a #1`), `Olivia Voldaren` (`isd`, `707.11 #1`), `Copy Artifact` (`lea`, `707.9b #1`), `Altered Ego` (`soi`, `707.9e #1`), `Fork` (`lea`) + `Emerald Charm` (`vis`, `707.10 #1`), `Dawnglow Infusion` (`shm`, `707.10 #3`), `Frontline Heroism` (`j25`) + `Anointed Procession` (`akh`, `707.10e #1`, + `token.soldier_haste`), `Croaking Counterpart` (`mid`, `723.3c #1`), `Essence of the Wild` (`isd`) + `Rusted Sentinel` (`m12`, `616.1f #2`).
  2. **DFC & Werewolf transform primitives**: `TurnState` last-turn spell counts (`Condition::NoSpellsCastLastTurn`, `Condition::PlayerCastSpellsLastTurnAtLeast(u32)`) + `TriggerCondition::Transforms`.
     - Cards: `Huntmaster of the Fells` (`dka`, `202.3b #1–#2`, + `token.wolf`), `Delver of Secrets` (`isd`, `202.3b #3`), `Village Ironsmith` (`isd`, `701.27c #1`), `Instigator Gang` (`isd`, `701.27d #1`), `Afflicted Deserter` (`dka`, `707.8a #1`).
  3. **Entry, layer & attachment primitives**: `SourceQuality::ChosenColor` (`Voice of All`, `pls`, `614.12 #1`, `616.1g #1`), `Condition::AttachedMatches(CardPredicate)` (`Rune of Flight`, `khm` + `Colossus Hammer`, `m20`, `613.7a #1`), `ZoneEntry` continuous type grant + `CounterKind::Manifestation` (`Arbiter of the Ideal`, `bng`, `611.2e #1`), `EntryChoiceKind::Opponent` + `LayerCount::ChosenPlayerControls` (`Lost Order of Jarkeld`, `ice`, `208.2a #1`).
  4. **Search, naming, reveal & pile primitives**: artifact-predicate filter on `NameAndExileFromTargetPlayer` / `NameCard` (`Dispossess`, `akh`, `201.4a #1`), opponent-separates mode on `SeparatePiles` (`Fact or Fiction`, `inv`, `700.3c #1`), `StaticAbility::OpponentsRevealHands` + `AdditionalCost::RevealFromHandOrMana` (`Telepathy`, `usg` + `Silvergill Adept`, `lrw`, `701.20c #1`), public-zone mandatory selection in `SearchNamed` + reveal-and-choose (`Splinter`, `uds` + `Howling Mine`, `lea`, `701.23b #1`; `Lobotomy`, `tmp`, `701.23c #1`), `TargetRelation::OwnedByEarlier` (`Loaming Shaman`, `dis`, `701.24d #1`), `Redirect::OwnerLibraryTop` (`Gravebane Zombie`, `mir`, `701.24g #1`).
  5. **Combat, crew, exhaust & station primitives**: `TriggerCondition::BecomesBlocked` per-event vs per-blocker (`700.1 #1`), `TriggerCondition::Crews` (`Veteran Motorist`, `kld`, `208.3a #1`), turn exhaust tracking + `StaticAbility::ReuseExhaustOnceEachTurn` (`Elvish Refueler` + `Loot, the Pathfinder`, `dft`, `702.177b #1`), `StaticAbility::UseToughnessIfGreater` for combat damage & station (`Tapestry Warden`, `eoe`, `702.184c #1`).
- Create the remaining 3 new set modules (`dmc.rs`, `j25.rs`, `uds.rs`).
- Update `cr_examples.jsonl` so **all 278 rows are resolved (`0 unreviewed`)** and lock `cr_examples_ledger.rs` to forbid `Status::Unreviewed` everywhere.
- Record first-run findings in `scratch/report.md` and run focused debug nextest.

### Pass 4 — Catalog/fixture refresh, cross-consumer verification, and final report

*Brings every consumer (Rust, Python, Academy, semantic conformance) into agreement with the expanded catalog and produces the complete final report.*

- Rebuild the CPython 3.13 extension atomically (`maturin build --release`, atomic replace in `managym/`).
- Refresh `managym/tests/fixtures/scryfall_cards.json` (`scripts/refresh_card_fixture.py`), `managym/cards/src/reprints.tsv` + `boosters.tsv` (`scripts/cards/refresh_printings.py /tmp/default-cards.jsonl.gz`), Academy opening fixtures (`scripts/refresh_academy_fixtures.py`), and active semantic conformance receipts (`conformance/semantic-kernel-w17-v6/` + `conformance/authored_match_parity.py`).
- Run the full acceptance check (`rules_tests`, `conformance_tests`, `semantic_conformance_tests`, `cards`, `cargo fmt --all --check`, `cargo clippy`, `scripts/public_api.py check`, `test_pinned_pilot.py`, `test_play_demo.py`).
- Finalize `scratch/report.md` (and PR/final summary):
  1. Counts per status across all 278 rows and across MTG-589's 144 rows (with `0 unreviewed`).
  2. Every example that failed on first run, with its fix or filed bug Task.
  3. Complete missing-mechanics table across all `needs` rows with the exact ledger rows each unlocks, grouped into ~3 mechanics per proposed follow-on Task (proposed only; none filed here).
