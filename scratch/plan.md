# MTG-589 plan: Comprehensive Rules examples as tests (continuous effects, replacement, keywords, and remaining sections)

**Status (2026-12-01).** Concept review folded in (`scratch/concept-review.html`, commit 781b4f91f) and docs written ahead of implementation (`managym/README.md`, `managym/cards/tests/cards/README.md`, `docs/observation-and-model.md`). Passes 1, 2, and 3a–3c are complete. The MTG-588 base (PR #684) includes the catalog and consumer refresh, completed blocker-declaration triggers, and mode and target choices for inherited triggers. The parent plan at `a42d75916:scratch/plan.md` records its completed reviews and the split card test targets. See [the report](report.md) for counts and first runs.

## User-visible outcome

Engine developers, rules authors, and players get:

1. **Zero `unreviewed` rows across the entire 278-example Comprehensive Rules ledger** (`managym/tests/fixtures/cr_examples.jsonl`, Wizards edition effective 2026-11-06): all 144 rows left `unreviewed` by MTG-588 — Parts 2 & 3 (`201`, `202`, `205`, `208`, `302`, `305`), `609–616`, `700`, `701`, `702`, and `707–728` — are resolved into `tested`, `needs` or `out-of-scope`; the ledger has no `unreviewed` or `bug` status, and open bugs are read from `#[ignore = "MTG-<n>: …"]` on tested rows. No rules text is vendored into the repository.
2. **Executable rules tests for up to 92 newly reviewed scenarios** across `managym/tests/rules/cr_<section>_*.rs` and `managym/cards/tests/cards/<set>.rs`, exercising Wizards' exact written examples without weakening any scenario. Any first-run failure is fixed here when small and general, or left `#[ignore = "MTG-<n>: …"]` with a filed bug Task (row stays `tested`).
3. **Up to 60 newly playable real card definitions** (59 real cards + 1 meld result `Chittering Host`, plus 2 tokens `token.wolf` and `token.soldier_haste`) in their first-printing set modules (adding 5 new set modules: `all.rs`, `bok.rs`, `dmc.rs`, `j25.rs`, `uds.rs`) so examples name and run against their actual Oracle-faithful cards in `managym`, Python, and Academy.
4. **One complete report** (`scratch/report.md` and final summary) giving status counts across all 278 rows and across MTG-589's 144 rows, every first-run failure with its fix or filed bug Task, and every missing keyword mechanic or subsystem in `needs` with the exact ledger rows each unlocks, grouped into ~3 mechanics per proposed follow-on Task (proposed only — neither implemented nor filed here).

## Direction and decisions

Settled direction from the updated MTG-589 Task brief and Jack Heart's steer comment:

- Jack Heart (2026-12-01, steer `553b4a1e-8d28-4b5a-9e0f-a087bbaf224e`):
  > Brief updated: also covers part 2, part 3 and rule 700; define missing cards the examples name, as MTG-588 did
- Task brief (`task_5a204b78e4dd41648818e9c4a27c0805`, 2026-12-01):
  > Work through the remaining ledger rows that the engine can express: 609-616 (effects, continuous effects and layers, replacement and prevention, interaction of effects), 701 keyword actions, 702 keyword abilities, and 707-730 (copies, face-down, double-faced, and the other additional rules the engine implements). Also take the rows MTG-588 left unreviewed outside those sections: part 2 (parts of a card), part 3 (card types) and rule 700, so that no ledger row stays unreviewed when this Task lands. When an example names a card the engine lacks, define that card as a real card in the set file of its first printing (as MTG-588 did) and test the example with it. A card that needs a whole keyword mechanic the engine lacks stays a needs row naming that mechanic; the report lists those mechanics with the rows each unlocks, grouped about three per follow-on Task, without filing them.

### Choices made for review (headless; reversible assumptions also in `scratch/questions.md`)

1. **The ledger has three statuses: `tested`, `needs`, `out-of-scope`.** Pass 1 deletes `Status::Unreviewed`, the `REVIEWED` allowlist and `Status::Bug`. `deny_unknown_fields` on the tagged enum then rejects `unreviewed` and `bug` by type. A `tested` row whose test carries `#[ignore]` must have the `MTG-<n>: …` reason form; the guard reads open bugs from those attributes, so fixing a bug is one edit in the test. The 3 existing `bug` rows become `tested`. A new rules edition changes `EXAMPLE_COUNT` and classifies its rows in that change. *Passed over*: keeping `bug` as a greppable ledger word (the ignore reasons are greppable and name the Task); keeping `Unreviewed` as a forbidden variant. (Concept review finding 3, question 4 → a.)
2. **Pass 1 classifies all 144 rows.** 38 become `tested`; the other 106 become `needs`: 52 with mechanic slugs, and 54 naming the card or primitive Pass 2 or 3 adds in lowercase kebab-case to match the slug validator (e.g. `card-banisher-priest`, `werewolf-transform`). Passes 2 and 3 only move rows from `needs` to `tested`; a primitive that grows leaves its row where it already is. Every pass lands alone. (Finding 4.)
3. **Full-card fidelity gate carried forward from MTG-588.** A card with any ability needing a whole unimplemented mechanic or major subsystem (`Guile`, `Wheel of Sun and Moon`, `Yixlid Jailer`, `Ashiok, Wicked Manipulator`, `Sutured Ghoul`, `Duplicant`, `Cytoshape`, `Vesuvan Doppelganger`) stays a `needs` row. No partial cards, no proxies.
4. **Indefinite `Effect::BecomeCopy { of, exceptions }` in Pass 3** over `Object::become_copy_of` (`managym/state/src/game_object.rs:760`), sharing `CopyException` with `EntersAsCopy`. Unlocks `201.5b #3`, `202.3b #3`, `707.4 #1`, `707.9a #1`, `707.11 #1`. Temporary copy effects (`701.27d #2` Cytoshape) stay `needs: ["temporary-copy-effects"]`.
5. **Last turn's casts are a record, not counters.** The turn boundary moves `TurnState.spells_cast` into `previous_spells_cast: [Vec<RecordedCast>; 2]` instead of dropping it. One reading `EffectValue::SpellsCastLastTurn { by: CastBy }` (`CastBy::{AllPlayers, MostByOnePlayer}`) with the existing `Condition::Compare` expresses both Werewolf wordings; no new `Condition`. `player_turn_state` appends a `spells_cast_last_turn` column (policy input, LLM text and learning tokens in the same change). "Last turn" is the previous turn taken, which covers extra and skipped turns. Check the `TurnState` inline `size_of` ceiling. *Passed over*: the plan's two counters and two conditions, which answer two cards and no third. (Finding 1.)
6. **One copy-spell verb.** `Effect::CopySpell { what: ObjectSelector, exceptions: Vec<CopyException>, targets: CopyTargets }` with `CopyTargets::{MayChooseNew, Each(selector), Set(selector)}`: Fork is `Target + MayChooseNew` with a red exception, Frontline Heroism `Triggering + Set(CreatedThisWay)`, Mirrorwing Dragon `Triggering + Each`. Fold `CopyTriggeringSpellForEach` into it with a `token_renames.rs` entry and a pinned-pilot check. `CopyTriggeringObject` (also copies abilities, seven card lines) stays. *Passed over*: the plan's `CopyTargetSpell` and `CopyTriggeringSpellOnto` (two more `<Verb><Object>` names hashed into tokens); folding `CopyTriggeringObject` too (deferred). (Finding 2, question 1 → a.) **For ship-review: the token rename is hard to undo once checkpoints train on it.**
7. **Spell copies keep sacrifices and drop mana only.** `copy_stack_object` (`managym/src/flow/retarget.rs:341-351`) uses `PaymentReceipt::without_mana`, which clears mana and keeps `contributions` and life. No ledger example covers life paid as a cost. *Passed over*: clearing life too, which the name would hide. (Question 3.)
8. **Pass 3 vocabulary follows the existing grammar** (findings 1–2 and the vocabulary list):
   - "If {G} was spent" is `EffectValue::ManaSpentToCast` narrowed by color, compared with `Condition::Compare`; no `Condition::ManaColorSpent`.
   - `Crews` and `Transforms` are events `{ subject: TriggerSubject, per, .. }` like `Attacks`. The inherited `Blocks.attacker` and `BecomesBlocked.by` predicates distinguish plain declarations from occurrences that bind each matching counterpart.
   - Gravebane Zombie folds into one `Redirect::OwnerLibrary { end }` replacing `OwnerLibraryShuffled { reveal }` with a rename entry. *Alternative for review*: add `OwnerLibraryTop` and leave the fold separate; passed over because it is a second hashed name for one destination.
   - Telepathy's cost follows `ForageOr`'s shape (`RevealOr(ManaCost)`-style); a general alternative cost is separate.
   - `StaticAbility::UseToughnessIfGreater` takes an affected-creature predicate; `ReuseExhaustOnceEachTurn` stays one rule.
   - `Condition::AttachedMatches(CardPredicate)` and `BecomeCopy` beside `EntersAsCopy` hold as planned.
9. **The missing-mechanics table is a query over the ledger,** pasted into the report and PR body:
   `jq -r 'select(.status=="needs") | .needs[] as $s | "\($s)\t\(.rule) #\(.n)"' managym/tests/fixtures/cr_examples.jsonl | sort`
   Only the grouping into ~3-mechanic follow-on Tasks is authored; it survives in the coverage Wave memory (question 2 → b). No slug registry: a misspelled slug shows as its own line.
10. **`701.12a #1` stays `needs: ["exchange-control"]`** (no card named; no invented card for observability). MTG-588 slugs reused verbatim where mechanics overlap; MTG-588's reviewed rows keep their classification except the 3 `bug` → `tested` conversions.

## Done when

Derived from `.lf/wave/coverage/GOAL.md` (faithful rules, one exact authority, observable choices, viewer privacy, real consumers) and the MTG-589 brief:

- Every one of the 278 rows is `tested`, `needs`, or `out-of-scope`; `Status::Unreviewed`, `Status::Bug` and `REVIEWED` are gone; `managym/README.md`'s ledger section describes the three statuses and the ignore-reason rule.
- All targeted MTG-589 scenarios (up to 92 rows across Passes 1–3) have faithful tests in `managym/tests/rules/cr_<section>_*.rs` or `managym/cards/tests/cards/<set>.rs`; each passes in debug nextest, or has a small general fix landed here, or is `#[ignore = "MTG-<n>: …"]` with a filed bug Task.
- Every newly authored card passes Scryfall shell conformance (`conformance_tests`), offline Scryfall/printing checks (`cards::scryfall`), and observability / viewer-safety guards (`cards::observability`).
- Rebuilt Python extension, refreshed printings (`reprints.tsv`, `boosters.tsv`), `scryfall_cards.json`, Academy opening fixtures, and active semantic conformance receipts agree with zero regressions in `tests/model/test_pinned_pilot.py`, `tests/academy/test_play_demo.py`, and `scripts/public_api.py check`.
- `scratch/report.md` and the PR body record status counts (all 278 and MTG-589's 144), every first-run failure with fix or filed bug Task, and the derived needs table (choice 9) with the ~3-mechanic grouping; the grouping is also in the coverage Wave memory.

## Acceptance check

```bash
# 1. Ledger guard, rules tests and conformance, then all split card test roots
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml -p managym \
  --test rules_tests --test conformance_tests --test semantic_conformance_tests --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml -p managym-cards --test-threads 2

# 2. Focused ledger guard demo (all 278 rows classified)
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_examples)' --test-threads 2

# 3. Formatting and lint across all three workspace crates
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
CARGO_BUILD_JOBS=2 cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings

# 4. Python extension + cross-consumer checks (after rebuilding cp313 extension in Pass 4)
uv run --no-sync python scripts/public_api.py check
uv run --no-sync --extra dev pytest tests/model/test_pinned_pilot.py tests/academy/test_play_demo.py -q
```

Expected result: every command exits 0; `cr_examples_ledger_is_valid` passes with all 278 rows resolved (no missing or mis-marked test references); `conformance_tests`, `scryfall`, `observability`, `semantic_conformance_tests`, `test_pinned_pilot.py`, `test_play_demo.py`, and `public_api.py check` pass.

## Source of truth

- **CR example index**: `managym/tests/fixtures/cr_examples.jsonl` (278 entries matching Wizards Comprehensive Rules effective 2026-11-06; `/tmp/MagicCompRules_20261106.txt` used offline during authoring and never committed).
- **Verified debut printings**: `/tmp/mtg589-debut-printings.json` (extracted from `/tmp/default-cards.jsonl.gz` excluding promo/showcase/etched variants; all 60 planned definitions verified).
- **Card & token definitions**: `managym/cards/src/<first_printing_set>.rs` and `managym/cards/src/tokens.rs`, exposed only through `managym_cards::catalog()` and `token_catalog()`.
- **Rules & card tests**: `managym/tests/rules/cr_<section>_*.rs` (generic and multi-card rules scenarios) and `managym/cards/tests/cards/<set>.rs` (single-card examples and directed card witnesses).

## De-risking findings (verified against the codebase)

1. **Exact 144-row bijection verified** against `managym/tests/fixtures/cr_examples.jsonl` and `/tmp/MagicCompRules_20261106.txt`:
   - Sections remaining: `201` (6), `202` (8), `205` (6), `208` (2), `302` (1), `305` (1), `609` (3), `610` (1), `611` (6), `613` (12), `614` (7), `615` (3), `616` (4), `700` (5), `701` (15), `702` (26), `707` (23), `709` (2), `710` (1), `713` (6), `723` (1), `724` (4), `728` (1) = **144 rows**.
   - Breakdown: **38** existing-card / generic (Pass 1) + **21** existing-types new cards (Pass 2) + **33** small shared primitives + new cards (Pass 3) + **52** `needs` = **144 rows**.
2. **Real engine bugs already identified during kickoff code inspection** (both small, general fixes):
   - **CR 707.10 #3 (`managym/src/flow/retarget.rs:341-351`)**: `copy_stack_object` clones `SpellOnStack` including `spell.spent: PaymentReceipt` without clearing the spent mana units. A spell copy therefore inherits mana spent on the original spell, while `PaymentReceipt::contributions` (`How::Sacrificed` for Fling, CR 707.10 #2) *must* be preserved. Fix: `PaymentReceipt::without_mana(&self)` clearing mana only (choice 7).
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
4. **Confirmed engine boundaries (genuine `needs` — 52 rows)**:
   - Casting prices implement reductions only. CR 609.2 #1 also requires a casting surcharge, so it records `spell-cost-increases`.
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
- `managym/tests/rules/cr_examples_ledger.rs` (`Unreviewed`, `Bug`, `REVIEWED` deleted; ignore-reason rule)
- `managym/tests/rules/` (new and updated `cr_<section>_*.rs` modules registered in `mod.rs`: `cr_202_mana_cost.rs`, `cr_205_types.rs`, `cr_305_lands.rs`, `cr_609_effects.rs`, `cr_611_continuous_effects.rs`, `cr_613_continuous_effects.rs`, `cr_614_replacement.rs`, `cr_700_general.rs`, `cr_701_keyword_actions.rs`, `cr_702_keywords.rs`, `cr_707_copy.rs`, `cr_713_meld.rs`, `cr_724_control_player.rs`)
- `managym/state/src/` (`ability.rs`, `card.rs`, `effect.rs`, `payment.rs`, `permanent.rs`) and `managym/src/flow/` (`retarget.rs`, `resolution.rs`, `decision.rs`, `proposed_event.rs`, `triggers.rs`, `statics.rs`, `turn.rs`, `play.rs`, `combat_actions.rs`, `zones.rs`, `knowledge.rs`) + `managym/src/agent/` (`ability_description.rs`, `observation.rs`, `observation_encoder.rs`, `record_vocabulary.rs`) for Pass 3 primitives and small bug fixes
- `managym/cards/src/` (5 new set modules `all.rs`, `bok.rs`, `dmc.rs`, `j25.rs`, `uds.rs`; ~36 existing set modules; `tokens.rs`; `lib.rs`; `reprints.tsv`; `boosters.tsv`)
- `managym/cards/tests/` (`cards.rs`, `cards/<set>.rs`, `cards/observability.rs`)
- `managym/tests/fixtures/scryfall_cards.json`, `managym/academy/fixtures/*-opening-v1.json`, `conformance/semantic-kernel-w17-v6/`, `conformance/authored_match_parity.py`
- Python extension (`managym/_managym.*.so`), verified via `test_pinned_pilot.py`, `test_play_demo.py`, and `scripts/public_api.py check`

## Absent and error states

- **Ledger guard (`cr_examples_ledger.rs`)**: fails with exact `(rule, n)` if any row has an unknown status (incl. `unreviewed`, `bug`), duplicate/out-of-order `(rule, n)`, total count != 278, vendored CR text, a missing `tested` reference, an `#[ignore]` on a tested reference without the `MTG-<n>: …` form, or empty/malformed `needs` slugs.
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

- **Missing keyword mechanics and major subsystems (52 rows in `needs`)**: neither implemented nor filed as Tasks here; documented in `scratch/report.md` with exact unlocked ledger rows and proposed groups of ~3 per follow-on Task.
- **Task 3 (set release notes / card rulings)**: separate serial Task after MTG-589 lands.
- **MTG-588's 83 already-reviewed rows**: preserved intact (no re-classification unless directly needed for consistency).

## What goes

- Nothing is removed; all existing tests, MTG-588's 46 tests, frozen conformance corpora, existing token names, and published API contracts survive intact.

## Passes

Pass 1 (`54ac3d1c1`) classified all 278 ledger rows and verified the tests for 38 existing-engine examples. CR 609.2 #1 needs casting surcharges. See [first runs](report.md#pass-1-first-runs).

Pass 2 (`936555477`) added 23 debut definitions and verified 21 more ledger examples, including the shared fixes for control durations, copy CDAs, redirected shuffles and meld graveyard triggers. See [first runs](report.md#pass-2-first-runs).

Pass 3a (`834bb45dc`) added Lobotomy, Splinter, Howling Mine and Gravebane Zombie, completed the named-search and library-position primitives, and linked the inherited blocker witness.

Pass 3b (`d7d6c588e`) added six debut cards and four verified ledger examples for spell-copy choices, mana spent, and copiable types. The Fling and Mirrorwing Dragon regressions passed.

Pass 3c (`cf827f2c8`) added four debut cards and verified four ledger examples for exact self-reference, copiable retained abilities, and existing effects on an in-place copy.

### Pass 3 — Remaining shared primitives and cards

1. Complete chained entry copies in `managym/src/flow/proposed_event.rs`.
   Replace the single `PendingEvent.copy_chosen` flag with per-replacement
   tracking and reconsider the prospective face after every copy. Make Altered Ego (`soi`) lose its
   additional entry counters when a second copy replaces the first (CR
   707.9e). Add the compulsory external entry-copy replacement for Essence of
   the Wild (`isd`) and Rusted Sentinel (`m12`). Croaking Counterpart (`mid`)
   needs `CopyException::SetCreatureTypes` and uses the color and P/T exceptions
   to test the prepared spell that Encouraging Aviator's copy produces. Check
   CDA removal when an exception replaces color or creature types (CR 707.9d).
2. Werewolves: `previous_spells_cast` record, `SpellsCastLastTurn { by }`, `player_turn_state` column, `Transforms` event. Cards: `Huntmaster of the Fells` (`dka`, + `token.wolf`), `Delver of Secrets` (`isd`), `Village Ironsmith`, `Instigator Gang` (`isd`), `Afflicted Deserter` (`dka`). CR 202.3b #3 needs an in-place copy to retain its physical double-faced orientation while taking the copied face's mana value. The entry-copy path currently clears the raw faces.
3. Entry/layer/attachment: `SourceQuality::ChosenColor` (`Voice of All`, `pls`), `Condition::AttachedMatches` (`Rune of Flight`, `khm` + `Colossus Hammer`, `m20`), entry type grant + `CounterKind::Manifestation` (`Arbiter of the Ideal`, `bng`), `EntryChoiceKind::Opponent` + `LayerCount::ChosenPlayerControls` (`Lost Order of Jarkeld`, `ice`).
4. Naming/reveal/piles: artifact filter on naming (`Dispossess`, `akh`), opponent-separates piles (`Fact or Fiction`, `inv`), `OpponentsRevealHands` + reveal-or-mana cost (`Telepathy`, `usg` + `Silvergill Adept`, `lrw`), `TargetRelation::OwnedByEarlier` (`Loaming Shaman`, `dis`). The naming filter has to preserve catalog indices in `Observation` and the policy `name_candidates` block.
5. Combat/crew/exhaust/station: `Crews` event (`Veteran Motorist`, `kld`), `ReuseExhaustOnceEachTurn` (`Elvish Refueler` + `Loot, the Pathfinder`, `dft`), `UseToughnessIfGreater { affected }` (`Tapestry Warden`, `eoe`).
- Each new variant is printed by its card and has a directed test (observability guard). Rows whose primitive grows stay `needs`.

### Pass 4 — Catalog refresh, cross-consumer check, report

- Rebuild the cp313 extension atomically; refresh `scryfall_cards.json`, `reprints.tsv`/`boosters.tsv` (`scripts/cards/refresh_printings.py /tmp/default-cards.jsonl.gz`), Academy fixtures (`scripts/refresh_academy_fixtures.py`), semantic conformance receipts.
- Pinned pilot: the new `player_turn_state` column and the token renames (choices 5, 6, 8) need `token_renames.rs` entries and an appended column; `tests/model/test_pinned_pilot.py` must pass or record the break with `scripts/pinned_pilot.py record --reason`.
- Full acceptance check; report: counts, first-run failures, derived needs table (choice 9) with grouping; write the grouping to coverage Wave memory.

## Deferred findings

- **Fold `CopyTriggeringObject` into `CopySpell`/a copy-object verb**: one token rename, no behavior change, seven card lines. Separate outcome.
- **Fold legacy count conditions into `Condition::Compare`** (`SacrificedThisTurnAtLeast`, `OpponentLostLifeThisTurnAtLeast`, `CardsDrawnAtLeast`, siblings): pure rename with `token_renames.rs` entries and pinned-pilot check; no ledger row depends on it.
- **General alternative costs** ("this or mana" beyond `ForageOr`, `PayLifeOrMana`, Telepathy's): separate design.
- **Life paid as a cost on spell copies**: settle when a rule or example covers it (choice 7).
