# MTG-588 plan: Comprehensive Rules examples as tests (ledger and core rules)

**Status (2026-12-01).** Passes 1–11 are implemented; Pass 12 (seventh concept review fix) is next. The published Linux Engine Budget check remains the performance gate. [Report](report.md)

## User-visible outcome

Engine developers, rules authors, and players get:

1. **One committed CR-example ledger** (`managym/tests/fixtures/cr_examples.jsonl`) covering all 278 worked examples from the Comprehensive Rules effective 2026-11-06, with a guard test (`managym/tests/rules/cr_examples_ledger.rs`) that fails if any `tested` or `bug` row names a missing or mis-marked test, or if any example in a reviewed section is left `unreviewed`. No rules text is vendored into the repository.
2. **Executable rules tests for the core sections** (Parts 1, 4, 5, 601–608, and 704): 46 targeted scenarios across `managym/tests/rules/cr_<section>_*.rs` and `managym/cards/tests/cards/<set>.rs` exercising the exact scenarios Wizards wrote, never weakened to pass. Any first-run failure is fixed if small and general, or left `#[ignore]` with a filed bug Task named beside it.
3. **27 newly playable real cards and 4 new tokens** in the world catalog (available in `managym`, Python, and Academy) so the core scenarios with complete supported mechanics use their actual card definitions.
4. **One report** (`scratch/report.md` and final summary) giving counts per status, every example that failed on first run with its fix or bug Task, and every missing keyword mechanic / major subsystem with the ledger rows it unlocks, grouped into ~3 mechanics per proposed follow-on Task (proposed only — neither implemented nor filed here).

## Direction and decisions

Settled direction from `scratch/design.md` and Jack Heart's comments:

- Jack Heart (2026-12-01, Task conversation):
  > ok, so i guess we would be defniing the missing cards, that would make sense. we can do it in this task.
- Jack Heart (2026-12-01, steer `9181f96a-9228-40e8-a9dd-8ca36c69d79e`):
  > Direction recorded in scratch/design.md (read it in full): define the cards rules examples name; cards needing a whole new keyword mechanic stay "needs" rows naming the mechanic. In the report, list those mechanics with the ledger rows each unlocks and propose groups of about three per follow-on Task. Do not file those Tasks or build those mechanics here.

### Choices made for review (headless kickoff; reversible assumptions also in `scratch/questions.md`)

1. **Ledger path**: `managym/tests/fixtures/cr_examples.jsonl`. MTG-229 has no committed index yet; placing it beside the existing engine test fixtures lets Rust tests read it with `CARGO_MANIFEST_DIR` and lets MTG-229 extend it later. *Passed over*: `docs/` markdown table (harder to parse cleanly and duplicates structure).
2. **Status taxonomy (5 statuses)** — revised by concept review findings 2–3 (see below):
   - `tested` — `test` (`rules::<mod>::<fn>` or `cards::<set>::<fn>`), verified present and not `#[ignore]`. Several rows may name one test (Wall of Tears covers three).
   - `bug` — names only `test`; the guard requires that test to carry `#[ignore = "MTG-<n>: …"]` and reads the bug id from there. The id has one owner: the test attribute.
   - `needs` — a list of fixed mechanic slugs (`["morph"]`, `["multi-kicker","regeneration"]`); the follow-on Tasks group by slug. A list rather than repeated rows keeps `(rule, n)` unique (review suggested repeated rows; passed over for that reason).
   - `out-of-scope` — names `reason` (multiplayer, tournament procedure, casual/Unfinity formats the engine does not model).
   - `unreviewed` — what is true of the example (nobody has written its test yet), not which Task will. The guard holds a list of reviewed sections (100–123, 400, 500–510, 601–608, 704) and forbids `unreviewed` inside them; Tasks 2 and 3 extend that list. No Task number in code.
   - The guard states the rules edition (effective 2026-11-06) beside the count 278, so a count mismatch after a rules update explains itself.
3. **Stickers (`123.6b #1`, `123.6c #1–#3`) and `Blatant Thievery` (`608.2f #1`)**: marked `out-of-scope` (Unfinity/casual stickers outside modeled competitive formats; Blatant Thievery requires 2+ opponents to exercise simultaneous multi-target control gain). `101.4 #1` (APNAP simultaneous sacrifice) works in 2-player and is **tested**, not excluded.
4. **Full-card fidelity gate**: every newly authored card must match its full Scryfall Oracle text (`managym/tests/conformance_tests.rs`). If a card has *any* ability needing a whole new keyword mechanic — e.g. `Heart-Piercer Manticore` (Embalm), `Spitting Image` (Retrace), `Plague Spores` (Regeneration), `Stormscape Battlemage` (multi-kicker + Regeneration), `Absolver Thrull` (Haunt), `Dermoplasm` (Morph), `Young Wolf` (Undying) — it stays a `needs` row rather than authoring a half-implemented card.
5. **No content-hash or refresh script (Vision D)** in this Task.

### Concept review (`scratch/concept-review.html`, 2026-12-01) — recommended answers taken headless, for review

Nobody answered the review's questions; each recommended direction is taken and listed here so `ship-review` surfaces it.

1. **Static abilities carry actor and predicate as fields** (review Q1 → a). The design review chose shared statics with these fields:
   - `StaticAbility::CantPlayLands { who: Actor }` (deferred with Worms of the Earth)
   - `StaticAbility::CantEnterBattlefield(CardPredicate)` (deferred with Worms of the Earth)
   - `StaticAbility::CantCast { who: Actor, spells: CardPredicate }` (Void Winnower)
   - Void Winnower's block clause as `StaticAbility::Restriction(StaticRestriction { scope: StaticScope::OpponentsControl(pred), kind: Restriction::CantBlock, unless: None })` — new `StaticScope::OpponentsControl` and `Restriction::CantBlock`, read by the existing blocker solver.
   - Search Party Captain as existing `StaticAbility::CostsLess { amount: EffectValue::CreaturesAttackedThisTurn, .. }` — one new `EffectValue`.
   - `LoyaltyAbilitiesCostAdditional(i32)` and `RevealLibraryTop` unchanged.
   - First Pass 3 check: every reader of `StaticScope` (`managym/state/src/card.rs:354`) handles an opponent scope without a hot-path cost.
   - *Passed over*: the plan's seven variants (each costs an observability row, token and template, and renaming after ship needs `token_renames.rs`). Also passed over: converting existing `OpponentsCastOnlyFromHand`, `PlayersCantGainLife`, `OpponentsEnterTapped` — token renames, own change.
2. **CR 111.4 token names are a separate outcome** (review Q2 → a). About fifty token names would change and they feed the naming vocabulary checkpoints record. Here: write the 111.4 #1 test faithfully, `#[ignore = "MTG-<n>: …"]`, file the bug Task (derive unnamed token names from subtypes + "Token"; only named tokens store a name). No rename attempt in Pass 2. *Passed over*: renaming here.
3. **Ledger shape** (review Q3 → a): single bug-id owner, `unreviewed`, reviewed-section list, rules date — folded into the taxonomy above.
4. **`LayerCount::CardsInHand`** is added for Maro as planned; unifying `LayerCount` with `EffectValue` is deferred (see Deferred findings).
5. **Block triggers name the other creature, not an occurrence count** (post-Pass-5 review Q1 → a, taken headless, for review). Pass 5 gave `Blocks`/`BecomesBlocked` a `per` field; on block triggers `Per::Object` counts and binds the creature on the other side, while on `Attacks` it counts and binds the subject, and `BecomesBlocked { by, per: Batch }` describes a text CR 509.3 does not list. Replace with `Blocks { subject, attacker: Option<CardPredicate> }` and `BecomesBlocked { subject, by: Option<CardPredicate> }`: `None` = "blocks"/"becomes blocked", once per subject, binds the subject (CR 509.3a, c); `Some(pred)` = once per matching other creature, binds it (509.3b, d, f). *Passed over*: keeping `per` with corrected docs and rejecting `Batch` with `by` (leaves two meanings of `Per`). Free now; after merge it needs `token_renames.rs` entries.
6. **One spelling for "this creature can't block"** (third review at `cb31dcb94`, Q1 → a, taken headless, for review). `Restriction::CantBlock` over a `StaticScope` says who can't block; `BlockRestriction` is only for which attackers (a real predicate). This branch created the overlap, so the doc comment lands here; moving the existing empty-predicate cards is deferred. *Passed over*: moving them here (changes shipped cards' tokens, needs pinned-pilot work); leaving both spellings unmarked.
7. **Fifth concept review (at `25de8be31`), questions unanswered, recommended answers taken headless, for review.** (a) The cast's CR 401.5 exposure boundary lives in the in-flight rules operation, not in a list of action variants. *Passed over*: adding `SelectCard` to the variant list (it would also conceal around ordinary card selections such as sacrifice choices). (b) Academy shows the scoped block prohibition with its source, from the same layered rule as legal block offers; the MTG-649 spelling migration comes into this branch if the token/checkpoint contract is preserved. (c) Share only the hand-size read between `LayerCount` and `EffectValue`; the layer interpreter keeps its restricted input set. *Passed over*: folding `EffectValue` into layers (admits resolution-only inputs like targets and X).
8. **Sixth concept review (at `9f24b1236`), questions unanswered, recommended answers taken headless, for review.** (a) The new library top is first shown at the first resolution prompt after the last enclosing announcement is paid: a mana activation's concealment ends when its costs are paid, before `ManaChoice` or any resolution effect; a nested activation ends only its own boundary. *Passed over*: closing at `ChooseMode` or after bonuses (hides information the player is owed before choosing), or right after the sacrifice (too early if a replacement or cost choice still needs input). (b) A loyalty ability has one combined signed loyalty cost (printed symbol + continuous modifiers + same-source additional loyalty costs), stored once locked so forks, the stack record and loyalty-activation triggers read the paid value. *Passed over*: netting only the completion event (still rejects affordable activations and emits separate counter events replacements can see).
9. **Seventh concept review (at `143d6edb6`, `scratch/concept-review.html`), questions unanswered, recommended answers taken headless, for review.** (a) A revealed library object expires at the completed real shuffle or reorder (CR 701.20d, 401.5–6), not at the next decision, so later instructions and exact object checks see it gone even while the card stays hidden. (b) The next offer and an exact replay both bind the fresh public appearance once the enclosing announcement permits; hypothetical placements (determinization, exact-world materialization, search sampling) keep the appearance the viewer already knows. *Passed over*: refreshing only at the next decision (fixes the displayed top, leaves the old object live below it); retiring on every in-place library mutation (changes viewer ids during sampling).
10. **Risk held**: if a Pass 3 primitive stalls, its example becomes a `needs` row and its card waits; the ledger never waits on it.

## Done when

Derived from `.lf/wave/coverage/GOAL.md` (faithful rules, one exact authority, observable choices, real consumers) and the Task brief:

- `managym/tests/fixtures/cr_examples.jsonl` lists all 278 worked examples from the 2026-11-06 Comprehensive Rules in CR order with zero vendored rules text, and every one of the 83 in-scope examples is classified as `tested`, `bug`, `needs`, or `out-of-scope` (zero `unreviewed` in scope).
- The ledger guard test passes and catches missing tests, wrong `#[ignore]` state, duplicate `(rule, n)`, or `unreviewed` rows inside the reviewed sections.
- All 46 targeted in-scope examples have faithful tests; each passes in debug nextest, or has a small general fix landed here, or is `#[ignore = "MTG-<n>: …"]` with a filed bug Task (`status: "bug"`).
- Every newly authored card passes Scryfall shell conformance (`conformance_tests`), offline Scryfall/printing checks (`cards::scryfall`), and observability guards (`cards::observability`).
- Rebuilt Python extension, refreshed printings (`reprints.tsv`, `boosters.tsv`), Academy opening fixtures, and semantic conformance receipts agree with zero regressions in `test_pinned_pilot.py` and `scripts/public_api.py check`.
- The final report records counts per status, every first-run failure with fix or bug Task, and the missing-mechanics table grouped into ~3 mechanics per proposed follow-on Task.

## Acceptance check

```bash
# 1. Ledger guard + rules tests + shell conformance, then every card test root
#    (cards split into per-set test roots such as `h_l` and `observability` at sync `dfe52e83f`)
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml -p managym \
  --test rules_tests --test conformance_tests --test semantic_conformance_tests --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml -p managym-cards --test-threads 2

# 2. Focused ledger guard demo
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests -E 'test(cr_examples)' --test-threads 2

# 3. Formatting and lint across all three workspace crates
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
CARGO_BUILD_JOBS=2 cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings

# 4. Python extension + cross-consumer checks (after rebuilding cp313 extension)
uv run --no-sync python -m scripts.public_api check
uv run --no-sync --extra dev pytest tests/model/test_pinned_pilot.py \
  tests/academy/test_learn_setup.py tests/academy/test_choice_navigation.py -q
```

Expected result: all commands exit 0; the ledger guard verifies all 278 rows (all 83 in-scope resolved, 0 missing test names); `conformance_tests`, `scryfall`, `observability`, `semantic_conformance_tests`, `test_pinned_pilot.py`, and `public_api.py check` pass.

## Source of truth

- **CR example index**: `managym/tests/fixtures/cr_examples.jsonl` — one JSON object per line, sorted in CR order:
  ```json
  {"rule":"510.1c","n":1,"status":"tested","test":"rules::cr_510_combat_damage::cr_510_1c_elvish_regrower_damage_split","summary":"blocked attacker divides combat damage freely among blockers"}
  {"rule":"704.8","n":1,"status":"needs","needs":["undying"],"summary":"+1/+1 and -1/-1 counters cancel only after SBA checks death LKI"}
  {"rule":"608.2f","n":1,"status":"out-of-scope","reason":"multiplayer (simultaneous control gain across multiple opponents)","summary":"Blatant Thievery gains control of each opponent's target simultaneously"}
  ```
  Rules source: Wizards Comprehensive Rules effective 2026-11-06 (`MagicCompRules 20261106.txt`, downloaded to `/tmp/` during authoring, never committed). Verified parse: 278 `Example:` lines, 0 mid-line occurrences, 0 multi-paragraph continuations; 83 in MTG-588 scope (Parts 1: 34, 4: 1, 5: 8, 601–608: 37, 704: 3) and 195 outside MTG-588 scope (Parts 8–9: 44 `out-of-scope`; Parts 2, 3, 609–616, 700–703/705+: 151, split between `out-of-scope` where applicable and `unreviewed`).
- **Card & token definitions**: `managym/cards/src/<first_printing_set>.rs` and `managym/cards/src/tokens.rs`, exposed only through `managym_cards::catalog()` and `token_catalog()`.
- **Rules & card tests**: `managym/tests/rules/cr_<section>_*.rs` (for generic examples and multi-card rules scenarios) and `managym/cards/tests/cards/<set>.rs` (for single-card examples and card behavior witnesses).

## De-risking findings (verified against the codebase)

1. **Exact 83-example bijection** (verified by script against `MagicCompRules 20261106.txt` and `managym/tests/fixtures/scryfall_cards.json`):
   - **22 existing-card or generic tests**: `101.4#1`, `107.1b#1`, `107.4e#1`, `113.2a#1`, `113.6m#1` (`Reassembling Skeleton`), `118.12#1` (`Standstill`), `120.5#1` (`Lightning Bolt`), `510.1c#1` (`Elvish Regrower` + `Vampire Spawn` + `Helpful Hunter`), `601.2c#1`, `602.1a#1`, `603.2c#1`, `603.2e#1`, `603.2g#1`, `603.6b#1`, `603.7a#1`, `603.7a#2`, `603.7c#1`, `603.8#1`, `603.10a#1`, `605.2#1`, `605.4a#1`, `608.2d#1`.
   - **10 `tested` with 12 new real cards + 4 tokens using today's rules types**:
     - `107.1b#2`: `Viridian Joiner` (`mrd.rs`) — `Effect::AddMana { amount: EffectValue::SourcePower }` already exists (`managym/state/src/ability.rs:1055`, `managym/src/flow/layers.rs:563`).
     - `107.1b#3`: `Chameleon Colossus` (`mor.rs`) — `Keyword::Changeling`, `StaticAbility::Protection(Color::Black)`, `Modification::ModifyPt` with `SourcePower` already exist.
     - `111.3#1`: `Jade Mage` (`m12.rs`) + `token.saproling`.
     - `111.4#1`: `Dwarven Reinforcements` (`khm.rs`) + `token.dwarf_berserker` (`StaticAbility::Foretell` already exists at `managym/state/src/card.rs:1431`).
     - `111.4#2`: `Minsc, Beloved Ranger` (`afr.rs`) + `token.boo` (`SetBasePt { X, X }`, `AddSubtypes`, `sorcery_timing` already exist).
     - `111.11#1`: `Disa the Restless` (`m3c.rs`, new set module) + `Tarmogoyf` (`fut.rs`) + `token.tarmogoyf` (`LayerValue::GraveyardCardTypes` already exists at `managym/state/src/card.rs:1246`; `token.ajanis_pridemate` in `managym/cards/src/tokens.rs:85` establishes the exact pattern for predefined named card tokens). Note: Disa's first trigger ("put into your graveyard from anywhere other than the battlefield") needs a tiny `not_from_zone` or `exclude_zone: ZoneType::Battlefield` check beside `TriggerCondition::FromZone` (`managym/src/flow/triggers.rs:2218`).
     - `601.2h#1`: `Altar's Reap` (`isd.rs`) + `Thunderscape Familiar` (`pls.rs`).
     - `603.4#1`: `Felidar Sovereign` (`zen.rs`).
     - `607.4#1`: `Paradise Plume` (`tsp.rs`) — `AsEntersChoose(Color)`, `CardPredicate { chosen_color: true }`, and `AddOneColorManaValue { chosen_color: true }` all exist (`managym/src/flow/mana/tests/manual_payment.rs:1019–1030`).
     - `608.2b#1`: `Sorin's Thirst` (`m12.rs`).
   - **16 originally proposed examples with shared primitives**. Pass 3 classified two as `needs` after the Worms of the Earth dependency surfaced:
     - `101.2#1` + `608.3e#1`: `StaticAbility::PlayersCantPlayLands` (in `Game::can_play_land`, `managym/src/flow/play.rs:181`) and `StaticAbility::LandsCantEnterBattlefield` (in `proposed_event.rs` / `resolution.rs` per CR 608.3e), printed by `Worms of the Earth` (`drk.rs`), paired with `Dryad Arbor` (`fut.rs`, using existing `color_override` at `managym/state/src/card.rs:2306`) and existing `Clone`.
     - `111.12#1`: `Mimic Vat` (`som.rs`) — `ObjectSelector::ExiledWithSource`, `Effect::MayExileTriggeringWithSource`, `Effect::CreateTokenCopy` over arbitrary selectors (`managym/src/flow/resolution.rs:2414`), and `CreateDelayedTrigger` already exist; only needs returning prior `ExiledWithSource` cards to their owners' graveyards on imprint.
     - `113.12#1`: `Muraganda Petroglyphs` (`fut.rs`) + `Runeclaw Bear` (`m10.rs`) — needs `CardPredicate.no_abilities` (reads layered `Characteristics` in layer 7c).
     - `115.1a#1`: generic cycling trigger — `ActivatedAbilityDefinition.discard_source` already exists (`managym/state/src/card.rs:1088`); needs `KeywordAction::Cycle` emitted on cycling activation so a triggered ability can fire when cycled.
     - `115.7e#1`: `Arc Trail` (`som.rs`, uses existing `TargetRelation::DistinctFromEarlier` at `managym/state/src/ability.rs:2384`) + `Redirect` (`m11.rs`) + `Runeclaw Bear` + existing `Llanowar Elves` — `Game::next_retarget` ALREADY implements `may_keep: bool` and coupled swap completion (`managym/src/flow/retarget.rs:8–16, 256`); just expose `may_keep: bool` (`skip_serializing_if = "Not::not"`) on `Effect::ChangeTarget`.
     - `508.2a#1`, `509.3f#1`, `608.2k#1` (`Wall of Tears`, `sth.rs`): `TurnStep::EndOfCombat` (appended to `TurnStep` at `managym/state/src/ability.rs:813`) + `TriggerCondition::Blocks` and `TriggerCondition::BecomesBlocked`.
     - `509.1c#1`: `Restriction::BlocksEachCombat` wired into the existing coupled blocker solver (`managym/src/flow/block_requirements.rs`).
     - `601.3a#1`: `Void Winnower` (`bfz.rs`) + `Rolling Thunder` (`tmp.rs`, `TargetRequirement { max: ANY_NUMBER, division: Some(EffectValue::X) }` already exists at `managym/src/flow/target_authority_tests.rs:1509–1516`) — needs `CardPredicate.even_mana_value` + `StaticAbility::OpponentsCantCast(CardPredicate)` (with CR 601.3a X-spell legality check) + `StaticAbility::OpponentsCantBlock(CardPredicate)`.
     - `601.3e#2`: `Garruk's Horde` (`m12.rs`) + `Melek, Izzet Paragon` (`dgm.rs`) + `Giant Killer // Chop Down` (`eld.rs`) — `CastFromLibraryTop` already evaluates Adventure inset faces (`managym/src/flow/play.rs:366–375`), `InsetSpell::Adventure` and `CopyTriggeringObject` already exist; only needs `StaticAbility::RevealLibraryTop` (public top card, mirroring 4-line `LookAtLibraryTop` at `managym/src/flow/statics.rs:512, 660`).
     - `606.5#1`: `Carth the Lion` (`mh2.rs`) — needs `StaticAbility::LoyaltyAbilitiesCostAdditional(i32)` checked in loyalty legality & payment; its look-at-top-7 ability uses existing `Effect::LookAndSelect`.
     - `608.2i#1`: `Search Party Captain` (`mid.rs`) + existing `Bear Cub` — needs `StaticAbility::CostsLessPerCreatureAttackedThisTurn` reading existing `TurnState.attacks_this_turn` (`managym/src/flow/turn.rs:416–430`).
     - `608.2j#1`: generic — needs `CardPredicate.not_colors: Vec<Color>` (mirrors `not_card_types` / `not_subtypes` in `managym/state/src/predicate.rs:82, 105`).
     - `704.4#1`: `Maro` (`mir.rs`) — needs `LayerCount::CardsInHand` (mirrors existing `EffectValue::CardsInHand` at `managym/state/src/ability.rs:1109`).
   - **32 `needs`** (the 30 below plus `101.2#1` and `608.3e#1` from Pass 3; whole keyword mechanics or major subsystems, NOT built here; grouped into ~3 per follow-on Task in the report):
     - Keyword mechanics: `phyrexian mana` (`107.4f#1`), `flip cards` (`110.5c#1`), `retrace` (`111.4#3`), `haunt` (`113.6k#1`), `morph` (`118.12#2`, `601.3e#1`), `wither` (`120.4d#1`), `shadow` (`509.1b#1`), `bestow` (`601.3b#1`), `embalm` (`603.12#1`), `regeneration` (`608.2b#2`, plus `607.2i#1`), `multi-kicker` (`607.2i#1`), `undying` (`704.8#1`).
     - Major subsystems: `stack-continuous-effects` (`112.4#1`), `dynamic/board-dependent mana abilities` (`106.5#1`, `106.6#1`, `106.7#1` — payment search/direct cross-check contract in `managym/src/flow/mana/`), `draw replacement & non-mana cumulative upkeep` (`118.11#1`), `damage prevention shields & life-floor replacement` (`120.4d#2`), `game-loss replacement` (`400.6#1`, `704.7#1`), `additional upkeep steps` (`500.10#1`), `coupled attacker restrictions & requirements` (`508.1c#1`, `508.1d#1` — `combat_actions.rs:112` checks only single-creature `must_attack`, no coupled attacker solver exists), `multi-mode / kicked-mode spells` (`601.4#1`), `first-draw reveal static & linked reveal trigger` (`603.11#1`), `temporary ability-copying & linked exile pools` (`607.5#1`), `become-copy effects & per-ability-set entry choices` (`607.5a#1`, `607.5a#2`), `arbitrary-count targeting & resolution target ordering` (`608.2f#2`).
   - **5 `out-of-scope`**: `123.6b#1`, `123.6c#1–#3` (stickers); `608.2f#1` (Blatant Thievery, multiplayer).

2. **Observability guard constraint** (`managym/cards/tests/cards/observability.rs:3109`): every new `StaticAbility` or `AdditionalCost` variant MUST be printed by a real registered card and have a named directed behavior test in `managym/cards/tests/cards/<set>.rs`. The added variants are printed by `Carth the Lion`, `Garruk's Horde` and `Melek`, and `Void Winnower`.

3. **CR 111.4 unnamed token naming**: `managym/cards/src/tokens.rs` names unnamed tokens without `" Token"` (Scryfall's printed token name), whereas CR 111.4 #1 (`Dwarven Reinforcements`) requires `"Dwarf Berserker Token"`. Decided: `bug` row, ignored test, filed bug Task (concept review decision 2).

4. **Downstream fixtures shifted by new cards**: adding 27 cards shifts name-ordered `CardDefId`s in `default_content_pack()`. Verified from recent card PRs (`ac2b7d6bb`, `5ea45c0b6`) that we must refresh:
   - `managym/tests/fixtures/scryfall_cards.json` (`scripts/refresh_card_fixture.py`)
   - `managym/cards/src/reprints.tsv` and `managym/cards/src/boosters.tsv` (`scripts/cards/refresh_printings.py /tmp/default-cards.jsonl.gz`)
   - Academy opening fixtures (`scripts/refresh_academy_fixtures.py`)
   - Active semantic conformance receipts (`conformance/semantic-kernel-w17-v6/evidence-interchangeable-v1.json` + `conformance/authored-match-parity-w17-v2/` + `conformance/authored_match_parity.py`)
   - Verify `tests/model/test_pinned_pilot.py` (binds by key; must pass without re-recording unless a token/column changes) and `scripts/public_api.py check`.

## Affected surfaces and consumers

- `managym/README.md` (`### Comprehensive Rules example ledger`) and `managym/cards/tests/cards/README.md` (user/contributor docs for the ledger and test-path contract, written ahead of implementation)
- `managym/tests/fixtures/cr_examples.jsonl` (new source of truth for CR examples)
- `managym/tests/rules/` (`cr_examples_ledger.rs` guard + `cr_<section>_*.rs` test modules registered in `mod.rs`)
- `managym/state/src/` (`ability.rs`, `card.rs`, `predicate.rs`) and `managym/src/flow/` (`play.rs`, `statics.rs`, `triggers.rs`, `resolution.rs`, `proposed_event.rs`, `block_requirements.rs`, `combat_actions.rs`, `layers.rs`) + `managym/src/agent/` (`ability_description.rs`, `observation.rs`, `observation_encoder.rs`, `record_vocabulary.rs`) for the small Pass 3 primitives
- `managym/cards/src/` (1 new set module `m3c.rs`, 22 existing set modules, `tokens.rs`, `lib.rs`, `reprints.tsv`, `boosters.tsv`)
- `managym/cards/tests/` (`cards.rs`, `cards/<set>.rs`, `cards/observability.rs`)
- `managym/tests/fixtures/scryfall_cards.json`
- `managym/academy/fixtures/*-opening-v1.json`
- `conformance/semantic-kernel-w17-v6/` and `conformance/authored_match_parity.py`
- Python extension (`managym/_managym.*.so`), verified via `test_pinned_pilot.py`, `test_learn_setup.py`, `test_choice_navigation.py`, and `scripts/public_api.py check`

## Absent and error states

- **Ledger guard (`cr_examples_ledger.rs`)**: fails with the exact `(rule, n)` and reason if:
  - any line is malformed JSON or missing `rule`, `n`, `status`, or `summary`;
  - `(rule, n)` is duplicated, out of CR order, or total count != 278;
  - any summary starts with `"Example:"` or looks like vendored CR text;
  - any `tested` row lacks `test`, points to a missing file/function, or points to an `#[ignore]`d test;
  - any `bug` row lacks `test`, or its test is missing or lacks `#[ignore = "MTG-<digits>: …"]`;
  - any `needs` row lacks a nonempty slug list, or any `out-of-scope` row lacks `reason`;
  - any `unreviewed` row falls inside the guard's reviewed-section list;
  - the count differs from 278, with a message naming the rules edition (effective 2026-11-06).
- **Card definitions**: missing Scryfall fixture row fails `conformance_tests`; duplicate/malformed Scryfall UUID or unsorted `reprints.tsv`/`boosters.tsv` fails `cards::scryfall`; unmapped rules-type variant fails `cards::observability` at compile time or test time.
- **RevealLibraryTop**: when library is empty, exposes nothing; when non-empty, both viewers observe the top card and hidden-world samplers pin that known top card instead of resampling it.

## Operational boundary

- **Build & test limits**: always validate in debug with `CARGO_BUILD_JOBS=2` and `--test-threads 2`. Every new test must complete in < 1s (well under CI's 5-minute nextest timeout).
- **Offline CI**: all tests and the ledger guard run completely offline; Scryfall bulk data (`/tmp/default-cards.jsonl.gz`) and the Wizards CR text (`/tmp/MagicCompRules_20261106.txt`) stay strictly in `/tmp/` and are never committed or read by tests.
- **Memory/perf ceilings**: keep `Game`/`GameState` within existing inline `size_of` assertions in `managym/src/flow/game.rs`; no hot-path regressions on boards without the new static abilities.

## Security and privacy

- No auth, credentials, secrets, telemetry, or untrusted input paths change; `lf security-review` is not required.
- Viewer-safety invariant: `StaticAbility::RevealLibraryTop` reveals only the top card of the controller's library (matching printed text "Play with the top card of your library revealed"), keeping all deeper library cards and hidden hands private; verified by `cards::observability` viewer-safety checks.

## Exclusions

- **Missing keyword mechanics and major subsystems (32 rows in `needs`)**: documented in the report with unlocked rows and proposed groups of about three per follow-on Task.
- **Serial Tasks 2 & 3 sections** (Parts 2, 3, 609–616, 700–703/705+): listed in the ledger (as `unreviewed`, or `out-of-scope` for multiplayer/casual/procedure) but tests are not written in MTG-588.
- **Content hashes and CR refresh tooling** (Vision D): excluded.
- **Engine Budget baseline re-recording**: not planned unless a benchmark digest legitimately moves from catalog-id shifts (checked in Pass 4).

## What goes

- The per-assignment trigger event becomes a completed blocker declaration. The unused generic cycling keyword action is retired. Card-specific cycling uses `YouCycleThis`.

## Passes

### Pass 1 — Ledger, guard, and 22 scenarios shipped in `8f51a9ad1` (21 pass, one tracked bug)

CR 603.8 #1 exposed a missed state trigger during discard then draw.
[MTG-611](https://linear.app/loopflow/issue/MTG-611/detect-state-triggers-during-resolution-under-cr-6038)
tracks the ignored test. The state-trigger contrast in CR 704.4 #1 must stay
in the Maro scenario and may reproduce the same bug.

### Pass 2 — Added 12 cards and four tokens in `548bf3144` (nine examples pass, CR 111.4 #1 tracked by MTG-612)

The Scryfall bulk file is at `/tmp/default-cards.jsonl.gz`. The sixteen
remaining cards' debut-set records are in `/tmp/mtg588-pass3-printings.json`,
keyed by Scryfall name. Pass 2 first-run findings are in `scratch/report.md`.

### Pass 3 — Shared primitives, 15 cards and 14 scenarios in `e23030794`

CR 704.4 #1 reproduced MTG-611. The Maro survival check passes independently.
CR 101.2 #1 and CR 608.3e #1 need both land prohibitions and the ordered
optional upkeep payment for a complete Worms of the Earth. Pass 4's report
should include those two dependencies. Seven existing typecycling abilities
now identify their cycling activations in the token catalog, so run the
pinned-pilot check before recording any new evidence.

### Pass 4 — Catalog and consumer refresh in `1dad49449`, `f336d01fb` and `2b2009df2`

Rebuilt CPython 3.13, verified the Scryfall fixture, refreshed printings and
Academy openings, and recorded current semantic-kernel, authority and parity
receipts. The report gives the verification results, coverage counts,
first-run failures, and proposed follow-on Tasks.

### Pass 5 — As-built concept review fixes in `95a7841ba`

Block occurrence counts, exhaustive ability predicates, library-top visibility, cycling vocabulary retirement, and ledger corrections. The review choices are in [questions 13–14](questions.md).

### Pass 6 — Counterpart predicates for block triggers, mirror binding regression, departed ability check, and cycling token cleanup in `28c903194`

### Pass 7 — Comprehensive Rules citations for nine rules entries and a corrected Vampire Interloper comment (`3e604c8b7`)

### Pass 8 — Reuse cast choices, spell costs, the layered blocker board, and library reveal bookkeeping (`921686cfe`)

### Pass 9 — Composed predicate sync (`7cb033f69`), source-relative X checks, CR 401.5–6 library exposure, and completed CR 601.3e casts (`f0096d010`)

### Pass 10 — Rules-operation concealment, sourced block prohibitions, locked loyalty and shared hand size in `fbe89588d`

### Pass 11 — Mana exposure at paid costs and one combined loyalty cost in `1d5c7ea7c`

### Pass 12 — Retire revealed library objects at real shuffles and reorders (next)

Seventh review finding 1, reproduced at `143d6edb6`: Melek keeps the defender's top public; Bribery searches, finds nothing, shuffles. In a five-card library at seed 1 the same physical card returns to top and both viewers still see viewer id 26 with no new reveal; at seed 3 a different card is revealed (id 22) but the old exact object stays live below the top. Cause: `Game::shuffle_library` (`managym/src/flow/zones.rs:188`) only forgets order; retirement/renewal (`knowledge.rs` `renew_top`, `game.rs:766` `renew_library_top`) runs only on the reveal-then-shuffle event path (`proposed_event.rs:1275`). Deliver:

- At each actual rules shuffle or ordered placement (ordinary shuffle, Bribery-style search-then-shuffle, scry/surveil/order-library reorders): retire the affected revealed appearances in place (existing generation + viewer-id transition), keep physical cards and final ranks, then apply positional knowledge changes; the existing announcement boundary then exposes the resulting top, even when it is the same physical card. No scan or allocation when no reveal is active.
- Leave hypothetical placements (`selection_sampling.rs:432`, determinization, exact-world materialization) untouched.
- Rollback restores original identities and knowledge; an exact fork from before the shuffle reproduces the new appearance and exactly one reveal event.
- Witnesses (in `managym/cards/tests/cards/dgm.rs` or the existing library-top test home): same card returns to top → fresh id, one reveal; another card reaches top → old object retired below, new top public; reveal static still active through a scry reorder; a shuffle inside an enclosing announcement stays hidden until cast; a no-permutation search sample keeps the viewer's ids; a new top cast offer binds the fresh object; a stale Command fails at the frame boundary.
- Re-check active semantic/parity receipts and Academy fixtures for moved digests; keep historical receipts.

Teaches: whether reveal lifetime is now fully owned by rules transitions. If an eighth review raises yet another library-top boundary, defer it to the follow-on Task rather than iterate again.

## Deferred findings

- Library-top concealment boundaries beyond Pass 12 (any eighth-review finding there) belong in a follow-on Task.
- **CR 111.4 token-name derivation** (concept review finding 4): unnamed tokens should derive their name from subtypes + "Token"; only named tokens (Boo, Tarmogoyf, Ajani's Pridemate, Marit Lage) store one, and the Scryfall check compares printed names separately. ~50 token names change and they feed the naming vocabulary checkpoints record, so it needs `token_renames.rs` handling and a pinned-pilot check. Filed as the bug Task named on the ignored 111.4 #1 test.
- **Unify `LayerCount` and `EffectValue`** beyond the shared hand-size read of Pass 10: needs a review of which values are safe inside layer evaluation.
- **Convert existing actor-in-name statics** (`OpponentsCastOnlyFromHand`, `PlayersCantGainLife`, `OpponentsEnterTapped`) to the field shape of decision 1; token renames, own change.
- **`colors_any` onto `ColorMask`** (note B): no token rename (serializes as names); needs a check that no definition relies on color order or repeats.
- **Printless rules types** (note D): `YouCycleThis`, `BecomesBlocked` and `Restriction::BlocksEachCombat` have hand-registered tokens in `record_vocabulary.rs`; the first card printing each removes its hand entry.
- **Remaining third-review notes**: a bound block member carries one id, so "the blocker deals damage to it" needs a second when a card needs it; `even_mana_value` cannot say odd; CR 509.3a–d triggers from effects that force a creature to block or put it onto the battlefield blocking are unmodeled (fifth review: file a Task for these block-event producers) (they must also distinguish blocked-by-a-creature from blocked-by-an-effect) (revisit the `!blockers.is_empty()` filter where `tick.rs` builds `BlocksAssigned`).
- **Block-event producers**: forced blocks and creatures put onto the battlefield blocking need their own occurrences distinguishing blocked-by-a-creature from blocked-by-an-effect (sixth review: separate outcome).
- **Missing mechanics** (32 `needs` rows): grouped ~3 per follow-on Task in the report; the Task conversation files them.
