# MTG-578 Plan: VOW 2 — Blood Tokens and Vampires (45 cards)

Base commit: `9187912abdf70ab362b119a8ee2c5ef0067d0d84`
Parent scope: `MTG-576` (Innistrad: Crimson Vow closure, Wave 1 beside `MTG-577` VOW 1: day/night, werewolves and wolves).
Set ledger: none exists yet for `vow` (`.lf/wave/coverage/research/standard-2026-11/sets/` holds post-rotation Standard sets; VOW was scoped directly into `MTG-577`–`MTG-582`).
Target files: `managym/cards/src/vow.rs`, `managym/cards/src/tokens.rs`, `managym/cards/tests/cards/vow.rs` (mounted in `managym/cards/tests/cards.rs`).
Boundary: touches no spell-casting or turn-structure code.

---

## 1. Status

All 45 cards are defined and tested (slices 1–6 below); branch-wide gates passed at `65ebffbf8`. The ten primitives the cards needed are recorded in the slice lines; their design detail is in the commits. Tokens added: `token.blood`, `token.vampire_1_1_wb_lifelink`, `token.insect_1_1_g` (main's `de8bb6ae5` renames unnamed tokens by subtype, so their printed-name assertions change on sync).

## 2. Finished slices

### Slice 1 — DONE `81082dd31`: `token.blood`, `SacrificeCost::count`, sacrifice feasibility on graveyard/hand abilities; Falkenrath Forebear, Restless Bloodseeker (6 tests in `cards/tests/cards/vow.rs`, fixture rows appended).
- Findings for later slices: (a) `observability::every_token_is_referenced_by_its_creator…` fails for a token no card creates, so add `token.vampire_1_1_wb_lifelink` with Edgar (Slice 4) and `token.insect_1_1_g` with Old Rutstein (Slice 6), not earlier. (b) A permanent that only *taps* for mana may tap and then be sacrificed (CR 601.2g–h); only a sacrifice-itself mana ability conflicts with a sacrifice cost, and the existing model already encodes that. (c) Identical Blood tokens collapse to one interchangeable `SelectCard` offer; tests pick the offered representative. (d) `cargo fmt --all` reformats unrelated files on this toolchain; revert hunks outside the slice.

### Slice 2 — DONE `e0efa522f`: `Effect::Move { attacking }` + `EventBinding::Moved { attacking }` and `CreateTokenCopy { tapped_and_attacking }` through `enter_attacking_choice`; granted state triggers in `check_state_triggers` (occurrence identity = index + grant key + program); `Effect::Reveal` publishes any revealed library card by owner and binds `CardsThisWay`; Olivia, Crimson Bride and Runo Stromkirk // Krothuss.
- Findings for later slices: (a) "If a [card] is revealed this way" is `Reveal { Selected }` then `If { CardsThisWayMatch(..) }` inside `SelectCards`; no new condition needed. (b) New execution text `bind moved attacking` registered in `EXECUTION_TEXT` (runtime token; check pinned pilot in CI). (c) Move/CreateTokenCopy literals across sets gained `attacking: false` / `tapped_and_attacking: false`.

### Slice 3 — DONE `83b3beb27`: `GameEvent::PermanentTransformed` + `TriggerCondition::Transforms`, `AttackSize::Exact`, `DamageRecipientFilter::Permanent` (live or LKI; binds the damaged permanent as `Triggering`), `TargetRequirement::max_mana_value` in `target_fits_clause`; Alluring Suitor // Deadly Dancer, Vampire Slayer, Dominating Vampire (7 tests).
- Findings for later slices: (a) `Game::transform_permanent` called directly from a test followed by `scenario_refresh_priority` does not process events; transform through a real action (attack, activation) when a test needs the transform trigger. (b) `five_color_setup` floats 4 of each color, so assert mana deltas or reset the pool. (c) `DamageRecipientFilter` lost `Copy` (it now boxes a `TriggerSubject`).

### Slice 4 — DONE `d203e0bd1`: `Condition::AttachedMatches` (layers + statics), `CardPredicate::exiled_with_source_name` (answered only by cast triggers, which now carry their `AbilitySet` through `collect_occurrences`/`trigger_condition_fires`), `EffectValue::DistinctKeywords { of, listed }`, `CounterKind::Bloodline`, and `RemoveAllCounters { from, kind: Option<CounterKind> }` in place of a new `RemoveCountersOfKind` variant; `token.vampire_1_1_wb_lifelink`; Gift of Fangs, Circle of Confinement, Odric, Edgar // Coffin (8 tests).
- Findings for later slices: (a) `Keywords` now deserializes (needed inside `EffectValue`). (b) Opponent casts in tests need a one-color exact pool, or generic payment stops at a spend choice. (c) Not covered by a test: Edgar returning under its owner after being stolen, and Circle's linked set for a granted (acquired) copy of its trigger.

### Slice 5 — DONE `695acb378`: 18 Blood makers and sacrifice payoffs composed from existing types (Syphon Essence … Vampires' Vengeance), 13 tests. Findings: multi-target returns use `ObjectSelector::Targets` (not `Target`); conformance compares fixture `keywords` with printed keywords, so a card that only *mentions* keywords (Odric) gets `[]` in its fixture row. Assumptions in `scratch/questions.md`.

### Slice 6 — CARDS DONE `0cd99e433`, `2dcbdf50c`: 16 Vampire payoffs and DFCs (Voldaren Epicure … Wedding Invitation) + `token.insect_1_1_g`, 21 tests; vow::/observability::/scryfall:: 169/169. Findings: floating mana empties between steps, so tests refloat where they pay; a mana ability (Voldaren Estate) is offered only while paying, so its restriction is tested through castability.
- Branch-wide gates DONE: extension rebuilt at 65ebffbf8; Academy fixtures refreshed; pinned pilot/vocabulary/admission/learn-setup 35 passed (no drift); conformance_tests 2/2; tour written.
- Cost-field refactor is MTG-543 Pass 11's (steer 2026-12-01); this branch keeps current cost fields and rebases if it lands second.

## 3. Concept review (cf0295722, branch 5e09a7cc1..b8249240c, main inspected at 8d59f4837)

Passed: Blood payment rules and fork/stale-Command determinism for Forebear; Voldaren Estate restricted mana end to end; Alluring Suitor / Deadly Dancer; Edgar's bloodline removal; Gift of Fangs, Circle and Dominating Vampire on printed examples; Vampire Slayer's printed filter. Debug conformance, rules, VOW, observability, Scryfall and pinned-pilot/Academy Python checks passed.

Failed, each queued below by substance (reproductions in `scratch/concept-review.html`):

- **R1 Markov Retribution mode admission (crash).** One creature, no opponent creatures: native offers damage/both; stepping raises `AgentError("no legal targets")`, a bound Command panics in `decision_surface.rs::apply_search_action`. `legal_spell_modes` checks clauses separately and ignores `TargetRelation::DistinctFromEarlier`. Also the first damage clause should be "target Vampire you control" as printed.
- **R2 Olivia's granted exile follows the creature.** The granted trigger uses `This`, so an exile trigger on the stack follows the Ogre into the graveyard. Use `ExactSource`. Occurrence identity in `triggers.rs::state_trigger_waiting` gives every grant index 0 and compares cloned effect vectors, so two same-effect inherited slots suppress each other; identify by source appearance + ability origin (inherited slot). `ability_description.rs::trigger_description` calls the inline effect a delayed ability; describe it from the recorded origin.
- **R3 Noncreature copy enters attacking.** Krothuss copying an animated Sanguine Statuette offers a defender and leaves a noncreature `attacking=true`. Decide with the entering permanent's effective characteristics in `proposed_event.rs::enter_attacking_choice`, and guard combat membership in `zones.rs` by the same rule (VOW release notes: a noncreature copy stays out of combat).
- **R4 Odric misses qualified hexproof.** Knight of Grace (first strike + hexproof from black) yields one Blood instead of two. Count listed keyword families from the effective view including `HexproofFrom` statics, one calculation shared by `resolution.rs::effect_value` and `layers.rs`; Grace + Malice still count hexproof once.
- **R5 Reveal publishes a private offset (privacy).** `SelectCards(LibraryTop(2))` revealing only the second card writes public position `{1: Craw Wurm}`. `Reveal` should publish identity, and a public position only when the instruction names one (Runo's single top card). Exercise Loyal Tutor's search/reveal/shuffle/top too; check opponent observation and sampling.
- **R6 Sacrifice progress not shown; quadratic choice check.** Successive Forebear prompts don't say how many sacrifices remain; project `CostComponent::Sacrifice.count` into the continuation and text like a counter payment's remainder, reading every reserved object from the receipt (keep scalar `reserved_sacrifice` compatible). `mana.rs::sacrifice_payment_choices` does N×(N−1) inspection for N plain Blood tokens; classify competing sources once per payment position.
- **R7 Card cleanups.** `voldaren_bloodcaster`'s two death slots → one `TriggerSubject::ThisOr` (as Arahbo in fdn). Anje's entry trigger the same way under `OnceEachTurn`. Consolidate `create_blood`/`create_bloods` on the counted token constructor.
- **R8 Circle's linked predicate** is only intercepted at the outer predicate of cast triggers. Main's `8a44f87b9` composed source-relative predicates; on sync, move `exiled_with_source_name` into main's `SourceRelation` evaluator with the source's linked ability set (nested predicates included). Test two Circles with different exiles.

## 4. Remaining passes

**Sync (next loop step).** Rebase onto main (`8d59f4837`+): per-set crates (`managym/cards/sets/vow/src/lib.rs` paths `../../../src/vow.rs`), `8dac75d0f` inherited trigger programs/placement (touches R2's area), `8a44f87b9` source relations (R8), `de8bb6ae5` token names (update Blood/Insect/Vampire name assertions). VOW 1 (`MTG-577`) has not landed on main as of 8d59f4837; if it lands first, reconcile `PermanentTransformed`/`Transforms` and regenerate fixtures.

**Pass 7 — review fixes (one implement pass).** R1, R2 (ExactSource + occurrence identity + description), R3, R4, R5, R7, R8, and R6's remaining-count projection. Each fix gets the directed test the review names (Markov at one- and two-creature roots from clones, every admitted offer executes; countered Olivia exile retriggers; Ogre/animated-artifact copy with one and two defenders; Grace alone and Grace+Malice; LibraryTop(2) reveal of the second card; restored second Forebear choice). Then rebuild the extension, refresh Academy fixtures, rerun pinned pilot. Teaches whether the sync left the trigger and predicate areas coherent.
- Choice marked for ship-review: R6's remaining count rides the existing continuation fact that counter payments use for their remainder (alternative: a new sacrifice-specific field; passed over to keep one representation).
- Choice: R1 filters the existing mode enumeration by a first-witness completeness check, preserving offer order where all three modes work.

**card-perf.** Section 5 shapes; measure R6's quadratic `sacrifice_payment_choices` at 4/8/16 Blood tokens and fix there if it shows.

## 5. Large-board stress shapes for `card-perf`

When `card-perf` runs `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml`, run these existing states plus compact VOW recipes at sizes `4,8,16` (checking linear `calls`, `states`, and retired instructions):

1. **Blood token flood & multi-sacrifice payment (`duplicate-tokens`, plus compact VOW recipe with `N` Blood tokens, `N` cards in hand, `Restless Bloodseeker` on board, and `Falkenrath Forebear` in graveyard):**
   - Exercises `actions`, `step:activate`, `observe`, `clone`: verifies `priority_activate_ability_actions`, `priority_card_ability_actions`, and `sacrifice_activation_possible` (`count: 2`) do not scale quadratically/exponentially with `N` Blood tokens or `N` hand cards.
2. **Blood sacrifice & Vampire ETB trigger fanout (`triggers`, `collector-food`, plus compact VOW recipe with `N` copies of `Gluttonous Guest` + `Blood Hypnotist` + `Sanguine Statuette` + `Voldaren Bloodcaster` + `Welcoming Vampire` on Blood creation/sacrifice):**
   - Exercises `triggers`, `step:resolve`, `observe`: verifies `EventKind::PermanentSacrificed`, `OnceEachTurn` suppression, and Blood-count intervening-if checks stay linear.
3. **Granted state triggers & Aura/tribal layer rebuilds (`diverse-statics`, `attachments`, plus compact VOW recipe with `N` creatures reanimated by `Olivia, Crimson Bride`, `N` `Gift of Fangs`, `Edgar, Charmed Groom`, and `Bloodsworn Knight`):**
   - Exercises `characteristics`, `step:resolve`, `clone`: verifies `check_state_triggers` over granted `TriggerCondition::State` abilities and `Condition::AttachedMatches` CR 613.8 dependency sorting stay linear.
4. **Graveyard activation & dynamic target MV enumeration (`graveyard-routes`, plus compact VOW recipe with `N` `Falkenrath Forebear` in graveyard + `N` Blood tokens, and `Dominating Vampire` entering beside `N` Vampires against `N` opponent creatures):**
   - Exercises `actions`, `step:resolve`: verifies graveyard multi-sacrifice feasibility and `TargetRequirement::max_mana_value` candidate filtering stay linear.
5. **Restricted Vampire mana & Vampire cost-reduced activation (`restricted-filter`, `diverse-mana`, plus compact VOW recipe with `N` `Voldaren Estate` + `N` Vampires + Vampire/non-Vampire hand):**
   - Exercises `actions`, `step:cast`, `step:activate`: verifies `ManaRestriction::spell(["Vampire"])` + `life_cost: 1` + `cost_reduction_per` payment search stays linear.
6. **Multi-attacker copy/reanimation combat (`choices`, plus compact VOW recipe with `Krothuss, Lord of the Deep` + `N` attacking Krakens/Vampires + `Olivia, Crimson Bride` + `Alluring Suitor` vs opponent with planeswalker):**
   - Exercises `step:attack`, `step:choice`, `step:resolve`: verifies `Decision::EnterAttacking`, simultaneous `CreateTokenCopy { tapped_and_attacking: true }`, and `AttackSize::Exact(2)` trigger matching stay linear.

---

## Deferred findings

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away. Fix: capture state triggers at committed instruction boundaries in `advance_event_batch`/`run_frame`, placement at the next priority window. Engine-wide timing change for a rare line; own Task.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.
- Untested: Edgar returning under its owner after being stolen; Circle's link for a granted copy of its trigger; Old Rutstein land-creature case (no such card defined).
