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

## 3. Concept review 4 (`1a0586929`, read at `a4a62127d`)

Reviews 1–3 (R1–R8, N1–N6, M1, M2) are fixed; review 4 confirms `ProspectiveEntry` answers every replacement filter and the defender question, and M2's single count. 82 targeted debug tests passed at `a4a62127d`. Two in-scope findings, queued as Pass 11:

- **P1 Own entry replacements bypass the view (latent bug).** `proposed_event.rs::printed_entry_replacements` (~1855) returns the printed face's replacements unless a `layer_board().land_type_overwrites` predicate matches — a Blood Moon-shaped list built only for this caller (`layers.rs` ~1099, 1284-1293, 1403; `statics.rs` ~480, 815). An `All`-scoped `LoseAllAbilities` (Humility style) is ignored: a creature with `EntersWithCounters` still gets its counters (CR 614.12, 613.1f). Fix: rename to `own_entry_replacements`; return none when the view's `characteristics().abilities_lost`; replace `land_type_overwrites` with a board flag `removes_abilities` (any live `All`-scoped plan that removes abilities: `LandType` overwrite or `LoseAllAbilities`) used only to keep the clone off ordinary boards. Witness: keep `tla.rs::zhao_removes_dark_depths_ice_counter_ability_before_entry` (its layer-6 control must still pass) and add a test in `tla.rs` that injects an `All`-scoped ability loss beside an `EntersWithCounters` creature (no printed witness; review recommended landing it anyway).
- **P2 One view per entry.** `entry_question` (~1613), `enter_attacking_choice` (~1688), the copy decision (~1792) and `zone_move_replacements` (~2261) each build a `ProspectiveEntry`, so an attacking Krothuss copy under Authority clones twice. Build one in `zone_move_replacements` and pass it to the per-member questions (rebuild only after an applied replacement changes the entry); correct the comment at ~2260.

Review 4 questions, taken as recommended: land P1 without a printed witness; if the entry-filter perf shape shows the clone, replace it with a hypothetical-row layer evaluation in this Task.

## 4. Remaining passes

Done: sync onto `b3c40ef4d` (`1da8fc835`); Pass 8 N1/N2/N3/N5/N6 (`0b28d596b`, `5acbba123`, `f815144f3`); Pass 9 N4 (`eea5c6e2c`); gates at `ac4354565` (extension, Academy fixtures, pinned pilot, text observation 113, choice navigation 8, `public_api.py check`).

**Pass 10 — DONE `7b209adc0`, fixtures `711fbd60b`:** `ProspectiveEntry` is the one CR 614.12 view (lazy clone per discovery round, only when a filter or the defender question asks); printed-face `entry_matches_predicate` deleted; Airship/Authority test in kld.rs (h_l root). Academy count only on the Rail; pending reads "N still to sacrifice." Gates: 356 targeted debug tests (vow, kld, observability, enter/tapped/manifest/meld/copy, cr_614/305/508), extension rebuilt, text observation 122, choice navigation 8, pinned pilot, `public_api.py check`. Deferred to CI: `bench_steps` timing/digest (Engine Budget compares on one runner), `prompt.test.ts`, Playwright.

**Pass 11 — DONE `117cd8ab7`:** P1 `own_entry_replacements` reads the view (`abilities_lost`), gated by the `removes_abilities` board flag that replaced `land_type_overwrites`; `tla.rs::ability_loss_over_all_creatures_removes_an_entering_counter_replacement` (Mossborn Hydra under an injected All-scoped loss) plus Zhao's layer-6 control pass. P2 one view per `member_question` round, shared by discovery, the as-enters question and the attacking defender question. Gates: 120 cards (tla/h_l/vow), 28 rules, 58 engine lib debug tests; extension rebuilt; pinned pilot; `public_api.py check`. Academy fixtures not refreshed (no entry under ability loss in them); fixture tests and Engine Budget deferred to CI.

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

7. **Entry filters clone the game (`ProspectiveEntry`)**: compact recipe with Authority of the Consuls or Zhao, the Moon Slayer (conqueror) plus `N` entering creatures/nonbasic lands at `4,8,16`; count clones per entry. `bench_steps` (TLA Allies mirror) has no such filter, so Engine Budget cannot see this cost. If it shows, swap the clone for a hypothetical installed-row layer evaluation.

---

## Deferred findings

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away; review 2 reproduced it on two forks and asks for it here. Kept deferred (marked for ship-review): it is an engine-wide timing change (capture after committed instructions/simultaneous batches in `decision.rs::run_payment_frame`, `advance_event_batch`, `check_state_triggers`; preserve across choices, exact restore and grant loss; place at next priority) that needs a second card to witness; its own Task.
- **Mode admission for 3+ mutually distinct target clauses.** No printed card here; Markov's two clauses work. One short-circuit completion check in `play.rs::clause_has_targets` / `triggers.rs::relations_admit`.
- **Circle's linked predicate in a continuous scope.** `layers.rs::Eval::predicate_source` passes an empty linked lookup; no card uses it in a scope. Acquired-Circle witness also deferred.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.
