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

## 3. Concept review 2 (`5c11abb02`, rules at `5fa4040bd`, main inspected at `b47534d91`)

First review R1–R8 fixed in Pass 7 (`3788466e9`..`b9e5d1a20`); review 2 confirmed R1, R2, R4, R7, R8 and the R3/R5/R6 direct controls. Passed again: Estate manual/auto restricted spends, Markov printed modes, Odric qualified hexproof, two Circles, Forebear bound Commands and stale rejection. Reproductions in `scratch/concept-review.page.html`.

Review 2 findings, by substance:

- **N1 Nested selection publishes a private offset (privacy, before release).** Look at two, privately select Craw Wurm (2nd), then an inner optional selection of that one card, then reveal: opponent gets `known_library {1: Wurm}`; seeds 1–4 sample it second. The Pass 7 R5 rule ("publish when the selection has one selected and nothing unselected") is wrong: a one-card pool can come from anywhere. Fix: the *instruction* names the position it discloses (Runo's `LibraryTop(1)`; Loyal Tutor's later public top placement establishes its own); carry that through suspended/nested selections in `decision.rs::finish_card_selection`, `EffectFrame::select_scope`, `resolution.rs::Reveal`; fix `Effect::Reveal` docs. Academy `decision_context.rs` / `board/prompt.ts` call Runo's private look "revealed cards" before consent; distinguish the look from a reveal. Test: reveal and decline forks; opponent observation and sampled position.
- **N2 VOW booster admission (bug).** All 45 new keys are in `set_cards("vow")` but none in `Limited.of_boosters(["vow"])`: 39 Swamp + 1 Voldaren Epicure reports `format_card`. Restore booster and reprint rows for the 45 cards (`boosters.tsv`, `reprints.tsv`) from Scryfall printing data (`scripts/cards/refresh_printings.py`, or appended rows from per-card Scryfall reads if the bulk file is too heavy); add a test that VOW booster membership includes them.
- **N3 Sacrifice remainder hijacks `mode` (my R6 choice).** Forebear exposes `chosen_mode=2` then `1`; `text_observation.py` prints "Chosen mode: 3/2"; Academy `LOOK_AND_SELECT` calls the Blood "revealed cards"; `Rail.svelte` shows no count. Fix: derive the remainder once from `Payment`, keep `mode` as the real announced mode, project the remainder through main's shared continuation builder (`cbb1bee01`, arrives with sync) into viewer-safe instruction text and a payment fact with its own meaning (append-only; v11 stored inputs keep reading). Drop the duplicated remainder test in `continuation.rs` vs `effect_execution.rs`. Check text and rail on both stops and on reconnect.
- **N4 Defender choice ignores static animation (my R3 choice).** All artifacts 3/3 + Krothuss copying Sanguine Statuette opposite Ajani: copy enters as a creature, not attacking, no defender choice. `enter_attacking_choice` and `zones.rs::install_permanent` should share one prospective effective view (continuous effects + entry replacements). Keep the temporary-animation negative control.
- **N5 Spell copy becoming a Blood token triggers Bloodcaster.** A copied permanent spell resolving as a token (CR 111.13, 608.3f; e.g. copied Clone copying an animated Blood) is not "create". Bind Bloodcaster to the committed creation event via the existing creation path; keep ordinary token-entry triggers. Test beside a Blood genuinely created by Epicure/Kiss. Revises the questions.md Slice 5 choice.
- **N6 Directed tests of printed behavior.** Edgar dying under an opponent's control returns to its owner; Old Rutstein with a land-creature mill makes both tokens (define the land creature if none exists, e.g. Dryad Arbor in its first-printing set); extend the Estate castability test through manual and auto spends.

## 4. Remaining passes

**Sync onto main (`b3c40ef4d`) — DONE.** Carried R6's payment text through the shared continuation builder and replayed the Academy fixture Commands. Recorded combined semantic and authored-match evidence. The 14 semantic cases keep their 2,916 Commands. Authored parity checks 174 Commands and 1,050 viewer projections. N3 remains in Pass 8. Activated-cost migration stays MTG-543's.

**Pass 8 — review 2 fixes — N1, N2, N3, N5, N6 DONE** (`0b28d596b`, `5acbba123`, `f815144f3`): VOW booster/reprint rows from Scryfall printings plus a VOW-pool membership test; `TriggerCondition::WasCreated` binds Bloodcaster to created tokens (spell-copy probe test); `EffectFrame::selected_library_top` replaces the one-card rule for positioned reveals (nested-selection reveal/decline forks); `Payment::sacrifices_remaining` feeds a `sacrifices remaining` execution fact, the instruction and pending line (text observation shows `additional_cost` pending; Academy prompt names looks, costs and the owed count); Edgar/Rutstein/Estate directed tests. vow 74, catalog 21, observability 97, engine/rules filters green in debug.

**Pass 9 — N4 DONE** (`eea5c6e2c`): `entering_characteristics` commits the entry on a clone and reads the installed view (CR 614.12), so `enter_attacking_choice` and `install_permanent` read the same characteristics; Krothuss copying a crewed Phoenix Fleet Airship beside seven others enters attacking (defender question with Ajani), Statuette control unchanged. vow 75, rules `attacking` 3 in debug.

**Gates — DONE except Node:** extension rebuilt; Academy fixtures refreshed (5 files, same Commands, derived digests/revisions only); pinned pilot 1 passed; text observation 113 passed; Academy choice navigation 8 passed; `public_api.py check` matches. `prompt.test.ts` and Playwright choice checks deferred to CI (no node_modules here).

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

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away; review 2 reproduced it on two forks and asks for it here. Kept deferred (marked for ship-review): it is an engine-wide timing change (capture after committed instructions/simultaneous batches in `decision.rs::run_payment_frame`, `advance_event_batch`, `check_state_triggers`; preserve across choices, exact restore and grant loss; place at next priority) that needs a second card to witness; its own Task.
- **Mode admission for 3+ mutually distinct target clauses.** No printed card here; Markov's two clauses work. One short-circuit completion check in `play.rs::clause_has_targets` / `triggers.rs::relations_admit`.
- **Circle's linked predicate in a continuous scope.** `layers.rs::Eval::predicate_source` passes an empty linked lookup; no card uses it in a scope. Acquired-Circle witness also deferred.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.
