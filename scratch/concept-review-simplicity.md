# MTG-577 Concept Review — Simplicity & YAGNI Audit (PR #704)

**Scope reviewed:** `4433cd324..acf6964da` (PR #704 vs merge-base with `origin/main`, 134 files, `+20,233 / -7,254`).
**Goal:** Identify the smallest correct version of MTG-577 for its 32 VOW cards (day/night, daybound/nightbound, werewolves/wolves, transform triggers, damage-dealt triggers, graveyard-exile costs, discard counts) plus any real invariants needed by code already on `main`.
**Decided and kept (not re-opened):** `TransformCause` in one `can_transform` check, `GameEvent::DayNightChanged`, and `Each`'s `except` in place of a `ControlsAtLeast.another` flag.

---

## 1. Where the 20k+ / 7k- Diff Actually Came From

Before cutting code, separate generated/non-code churn from actual engineering diff:

| Bucket | Files | Added | Removed | Notes |
|---|---:|---:|---:|---|
| Academy fixtures (auto-regenerated) | 5 | +6,623 | -6,348 | `choice-navigation-opening-v1.json` alone is `+6,410 / -6,135` (`12,431` lines of alphabetical card-ID renumbering from adding 32 cards + 3 tokens). Unavoidable when cards enter the catalog. |
| `scratch/` artifacts | 5 | +3,890 | 0 | `scratch/concept-review.html` alone is `+2,750`. Not present on `origin/main`. |
| **Actual code, tests, schemas, benchmarks** | **124** | **+9,720** | **-906** | **What this review audits.** |
| **Total PR #704** | **134** | **+20,233** | **-7,254** | |

Inside the **124 code/test/schema/benchmark files (`+9,720 / -906`)**, roughly **4,475 added / 680 removed lines (~5,155 diff lines, ~60 files)** are YAGNI, unrelated refactors, synthetic-fixture hardening, or optimizations for machinery the 32 cards do not need.

### What the smallest correct version looks like

Excluding auto-regenerated Academy fixtures and `scratch/`, the smallest correct MTG-577 is **~60 files, ~`+5,250 / -225`**:
- **~`+2,210`**: 32 VOW card definitions (`vow.rs`), 3 tokens (`tokens.rs`), Scryfall fixture (`scryfall_cards.json`), 4 one-line `optional: false` updates.
- **~`+1,400`**: real per-card, rule, and 4-scenario synergy tests in `managym/cards/tests/cards/vow.rs`.
- **~`+380`**: current-state wire/Academy/LLM-text/public-API plumbing (`Turn.day_night`, `cards_discarded`, `PresentationKind::DayNight`, protocol schemas).
- **~`+1,260`**: core engine/state/rules code across all 5 mechanics (day/night + daybound/nightbound, transform triggers + optional revealed-hand discard, recipient damage triggers + `DamagedThisWay`, Kessig Wolfrider's graveyard-exile cost + Voltaic Visionary's linked-exile play trigger, and turn-history discard counts).

---

## 2. Findings Ranked by Lines Removable

Each finding is disjoint (no double-counting between code and paired tests).

### #1. Graveyard-exile mana abilities, coupled graveyard payment search, `Obligation::Exile`/`Delve`, and forage+delve coupling (Slices 15–20b + perf slices 1–3)
- **Removable:** **~2,310 added / ~132 removed (~2,440 diff lines)**
- **What to delete or collapse:**
  - Restore the 1-line guard rejecting `exile_from_graveyard` in `ActivatedAbilityDefinition::mana_parts()` (as in Slice 4).
  - Delete all graveyard-exile mana-ability execution and planning: `ManaUpfrontActivation::exile_from_graveyard` & `exile_remaining`, `Decision::ManaUpfront::exiled`, `mana_exile_cost_actions`, `pay_mana_exile_cost`, `apply_mana_exile_choice`, `mana_graveyard_exile_candidates`, `ManaExileCost`, `PaymentSelection::ReservedCard`, `PaymentModel::reserve_cards`, `plan_after_exile`, `plan_with_reserved_card`, `payable_with_reserved_card`, `exile_candidate_sets`, `exclude_reserved_cards`, `reserved_graveyard_cards` (caller-chain walk), `CostPermissionContext.casting`, `ManaUpfront` context/continuation/execution projections, and `ManaUpfront` exile labels.
  - Delete `Obligation::Exile`, `Obligation::Delve`, `Obligation::leading_generic`, `Obligation::pay_leading_generic`, `PaymentResources::exiled` / `exile_candidates` / `exile`, `PaymentStep::Exile`, `lower_uncontested_delve`, `activation_exile_obligation`, `payable_exile_choices`, `Forage` enum, `withdraw_card`, `delve_card`, `payable_after_forage`, `payable_forage_cards`, `payable_graveyard_cards`, and all coupled-search graveyard withholding (`CoupledPayment::cards`, `CoupledSearch::cards`, `PaymentCandidate::Exile`, `ActivationFacts::exiles`).
  - Keep **only** Kessig Wolfrider's simple activation cost in `payment.rs` (~100 lines total): `CostComponent::ExileFromGraveyard`, `activation_cards_available` (count check), `graveyard_exile_objects` (unreserved matches, gated by `remaining <= matches.len()` and `can_pay_mana_and_life(player, mana, None, life)`), batch exile on payment completion (`reserved_graveyard_exiles` + `reserved_exile_proposals`), and the 5-line `graveyard_payers` exclusion so delayed-exile `Forage` cannot offer a reserved card to `Delve`.
- **Files:**
  - `managym/src/flow/mana/tests/manual_payment.rs` (+872 → 0)
  - `managym/src/flow/mana.rs` (+649 / -40 → 0)
  - `managym/src/flow/payment.rs` (+309 / -37 → ~+109 / -7)
  - `managym/src/flow/mana/help.rs` (+178 / -21 → 0)
  - `managym/src/flow/mana/coupled.rs` (+138 / -13 → 0)
  - `managym/cards/tests/cards/blb.rs` (+85 → 0)
  - `managym/src/flow/decision.rs` (+38 removed from `ManaUpfront`)
  - `managym/src/flow/mana/tests.rs` (+33 → 0)
  - `managym/src/decision_context.rs` (+30 removed from `ManaUpfront`)
  - `managym/src/flow/play.rs` (+15 / -15 removed; keep +9 for `ExiledCardPlayed`)
  - `managym/src/agent/effect_execution.rs` (+18 removed from `ManaUpfront`)
  - `managym/state/src/card.rs` (+13 removed from `mana_parts` / `graveyard_exile`)
  - `managym/src/agent/continuation.rs` (+12 removed)
  - `managym/src/flow/mana/autotapper.rs` (+8 / -9 → 0)
  - `managym/src/flow/mana/profile.rs` (+8 → 0)
  - `managym/README.md` (+7 / -4 → 0)
  - `managym/src/benchmark_payments.rs` (+6 removed)
  - `managym/src/flow/action.rs` (+3 removed)
- **Which card or rule still needs it:** **Zero VOW cards and zero cards on `main`** have a graveyard-exiling mana ability (verified across all of `managym/cards/src/`; every test in `manual_payment.rs` uses a synthetic Gray Ogre fixture). Only one card in the entire repo has `exile_from_graveyard`: **Kessig Wolfrider** (an ordinary non-mana activated ability). `Feed the Cycle` (`blb.rs`) + `Teval` (`tdm.rs`) are pre-existing cards on `main`; keeping the 5-line `graveyard_payers` exclusion preserves no-double-exile under delayed batch exile without any solver changes.
- **Risk:** **Very low.** Five review rounds of spot-fixes to this solver still left four open bugs (F1, F3, F5, F6) on synthetic Ogre boards and caused a curated-benchmark instruction regression (+3.45% / +6.45% before perf slices 1–3 clawed part of it back). Rejecting `exile_from_graveyard` in `mana_parts()` is safe and explicit until a real card requires it and the deferred cast-sequence Task (R2) designs ordered payment once.

---

### #2. Keyword-mirror derivation refactor (`c28615fd0`)
- **Removable:** **~478 added / ~447 removed (~925 diff lines, plus `Cargo.lock` and `paste` dependency)**
- **What to delete or collapse:** Revert `c28615fd0` in full: `for_each_keyword!` macro, `paste` crate in `managym/state/Cargo.toml`, rewriting `KeywordData` as a `Keywords` newtype with custom serde `Visitor`, macro-generated `PyKeywords`, `_keyword_names` FFI export, `pydantic.create_model` in `decision_capture.py`, dynamic `KEYWORD_NAMES` in `experience_projection.py`, and mechanical `.flying` → `.has(Keyword::Flying)` rewrites across 6 heuristic files and 8 unrelated card test files. Instead, simply append `Daybound => "daybound"` and `Nightbound => "nightbound"` to `keywords!` in `managym/state/src/card.rs` (just like `Changeling` on `main`).
- **Files (23):** `managym/state/src/card.rs`, `managym/state/Cargo.toml`, `managym/Cargo.lock`, `managym/src/agent/observation.rs`, `managym/src/agent/observation_encoder.rs`, `managym/src/python/bindings.rs`, `managym/decision_capture.py`, `managym/experience_projection.py`, `managym/src/agent/continuation.rs`, `managym/src/agent/heuristic/{choices,combat,impact,mana,tests,value}.rs`, `managym/cards/tests/cards/{dka,fdn,fin,fra,observability,stx,tla}.rs`, `tests/semantic/test_text_observation.py`.
- **Which card or rule still needs it:** **None.** `Daybound` and `Nightbound` are open keyword facts (`KeywordData::open_keywords`, identical to `Keyword::Changeling` already on `main`). Zero behavior change.
- **Risk:** **None.** Pure repo-wide cleanup refactor that belongs in its own standalone PR if wanted.

---

### #3. Decision-memory, public capture history, and `MemoryStore` refactors (Slices 10, 12 F6, 15, 19 R9)
- **Removable:** **~520 added / ~75 removed (~595 diff lines across 20 files)**
- **What to delete or collapse:** All four layers added after Slice 9:
  1. **`decision_records` columns 74–75 (`DAY`, `NIGHT`) & variable record widths (`03a539b43`, ~150+ / ~24-):** Revert `DAY`/`NIGHT` in `observation_layout.rs`, `header[74..76]` in `decision_memory.rs`, `record_numbers` plumbing in Torch & MLX `DecisionMemory`/`policy.py`, `checkpoint.py`, `policy/decision_memory.py`, `_ARCHIVED_RECORD_WIDTH` 74→76 compat in `memory_store.py`, and the 4 memory test updates.
  2. **`HistoryKind::DayNight` in `policy_history.rs` + dual-class eviction (`ca6d7f303`, ~160+ / ~15-):** Revert `HistoryKind::DayNight`, `policy_row()`, the two-class `VecDeque` eviction loop in `policy_history.rs`, the dual-limit check in `observation_json.rs`, `_HISTORY_DAY_NIGHT` in `text_observation.py`, and its capture/text tests.
  3. **`DecisionContext.day_night` & LLM `time:` diffing (`05f3ee818`, ~110+ / ~6-):** Revert `DecisionContext.day_night` in `decision_memory.rs` and `decision_memory.py`, `time:` rendering in `text_observation.py`, and its tests.
  4. **`MemoryStore` chunk-interning refactor & `frozen_rows` independent headers (`5085c01b1` + `21cad2c6d` R9, ~100+ / ~30-):** Completely unrelated to VOW; revert in `memory_store.py`, `test_memory_prefix_storage.py`, `test_rollout_transport.py`.
- **Files (20):** `manabot/backends/{mlx,torch}/{decision_memory,policy}.py`, `manabot/env/memory_store.py`, `manabot/policy/{checkpoint,decision_memory}.py`, `manabot/semantic/text_observation.py` (history/memory hunks only; keep `"It is day/night."` and `"discarded N cards"`), `managym/decision_memory.py`, `managym/src/agent/{decision_memory,observation_json,observation_layout,policy_history}.rs`, `managym/src/decision_capture.rs`, `tests/model/{test_decision_memory,test_input_scales}.py`, `tests/semantic/test_text_observation.py` (history/memory hunks), `tests/training/{test_memory_chunk_cache,test_memory_prefix_storage,test_rollout_transport}.py`, `tests/verify/test_opponent_decision_memory.py`.
- **Which card or rule still needs it:** **None.** The current observation already carries `is_day` and `is_night` (player columns 76–77), `Turn.day_night` is on JSON/Python/Experience, LLM text already renders `"It is day."` / `"It is night."`, and Academy already narrates `"It became day"` / `"It became night"` via `PresentationKind::DayNight`. `HistoryKind::DayNight` is explicitly skipped by the policy encoder; `decision_records` stores no other global turn state; and `MemoryStore` interning has nothing to do with VOW.
- **Risk:** **None** for gameplay, replay, Academy, or policies. Only trade-off: an LLM prompt won't see an unobserved day→night→day double-flip between two decisions in capture history, and future memory-model policies won't see historical day/night per past decision record until a memory study actually asks for it.

---

### #4. VOW stress benchmark suite (`managym/examples/bench_states/vow.rs`)
- **Removable:** **~381 added / ~7 removed (~388 diff lines)** (or ~300 lines if trimmed to 2 compact recipes)
- **What to delete or collapse:** Remove `managym/examples/bench_states/vow.rs` (+356) and its hookups in `bench_states.rs` (+24 / -7) and `bench_payment.rs` (+1). Notice `examples/bench_states/` is a brand-new directory created solely for this PR, and ~150 lines of `vow.rs` exist only to benchmark Wolfrider payment-model churn and Blossom-Clad empty-exile allocations (artifacts of Finding #1).
- **Files:** `managym/examples/bench_states/vow.rs`, `managym/examples/bench_states.rs`, `managym/examples/bench_payment.rs`.
- **Which card or rule still needs it:** **None at runtime.** It is a dev benchmark harness created for `card-perf`. Once Finding #1 is dropped and `bench_steps` / `bench_search` no longer regress, keeping 356 lines of VOW-only stress fixtures is unnecessary (if the team wants a permanent werewolf-flip stress state in `bench_states.rs`, 1–2 recipes inline take ~50 lines).
- **Risk:** **Low.** Not shipped in wheels or used by rules/training; only loses automated stress runs on synthetic 16-copy VOW boards.

---

### #5. Synthetic / non-cohort edge-case tests in `managym/cards/tests/cards/vow.rs`
- **Removable:** **~300 added lines** (out of 2,085 in `vow.rs`, excluding tests already counted in Findings #6, #7, #8, #9)
- **What to delete or collapse:** Delete tests constructed solely with injected synthetic abilities/costs that no card in VOW or on `main` can produce:
  - `a_graveyard_exile_cost_is_admitted_from_the_hand_too` (25 lines — no hand activation has `exile_from_graveyard`)
  - `a_graveyard_source_exiled_for_its_own_cost_pays_no_other_exile` (47 lines — no graveyard activation has `exile_from_graveyard`)
  - `a_graveyard_exile_cost_of_zero_exiles_nothing` (25 lines — no card has `count: 0`)
  - `a_permanent_with_both_bound_keywords_never_turns_over` (27 lines — no card grants Daybound or Nightbound)
  - `a_werewolf_entering_mid_ability_makes_it_day_for_the_next_instruction` (39 lines — synthetic multi-instruction ability)
  - `wildsong_howler_triggers_when_night_and_day_pass_within_one_ability` (34 lines — synthetic double `SetDayNight` in one ability)
  - `revealing_eye_triggers_though_it_loses_its_abilities_right_after` (32 lines — synthetic transform + `LoseAllAbilities` in one ability)
  - Collapse `damaged_this_way_names_only_the_latest_damage_instruction` (48 lines) + `a_bite_names_only_the_creature_it_damaged_this_way` (54 lines) into one short ~20-line check (~80 lines saved).
- **Files:** `managym/cards/tests/cards/vow.rs`.
- **Which card or rule still needs it:** **None of the 32 VOW cards or cards on `main`** can construct these board states.
- **Risk:** **Low.** Real card and rule tests (`day_and_night_alternate_with_the_active_players_casts`, `a_daybound_permanent_transforms_no_other_way`, `a_werewolf_without_daybound_turns_over_when_it_regains_it`, `entering_transformed_at_night_is_not_a_transform`, `a_werewolf_turned_face_up_while_it_is_neither_makes_it_day`, `entry_replacements_see_the_face_a_werewolf_enters_with_at_night`, `a_werewolf_phasing_in_is_reconciled_before_the_day_night_check`, `a_token_copy_made_at_night_enters_front_face_up_then_transforms`, `a_copied_spell_does_not_count_toward_day`, `koh_acquiring_voltaic_visionary_keeps_its_linked_pair`, plus all per-card and 4 synergy tests) stay intact.

---

### #6. Prospective night-entry layer probe + static-whitelist shortcut (`day_night.rs`, `proposed_event.rs`, `vow.rs`)
- **Removable:** **~245 added lines (~78 code + ~167 tests)**
- **What to delete or collapse:**
  - Delete `Game::entry_keywords` (which clones the entire `Game` to probe layered entry keywords), `Game::printed_daybound_applies`, and `preserves_daybound` (67 lines in `day_night.rs`), plus the 12-line post-replacement re-evaluation loop in `proposed_event.rs`.
  - Replace `night_entry_face` with a 6-line check of `card.keywords.has(Keyword::Daybound)` (keeping the 1-line recheck after `EntersAsCopy` selects its copied face).
  - Delete the 4 synthetic tests in `vow.rs` lines 1580–1746 (`a_werewolf_that_would_enter_without_daybound_enters_front_face_up_at_night`, `a_card_granted_daybound_enters_transformed_at_night`, `an_entrants_own_keyword_grant_can_make_it_enter_transformed_at_night`, `a_card_an_entry_replacement_gives_daybound_enters_transformed_at_night`).
- **Files:** `managym/src/flow/day_night.rs`, `managym/src/flow/proposed_event.rs`, `managym/cards/tests/cards/vow.rs`.
- **Which card or rule still needs it:** **Zero cards in VOW or on `main`.** Every `LoseAllAbilities` card in `managym/cards/src/` (`Witness Protection`, `Imprisoned in the Moon`, `Tishana's Tidebinder`, `fra.rs` Aura, `tla.rs` EOT) applies only to already-on-battlefield permanents — none is a Humility/Dress Down board-wide entry ability-remover — and zero cards in the catalog grant `Daybound`. Even pass 1 of this branch's performance review found `entry_keywords` caused a 2.6× night-entry regression and added 50 lines of whitelist shortcut just to bypass it on every real board.
- **Risk:** **Low.** Only matters if Humility, Dress Down, or a daybound-granting static is added in a future set, at which point CR 614.12 prospective ability-loss should be built once for all entry replacements (not special-cased for daybound).

---

### #7. Dedicated transform-observer trigger index (`1c988ac79`, partial)
- **Removable:** **~110 added / ~15 removed (~125 diff lines)**
- **What to delete or collapse:** Delete `EventKinds::OBSERVES_OTHER_TRANSFORMS`, `TriggerIndex::transform_observers`, `Game::transform_sources`, the `if let GameEvent::PermanentTransformed` branch in `trigger_ability_sources`, and the synthetic `transform_observers_and_self_triggers_keep_event_and_object_order` test in `vow.rs`. **Keep** the 15-line `trigger_source_entry` improvement from the same commit that omits permanents with `EventKinds::NONE` from `TriggerIndex::sources` — *that* is what actually gave the −2.44% Search-64 speedup on curated decks!
- **Files:** `managym/src/flow/triggers.rs` (~65 lines), `managym/cards/tests/cards/vow.rs` (43 lines).
- **Which card or rule still needs it:** **None.** Only 2 cards in the entire repo have `TriggerCondition::Transforms` (`Howlpack Piper`, `Concealing Curtains`), both with `TriggerSubject::This`, and zero cards observe *other* permanents transforming. With `EventKinds::NONE` omitted, `indexed_sources(EventKinds::of(EventKind::PermanentTransformed))` already scans only permanents that actually have a transform trigger (at most 4–8 in any legal deck, not N).
- **Risk:** **Very low.** Only affects a synthetic 16-copy Piper stress board that cannot exist under constructed deck rules.

---

### #8. Unprinted `TriggerCondition::DayNightChanges` trigger
- **Removable:** **~75 added / ~2 removed (~77 diff lines)**
- **What to delete or collapse:** Remove `TriggerCondition::DayNightChanges` (while **keeping** `GameEvent::DayNightChanged`, `EventKind::DayNightChanged`, and Academy's `PresentationKind::DayNight` tell as decided). Also removes its manual `record_vocabulary.rs` runtime-token registration, `engine_events.rs` synthetic test, and `a_granted_day_night_trigger_encodes_in_the_policy_input` in `vow.rs`.
- **Files:** `managym/state/src/ability.rs`, `managym/src/flow/triggers.rs`, `managym/src/flow/functioning_abilities.rs`, `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`, `managym/cards/tests/cards/observability.rs`, `managym/tests/rules/engine_events.rs`, `managym/cards/tests/cards/vow.rs`.
- **Which card or rule still needs it:** **Zero cards in the 32-card cohort or on `main`.** No printed card uses it yet (hence needing a manual runtime-token entry in `record_vocabulary.rs`).
- **Risk:** **None.** Trivial (~15 lines) to add when Brimstone Vandal, The Celestus, or Unnatural Moonrise lands in a later VOW batch, on top of the `GameEvent::DayNightChanged` event we are keeping.

---

### #9. `TriggerCondition::Transforms.into` result-predicate filter
- **Removable:** **~55 added / ~2 removed (~57 diff lines)**
- **What to delete or collapse:** Drop the `into: Option<CardPredicate>` field from `TriggerCondition::Transforms` (making it `TriggerCondition::Transforms { subject: TriggerSubject }`) and delete `a_renamed_piper_does_not_transform_into_wildsong_howler` in `vow.rs`.
- **Files:** `managym/state/src/ability.rs`, `managym/src/flow/triggers.rs`, `managym/src/agent/ability_description.rs`, `managym/cards/src/vow.rs`, `managym/cards/tests/cards/vow.rs`, `managym/cards/tests/cards/observability.rs`.
- **Which card or rule still needs it:** **None.** Both VOW cards with `Transforms` (`Wildsong Howler`, `Revealing Eye`) print the trigger on the back face only, so post-flip matching already fires exclusively on front→back transforms. The only card in the entire catalog that renames a permanent (`snc.rs` Witness Protection) also applies `Modification::LoseAllAbilities`, so the trigger is already gone on every installed card.
- **Risk:** **Very low.** Only matters if a future card renames a creature *without* removing its abilities (e.g., Psychic Paper).

---

### Summary of Removable Code/Tests/Benchmarks

| Rank | Area | Files | Removable Diff | Needed by 32 VOW cards or `main`? |
|---:|---|---:|---:|---|
| 1 | Graveyard-exile mana abilities + coupled/delve/forage payment search | ~18 | ~+2,310 / -132 | **No** (0 graveyard-exile mana abilities in repo; Wolfrider needs ~100 lines in `payment.rs`) |
| 2 | Keyword-mirror derivation (`c28615fd0`) | 23 | ~+478 / -447 | **No** (pure refactor; `Daybound`/`Nightbound` are open keyword facts) |
| 3 | Decision memory, capture history & `MemoryStore` refactors | 20 | ~+520 / -75 | **No** (current obs/Academy/LLM text already have day/night; `MemoryStore` unrelated) |
| 4 | VOW stress benchmark suite (`bench_states/vow.rs`) | 3 | ~+381 / -7 | **No** (dev stress harness; half tests Finding #1 artifacts) |
| 5 | Synthetic non-cohort tests in `vow.rs` | 1 | ~+300 / 0 | **No** (injected synthetic abilities/costs) |
| 6 | Prospective night-entry layer probe + whitelist shortcut | 3 | ~+245 / 0 | **No** (0 Humility/daybound-grant cards in repo) |
| 7 | `TriggerIndex::transform_observers` / `transform_sources` | 2 | ~+110 / -15 | **No** (0 other-permanent transform observers; keep 15-line `NONE` filter) |
| 8 | Unprinted `TriggerCondition::DayNightChanges` | 8 | ~+75 / -2 | **No** (0 cards use it; keep `GameEvent::DayNightChanged`) |
| 9 | `TriggerCondition::Transforms.into` predicate | 6 | ~+55 / -2 | **No** (only rename card in repo also strips abilities) |
| — | **Total removable (code/tests/benchmarks)** | **~64 net files dropped** | **~+4,474 / -680 (~5,154 lines)** | Leaves **~60 files, ~+5,250 / -225** (+ 5 auto-regenerated Academy fixtures) |

*(Plus `scratch/` adds `+3,890` across 5 files — mostly `+2,750` of generated `scratch/concept-review.html` — which does not exist on `origin/main` and should not land with the PR.)*

---

## 3. What Is Genuinely Good and Should Stay

Every item below directly serves the 32 VOW cards or a real cross-set interaction with cards already on `main`, and is clean in its current form:

1. **The 32 VOW cards, 3 tokens, Scryfall fixture, and real card/synergy tests** (`managym/cards/src/vow.rs`, `tokens.rs`, `scryfall_cards.json`, and ~1,400 lines of real card, rule, and 4-scenario synergy tests in `cards/tests/cards/vow.rs`). Note: `Volatile Arsonist` dealing its three target clauses in one `Simultaneously` batch (so lifelink gains once) and `Each`'s `except: This` for Hungry Ridgewolf and Packsong Pup are both clean, minimal compositions.
2. **Core Day/Night and Daybound/Nightbound rules** (`day_night.rs` minus `entry_keywords`/`printed_daybound_applies`/`preserves_daybound`, `zones.rs`, `statics.rs`, `turn.rs`, `tick.rs`, `stabilization.rs`, `event.rs`, `hash.rs`):
   - `DayNight`, `TurnState::day_night`, `TurnState::previous_turn_spells` (consumed at untap, skipping turn 1), `Condition::DayNight`, `Effect::SetDayNight`, `Keyword::Daybound`/`Nightbound` as open keyword facts.
   - `TransformCause` + single `Game::can_transform` / `transforms_for` check (decided & kept).
   - `GameEvent::DayNightChanged` (decided & kept) and `GameEvent::PermanentTransformed`.
   - `LayerBoard::day_night_bound` + simultaneous `sync_day_night()` + untap phasing order (`phase_in` → `sync_day_night` → `process_game_events` → `check_day_night_at_untap`) + `settle_day_night()` (~10 lines, cheap, handles mid-resolution day/night cleanly).
   - State hashing of `day_night` and `previous_turn_spells`.
3. **Transform triggers & Concealing Curtains / Revealing Eye** (`TriggerCondition::Transforms { subject }`, `Effect::RevealHandDiscardChosen { optional }` + `EventBinding::Moved` on revealed-hand discard, and the 4 one-line `optional: false` updates in `dmu.rs`/`fra.rs`/`tla.rs`/`usg.rs`). Much cleaner than building a second hand-selection path.
4. **Recipient damage trigger & `DamagedThisWay`** (`GameEvent::PermanentDealtDamage` batch aggregation, `TriggerCondition::IsDealtDamage`, `EffectFrame::damaged` cleared on every damage batch including `DealDamageToPlayer`, `ObjectSelector::DamagedThisWay`). Clean mirror of `SourceDealtDamage` / `CardsThisWay`; directly unlocks Ill-Tempered Loner, Howlpack Avenger, and Ballista Wielder.
5. **Minimal Kessig Wolfrider graveyard-exile cost + Voltaic Visionary linked-exile play trigger**:
   - `GraveyardExileCost` on `ActivatedAbilityDefinition`, `CostComponent::ExileFromGraveyard`, reserving chosen graveyard exiles on `payment.receipt` so they exile together in `announced_cost_batch` (one `CardsLeftGraveyard` event, matching `Sacrifice`), and the 5-line `graveyard_payers` exclusion for reserved exiles.
   - `GameEvent::ExiledCardPlayed`, `TriggerCondition::PlaysExiledWithThis`, and `TriggerOwner` / `AbilitySet` / `ability_face` on activated frames — **Koh, the Face Stealer** (`tla.rs`) is already on `main`, so pairing linked exiles by firing ability set (~45 lines + 1 real cross-set test) fixes a genuine cross-set bug cleanly.
6. **Turn-history discard counts** (`PlayerTurnHistory::cards_discarded`, `EffectValue::CardsDiscardedThisTurn`, `turn_state[16] cards_discarded`, boxing `Game::card_capture` to stay under the 5248-byte inline `Game` ceiling).
7. **Current-state observability, Academy, LLM text, and public API**:
   - `player` columns 76–77 (`is_day`, `is_night`), `turn_state` column 16 (`cards_discarded`), `observability.rs` witnesses.
   - `TurnData.day_night`, Python `Turn.day_night` + `managym/__init__.pyi` + `tests/public_api.json`.
   - Academy `Board.svelte` turn indicator, `PresentationKind::DayNight` ("It became day/night"), constrained `day_night` enum in the 6 protocol schemas (`experience.rs` + `test_experience_protocol.py`).
   - LLM text `"It is day."` / `"It is night."` and `"discarded N cards"`.
   - Regenerated Academy fixtures.
8. **Omitting `EventKinds::NONE` entries in `TriggerIndex::trigger_source_entry`** (~15 lines in `triggers.rs`): tiny, clean, and cut Search-64 instructions by 2.44% on curated decks.

---

## 4. Not Now (Out of Scope for MTG-577)

1. **Cast-sequence ownership & graveyard-exiling mana abilities (deferred R2 / F1, F3, F5, F6):** Build once when a set actually adds a graveyard-exiling mana ability (e.g., Deathrite Shaman), modeling announcement, mana window, and ordered zone transitions in one place rather than adding search obligations to the current payer.
2. **Pre-existing `Feed the Cycle` + `Teval` (forage + delve) admission & `Bargain` cost permissions (F4):** Both are pre-existing bugs between cards already on `main` (`blb.rs`, `tdm.rs`, bargain cards); fix in their own small bug Task.
3. **Standalone `for_each_keyword!` keyword-mirror derivation PR:** Good cleanup (`c28615fd0`), just belongs in its own focused refactor PR rather than inside a set batch.
4. **Standalone `MemoryStore` single-freeze interning & independent array headers PR:** Good hygiene (`5085c01b1` + R9), completely unrelated to VOW.
5. **General CR 614.12 prospective entry ability-loss & copy-before-night-face (F2):** Revisit when a Humility/Dress Down static, daybound-granting card, or daybound copy-entrant enters the catalog.
6. **`TriggerCondition::DayNightChanges`:** Add in ~15 lines in the later VOW batch that introduces Brimstone Vandal, The Celestus, or Unnatural Moonrise.
7. **Historical day/night in `decision_memory` / `policy_history`:** Add only when a memory-model experiment or LLM prompt actually needs past day/night state across historical decisions.
