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

## 3. Concept reviews

Reviews 1–4 (R1–R8, N1–N6, M1, M2, P1, P2) are fixed; P1/P2 landed in Pass 11 (`117cd8ab7`). Review 4's questions were taken as recommended: P1 landed without a printed witness (injected `All`-scoped loss in `tla.rs`); `removes_abilities` flags any Type/Ability-layer loss or land-type overwrite over a predicate scope (overestimating only costs a clone). Decision pass 5 (realign after Pass 11, no fresh review): no in-scope implementation work remains; advance to `card-perf`.

## 4. Remaining passes

Done: sync onto `b3c40ef4d` (`1da8fc835`); Pass 8 N1/N2/N3/N5/N6 (`0b28d596b`, `5acbba123`, `f815144f3`); Pass 9 N4 (`eea5c6e2c`); gates at `ac4354565` (extension, Academy fixtures, pinned pilot, text observation 113, choice navigation 8, `public_api.py check`).

**Pass 10 — DONE `7b209adc0`, fixtures `711fbd60b`:** `ProspectiveEntry` is the one CR 614.12 view (lazy clone per discovery round, only when a filter or the defender question asks); printed-face `entry_matches_predicate` deleted; Airship/Authority test in kld.rs (h_l root). Academy count only on the Rail; pending reads "N still to sacrifice." Gates: 356 targeted debug tests (vow, kld, observability, enter/tapped/manifest/meld/copy, cr_614/305/508), extension rebuilt, text observation 122, choice navigation 8, pinned pilot, `public_api.py check`. Deferred to CI: `bench_steps` timing/digest (Engine Budget compares on one runner), `prompt.test.ts`, Playwright.

**Pass 11 — DONE `117cd8ab7`:** P1 `own_entry_replacements` reads the view (`abilities_lost`), gated by the `removes_abilities` board flag that replaced `land_type_overwrites`; `tla.rs::ability_loss_over_all_creatures_removes_an_entering_counter_replacement` (Mossborn Hydra under an injected All-scoped loss) plus Zhao's layer-6 control pass. P2 one view per `member_question` round, shared by discovery, the as-enters question and the attacking defender question. Gates: 120 cards (tla/h_l/vow), 28 rules, 58 engine lib debug tests; extension rebuilt; pinned pilot; `public_api.py check`. Academy fixtures not refreshed (no entry under ability loss in them); fixture tests and Engine Budget deferred to CI.

**card-perf — optimize.** Both curated workloads stay within 2%. The card-specific stress results and the scope for engine-measure are in section 5.

## 5. Large-board stress shapes for `card-perf`

### Curated workloads

Apple M4 Max, arm64 macOS, rustc 1.98.1. Base `83833e827` is the Task's last sync. Candidate engine is `916f5feaf`. Both ran the unchanged release examples with default features and arguments. Counts are whole-process retired instructions from `/usr/bin/time -l`.

| Workload | Base | Candidate | Change | Matched behavior |
| --- | ---: | ---: | ---: | --- |
| `bench_steps` | 35,858,414,548 | 36,504,151,464 | +1.80% | 512 games, 117,146 steps, zero capped. Digest `14376018159429316568`. |
| `bench_search` | 616,129,285,490 | 619,706,075,601 | +0.58% | 40 decisions per seed. Seeds 1/2/3 ran 8,640 / 7,360 / 6,784 simulations, zero cap hits. |

Search digests in seed order were `10922039126271956452`, `8584956419611041454`, and `2451713630975542384`. The full BLAKE3 score digests and every per-decision action count matched across revisions.

### Constructed workloads

One release sweep at 4, 8 and 16 copies. The table gives **thousands of retired instructions per operation**, rounded, median of the harness's three forks. A temporary macOS harness read `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately around the operation. The stock harness agreed on all 435 work records and the digest `71b91b5910be70279096bf7662abf553ab9bc2c7227abd488163afd0c1af10e0`. This command reproduces the checkpoints and deterministic work.

```sh
cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- \
  blood-payment forebear-graveyard blood-listeners olivia-grants dominating-vampire voldaren-estates krothuss-attack authority-entry \
  --sizes 4,8,16 --layers actions,step:activate,step:cast,step:attack,step:resolve,step:choice,triggers,characteristics,observe,clone
```

| State and operation | 4 | 8 | 16 | What grew |
| --- | ---: | ---: | ---: | --- |
| `blood-payment`, priority actions, one Forebear | 43 | 65 | 122 | Blood tokens and cards in hand. The first sacrifice choice took 95 / 134 / 213. |
| `forebear-graveyard`, priority actions | 71 | 149 | 370 | Same board with N graveyard Forebears. Committing the second sacrifice and publishing the next decision took 262 / 451 / 957. |
| `blood-listeners`, first trigger-order choice | 119 | 147 | 206 | Sacrificing one Blood offered 6 / 10 / 18 triggers. Resolving Blood creation took 168 / 202 / 267. |
| `olivia-grants`, cold characteristics | 89 | 170 | 413 | One Gift and one granted trigger per creature. Resolving Blood Fountain on that board took 747 / 1,407 / 2,746. |
| `dominating-vampire`, resolve the entering spell | 164 | 287 | 528 | N Vampires and N opposing Ogres. The trigger offered three interchangeable target classes at each size. |
| `voldaren-estates`, priority actions | 161 | 318 | 793 | N Estates and N Vampires. Search calls were 12 / 16 / 24 and states 10 / 14 / 22. Casting the Vampire took 581 / 1,031 / 2,506. |
| `krothuss-attack`, third entering defender choice | 297 | 337 | 406 | Two Inkmage copies and one Olivia reanimation each ask for a defender. Resolving the first attack trigger took 269 / 311 / 360. |
| `authority-entry`, resolve Rise of the Dark Realms | 537 | 1,014 | 2,091 | N Ogres enter opposite Authority and N established Ogres. The same resolution on base took 254 / 422 / 724. Both found N triggers. |

LLVM source coverage, reset immediately before the resolution, counted **8 / 16 / 32** executions of the game clone in `ProspectiveEntry::entered`, exactly two per entering Ogre. The Authority resolution rebuilt characteristics 10 / 18 / 34 times versus 2 / 2 / 2 on base. Its added work rose from 283k to 1,367k instructions across a fourfold increase in size.

Control states exercised duplicate tokens, triggers, Collector/Food, statics, attachments, graveyard routes, mana and choices. Restricted-filter used its documented 2/3/4 sizes. The control sweep produced digest `6dd0f9e0b364cd9d3866637bfeab7525328162970dbe929f13de3ce0672c23b3`. Cold attachment characteristics already cost 123 / 304 / 880 on base and 123 / 302 / 875 on candidate. Diverse-mana priority actions cost 312 / 520 / 1,000 on base and 309 / 516 / 990 on candidate.

**Scope for engine-measure.** Profile the added cost of `authority-entry` resolution, priority enumeration with many Forebears, and Voldaren Estate priority enumeration/casting. For `olivia-grants`, isolate the card-specific increment over the existing attachment/layer cost. Shared layer and mana hotspots reproduced on base belong to engine-performance Tasks.

---

## Deferred findings

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away; review 2 reproduced it on two forks and asks for it here. Kept deferred (marked for ship-review): it is an engine-wide timing change (capture after committed instructions/simultaneous batches in `decision.rs::run_payment_frame`, `advance_event_batch`, `check_state_triggers`; preserve across choices, exact restore and grant loss; place at next priority) that needs a second card to witness; its own Task.
- **Mode admission for 3+ mutually distinct target clauses.** No printed card here; Markov's two clauses work. One short-circuit completion check in `play.rs::clause_has_targets` / `triggers.rs::relations_admit`.
- **Circle's linked predicate in a continuous scope.** `layers.rs::Eval::predicate_source` passes an empty linked lookup; no card uses it in a scope. Acquired-Circle witness also deferred.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.
