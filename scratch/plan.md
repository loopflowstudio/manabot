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

**Performance.** Card-perf baselines are in §5. Engine measurement is complete. The four optimization slices and their focused checks are in §6.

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

## 6. Engine measurement and optimization slices

The engine at `794570e71` is the one measured in §5. This commit added the constructed workloads and notes. The repeated stock command in §5 produced 435 work rows and reproduced its closing digest. The following profiles use the existing 4/8/16-copy states with native trivial skipping enabled.

### What the profiles attribute

The repeat used the default arguments of both locked, default-feature release examples on the same M4 Max. Search ran a two-second CPU sample on each revision. Both revisions matched the §5 behavior digests, search scores, action counts and cap counts. The host was contended, with other builds running. Use the retired instructions for comparison. The elapsed seconds include descheduling.

| Curated workload | Base wall | Candidate wall | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bench_steps` | 30.29 s | 15.26 s | 35,988,336,591 | 36,618,267,340 | +1.75% |
| `bench_search` | 507.89 s | 257.74 s | 618,472,534,440 | 621,080,370,825 | +0.42% |

In the two Search-64 samples, priority enumeration and layer evaluation appeared on both revisions. Of 776 base and 896 candidate main-thread samples, respectively, 34 and 79 ended in `priority_action_space`, and 25 and 53 in `evaluate_board`. The two windows covered different rollout positions.

Each constructed-state profile starts immediately before the named operation on a prepared fork. LLVM source counters were reset at that boundary and read at the return. The paired controls below use the release engine without coverage. Instruction counts are in thousands, rounded from the median of three forks. The controls change one fixture property to distinguish costs. Function estimates come from a separate release build with one inclusive instruction probe active at a time. An empty probe cost about 6.2k per call, subtracted from those estimates. The probes reproduced the stock work records for their operations.

| Operation | Profile at 4 / 8 / 16 | Interpretation |
| --- | --- | --- |
| Authority, Rise resolution | 8 / 16 / 32 hypothetical entries. The `ProspectiveEntry::matches` calls alone used about 240 / 525 / 1,215. | Each Ogre pays for an entry on a cloned game in two replacement rounds. The real batch still commits once and finds one trigger per Ogre. |
| Forebear, priority | 30 / 90 / 306 permanent predicate checks across 5 / 9 / 17 sacrifice scans. Replacing all but one graveyard Forebear with Gray Ogres at fixed graveyard, hand and board sizes reduces 81 / 160 / 378 to 44 / 68 / 128. | Each extra card gets its own activation offer. Admission revisits the whole battlefield to find two eligible Blood. The inclusive cost of `sacrifice_candidates` grew from about 15 to 150. |
| Estate, priority and cast | Priority makes zero discount scans. Casting makes 4 / 8 / 16 scans visiting 32 / 128 / 512 permanents. Giving each Estate the already-discounted cost in this position takes 555 / 931 / 2,246 for casting versus 582 / 1,031 / 2,506 with the printed ability. | Discount finalization contributes to casting. The fixed-cost control retains the priority and cast payment work, witnesses and offer counts. At 16, priority costs 793 with the printed ability and 794 with fixed pricing. The discount branch of `price_activation` itself took about 155 at 16. |
| Olivia, Blood Fountain resolution | Full step 748 / 1,413 / 2,748, or 211 / 323 / 540 with Olivia's grants omitted. Both arms retain Edgar, Olivia, every attached Gift, the transformed Squire and the same trigger count. Native `Game::step` alone costs 250 / 440 / 877 versus 144 / 228 / 410. | The grants add about 467k native instructions at 16, and another 1.74M in returning the step result. The latter includes building the viewer's observation. |
| Olivia, state checks and layers | Cold characteristics cost 89 / 170 / 412 with grants and 44 / 91 / 213 without. Blood Fountain resolution checks 12 / 24 / 48 state conditions, each finding the first legendary Vampire. None fires. At 16, `check_state_triggers` used about 255, including 175 in `indexed_sources(STATE_TRIGGER)`, which captured 48 full source snapshots for these false conditions. | Per-grant state checks and projection are distinct from the existing cold attachment/layer cost in §5. |

### Planned slices, in order

**Slice 1 has a replacement-timing counterexample.** `ProspectiveEntry::entered` in `managym/src/flow/proposed_event.rs` commits the move before it evaluates characteristics. That makes the arriving permanent available to battlefield counts. The eighth Phoenix Fleet Airship is the boundary case. Authority of the Consuls checks its tap replacement while the opponent still controls seven Airships. After entry the opponent controls eight, the Airship is a creature, and Authority's life-gain ability can trigger. This applies the timing distinction Wizards makes for a God whose own mana symbol reaches the devotion threshold. [CR 614.12](https://media.wizards.com/2026/downloads/MagicCompRules%2020260619.pdf#page=118) · [Theros Beyond Death release notes, Gods](https://magic.wizards.com/en/news/feature/theros-beyond-death-release-notes-2020-01-10) · [Phoenix Fleet Airship card text](https://magic.wizards.com/en/news/feature/avatar-the-last-airbender-release-notes)

At `d06e946e5`, a temporary extension of the focused debug test exercised six, eight and seven existing Airships, in that order. The seventh arrived untapped as a noncreature and the ninth arrived tapped as a creature. The eighth arrived as a creature but failed the untapped assertion (`left: true`, `right: false`). All three used the ordinary zone-change path. The original test was restored after the run.

The current `kld::authority_taps_an_airship_its_own_static_ability_animates` test in `managym/cards/tests/cards/kld.rs` requires the eighth Airship to enter tapped. Review the replacement check separately from the creature check at arrival and Krothuss's entering-attacker decision in `managym/cards/tests/cards/vow.rs`. A blanket requirement to match the clone would preserve the timing error. Set the expected boundary behavior before using differential checks or measuring a replacement implementation.

1. **Compute prospective entry characteristics without committing a game clone.** The hypothesis is that eliminating the speculative zone move and full board rebuild removes the measured Authority regression. Use the same entry choices and layered characteristics authority for replacement discovery and the attacking-defender question. Represent the prospective permanent against the pre-batch board and account for its own static abilities and their effects on other permanents. Re-evaluate after a changed proposal. Use clone-and-commit for differential checks only where including the entrant gives the same answer. Check the replacement boundary against the explicit Airship expectations above. On `authority-entry / resolution / step:resolve`, check for zero release-path speculative game clones, all N tapped arrivals and triggers, the same resulting state, and lower instructions at each size against §5. Exercise the eighth Airship under Authority, Krothuss's entering attacker, ability loss on entry, copy choices and simultaneous entry.
2. **Stop sacrifice admission when enough independent objects have been found.** Feed candidate matches lazily to `sacrifice_choice_exists`. As soon as enough distinct noncompeting candidates cover the sacrifice count, check the remaining costs on the original payment model. This drops the tail of the battlefield scan and its temporary list. Keep exact reservation search for competing sources and coupled payments. Apply the short circuit only to feasibility. Enumeration must still visit every possible first sacrifice, retain aliases and ordering, and account for previously reserved objects. Recheck priority, both sacrifice choices and commitment on `forebear-graveyard` and `blood-payment`, with the same offers, witnesses and receipts. The 306 candidate checks at 16 should fall while all 42 priority actions remain. Run the Forebear test where one Blood must sacrifice itself to supply black mana.
3. **Share the Vampire count when finalizing several Estates on one board.** Reuse a source-independent predicate count for the same controller and immutable state across the finalized abilities. This deletes repeated full-board scans for an identical discount. Source-relative predicates must retain their asking source, and a change in any state the predicate reads must force a fresh answer. At 16 Estates, check that the 16 scans in one cast collapse to one per distinct unchanged state, that whole-cast instructions fall, and that every payment witness and action remains. Exercise a Vampire entering or leaving, control changes, the restricted mana/life payment, and Waterbending Scroll's Island discount in debug.
4. **Capture the source of a state trigger when it fires.** For Olivia's grants, test the condition and the existing waiting-occurrence identity from the live source and effective ability. Delay construction of last known information until a new occurrence will actually be queued. This removes the measured full snapshots for false conditions while retaining the normal checks at all three opportunities. At 16 grants, verify that the 48 false checks produce zero state-trigger snapshots and that native resolution gets cheaper. Remove the last legendary Vampire in the focused card test, then verify that the waiting trigger keeps its source appearance, grant key, ability slot, program and intervening condition across stack placement, a fork and a subsequent change to the source. Keep printed and command-zone sources working and preserve existing trigger timing.

**Shared engine-performance follow-ups.** Estate priority visits 80 / 224 / 704 source slots in the existing mana planner's `source_bounds`. The work grows with the number of sources and search calls even at fixed pricing. Olivia's observation constructs 8 / 16 / 32 grant payloads for 4 / 8 / 16 active grants. Both `shared_effects::project` and the per-permanent effect list build the same modification description and rules tokens. Those paths already exist on base, as does the layer dependency scan on attachments. Keep their general optimization with engine-performance. Preserve the shared effect records, member order, per-object output and vocabulary in any such work.

For each slice, repeat the focused release operation and compare its instructions, work and post-step digest. A full §5 sweep after implementation must retain the constructed digest, complete legal actions and native skip behavior. Run the focused debug witnesses with cache recomputation enabled, keep the observation capacities and compare the uninstrumented Steps and Search-64 behavior with §5. The numbers above are pre-change costs.

---

## 7. Performance review, pass 1 — iterate

The preceding pass set out to remove speculative entry clones. It produced a failing rules witness at the eighth Airship and committed the finding in `b94457170`. All four optimization slices remain open. The sync brought vector-environment changes from `865fe8975`. The rules, card definitions and benchmarks are identical to the profiled tree at `12e0433b9`. There is no post-optimization measurement.

Both same-host release comparisons in §§5–6 matched the curated behavior digests. Steps retired 1.75–1.80% more instructions and Search retired 0.42–0.58% more. The CPU samples covered different rollout positions, so they cannot assign those small differences to one function. The focused Authority profile does identify a branch regression. At 16 entries, 32 speculative clones accompanied 2.091M instructions for resolution, against 0.724M on base. Review reran the stock stress sweep and reproduced the §5 digest. All 75 debug VOW tests passed, including the Krothuss defender choices.

Start slice 1 in `managym/src/flow/proposed_event.rs` with the seventh, eighth and ninth Airship cases in `managym/cards/tests/cards/kld.rs`. Check replacement timing before entry and creature status and Authority triggers after entry. Keep the Krothuss defender choices in `managym/cards/tests/cards/vow.rs`. The acceptance measurement is the ordinary Ogre batch in `managym/examples/bench_states.rs` at 4/8/16 entries, where the rules outcome stays fixed. Compare retired instructions, verify zero speculative clones, and retain all tapped arrivals and triggers. Score the corrected Airship behavior separately. Forebear admission, Estate pricing and Olivia's false-trigger snapshots remain the next branch-local targets in §6.

## Deferred findings

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away; review 2 reproduced it on two forks and asks for it here. Kept deferred (marked for ship-review): it is an engine-wide timing change (capture after committed instructions/simultaneous batches in `decision.rs::run_payment_frame`, `advance_event_batch`, `check_state_triggers`; preserve across choices, exact restore and grant loss; place at next priority) that needs a second card to witness; its own Task.
- **Mode admission for 3+ mutually distinct target clauses.** No printed card here; Markov's two clauses work. One short-circuit completion check in `play.rs::clause_has_targets` / `triggers.rs::relations_admit`.
- **Circle's linked predicate in a continuous scope.** `layers.rs::Eval::predicate_source` passes an empty linked lookup; no card uses it in a scope. Acquired-Circle witness also deferred.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.
