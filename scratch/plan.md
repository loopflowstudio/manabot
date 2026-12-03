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

**Performance.** Card-perf is complete. The five card-specific changes and shared printed text passed the final comparison in §15.

**Compression.** `6dab551cb` removed the intermediate state-trigger record and the empty spell announcement used to find sacrifice candidates. Four cards share the Act of Treason instructions. The 78 VOW tests, six related card tests, five engine tests and the frozen catalog digest check passed. Old Rutstein’s four mill outcomes now share one table. The performance figures in §15 describe the measured pre-compression engine.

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

1. **DONE `db0e216fc`, `0d261e9c0` — compute prospective entry characteristics without committing a game clone.** Replacement filters see the pre-entry counts and defender selection sees the arrival. The seventh through ninth Airship cross the threshold in play, and all three Ogre batches retain their post-step digest. Measurements in §7.
2. **DONE `7971afd42` — stop sacrifice admission once independent objects cover the count.** Competing mana sources keep exact reservation search. Payment choices keep battlefield order and exclude earlier reservations. Measurements in §8.
3. **DONE `928aaefaa` — share activation discounts across sources.** Each controller's Estates count Vampires once per revision. Source-relative discounts keep their asking object, and forks share the immutable totals. Measurements in §9.
4. **DONE `815565c79` — capture the source of a state trigger when it fires.** All 48 false checks at 16 Olivia grants took zero source snapshots. The fired occurrence retained its source and grant through a fork at trigger ordering. Measurements in §10.

**Shared engine-performance follow-ups.** Estate priority visits 80 / 224 / 704 source slots in the existing mana planner's `source_bounds`. The work grows with the number of sources and search calls even at fixed pricing. Olivia's observation constructs 8 / 16 / 32 grant payloads for 4 / 8 / 16 active grants. Both `shared_effects::project` and the per-permanent effect list build the same modification description and rules tokens. Those paths already exist on base, as does the layer dependency scan on attachments. Keep their general optimization with engine-performance. Preserve the shared effect records, member order, per-object output and vocabulary in any such work.

For each slice, repeat the focused release operation and compare its instructions, work and post-step digest. A full §5 sweep after implementation must retain the constructed digest, complete legal actions and native skip behavior. Run the focused debug witnesses with cache recomputation enabled, keep the observation capacities and compare the uninstrumented Steps and Search-64 behavior with §5. The numbers above are pre-change costs.

---

## 7. Authority entry measurements

The first pass (`b94457170`, review `973248368`) reproduced the eighth Airship entering tapped. It established the timing counterexample and produced no speedup. Under Authority the seventh Airship enters untapped as a noncreature, the eighth untapped as a creature, and the ninth tapped as a creature. The last two each gain Authority's controller one life. Krothuss offers its eighth Airship copy an opposing planeswalker as a defender. [CR 614.12](https://media.wizards.com/2026/downloads/MagicCompRules%2020260619.pdf#page=118) · [Theros Beyond Death release notes, Gods](https://magic.wizards.com/en/news/feature/theros-beyond-death-release-notes-2020-01-10)

Release measurements on the §5 host use the unchanged `authority-entry / resolution / step:resolve` workload. The comparison runs from `973248368` to `0d261e9c0`. A temporary example read the macOS process instruction counter around each timed operation. Counts below are medians of three forks.

| Returning Ogres | Before | After | Reduction | Board evaluations | Authority triggers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 540,431 | 285,937 | 47% | 10 → 2 | 4 |
| 8 | 1,024,470 | 467,393 | 54% | 18 → 2 | 8 |
| 16 | 2,132,892 | 823,538 | 61% | 34 → 2 | 16 |

The speculative game clone and zone move are gone from the production entry path. At 16, resolution still costs about 100k instructions more than the §5 base. The focused state and action digest was `41a1c3dcb2f779351f90317a48876eab455f8602b401341808075e942e251f49` in both arms. The eight-state sweep emitted 435 work rows and reproduced the §5 digest `71b91b5910be70279096bf7662abf553ab9bc2c7227abd488163afd0c1af10e0`.

The default-feature release Steps and Search examples ran unchanged under `/usr/bin/time -l`. Before this slice, Steps retired 36,615,318,610 instructions and Search retired 621,986,221,903. The first implementation (`db0e216fc`) raised those by 0.60% and 1.10%. Compiling the ordinary layer pass directly over the game (`0d261e9c0`) reduced both increments. Final Steps retired 36,715,354,161 (+0.27%) and Search retired 625,165,475,477 (+0.51%). The measured speedup is confined to the Authority entry operation. Across all three revisions, Steps finished the same 512 games in 117,146 steps, and Search preserved every action count and score digest across all 120 decisions. Neither workload hit its cap.

All 17 focused debug checks passed, including the Airship boundary, Krothuss and Olivia defender choices, copy replacement order, meld, manifest, ability loss, the layer and payment oracles, and every returning Ogre's tap and trigger. The three remaining `bench_states` debug self-tests passed. CI retains the full suites.

## 8. Blood sacrifice measurements

The release comparison used the final §7 engine and `7971afd42` on the same host. Counts are median retired instructions across three forks, measured around the operation. At each size both revisions offered the same ordered actions, produced the same payment witnesses and reached the same post-step states.

| Blood tokens | Forebear priority, one copy | Forebear priority, one copy per Blood | Second sacrifice committed, one copy per Blood |
| ---: | ---: | ---: | ---: |
| 4 | 42,921 → 40,454 | 70,957 → 64,991 | 261,381 → 258,237 |
| 8 | 65,205 → 58,310 | 149,547 → 118,442 | 451,237 → 409,309 |
| 16 | 122,113 → 106,672 | 371,399 → 239,495 | 959,040 → 738,142 |

A separate probe counted predicate checks during priority enumeration. With 4, 8 and 16 graveyard Forebears the counts fell from 30 / 90 / 306 to 20 / 36 / 68, with 12 / 22 / 42 priority actions. The single-Forebear fixture made eight checks at every size. In both fixtures each sacrifice prompt's representatives and aliases accounted for every eligible Blood exactly once, including after the first reservation. Each alias matched its representative's tapped state.

The focused `blood-payment` and `forebear-graveyard` runs matched all 24 work rows and digest `e52ec46bfe16fccbf7130b7da17014fb9715d6238c884916602aed35f4ce59d8`. The full eight-state sweep matched all 435 rows and the §5 digest. Eleven debug checks passed, including payment and layer oracles, the four benchmark self-tests, Forebear paying black mana with a third Blood, and all six ordered receipts using three distinguishable Blood.

Default-feature release Steps retired 36,561,368,235 instructions (−0.42% from §7) and Search retired 626,421,826,220 (+0.20%). Steps matched all 117,146 steps across 512 games. Search matched action counts, simulation counts and score digests for all 120 decisions. Neither run hit its cap. Candidate wall times were 7.33 s and 353.60 s on the shared host.

## 9. Voldaren Estate measurements

The same `voldaren-estates` release probe measured `7971afd42` and `928aaefaa` on the §5 host. The table reports median retired instructions over three forks. The cast starts at priority and ends at the payment decision for Voldaren Epicure.

| Copies of each permanent | Cast before | Cast after | Reduction | Cold characteristics before → after |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 580,123 | 575,098 | 0.9% | 63,959 → 58,814 |
| 8 | 1,033,417 | 1,002,776 | 3.0% | 125,679 → 95,331 |
| 16 | 2,514,392 | 2,374,801 | 5.6% | 314,742 → 175,584 |

A separate release trace counted discount queries, their state revisions and full predicate scans. At 4 / 8 / 16 Estates the cast made 4 / 8 / 16 queries on one revision. Each cast scanned once, down from 4 / 8 / 16 scans in §6. Cold characteristics also scanned once. Priority made zero queries, preserved 6 / 10 / 18 actions and used within 0.2% of its previous instructions.

The nine focused work records, ordered actions, payment witness digests and post-cast states matched digest `bfe59d0d0da20279c2ee9b7b2765ac3c666cc5be1ae343d950dcc3c64a9d44a0`. The eight-state sweep matched all 435 work records and the §5 digest. An initial owned table added 415 allocated bytes per Estate fork. Sharing immutable totals restored the previous bytes allocated per fork at all three sizes.

All 16 focused debug checks passed. The card tests cover a Vampire entering, changing controller and leaving, Waterbending Scroll counting Islands, and both manual and automatic restricted mana payments. Engine witnesses cover nested source-relative predicates, tapping and counter removal during payment, color totals across forks, and the layer and payment oracles. All four benchmark self-tests passed within those 16.

Default-feature release Steps retired 36,550,581,255 instructions (−0.03% from §8). All 512 games finished in the same 117,146 steps with the same digest. Search retired 624,450,801,704 instructions (−0.31%) and matched simulation counts, action counts and score digests for all 120 decisions with zero cap hits. The full test suites remain with CI.

## 10. Olivia state-trigger measurements

On the §5 host, the release comparison used the §9 engine and this pass. Both arms resolved Blood Fountain with 4, 8 and 16 attached Gifts and the same number of Olivia grants. Each cell gives the median retired instructions across three forks. The native step ends before the viewer's observation is built.

| Grants | Native game step before → after | Step including observation before → after |
| ---: | ---: | ---: |
| 4 | 253,155 → 200,263 (−20.9%) | 753,243 → 700,649 (−7.0%) |
| 8 | 445,217 → 332,931 (−25.2%) | 1,404,085 → 1,288,675 (−8.2%) |
| 16 | 886,872 → 668,988 (−24.6%) | 2,756,454 → 2,545,058 (−7.7%) |

A separate release trace counted three state checks per grant at each size. The 12 / 24 / 48 false conditions took zero source snapshots in all three forks at each size. The §6 profile found 48 snapshots at size 16.

Both revisions reproduced the same native-step digest `be10cae31e338ad983e51bd3e60daa59df1b6e6b62807f41656b314bfabd272c` and full-step digest `4669750d02265c7098fe78d98a539afc08bd4827f4be9e587e9b7af4b3052835`. The eight-state sweep matched all 435 work records, including fork allocation sizes, and the §5 digest.

All 16 focused debug tests passed. Olivia's death and High-Society Hunter's draw put two triggers in the player's ordering choice. A fork there retained the Ogre's exact appearance, grant, ability slot, inline effects and intervening condition through placement. Returning the Ogre to hand saved it on one fork. It went to exile on the other. Dark Depths, Mazemind Tome, a command-zone emblem, the layer and payment oracles, and all four benchmark self-tests passed.

Default-feature release Steps matched all 512 games and 117,146 steps, with 36,579,682,963 retired instructions (+0.08% from §9). Search matched simulations, action counts and score digests for all 120 decisions, with 622,419,153,542 instructions (−0.33%). Both finished without cap hits. All four planned optimization passes are ready for engine performance review. Full suites remain with CI.

## 11. Performance review, pass 2 — iterate

Pass 1 found the eighth-Airship timing error and had no optimized engine to measure. At 16 copies the four completed slices now use 61% fewer instructions for Authority's Ogre batch, 36% fewer for Forebear priority, 5.6% fewer for the Estate cast and 25% fewer for Olivia's native step. Including the viewer's observation reduces Olivia's gain to 7.7%. The Authority comparison uses Ogres, for which every arrival and trigger stayed the same. The corrected Airship boundary has its own debug witness. The stock eight-state sweep on the final engine reproduced all 435 deterministic work records and the §5 digest. All 28 focused debug checks passed, including the layer and payment oracles, ordered Blood payments, entering defenders and granted trigger identity.

The review compared the Task's synced base `865fe8975` directly with engine `815565c79` at checkout `7c4339c46` on the §5 M4 Max. Both builds used locked dependencies, default release features and unchanged example sources and inputs.

| Workload | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| Steps | 35,848,429,069 | 36,659,875,678 | +2.26% |
| Steps, repeat without sampling either process | 35,754,494,082 | 36,537,899,973 | +2.19% |
| Search-64 | 615,436,380,792 | 623,030,681,742 | +1.23% |

Steps matched all 512 games, 117,146 steps and the §5 digest. Search matched the per-decision action counts, simulations and both digest formats across all 120 decisions. Both finished without cap hits. The final candidate's two-second CPU samples included payment reservation, permanent observation and target admission in Steps, and cast admission, state-based actions and layer evaluation in Search. Fresh base sampling timed out. The earlier paired Search profiles in §6 cover different rollout positions. These samples do not attribute the curated instruction increases to a particular change.

**Dominating Vampire.** On the existing `dominating-vampire / resolution / step:resolve` checkpoint, doubling from 16 to 32 creatures per side raised cost 2.53×. The control gave the same trigger a fixed mana-value ceiling equal to its actual Vampire count at placement (N + 1). Each cell gives median retired instructions across three forks.

| Creatures per side before entry | Printed limit | Fixed limit |
| ---: | ---: | ---: |
| 4 | 169,101 | 216,628 |
| 8 | 269,698 | 276,960 |
| 16 | 532,440 | 372,600 |
| 32 | 1,348,206 | 590,901 |

Both arms matched the ordered actions, post-step states and digest `d181a2779524e4246f285c4517e4d6c806d0cdca0b3cda502871e0747e7550ef`. A size-64 attempt failed to reach the fixture's resolution checkpoint and supplies no measurement. In `managym/src/flow/triggers.rs`, `targets_for_characteristics` filters each candidate through `target_fits_clause_from` in `managym/src/flow/resolution.rs`. Each eligible creature evaluates the same `BattlefieldMatching` limit, scanning the controller's permanents again. The fixed control isolates a credible saving at 16 and 32. It is slower at 4 and 8. Both Dominating Vampire debug tests passed, including the loss of a target when a Vampire leaves before resolution.

**DONE `89ed374b6` — share the dynamic limit across one placement enumeration and recheck on submission and resolution.** The 4/8/16/32 measurements, alias test and matched-position Steps comparison follow in §12.

Estate priority still costs about 315k / 794k / 2,120k instructions at 8 / 16 / 32. Its §6 fixed-price control and source-slot profile locate the growth in the shared mana planner. Olivia's cold characteristics and trigger indexing still grow faster than board size on the attached-Gift fixture. The shared attachment scan and duplicate grant projection remain `engine-performance` follow-ups.

## 12. Dominating Vampire target enumeration

The measured engines are `815565c79` and `89ed374b6`. The same release probe measured the printed trigger in both. Each cell gives the median instructions across three forks of the §11 resolution checkpoint.

| Creatures per side before entry | Before | After | Reduction |
| ---: | ---: | ---: | ---: |
| 4 | 168,863 | 145,114 | 14.1% |
| 8 | 269,431 | 199,229 | 26.1% |
| 16 | 532,503 | 300,596 | 43.6% |
| 32 | 1,348,304 | 517,844 | 61.6% |

A separate release trace counted 9 / 17 / 33 / 65 eligible creatures and one limit evaluation per placement in every fork. The previous filter evaluated the limit for every eligible creature. Each of the four work records and the `d181a277…` digest matched §11. The eight-state sweep reproduced all 435 work records and the §5 digest. Nine focused debug checks passed, including all four bench_states self-tests, both layer/payment oracles, ordered representatives and their alias, successful control change, and a target lost before resolution.

The default uninstrumented release Steps run retired 36,582,899,430 instructions. All 512 games and 117,146 choices matched the §5 digest with zero caps. Search retired 622,767,836,018 instructions, reproducing all 120 action counts, simulations and both kinds of digest with zero caps. These totals are 2.32% and 1.19% above the §11 base measurements, using the unsampled repeat for Steps. Full suites and the same-runner time budget remain with CI.

### Curated Steps attribution

The preceding review's fresh base CPU sample timed out. This pass measured the same positions on synced base `865fe8975` and candidate `89ed374b6`. Temporary default-feature release builds enabled one instruction probe at a time, reading `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` at function entry and exit. Across the first 64 seeds, 16,642 choices matched. Building the returned observation and outcome cost 56.2M additional instructions. Within observations, populating visible card rows cost 36.5M more, player rows 7.5M more and permanent rows 5.2M more. Priority enumeration across callers cost 6.1M more.

The full 512-game comparison reproduced the same game digest and the complete action tape in every run. The BLAKE3 digest of each action count followed by its selected index, both little-endian u32, was `0e5ad4125e74bc1aaf770ab6b05084f86e3f7b66d3d4bdb2f01239e302b521a7`. Counts below are millions of retired instructions, including probe overhead.

| Inclusive scope | Base calls | Candidate calls | Base | Candidate | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Env::step_once` | 117,146 | 117,146 | 35,255.1 | 35,803.8 | +548.7 |
| `finish_game_step` (returned observation and outcome) | 117,146 | 117,146 | 16,576.4 | 16,984.2 | +407.8 |
| `Observation::populate_cards` (includes reset observations) | 117,658 | 117,658 | 3,711.5 | 3,966.0 | +254.5 |
| `Game::step` | 117,146 | 117,146 | 19,321.2 | 19,475.2 | +154.0 |
| `evaluate_board` across all callers | 220,889 | 221,255 | 5,032.1 | 5,177.1 | +145.0 |

Within the measured step, most of the extra instructions occurred while constructing the return value. Visible card rows in `managym/src/agent/observation.rs` were its largest measured component. Layer evaluation in `managym/src/flow/layers.rs` grew on the same action tape and can run inside either observation or rules work. The scopes overlap and were measured in separate runs. The uninstrumented whole-process difference includes setup, destruction and work outside those scopes. The probes locate costs without identifying a single source change that explains the whole regression. Pass 3 reviews these paths against the paired figures in §13.

## 13. Performance review, pass 3 — iterate

Pass 2 asked for one Vampire count per target enumeration and a matched-position profile of Steps. At 32 creatures per side, placement now evaluates the limit once across 65 candidates and retires 517,844 instructions, down from 1,348,304. Doubling from 16 to 32 now costs 1.72×, down from 2.53×. The four placement records and the full 435-record sweep matched their §11 and §5 digests. All 78 VOW debug tests and both the layer and payment oracles passed on the reviewed engine. The target tests exercise folded copies, control change and the target becoming illegal before resolution.

Fresh locked, default-feature release builds on the M4 Max compared synced base `865fe8975` with checkout `407b7850b` (engine `89ed374b6`). The curated example sources, decks and lockfile match. Counts are whole-process retired instructions with the stock binaries.

| Workload | Base | Candidate | Change | Behavior |
| --- | ---: | ---: | ---: | --- |
| Steps | 35,830,376,017 | 36,598,901,565 | +2.14% | 512 games, 117,146 steps, digest `14376018159429316568`, zero caps |
| Search-64 | 615,321,285,146 | 623,177,163,125 | +1.28% | All 120 action counts, simulations and both digest formats matched, zero cap hits |

**Visible card rows.** The earlier base CPU sample timed out. This review profiled both stock binaries in separate runs by sampling the main thread with a process CPU timer. Both Steps profiles reached mimalloc's fresh-page path while `Observation::printed_characteristics_data` cloned the printed rules text. The call sites in both release binaries read the `text_box` field. The samples locate that allocation. The §12 matched-position counters quantify the 254.5M additional instructions in the enclosing card-row builder. Search profiles reached priority enumeration and ordinary layer evaluation on both revisions.

On the same Steps binaries, `MIMALLOC_SHOW_STATS=1` reported **27.2k total allocator pages on base and 126.2k on candidate**. Peak live pages were 207 and 213. With `MIMALLOC_ARENA_EAGER_COMMIT=1` the totals were again 27.2k and 126.2k, and the candidate still retired 2.22% more instructions. All four statistics runs matched the stock digest. These totals cover the whole process. How many of the extra pages came from rules-text clones remains open.

**DONE `d95cc4c30` — attribute page requests by caller, isolate the catalog contribution and share printed face text with viewer rows.** The full-catalog result and controls are in §14.

## 14. Allocator page attribution

A temporary Cargo path patch to the locked `libmimalloc-sys 0.1.49` recorded the block size and up to 19 return addresses at the fresh-page counter in `v3/src/arena.c`. Each arm built in its own target directory. Addresses were adjusted for the executable slide and grouped by size class and first caller outside allocation helpers using `nm -n -C`. The Steps example hashed each action count and choice as two little-endian u32s. On the same M4 Max, all three release builds reproduced the §12 action tape, 117,146 steps, and the §5 game digest. These are allocator pages acquired over the process lifetime. Requests at a caller need not be proportional to the live bytes that caller owns.

| Page acquisitions | Base `865fe8975` | Full catalog, engine `89ed374b6` | Candidate engine, base catalog |
| --- | ---: | ---: | ---: |
| All sizes | 27,365 | 126,221 | 27,441 |
| 224-byte blocks | 1 | 83,174 | 1 |
| Of those, printed rules-text clone in `printed_characteristics_data` | 0 | 62,157 | 0 |
| 2,560-byte blocks | 12 | 29,968 | 12 |
| Of those, `build_continuation_frames` | 0 | 10,473 | 0 |
| Of those, `pure_payment_model` | 0 | 10,193 | 0 |
| Of those, `populate_cards` | 0 | 5,961 | 0 |
| All other block sizes | 27,352 | 13,079 | 27,428 |

Across sizes, the printed rules-text clone requested 4,977 / 62,931 / 4,991 pages respectively. Symbolizing the return address placed it at the second string clone in the printed characteristics builder, after the name. The control restored the two original VOW cards, the original token catalog and the two printing tables on the candidate engine. This accounts for 98,780 of the 98,856 extra page acquisitions on this tape. The unchanged gameplay still allocates rows, payments and frames. Their page costs depend on which definitions the allocator already holds.

### Full-catalog result

Each printed face owns its rules text as an `Arc<str>`. A visible card, spell, permanent or private sideboard entry takes its reference from the face it already displays. A transform can replace that face while an earlier observation retains its original text. Historical JSON deserializes the recorded text directly.

The stock, locked release examples ran without the allocator probe or benchmark features. Base and pre-change counts are the same-machine §13 measurements. The last column compares the new run with the synced base.

| Workload | Base instructions | Before sharing | After sharing | After vs. base |
| --- | ---: | ---: | ---: | ---: |
| Steps | 35,830,376,017 | 36,598,901,565 | 35,620,898,528 | −0.58% |
| Search-64 | 615,321,285,146 | 623,177,163,125 | 624,472,684,512 | +1.49% |

Steps retired 2.67% fewer instructions than the preceding candidate. Stock page acquisitions fell from 126.2k to 52.6k, with 212 pages live at peak. Search retired 0.21% more instructions than the preceding candidate. All 120 Search action counts, simulations, game digests, score digests and cap counts matched §13.

A separate replay hashed the canonical viewer JSON including history returned from all 512 resets and 117,146 steps. Both full-catalog engines produced `a365ce702ee24e0d63ff0b0eff4d3b440fccd707679adada179be5a72c2fab15`. Both runs reproduced the Steps digest with zero caps. All 435 constructed work records and the §5 digest matched, as did the four Dominating Vampire resolution records through 32 copies and the §11 digest.

All 12 focused debug tests passed, including the retained hand observation across Bloodseeker's transform, copied spell and token rows, catalog conformance, clone allocations, both layer/payment oracles and all four `bench_states` self-tests. A Python 3.13 smoke using the rebuilt extension read the Bloodseeker hand text, private Blood Fountain sideboard text and Blood token text, and round-tripped the observation JSON byte for byte.

The planned optimization passes are complete. Advance to engine-performance review with the Search and page-count residuals above. The shared Estate payment and Olivia attachment work from §11 remains with engine-performance. CI owns the full suites and the same-runner timing gate.

## 15. Performance review, pass 4 — advance

Pass 3 asked which callers acquired the extra allocator pages on the 512-game tape. The §14 catalog control accounted for 98,780 of the 98,856 extra acquisitions. Of the 83,174 full-catalog acquisitions for 224-byte blocks, 62,157 came from copying printed rules text. Sharing each face's text brought stock Steps from 126.2k to 52.6k pages and removed its instruction regression. Base used 27.2k pages. The viewer JSON digest, including history, matched before and after sharing across every reset and step.

This review rebuilt synced base `865fe8975` and checkout `6a1db3fcd` (engine `d95cc4c30`) on the same M4 Max with the locked default-feature release builds. The curated examples, deck lists and lockfile matched. Separate unsampled runs gave the following whole-process retired instructions.

| Workload | Base | Candidate | Change | Matched behavior |
| --- | ---: | ---: | ---: | --- |
| Steps | 35,778,204,043 | 35,572,008,676 | −0.58% | 512 games, 117,146 steps, digest `14376018159429316568`, zero caps |
| Search-64 | 615,286,976,199 | 624,354,502,301 | +1.47% | All 120 action counts, all three simulation totals and both score digest formats, zero cap hits |

Separate CPU-timer profiles covered the complete workloads on each revision. Both Steps profiles reached allocator page acquisition. Both Search profiles reached ordinary layer evaluation, payment-source enumeration and priority actions. Search remained more expensive in both the §14 run and this repeat. Sampling did not isolate a VOW-specific caller that explains the difference. The 1.47% is an instruction cost; elapsed-time acceptance stays with the same-runner CI gate.

The final release instruction probe reproduced all 435 ordered-work records and the §5 digest. The four Dominating Vampire placement records also reproduced the §11 digest. Placement took 310,525 instructions at 16 creatures per side and 534,795 at 32 (1.72×). At 4 / 8 / 16 copies, Authority rebuilt the board twice at every size, Forebear priority cost 65k / 119k / 240k instructions, and Olivia's full resolution cost 701k / 1,286k / 2,535k. All 89 focused debug checks passed, including all 79 VOW tests, the payment and layer oracles, copied spell and token observations, and all four stress-harness tests.

The remaining superlinear shapes are the shared engine-performance follow-ups from §§6 and 11. From 8 to 16 copies, Estate priority rose 2.56× and casting rose 2.39×. Fixed-price Estates still exercise the shared mana planner's source scan. On Olivia's attached-Gift board, cold priority characteristics rose 2.38× and the trigger query rose 2.33×. The base attachment control already shows superlinear layer work, and the shared observation path still projects each grant twice. The measured card-specific repeated scans, speculative game clones, unused trigger snapshots and printed-text copies have been removed. The profiles supply no further card-branch optimization. Advance to compress. Full suites remain with CI.

## Deferred findings

- **State-trigger timing inside one resolution (CR 603.8).** Olivia exiled and returned within one resolution (Airbender Ascension end-step) misses that her reanimated Ogre's trigger should fire while she is away; review 2 reproduced it on two forks and asks for it here. Kept deferred (marked for ship-review): it is an engine-wide timing change (capture after committed instructions/simultaneous batches in `decision.rs::run_payment_frame`, `advance_event_batch`, `check_state_triggers`; preserve across choices, exact restore and grant loss; place at next priority) that needs a second card to witness; its own Task.
- **Mode admission for 3+ mutually distinct target clauses.** No printed card here; Markov's two clauses work. One short-circuit completion check in `play.rs::clause_has_targets` / `triggers.rs::relations_admit`.
- **Circle's linked predicate in a continuous scope.** `layers.rs::Eval::predicate_source` passes an empty linked lookup; no card uses it in a scope. Acquired-Circle witness also deferred.
- **Dynamic `TargetRequirement.max_mana_value` with announced X.** `target_fits_clause` builds a fresh frame, so X reads 0; the source-power graveyard special case returns before checking a maximum. No card here uses X. Fix: pass announcement values into placement, retargeting and resolution.
- **Damage-trigger role binding.** Changing `DealsDamage.to` from Any to Permanent switches `Triggering` from dealer to recipient; a departed recipient with `This`/`ThisOr` fails in `damaged_permanent_matches`. Correct for Vampire Slayer as printed; general fix binds the damaged object independently of the filter and evaluates live or LKI alike.

## Publication sync

Synced with main's FRA payment and choice change at `ac7e2ee22`. VOW uses
the shared payment costs and restrictions, with distinct Blood sacrifices
checked before offers and reserved until payment completes. Prospective
entry reads use main's shared expression evaluator and keep its entry
payments, Aura choices and timed copies.

On the combined engine, all 78 VOW tests, 21 catalog tests, 97 observability
tests and the multi-sacrifice waterbend regression passed. Academy replayed
its recorded fixture Commands. Its eight choice-navigation tests and 121
prompt tests passed, along with 124 pinned pilot and text observation tests
and the public API check. The combined native conformance receipt records 14
cases and 2,810 commands with the same outcomes and Phase results as main.
The authored-match receipt covers 174 commands across live, headless and
replay, including 1,050 viewer checks and the stale-object witness.

The performance measurements above describe the earlier engine. The
same-runner Engine Budget and full suites are CI checks. Olivia's
within-resolution leave-and-return timing remains listed under Deferred
findings for ship review.
