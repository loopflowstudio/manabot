# FRA Special Guests

Reality Fracture’s ten Play Booster guests now have playable definitions. Consider
and Sublime Epiphany were already present. The eight additions live with their
first paper printings and each has an SPG reprint row. FRA still has no standalone
booster index. The cube research ledgers record the pre-implementation snapshot.

| Guest | Set | Behavior covered by the directed tests |
|---|---|---|
| Necrodominance | MH3 | Skip the controller’s draw step, pay life at end step, set maximum hand size to five and exile owned graveyard moves. |
| Flesh Duplicate | WHO | Copy the entering face, granting vanishing 3 only when it lacks vanishing. The last time counter triggers sacrifice. |
| Consign to Memory | MH3 | Counter a triggered ability or colorless spell. Replicate copies can choose new targets, and the replicate trigger can itself be countered. |
| Mind Twist | LEA | Discard X distinct random cards in one batch, or the whole hand if it contains fewer than X. |
| Root Maze | TMP | Both players’ artifacts and lands enter tapped, including tokens. |
| Austere Command | LRW | Resolve two distinct modes in printed order, including permanents returned by an earlier mode. |
| Eye of Ugin | WWK | Reduce the controller’s colorless Eldrazi spells and tutor a revealed colorless creature. |
| Splinter Twin | ROE | Grant the enchanted creature a tap ability. Its hasty copy uses last known information and is exiled by a delayed trigger. |

## Rules and verification

- Turn advancement and the priority preview consult the same step-skip rule.
- The latest static hand-size setting supersedes earlier adjustments. Later
  player effects can adjust a numeric maximum or remove it (CR 402.2, 613.11).
- Necrodominance uses the grouped number choice. Its offers and payment check
  read the same life budget, including when life is locked or exceeds 255.
  Ownership determines the graveyard destination for cards and tokens (CR 400.3).
- Vanishing gets entry counters from the face that will enter. Printed,
  copied and granted keywords expand into the same triggers. Each trigger in a
  grant has a distinct ability index.
- Consign uses the engine’s stack-target legality check for the spell and its
  copies. X offers and commits share one validator. A commit prices the single
  announced amount.
- The five benchmark recipes exercise life payment, replicate, vanishing,
  random discard into exile and delayed token exile at sizes 4, 8 and 16.

The original mechanism proposals and Phase, Forge and XMage references are in
`c0a245a5d:scratch/plan.md`. The implementation choices and rule interactions
are in [the decision notes](questions.md).

## Card performance check

At `f0f27255f7`, the release build of `bench_states` with Cargo's `benchmark` feature ran all five recipes at sizes 4, 8 and 16 through every applicable layer. The 384 rows produced digest `2b7bbf033233cb75689891bf802511db1a7a49732663121afb891e1a44efb7ea`. Payment-search `calls` and `states` were zero throughout.

| Recipe and checkpoint | Work counted | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| Necrodominance, life payment at 64 / 128 / 256 life | Payment ranges offered | 2 | 3 | 5 |
| Consign, replicate count and original target (each) | Search simulations | 20 | 36 | 68 |
| Consign, same two checkpoints (each) | Trigger sources examined by search | 80 | 288 | 1,088 |
| Flesh Duplicate, board with vanishing copies | Trigger sources examined in 8 simulations | 568 | 1,136 | 2,272 |
| Mind Twist, resolve X discards with Necrodominance | Trigger sources examined in one resolution | 4 | 8 | 16 |
| Splinter Twin, end step with pending exiles | Board rebuilds in 8 simulations | 212 | 264 | 370 |

Consign's two search checkpoints each offered N + 1 actions. Four simulations per action examined N prowess sources apiece, giving exactly 4N(N + 1) source checks per reply. Choosing the original target once examined only N sources.

The uninstrumented release examples used the default Cargo workspace selection, the locked dependencies and their default workloads on the same Apple M4 Max (rustc 1.98.1). Each instruction count comes from one direct binary invocation under `/usr/bin/time -l`.

| Benchmark | Base `9b7f9d32df` instructions | Candidate `f0f27255f7` instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,889,374,486 | 36,760,109,550 | −0.35% |
| `bench_search` | 655,824,272,204 | 653,610,321,189 | −0.34% |

Both builds completed the same 512 games in 117,146 steps with digest `14376018159429316568`. Search matched every action count and full score digest over 40 decisions per seed, with zero cap hits.

| Search seed | Simulations | BLAKE3 score digest on both builds |
|---:|---:|---|
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

**Route to `optimize`.** Scope `engine-measure` to the `search` layer at `consign-replicate/replicate-count` and `consign-replicate/targets`. Determine how much work is required by the growing choice and trigger counts. Pre-existing global search or trigger costs belong in separate `engine-performance` Tasks.

The repeat at `6a617ebba8` (same engine as `f0f27255f7`) reproduced the 384-row guest digest above. The default uninstrumented release binaries ran sequentially under `/usr/bin/time -l` against `9b7f9d32df` on the same M4 Max. The 512-game digest, all three full score digests, action counts and cap hits matched again.

| Workload | Base wall (s) | Candidate wall (s) | Base instructions | Candidate instructions | Instruction change |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 3.05 | 3.13 | 36,899,132,539 | 36,758,095,034 | −0.38% |
| `bench_search` | 42.53 | 50.15 | 655,763,913,359 | 653,405,808,871 | −0.36% |

Wall times include process startup on a contended host (one-minute load average 81.86 at the start of profiling). They do not establish a throughput change.

### Consign search profile

With N Swiftspears, either checkpoint offers N + 1 choices. Each of four worlds tries every choice once. Casting Consign in each simulation produces N separate prowess triggers, one per Swiftspear. At both checkpoints, all 80, 288 and 1,088 source examinations at N = 4, 8 and 16 yielded a trigger. Each rollout reached its four-step horizon.

| Checkpoint | Instructions per reply, N = 4 | N = 8 | N = 16 |
|---|---:|---:|---:|
| Replicate count | 4,921,098 | 10,078,540 | 36,457,385 |
| Original target | 5,501,024 | 7,978,906 | 23,060,660 |

These are medians of the harness's three replies. A temporary release driver read macOS `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately around `flat_mc_scores(4, 1, 23, 4)`, excluding setup and the outer fork. This command runs the stock workload.

```sh
cargo run --locked --release --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- consign-replicate --sizes 4,8,16 --layers search
```

One direct invocation of that release binary retired 753,186,376 instructions including setup and all four checkpoints. Its digest was `369f2a03a222b06ac2c91437302cc0fa6fcf4c1648a45e0de2e5ec117ce47a87`.

The four-world CPU profiles captured only 9 samples inside search at replicate count and 5 at original target. A second diagnostic selected each checkpoint separately and used 16 worlds × 4 rollouts, keeping seed 23, the four-step horizon, the three sizes and the ordinary choices. macOS `sample` at 1 ms captured the following inclusive counts inside `flat_mc_scores`, excluding setup.

| Stack in search | Replicate count (164 samples) | Original target (142 samples) |
|---|---:|---:|
| Recompute `legal_x_values` inside `announce_x_action` | 61 | 0 |
| Advance spell payment (`advance_payment`) | 29 | 38 |
| Match an event's triggers (`check_triggers_for_event`) | 12 | 12 |

The replicate-count scan alone accounted for 37% of samples at that checkpoint. After the chooser picks one count, the engine prices counts 1 through the first unaffordable value again to test membership. At N = 16 that means 17 affordability probes for each of 68 simulations, including simulations that chose zero. At original target, payment, turn advancement and handling the resulting triggers account for much of the work. General layer rebuild, payment and fork costs remain topics for `engine-performance`. The profile supports one slice here.

#### Single-value validation

The pass started at `9db1755fb`. With `a8a785a3a`, committing a positive Consign replicate count prices that count once. Zero keeps its existing payment rule. An unaffordable count leaves the announcement pending. Each simulated cast still matches every prowess trigger.

| Instructions per four-world reply | N = 4 | N = 8 | N = 16 |
|---|---:|---:|---:|
| Replicate count after the change | 4,504,964 | 7,674,938 | 22,431,922 |
| Change from the profile above | −8.5% | −23.8% | −38.5% |
| Original target after the change | 5,655,276 | 7,745,187 | 22,845,365 |
| Change from the profile above | +2.8% | −2.9% | −0.9% |

The scoped readings used the same macOS instruction counter around the same search call, taking the median of three replies. The stock Consign search retired 752,074,194 instructions before and 739,375,389 after, including setup and all four checkpoints. All 12 rows matched in every deterministic field, including simulations, horizon hits, trigger matches and first payment witnesses. The 384 rows across all five recipes reproduced the digest above.

The default uninstrumented release binaries ran once each on the same M4 Max. The 512-game step digest and all three search score digests matched those above. The two builds agreed at every decision on action count, with the same simulation totals and zero caps.

| Workload | Pass base instructions | Candidate instructions | Change | Base / candidate wall (s) |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,740,488,910 | 36,689,271,802 | −0.14% | 3.76 / 3.14 |
| `bench_search` | 653,359,076,825 | 652,331,561,251 | −0.16% | 43.59 / 40.26 |

#### Performance review decision

Advance to `compress`. The engine tree at review commit `76952e16e` matches the measured candidate `a8a785a3a`. The CPU profile attributed 61 of 164 replicate-count search samples to rechecking the full offer. The commit now checks one count. That saved 38.5% of instructions per reply at 16 sources. At the original-target checkpoint, the four-source case cost 2.8% more and the larger cases cost slightly less. The profile showed no full-offer scan there.

On the same M4 Max, a fresh uninstrumented release run retired 36,685,765,783 instructions in `bench_steps` and 652,303,171,460 in `bench_search`, respectively 0.58% and 0.53% below the repeat measurements of Task base `9b7f9d32df`. The 117,146-step digest and all three full search digests matched, with zero caps. The five guest recipes reproduced the 384-row digest. All four directed Consign tests passed in debug, including rejection of a stale, unaffordable count followed by a successful legal choice. The pass verifier also records a pass for the measured engine commit.

The remaining superlinear trigger count at both Consign checkpoints follows from four simulations per offered action and one prowess trigger per source per simulation. At 16 sources, all 1,088 source visits matched triggers. The profile and instruction counts identify no further guest-specific regression. Shared payment, layer rebuild and fork costs remain follow-ups for `engine-performance`. Host contention limits the speed claim to retired instructions.

---

## Build slices (riskiest primitive first)

### Slice 1 — Necrodominance (M1–M4): built in `70d1980cd`. 5 directed tests in `cards/tests/cards/mh3.rs`; observability + catalog roots, `rules_tests` (296), `card_tests.py` pass. M3 shipped as `GraveyardMover::OwnedBy(Actor)`; M4 shipped as `EntryChoiceKind::LifeToPay` on the existing `ChooseEntryValue` number choice (no new Effect/Decision; payments cap at 255). See `scratch/questions.md`. Deferred to CI/handoff: Python suites (no built extension in this checkout), full card roots, reprints/boosters/Scryfall rows (Slice 4).

### Slice 2 — Flesh Duplicate (M5): built in `b384199c6`. 4 directed tests in `cards/tests/cards/who.rs`; observability (99), catalog (22), s_z (156), `rules_tests` (296), engine lib `state_edit|counter|ward|copy` (74), `card_tests.py` pass. Vanishing is `StaticAbility::Vanishing(u8)` (0 = bare); entry counters read the entering face like loyalty/lore; `StaticAbility::keyword_triggers` is the one Ward/Vanishing trigger expansion; `GameEvent::LastCounterRemoved` comes from `Game::change_counter_total`. See `scratch/questions.md`. Deferred: Python suites (no built extension), stress recipe `flesh-duplicate-vanishing` (Slice 4), possible Engine Budget digest move from the new event.

### Slice 3 — Consign to Memory & Mind Twist (M6–M7): built in `d068e1612`. 3 directed tests in `cards/tests/cards/mh3.rs` (targets, replicate retarget, countering the replicate trigger), 3 in `lea.rs` (X clamp/zero, seed replay, Necrodominance exile batch), 1 text test in `ability_description.rs`; roots m (130), h_l (103), observability (99), catalog (22), fra `curse_marred`, engine lib `target|impact|ability_description` (71), `rules_tests` (296) pass. M6 shipped as `TargetSpec::AbilityOrSpellMatching { ability: StackAbilityKind, spell: CardPredicate }` (no `Option`, no `ActivatedOrTriggered`); `StackObject::ability_kind()` is the one kind read. M7 shipped as planned (`DiscardAtRandom { who, count }`, one `choose_multiple` batch). Replicate copies' new-target offers omit the current target (existing behavior). Deferred: Python suites, stress recipes `consign-replicate` / `mind-twist-necro` (Slice 4).

### Slice 4 — Composing guests, printings, fixtures, stress states: built in `632c852f0` (cards, reprints/boosters rows, Scryfall rows) and `6e5be7603` (`examples/bench_states/spg.rs`: `necro-pay-life`, `consign-replicate`, `flesh-duplicate-vanishing`, `mind-twist-necro`, `splinter-twin-board`). Directed tests: `tmp` 1, `lrw` 2 (printed-order bullets with Necrodominance; Banishing Light returns mid-resolution per CR 610.3c), `wwk` 2 (cost reduction incl. changeling and Consign countering, tutor), `roe` 5 (copy + end-step exile, LKI, opponent activation, Consign counters delayed trigger, Flesh Duplicate copy keeps vanishing 3). `spg_stress_shapes_reach_their_choices_at_every_size` covers 4/8/16. Deferred: Academy fixture refresh and tour (see handoff record).

### Slice 5 — Concept-review fixes F2–F4: built in `632148c83`. F2 `EntryChoice::Number(u32)`, no payment cap (`mh3.rs` pays 256 and 300 at 300 life); F3 one `Game::skipped_step` rule read by `skip_steps_if_required` and `step_after_passes` over `turn::position_after` (lib `flow::step_skip_tests`, 2); F4 enumerated `ability_index` for layer `GrantStatic` keyword triggers (`who.rs` `granted_vanishing_triggers_are_distinct_abilities_of_the_grant`), `maximum_hand_size` cites CR 613.11. No finding changes later passes.

### Slice 6 — Built in `a8a785a3a`. X offers and commits share one legality check. Committing a replicate count prices only the chosen count. Measurements are under “Consign search profile.”

## Review targets
All four post-Slice-5 targets met per the concept review at `c5b2ed4c7` (`.lf/scratch/concept-review.html`): uncapped life payment (300 life pays 256 and 300), one `Game::skipped_step` rule, distinct granted `ability_index`, Slice 1–4 checks unchanged. No open target; the remaining review finding (F1) is deferred below.

The reading order in `scratch/tour.yaml` covers the shared step-skip rule, its directed tests and the X announcement change.

## Deferred findings
- **F1 — fold the six stack-target `TargetSpec` variants** (`Spell`, `SpellMatching`, `Ability`, `AbilityOrSpellMatching`, `SpellOrAbility`, `SpellOrAbilityWithSingleTarget`; `managym/state/src/ability.rs:3290-3320`) into one `StackObject { spells, abilities, single_target }` spec. **File Task.** Separate outcome; it changes catalog program tokens for every counterspell and Stifle-style card and likely needs a declared `pinned_pilot.py` record, which a person decides. `AbilityOrSpellMatching` stays in this branch.
- **`SkipStep(Untap)` would not fire** (a new turn enters untap without `advance_step`). **Drop** — no card uses it.
- **SBA counter annihilation and 0-loyalty paths emit no `LastCounterRemoved`.** **Drop** — no card triggers on those kinds (also in `scratch/questions.md`).
- **`EntryChoiceKind` naming** now carries a payment (`LifeToPay`). **Drop** — revisit only if `EntryChoiceKind` is renamed for its own reasons.

- **`turn::position_after` ignores scheduled additional combats.** Skipping a combat phase while an extra combat is pending skips only the original phase, as before. **Drop** — no card in this batch reaches it.

## Handoff check record
- Final build slice, tested at `6e5be7603` (+ fixture refresh): card roots h_l 105, m 130, n_r 128, s_z 159, catalog 22 (incl. `scryfall::`), observability 99 (6 s); `conformance_tests` 3 (91 s); engine lib `state_edit` 23; `card_tests.py`; `verify_plan.py run --base 130ed8deb` passed in 60 s (rules_tests 296, vector_env 40); bench_states `spg_stress`, `vow_stress`, `recipes_reach_large_boards`; release extension rebuilt (124 s); pytest `test_text_observation -k "label or every_observed_field"` 14, `test_input_scales` 14, `test_effect_vocabulary`+`test_admission`+`test_pinned_pilot` 21, `test_game_state_edits` 30, `tests/academy/test_choice_navigation.py` 8. Academy fixtures refreshed; `scratch/tour.yaml` rewritten.
- Slice 5 review fixes, tested at `632148c83`: engine lib `step_skip|layers|tick|entry|state_edit` 54 (89 s build); card roots m + observability + s_z 389 (61 s); `verify_plan.py run --base 670ce72e1` passed in 245 s (conformance_tests, rules_tests, every card root, dev extension build, pytest 224); bench_states `spg_stress` (`--features benchmark`, 46 s). Academy fixtures not refreshed (no offer label or serialized shape changed); `scratch/tour.yaml` still pins `c60153bde`.

- Slice 6, tested at `a8a785a3a`. Catalog check passed in 3.8 s. Nine directed tests across MH3, GPT, TLA and BFZ passed in 0.1 s after a 47 s build. The pass verifier against `9db1755fb` passed in 245 s, covering 3 conformance, 296 rules, 2,215 card, 40 vector and 224 Python tests. The 18 layer-cache and payment checks passed in 0.9 s and all six debug benchmark self-tests passed in 37.5 s including the build. The uninstrumented release and guest recipe results are in “Consign search profile.”

- Compress handoff at `e0eae4ab4`. The card catalog type-check passed.
  One two-job debug build passed all 84 selected Rust checks, including
  3 conformance tests, 11 Scryfall catalog tests, 23 native state-edit tests,
  the exhaustive effect-token witness and directed tests for all eight guests.
  All 6 debug benchmark fixture tests passed, including guest checkpoints
  at sizes 4, 8 and 16. With the CPython 3.13 dev extension rebuilt and
  atomically installed, 14 text label and field checks and 14 policy input
  scale checks passed. Release measurements above are from the performance pass.
