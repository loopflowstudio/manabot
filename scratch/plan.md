# MTG-529: a native heuristic that beats trained w160l8

## Outcome

`native-v4` replaces `native-v3` as the built-in heuristic (`managym.Heuristic`,
`PlayerPolicy::Heuristic`, the arena `heuristic` anchor). Against
`tla_trophies_colab_500k_v2/w160l8@40902` (`policies/00002000-raw.safetensors`,
float32, policy-only, sampled) on held-out TLA trophy deals it scores above
50%; `native-v3` scores 10.2% (13W–115L over 128 games).

It stays a pure function of `Observation` plus public card definitions, with
per-seat decision memory only, deterministic, and far under a millisecond a
decision.

## Done when

- 160 held-out deals (640 games, closed decklists, 4 crossed legs) against the
  checkpoint give the heuristic more than 50%, with 0 invalid games. With
  sampling noise of about ±2% at 640 games, a result of 50–54% is reported as
  "at parity", not as a win.
- Mean selection cost stays under 50 µs and no decision exceeds 1 ms on the
  M4 Max; 128 heuristic-vs-heuristic trophy games finish in under 5 s.
- `HEURISTIC_VERSION == "native-v4"`; a seat declaring `native-v3` is refused
  with the existing "Use a new tournament" error; stored `native-v3`
  tournaments remain readable records.
- `experiments/reports/native_heuristic_v4.md` states the question, the
  result against the checkpoint, the result against `native-v3`, speed, and
  limits.

## Acceptance check

```bash
uv run python -m experiments.native_heuristic_v4 --split held_out \
  --deals 160 --checkpoint .runs/mtg529/policy/00002000-raw.safetensors \
  --output-dir .runs/mtg529/held-out-160
```

Expected: 640 completed games, 0 invalid, heuristic score above 0.5 with its
interval. Add `--timing-deals 32` for 128 self-play timing games. The checkpoint (sha256 `26ff27b7…951f37`) comes from
`doppler run -p manabot -c prd -- uv run etude fetch …`; an identical copy is
at `/Users/jack/src/manabot.mtg-527-upgrade-to-etude/.runs/eval-throughput/policy/`.

## What was checked

- **Speed has two orders of magnitude of room.** v3 costs 4.1 µs a decision
  through the Python binding, observation clone included (60 heuristic
  self-play games on training pools, 15,340 decisions, probe in
  `/tmp/mtg529/probe.py` run from the built MTG-527 checkout). A bounded
  combat search of some thousands of nodes fits.
- **Where decisions are.** Same probe: Priority 75.2%, DeclareAttacker 9.9%,
  PayOrNot 4.2%, DeclareBlocker 4.0%, ChooseTarget 2.5%, Modal 1.3%,
  OrderTriggers 0.8%, LookAndSelect 0.7%, Scry 0.6%, Waterbend 0.6%,
  Discard 0.3%, LegendRule ~0%. The engine has 14 `ActionSpaceKind`s; v3
  falls through to `fallback()` on Modal, Scry, Waterbend, OrderTriggers and
  LegendRule, 3.3% of decisions. Sacrifice, exile, X, colour, damage
  division and the London mulligan arrive inside those kinds; their exact
  identity is in `Observation.continuation` and `ActionOption` flags (see
  `prompt.rs`). The probe did not count opening decisions. So the unhandled
  prompts are a minor lever; priority and combat are 89% of decisions and
  carry the gap the brief measured (attack 49–58% vs 76%, block 41–59% vs
  70%).
- **No decision in the probe offered more than 64 actions**, so the
  `heuristic:64` cap used by the trophy benchmark hides nothing in practice.
- **The iteration loop is fast enough to tune against the real target.**
  `experiments/eval_throughput.py` already plays this checkpoint against the
  heuristic on the trophy deals: 512 games in 89 s on MLX with 2 workers
  (`…mtg-527…/vector-m4-w160-shared-arena/summary.json`). It only deals from
  `playable("held_out")`; the new driver adds the train split.
  7,859 training pools and 873 held-out pools are playable.
- **The observation is rich enough.** `PermanentData` carries effective
  characteristics, keywords, counters, `attached_to`, `blocking`,
  summoning sickness, protection and continuous effects; players carry life,
  mana pools and zone counts; every object has `registry_key` (its
  `CardDefId`), so knowledge can be a `Vec` indexed by definition instead of
  v3's name-keyed map, which cannot tell apart two tokens sharing a name.
- **Versioning has a precedent.** v2 was replaced outright by v3:
  `require_heuristic_version` (`manabot/eval/agents.py:253`) refuses any other
  version and benchmark names embed the version
  (`tla-trophies-held-out-32-native-v3`), so a bump opens new tournaments and
  leaves old ones untouched.
- **Nothing budgeted in CI uses the heuristic**: no reference in
  `managym/benches`, `managym/perf` or `scripts/engine_budget.py`.

Not answerable before building: whether hand-written rules can beat a policy
trained on 500k games. The best zero-training attempts so far reached 18%.
Pass 1 exists to answer it early.

## Design

The heuristic keeps its shape: `Heuristic::select_action(&Observation,
max_actions) -> index`, one `Heuristic` per seat. `mod.rs` splits by
responsibility under `managym/src/agent/heuristic/`:

- `prompt.rs` — one `Prompt::from_observation(obs)` classifier, read before
  any handler. It reads `obs.continuation` first: `kind == 15` is the opening
  hand (`decision` 1 keep/mulligan with `mode` = mulligans taken, 4 London
  bottoming with `active_clause` = cards still to bottom, 5 opening entry;
  `managym/src/flow/opening.rs:60`), `kind == 6` carries the exact
  `decision_code`; then `ActionOption` flags (`announces_x`,
  `division_amount`, `pays_directly`, `is_mana_ability`,
  `name_definition`). `ActionSpaceKind` is the fallback only when
  `continuation` is empty (minimal JSON fixtures). Reason: `Modal` and
  `LookAndSelect` each carry opposite-polarity prompts; bottoming arrives as
  `LookAndSelect` with empty focus, so v3's `select()` bottoms its best card.
- `knowledge.rs` — one `Profile` per definition, compiled once by a typed
  walk over `ObjectDefinition` / `PrintedCharacteristics` / `Effect` (a local
  recursive match over `If`, `Modal`, `OptionalPayment`, `TargetClause`,
  `Repeat`, `ForPlayer`, …), not the serde JSON projection v3 probes.
  Indexed by `CardDefId` (`registry_key`) with separate inset profiles for
  Adventure/Omen/back-face casts (`ActionOption.spell_profile`);
  `registry_key < 0` (face-down) has no profile; `PermanentData.abilities_lost`
  suppresses printed-ability value. A profile holds the card's roles as data:
  removal kind and amount (fixed, kicked, Lesson-scaled, X), sweeper,
  counterspell, fight/bite, pump and trick size, Aura/Equipment bonus and
  equip cost, ETB value, trigger roles, lord and mana-dork flags,
  activated-ability roles (fetch, equip, mana, self-pump, repeatable sink),
  each mode rated separately, and an intrinsic quality rating. No card names
  in code. Test helpers look up real ids via
  `default_content_pack().definition_id(name)` instead of `registry_key = id`.
- `value.rs` — one valuation for permanents, cards and targets (effective
  P/T, keyword-by-power scaling, evasion, roles, attachments, counters) plus
  a position score (board, cards, life as a clock). Every choice ranks by it.
- `combat.rs` — one `CombatOutcome` evaluator (first/double strike,
  deathtouch, trample, lifelink, indestructible, menace, flying/reach,
  protection, marked damage) shared by attack search, block search,
  DeclareBlockers-step priority (tricks, self-pumps, instant removal on
  attackers/blockers) and trick targeting. Blocks search assignments
  including multi-blocks, lethal as a hard constraint; attacks search
  subsets answered by the opponent's best block, scored with the return swing
  (vigilance stays home) and race clock; planeswalker attack targets
  (`focus.len() == 2`) included; opposing open mana with cards in hand
  discounts close fights. Fixed node budget, deterministic; over budget it
  narrows to the highest-value creatures. Live combat state is read from
  `PermanentData.{attacking, blocked, blocking}`.
- `priority.rs` — mana packing across one or two spells by impact, early
  development, instant removal held for a worthy target, removal before
  combat when it clears a blocker, creatures/Equipment after combat unless
  they matter before it, equip, repeatable sinks with spare mana, responses
  only with a counter or a fight-saving trick.
- `choices.rs` — targets, modes, X, damage division, Scry/Surveil/
  OrderLibrary, LookAndSelect keep vs sacrifice/exile, Learn, Discard,
  Waterbend/TapForCost, PayOrNot, OrderTriggers, LegendRule, opening
  keep/bottom — all through `value.rs`. `fallback()` stays only as a guard.

Per-seat state stays within the active combat decision. Declarations retain
unconsumed slots and the creatures' initial equivalence classes. Damage
assignment remembers which blockers already received an assignment. A new
decision clears the relevant plan.

**Plans are symmetry-safe.** A legal choice for the planned creature's ID
takes precedence. When the engine prompts a different copy, it can take a
slot from its initial equivalence class before the engine suppresses a
declined copy's matching siblings. Intersect every choice with the live offers.

Viewer safety is structural: these modules import `Observation` types and the
content pack, never `Game`. Opponent hidden cards are read only as counts and
open mana.

**Identity lives in one module.** `manabot/sim/heuristic.py` owns
`HEURISTIC_VERSION = "native-v4"` and `HEURISTIC_COMPUTE_CLASS =
"heuristic-cpu-v4"`; `manabot/eval/admission.py:123` reads the latter.
`heuristic_source_paths()` lists every non-test `heuristic/*.rs` by glob (or
a test enforces the list), so the split cannot drop a file from the source
digest or wheel smoke. Once games are recorded under these names they are
frozen evidence.

**Measurement driver.** `experiments/native_heuristic_v4.py` (with its report
`experiments/reports/native_heuristic_v4.md`) plays the checkpoint against
the heuristic on `--split train|held_out` trophy deals, reusing
`tla_trophies.held_out_pairing(deal, playable(split), …)` with its own deal
indices and seeds for the train split, and writes win rate with CI, behaviour
rates (land_play, spell_cast, attack_rate, block_rate, chump_attack),
decision latency (mean/p99/max µs) and lost-game dumps.
`experiments/eval_throughput.py` (MTG-527's throughput benchmark) stays
untouched.

**v3 comparison without public surface.** At the scoring revision,
`heuristic/v3.rs` and an ignored release test played 128 v4-vs-v3 games
through externally supplied choices in `Env`. Pass 4 recorded the score
and removed the temporary selector, profiles, test and input export.

Choices made here, open to review:

- **v4 replaces v3; both are not kept** (concept review Q3, recommended 3a).
  Passed over: a permanently selectable `heuristic-v3`, doubling the anchor
  surface for a baseline trained models beat 9 to 1.
- **Tuning uses training-split deals against the target checkpoint**, weights
  set by hand from loss analysis. Passed over: automated weight search
  against one opponent, which tunes to that net's quirks.
- **Knowledge walks typed `Effect`s** (concept review F1). Passed over: the
  serde JSON projection, whose string probes return 0 silently on variant
  renames.
- **A dedicated experiment file** (Q2, recommended 2a). Passed over: a
  scratch driver plus `eval_throughput.py` for acceptance; the report needs
  win and behaviour numbers that file does not write.
- **Pass 1 builds the final boundary** (Q1, recommended 1a): prompt
  classifier, thin typed knowledge, valuation and combat together, so its
  score is a baseline plus a lost-game sample, not a refutation test on top
  of v3's 0-land keeps.

## Passes

1. **Boundary, combat and the driver.** Built and scored in `0b115455f`, with comparison progress in `58a5e9bc9`.
2. **Knowledge and priority.** Built typed effect profiles, mana planning, combat-aware plays, and target and mode ranking in `6de28d98a`.
3. **Finish prompts and repair decision bugs before tuning.** Fixed the six audit findings in `28eabd659` and tuned priority from replay in `aaf9c251b`.
4. **Score and retire the comparison code.** Completed the held-out and v3 runs, then removed the baseline in `dc5c8bc45`. See [the report](../experiments/reports/native_heuristic_v4.md).

5. **Repair the classifier and gates found by the post-implementation review**
   (`scratch/concept-review.html`, answers taken as recommended: 1a fix F1–F4
   here, 2a land at the measured 33.0%, 3a file F5 and F6 after landing).
   One pass, all in-scope:
   - **F1, one classifier.** Name continuation kinds and obligation codes as
     `pub(crate)` constants in `managym/src/agent/continuation.rs` and use them
     in `prompt.rs`, `mod.rs`, `choices.rs`, `combat.rs` (no raw 4/5/6/8/15/…
     left). Check payment offers (`pays_directly`, all `is_mana_ability`,
     `ManaUpfront` with `LookAndSelect`, `ChooseCostObject`) before the generic
     `kind == 6` obligation in `Prompt::read` (`prompt.rs:54`): today
     `Decision::Payment` (1) falls to `priority::pay` → `fallback()` and
     `ManaUpfront` (2) taps the *best* permanent via `select_card`. Make
     `Prompt` exhaustive so `mod.rs:181`'s `_ => match space` table goes;
     `ActionSpaceKind` survives only as `Prompt::read`'s last resort for
     fixtures without continuation. Route `ChooseObject` (4) by the effect's
     polarity (Untap/Prepare are beneficial) instead of always
     `select_for_loss`; give `Prompt::Name` an arm or drop it. Move scry's
     `name_value("kept on top")` decoding (`choices.rs:166`) into a
     `pub(crate)` helper beside the writer in `effect_execution.rs`.
   - **F2, four-state polarity.** `Effects::polarity()` (`knowledge.rs:158`)
     returns `Beneficial | Harmful | Mixed | Unknown`; `priority.rs:805,1219`
     stop defaulting `None` to beneficial. Read the clause's `TargetSpec`
     controller first; with Unknown/Mixed, never prefer own permanents.
   - **F3, combat state lifetime and the cap.** Reset `Heuristic.declaration`
     when no creature is currently declared, and `DamageAssignment` when none
     of its assigned blockers still block that attacker (same-turn extra
     combat). `combat::assign_damage` (`combat.rs:251-260`) reads
     `board.actions`, not `board.raw.action_space.actions`.
   - **F4, one version gate.** `build_code_player` (`manabot/sim/players.py:49`)
     refuses a heuristic registration whose `version` is not
     `HEURISTIC_VERSION` with the "Use a new tournament" error
     (`docs/evaluation.md:119` already promises this); test in
     `tests/sim/test_heuristic.py`.
   - Directed Rust tests: resolution payment taps the cheapest source,
     ManaUpfront taps the cheapest creature, ChooseObject untap picks own,
     unknown-polarity target avoids own, second combat starts a fresh plan.
     Run in debug (`CARGO_BUILD_JOBS=2`, `--test-threads 2`).
   - **Re-score only if live decisions move.** Rebuild the cp313 extension,
     then rerun the 32-deal held-out screen (`--deals 32`) and compare to the
     recorded 48W–80L outcomes. If any outcome differs, rerun the 160-deal
     acceptance command and replace the report's numbers and scoring
     revision; otherwise add a dated line to the report that the fixes left
     the 32-deal outcomes unchanged. Either way the report's pinned revision
     must still reproduce its numbers.
   Teaches: whether the shadowed payment and polarity paths ever fired on TLA
   trophy deals.

The plan calls for landing the stronger heuristic with its measured score
when it falls short of 50%. The held-out score was 33.0% (211W–429L, zero
invalid). It beat v3 in 105 of 128 games. The held-out timing sample met all
speed targets, and the training maximum still exceeded 1 ms wall time.

Pass 1–3 training-split evidence is in `scratch/plan.md` at `739f4bbff`
and summarized in the report.

### Pass 4 verification

- The 32-deal screen and the full 160-deal run agreed on all shared game
  outcomes. All 640 games passed replay checks. Receipts are in
  `.runs/mtg529/held-out-160/` and `.runs/mtg529/held-out-32/`.
- Twenty-seven directed Rust tests passed before removing the test-only
  baseline. The rebuilt cp313 wheel retained all seven heuristic source
  files. A one-deal smoke with the rebuilt wheel completed all four legs.
- Twenty-one focused Python tests and the public API check passed, including
  current registration, v3 rejection and reading stored v3 tournament
  definitions. Nine Academy tests passed. A headless Watch check selected
  Heuristic in seat 1 and recorded its choice in Academy.

## Affected consumers

- `manabot/sim/heuristic.py`: `HEURISTIC_VERSION`, and
  `heuristic_source_paths()` lists every non-test heuristic module (release
  `scripts/release/smoke.py` checks each path ships in the wheel).
- `manabot/eval/admission.py`, `manabot/eval/agents.py`: compute class read
  from `manabot/sim/heuristic.py`; error text names `native-v4`.
- Registration and legacy-version coverage lives in
  `tests/sim/test_heuristic.py`, `tests/eval/test_vector_eval.py`, and
  `tests/eval/test_experiment_files.py`.
- Any new training run with a `heuristic` opponent or monitor curve meets the
  stronger player; frozen experiments are pinned by commit and unaffected.
  Score-against-heuristic curves restart under `…-native-v4` names.
- Academy's heuristic opponent becomes much harder; `tests/academy` and the
  e2e specs that play it live are run in pass 4.
- `docs/engine.md#built-in-heuristic` and `docs/evaluation.md` (written ahead
  of implementation; re-check against final behavior in pass 4) plus the
  module header in `managym/src/agent/heuristic/mod.rs` describe the `native-v4`
  rules, identity, and approximations.
- `scripts/public_api.py check`: `HeuristicPlayer` keeps its signature.

## What goes

- v3's selection logic in `managym/src/agent/heuristic/mod.rs` and the
  v3-specific cases in `heuristic/tests.rs`, replaced by directed tests on
  constructed observations: a double-block that kills a bomb, a lethal
  alpha strike through blockers, holding back against a lethal return swing,
  first strike and deathtouch outcomes, equipping, removal held for a real
  target, a modal mode chosen by board state.
- `tests/fixtures/native_heuristic_smart_payment_parity.json`, its test
  `test_native_heuristic_matches_retained_python_decisions` and
  `scripts/record_heuristic_parity.py`: they pin v3's decisions to the retired
  Python heuristic.
- The name-keyed `Knowledge` map and its five booleans.
- `heuristic/v3.rs`, its card profiles, and its ignored comparison test.
- `Heuristic.kicked`, `Heuristic.blocks` and the `recent_events` reads.

Survives: batch-equals-scalar parity and reset behaviour
(`test_native_batch_matches_scalar_choices_rewards_and_reset`), `max_actions`
validation, `PlayerPolicy` strings `heuristic` and `heuristic:<N>`, stored
`native-v2`/`native-v3` tournament records, determinism for the same visible
state and history.

## Exclusions

- No `Game` access, rollouts or tree search over game states.
- No engine, observation or card-definition changes; a missing observation
  field is noted in `scratch/questions.md`, not added here.
- No use of the heuristic as a training teacher; that is later work.
- No Etude-launched tournament; scoring is local on the M4 Max.

## Deferred findings

- **Stop cloning `Env.heuristic_events` for heuristic seats** (concept review
  F6). Once v4 reads no `recent_events`, the `|| any(is_heuristic)` branch in
  `Env::remember_heuristic_events` (`managym/src/agent/env.rs:788,798`) only
  costs a per-step event clone. Not folded in: built-in stepping's retained
  events also back the documented combat-history/exact-fork contract and
  `heuristic_builtin_steps_retain_live_event_parity`, so removal needs its own
  check of those consumers. ~20 lines in `env.rs` plus that test and
  `hypothesize_decklist.rs`; file as a Task after this lands.
- **Native replay behaviour counts for `NativeHeuristic`** (concept review
  F5). `experiments/native_heuristic_v4.py:207-216` wraps the heuristic as a
  Python `CodeSeat` because built-in `PlayerPolicy::Heuristic` steps hide its
  choices from the replay reducer; the same file times the selector by Python
  wall clock, mixing binding overhead and preemption into the 1 ms check
  (1.67 ms / 19.09 ms wall vs 294 µs thread CPU). Needs recorded-vector capture
  of built-in choices plus a Rust selector timing harness; changes
  `managym` recording and `manabot/eval/vector.py`. File as a Task after this
  lands, with F6 above.
- **Temporary selectors stay out of `heuristic/*.rs`.** `heuristic_source_paths()`
  globs that directory, so removing pass 4's `v3.rs` shifted the source digest
  and arena sampling seeds between `83cf2c76e` and `dc5c8bc45`. Future
  comparison baselines belong under tests.
