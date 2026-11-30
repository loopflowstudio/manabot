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

Per-seat state is only the step-local declaration plan:
`declaration_step: Option<(turn, StepKind, Space)>`, `attack_plan`,
`block_plan`, cleared whenever the step leaves the declaration (so extra
combats work). No `kicked` or `blocks` maps and no `recent_events` reads;
kicker comes from `ContinuationFrame.kicked` / `StackObjectData.kicked`.

**Plans are symmetry-safe.** The engine suppresses an interchangeable
creature once an earlier identical copy is declined (`flow/tick.rs:526`,
`flow/block_requirements.rs:105`). Plans therefore assign by equivalence
class: the prompted creature takes any planned slot of its class before a
sibling is declined, and every planned choice is intersected with the
offered actions. A directed test: three identical 1/1 tokens planned as a
double-block on a 4/4 menace attacker must produce two blocks.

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

**v3 comparison without public surface.** During the build v3's selector
moves to `heuristic/v3.rs` under `#[cfg(test)]`, and an `#[ignore]`d release
test steps `Env` with both seats as `PlayerPolicy::Agent` to play 128
v4-vs-v3 trophy-pool games (`cargo test --release … heuristic_v4_vs_v3 --
--ignored --nocapture`). No `PlayerPolicy` variant is added. Pass 4 records
the final number in the report and deletes both.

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
3. **Finish prompts and repair decision bugs before tuning.** Fix the six
   findings from the pass 2 audit in this order:
   1. **Hostile targets.** In `knowledge.rs` and `priority.rs`, compile
      `OwnerPutsIntoLibrary` and Aura `StaticAbility::Restriction` (attack,
      block, untap and activation) as hostile effects. Audit polarity across
      TLA removal, Auras, bounce, exile, and tuck.
   2. **Clues and scry.** Value cracking a Clue with spare mana and on the
      opponent's end step in `priority.rs`. Implement curve-aware Scry and
      Surveil in `choices.rs`.
   3. **Damage assignment and X.** Wire `DivideDamage` and `AnnounceX` to
      `choices.rs`. Assign lethal damage to valuable blockers and send excess
      through with trample. Pick affordable X from the effect and legal
      offers, including the amount needed for lethal.
   4. **Interchangeable attackers and blockers.** Prefer exact planned IDs
      in `combat.rs` and snapshot equivalence at plan creation. Replaying the
      pass 1 trace for seed 1492919, leg 0, decisions 85–86 with the pass 2
      selector declares Glider Kids id 137 then declines id 120. The first
      declaration can consume its sibling's slot and the tapped comparison
      invalidates the remaining slot. Cover reverse-ID order including the
      tap after the first declaration.
   5. **Wide combat and the return swing.** Seed a legal defense across
      lanes before spending the search budget on improvements. Add mixed
      evasion and attack-trigger subsets. Exclude creatures that will stay
      tapped from the projected return swing.
   6. **Costs and timing.** Count each flexible mana source once when
      fitting two spells, decline kicker when base damage already kills,
      and price Airbend against the two-mana recast and another ETB. Locate
      the latency outlier in startup or steady-state selection.

   Cover changed behavior with directed tests in `heuristic/tests.rs`.
   Then use `scratch/study_losses.py blunders` and `ablate` on the new
   training run to rank the remaining fixes. Use `puzzles` for quick
   iterations where they agree with live replay. Finish the planned
   `choices.rs` prompts and rescore on training deals. End when the training
   score is above 50% or the losses stop pointing at fixable rules.
4. **Score and land.** 32 held-out deals, then the 160-deal acceptance run;
   speed measurement; record v4-vs-v3 and delete `v3.rs`, its card profiles and
   its test; review the versioning tests, docs and report. The version,
   compute class and source glob landed in pass 1.

If pass 3 ends below 50%, the Task still lands the stronger heuristic with
its measured score, and the report says the target was missed and why.

### Pass 1 evidence

- On 256 training deals, v4 scored 16.5% against w160l8 (169W–855L, zero
  invalid, 95% interval 14.3–18.8% by deal). The run used sampled float32 MLX
  and the scalar heuristic adapter in the vector arena to retain both players'
  full decision counts. See `.runs/mtg529/train-256-pass1/summary.json` and the
  16 replayable games in `.runs/mtg529/train-256-pass1/losses/`.
- The heuristic cast on 97.9% of eligible turns versus 93.4% for w160l8.
  Attacks were 42.3% versus 69.6%, blocks 63.8% versus 66.4%, and attackers
  lost without a trade 7.1% versus 2.4%. Pass 2 should improve what gets cast
  and when, especially developing pressure and converting combat tricks into
  profitable attacks. A higher cast rate alone is insufficient.
- On the M4 Max, 128 self-play games took 1.14 s. The mean, p99 and maximum
  across 45,166 selector calls through the Python binding were 4.69 µs,
  35.99 µs and 788 µs.
- The first 32-deal v3 sample gave 75W–51L with two unscored legs, 0 and 2
  of seed 1492923. Both stalled in native `CoupledPayment::plan` during
  activation-X affordability, outside the selector. Replacing the entire
  four-leg block with the next training deal (1492932) gave 77W–51L over
  128 games. The original counts, stall sample and balanced inputs are in
  `.runs/mtg529/train-256-pass1/`. Use a process-level timeout for the v3
  comparison in pass 4.
- Nine focused Rust tests, 18 Python integration tests, and the public API
  check passed. The cp313 release wheel contained all seven Rust paths in
  the v4 heuristic source bundle.

### Pass 2 evidence

- The first scoring attempt left 40 completed deals and no summary. The
  recovery reused those exact match keys and ran the other deals in bounded
  batches, retrying pending deals in smaller batches after two deadlines.
  Pass 2 scored 17.5% (179W–845L, zero invalid, deal-bootstrap 95% interval
  15.2–19.8%) on the same 256 training deals as pass 1's 16.5%. The paired
  difference was +1.0 percentage point (95% interval −1.7 to +3.5 points).
  See `.runs/mtg529/train-256-pass2-recovered/summary.json`, `arena/` and
  `losses/`.
- Against the same checkpoint, pass 2 cast on 88.8% of eligible turns
  (pass 1 97.9%, checkpoint 93.1%). Attack rate moved from 42.3% to 41.2%
  (checkpoint 69.0%), block rate from 63.8% to 64.3% (checkpoint 60.6%),
  and attackers lost without a trade from 7.1% to 4.3% (checkpoint 3.4%).
- The first 128-game self-play timing run alongside checkpoint scoring
  took 8.76 s with 5.49 µs mean, 29.44 µs p99 and 11.04 ms max. A repeat
  after the scorer exited took 15.54 s with 5.22 µs mean, 31.37 µs p99
  and 377 µs max at the first precombat priority decision. Both runs
  missed the 5 s self-play target. The selector spike did not recur.
  See `self-play.json` and `self-play-repeat.json` beside the summary.
  An instrumented step run hit its 35 s process deadline before writing
  a wall-time breakdown.
- Fourteen focused Rust tests, 18 focused Python integration tests, and
  the public API check passed. The installed cp313 extension and the
  selector's Rust sources matched the pass 2 wheel.
- Jack Heart reported an audit of 128 pass 2 games with 47 friendly
  targets among 48 Lost Days, Path to Redemption and Watery Grasp targets
  (10/11, 20/20 and 17/17). It found 0/3,606 Clue activations taken
  (checkpoint 83/1,026) and 99/99 scries kept (checkpoint bottomed 97/143).
  A separate 16-deal bottom-up phase swap had a 15.6% baseline with
  incremental gains of 6.2 points for main priority, 4.7 for combat
  priority, 3.1 for other prompts, and 1.6 for targets.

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
- `heuristic/v3.rs` and its ignored comparison test (pass 4).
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
