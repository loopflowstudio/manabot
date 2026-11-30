# MTG-535 — Verified tactics suite

## Outcome

Anyone holding a checkpoint gets a two-minute competency readout on CPU:

```sh
uv run python -m manabot.tactics score --checkpoint <policy.safetensors> --out .runs/tactics
```

prints one row per family (combat math, lethal, holding instants, sequencing,
blocking, resource timing) with its solve rate, then per-position results, and
writes `results.json` + `report.md`. The report header says what the suite is:
fast training feedback and competency diagnosis, not a substitute for paired
tournaments on release decisions.

Every position in the suite is *admitted*: its winning line wins, its trap line
loses, random play rarely solves it, and an exhaustive search found no passing
line that skips the tested move. Authors (people or agents) get a machine-readable
verdict for each candidate:

```sh
uv run python -m manabot.tactics validate manabot/tactics/positions/lethal/x.json
# {"decision": "modify", "reasons": [{"code": "unintended_line", "line": [...]}]}
```

## Done when

1. `validate` over the checked-in suite returns `accept` for every position, and
   the suite holds at least 36 admitted positions, at least 4 in each of the six
   families, built from TLA cards (the cards the retained checkpoints know).
2. `score` on the `w160l8` update-2000 checkpoint finishes in ≤120 s wall on the
   laptop CPU with 4 workers, and twice in a row writes byte-identical
   `results.json`.
3. The calibration report (`experiments/reports/tactics_calibration.md`) shows
   the suite's solve rate per retained checkpoint beside its recorded held-out
   win rate, with the rank agreement, pass or fail.
4. S1–S5 and their three harness modules are gone; their consumers run on the
   new suite.

## Findings that shape the design

- **Two injection surfaces exist.** `scenario_*` (`managym/src/flow/scenario.rs`)
  sets hands, battlefield and life but cannot tap, damage or add counters, and
  it drops replay provenance (`agent/env.rs:1720`), so
  `GameSnapshot.to_replay_json` fails after it. `GameStateEdit` +
  `Env.edit_game_state` (`managym/__init__.pyi:221-251`, `flow/state_edit.rs`)
  adds tokens, tapped, damage, counters, attachments and control, at priority
  or declare decisions. Neither sets phase, turn, stack, mana pool or library
  order. So a position is *rebuilt from its spec* each time (seed → keep
  opening hands → inject at seat 0's turn-1 main priority → optional scripted
  prelude to reach the tested decision), which is how
  `build_scenario_env` (`manabot/verify/scenarios.py:539`) already works. No
  engine change is planned; a position that needs one is not in this suite.
- **Every solver shares one shape**, `act(env, obs) -> int`
  (`manabot/sim/search/flat_mc.py:84`), built by `make_player`. It has no
  `heuristic` kind; `manabot/sim/heuristic.py:HeuristicPlayer` exists and must
  read the live observation (`env.last_raw_obs`), never a JSON round trip.
  Flat MC forks inside Rust with `game.clone()` + determinize
  (`agent/env.rs:1852`), and ran on injected positions in exp-09; `clone_env()`
  gives an independent copy for line enumeration.
- **Flat MC cannot hold cards.** exp-09: 300/300 immediate Pyroclasm, random
  beat search on 3/5 scenarios. Gating on "search solves it" would
  delete the holding-instants and resource-timing families, so flat MC is
  recorded, not gated (below). Closed-decklist flat MC now exists
  (`manabot/sim/search/deck_worlds.py`, MTG-524, `9c11e2e5e`).
- **The retained checkpoints are world-bound, not deck-bound.**
  `tla_trophies_colab_500k_v2` (`w64@40902`, `w160l8@40902`, 2,000 updates,
  raw checkpoints every 100 at
  `.../out/policies/{00000000..00002000}-raw.safetensors`, 42 files) trained
  over 7,859 TLA trophy pools with policy input v11. `validate_setup_binding`
  (`manabot/model/world.py:76`) admits any world-legal deck pair for them, and
  the update-2000 `w160l8` file played 640 games at HEAD on 2026-11-30
  (`experiments/reports/native_heuristic_v4.md`). S1–S5 use Gray Ogre and
  Shivan Dragon with exact-deck binding, so those checkpoints cannot score
  them; positions here use world-legal decks of TLA cards.
- **The recorded results to agree with** are in
  `experiments/reports/tla_trophies_colab.md` L101–123: win rate against the
  heuristic by update (w64: 9.4 / 60.2 / 72.7 / 80.1 / 84.7 % at 0 / 100 / 400 /
  1000 / 2000; w160l8: 10.9 / 60.9 / 79.7 / 87.8 / 89.0 %), and w160l8 over w64
  61.2% at 2000. w64 is flat after update 1000, so late ranks within a size
  are noise in the tournament itself.
- **The existing identity check is stale.** `scenario_identity`
  (`manabot/verify/scenario_validation.py:349`) hashes `competency.py`, but the
  positions live in `scenarios.py`; editing a position changes nothing.
- Not found anywhere in the repository or wave memory: "Taskforge", "mini840",
  Marin's finding, Ryan's loops, a `medium` screen by that name. `mini-r2` is
  the owned evaluation machine. The plan follows the brief's own description
  of the pipeline (see `scratch/questions.md`).

## Design

One new package, `manabot/tactics/`, Torch-free except the checkpoint solver's
composition root in its CLI. Not published API.

Revised after the pre-implementation concept review
(`scratch/concept-review.html`, 2026-11-30); its findings and where each went
are under "Review findings" below.

### Match setup

Every stage (controls, adversary, ladder, score) runs on
`MatchConfig(world=managym.WORLD_SETUP, decklists="closed")`: the retained
checkpoints trained and were evaluated only on closed decklists
(`tla_trophies_colab.md:11`, `native_heuristic_v4.md:5`), and the encoder
writes `DECKLISTS_OPEN` and the opponent decklist block from that setting, so
open decklists would be out of distribution.

### Position (the source of truth: puzzle facts only)

One JSON file per position, `manabot/tactics/positions/<family>/<name>.json`,
read into a frozen Pydantic record:

```
Position
  name, family, note                 # note: one sentence, what is tested
  decks: {hero, villain}             # world-legal decklists
  setup: {hero, villain}: hand, battlefield[{name, tapped, counters, damage}], life
  prelude: [Choice]                  # both seats; stops AT the tested decision
  villain: {script: [Choice], then: "heuristic" | "pass"}
  tactic_steps: int = 1              # hero decisions under test, from the root
  allow_prefixes: [[Choice]] = []    # commuting root moves that are not cooks
  win: [Choice]                      # reference line from the root
  win_then: "pass" | "heuristic"     # who plays hero after `win` ends
  traps: [[Choice], ...]             # tempting wrong opening moves (≥1)
  goal: Goal
  horizon_turns
```

No `band`, no `revision`: band is validation output (in `admitted.json`), and
the authoring attempt is an argument to `review`, so a later revalidation
after a heuristic bump is attempt 1.

`Choice` is a typed discriminated union where **one entry resolves to exactly
one native decision**, aligned with managym's decision verbs: `cast`,
`play_land`, `activate`, `pass`, `target` (card or player, seat explicit),
`attack`, `block`, `decline`, `mode`, `pay`, `scry`, `select`, `discard`, with
an optional disambiguator for duplicate permanents. Combat declaration is one
`attack`/`decline` per prompt. Resolution against the live observation that
matches zero or several legal actions is a validation error naming the choice
and the offered actions, never a guess.

`Goal` is a small closed set: `win_by(turn)`, `alive_at(turn)`, plus board
predicates (`absent(card, side)`, `life_at_least(n)`) joined by "and". Invariant:
**a hero game win by the horizon always satisfies the goal**, so a
checkpoint that wins outright is never marked wrong. Prefer terminal goals;
board predicates use the final native cleanup position to avoid counting a
later upkeep folded into the same step.

The suite's identity is the SHA-256 of each canonical position file plus
`managym.world_identity()["card_digest"]` and `HEURISTIC_VERSION`.

### Building a position

Rebuilt from its spec each time: reset with the deal seed → keep opening hands
→ `scenario_*` sets hands, battlefield and life at seat 0's turn-1 main
priority → read the observation's public ids → a second `edit_game_state`
batch sets tapped, damage, counters → play `prelude`. The villain is a fresh
native heuristic per game (or native `player_policies` when its script is
empty); one mutable `PyHeuristic` is never shared across `clone_env()`
branches, since it holds combat plans and has no `clone`.

Seeds: a **deal seed** fixes library order; a **solver seed** fixes solver
RNG. A position with no draws before its horizon uses one deal seed; one with
draws uses 8. Random always runs over 32 solver seeds.

### Validate → review

Functions, each returning a typed record; no runner class.

1. **Win control.** Replay `win`, then `win_then`; the goal must hold on every
   deal seed.
2. **Trap proof.** Replay each trap, then run the adversary: **no** hero
   continuation to the horizon may reach the goal (villain fixed). This makes
   "the trap loses" a fact about the position, not about passive follow-up.
3. **Cook check.** From the root, enumerate every hero line that diverges from
   `win` within the first `tactic_steps` decisions (outside `allow_prefixes`),
   each continued by the adversary; any that reaches the goal is an
   `unintended_line`. Lines past the window are not cooks, so equivalent
   turn-3 finishes do not reject a position. Budget 200,000 nodes per deal
   seed; over budget the result is `adversary_incomplete`.
4. **Ladder (recorded, gating only on random).** random over 32 solver seeds
   must be ≤ 0.20. Native-v4 heuristic and closed-decklist flat MC
   (`manabot/sim/search/deck_worlds.py:closed_flat_mc_scores` with
   `UniformDeckBelief`, 256 rollouts) are recorded; band is derived from the
   flat-MC rate (`search_solvable` ≥ 0.80, else `beyond_flat_mc`). Flat MC
   optimizes game wins, not the goal, and fails held cards (exp-09), so it
   does not gate; the exhaustive adversary is the cheat test.
5. **Review**, a pure function `review(validation, attempt=1, max_attempts=3)`:
   - `abandon`: cannot be built, a choice is illegal or ambiguous, the win
     control fails; or any failure at `attempt ≥ max_attempts`.
   - `modify`: `trap_wins`, `too_easy` (random > 0.20), `unintended_line` (with
     the line), `seed_dependent`, `adversary_incomplete`.
   - `accept`: otherwise.
   Each reason carries its code and evidence (seed, line, rates).

`manabot/tactics/admitted.json` records, per position digest, its validation
summary and derived band. A test replays every control and fails when a
position file and its admitted digest disagree.

### Score

`score` plays each admitted position greedily (argmax over legal actions) on
its deal seeds, workers launched with `manabot.sim.child.ChildProcess` (never
`multiprocessing` spawn), each loading the checkpoint once; backend chosen at
the CLI root with `manabot.backends.resolve`. Checkpoint deck admission runs
once per position, not per decision (`AgentMatchupPlayer.act`,
`flat_mc.py:158`, re-checks every action; fix or bypass it there). Reports
solve rate per position, family mean (mean of position rates), and per derived
band. Solver kinds reuse `manabot/sim/players.py:build_code_player`
(`random`, `heuristic`) plus `checkpoint:<path>`; `flat_mc.py:make_player` is
not extended. Technical failures (admission, capacity) are `failed`, never a
tactical miss, and listed. Output is `results.json` (with each chosen action
line) and `report.md`; no replay traces.

### Calibration

`uv run python -m manabot.tactics calibrate --checkpoints <map.json>` scores 16
retained checkpoints: both sizes at updates 0, 100, 200, 400, 700, 1000, 1500,
2000, fetched free with
`doppler run -p manabot -c prd -- uv run --extra reports etude fetch …`.
The report opens with the committed paragraph before any checkpoint is scored:

- Question: does the suite's solve rate order checkpoints the way the held-out
  tournament does?
- Prediction: Spearman ρ ≥ 0.8 within each size between suite solve rate and
  recorded win rate against the heuristic over the 8 updates.
- Refuting result: ρ < 0.6 in either size, or update 0 not last.
- Cost cap: USD 0 (laptop CPU; R2 reads only).

The cross-size comparison (w160l8 over w64 at 2000) is reported, not gated.
A failed calibration is reported as failed; the docs then say the suite is
uncalibrated, and the Task stops for review rather than tuning positions
against the checkpoints (positions are frozen in `admitted.json` first).

## Choices made for review

- **Replace, not wrap.** S1–S5, their tracker classes, `scenario_validation.py`
  and `checkpoint_scenarios.py` are removed. Passed over: a legacy family; they
  bind exact non-TLA decks no retained checkpoint can play.
- **Goals on game state; the tested move is a decision window, not a flag.**
  `tactic_steps` + cook check + adversary-proved traps replace the first plan's
  `key=true`, which matched every line on `pass` and could not express
  "decline both ground creatures". Passed over: tracker classes (not checkable
  by the adversary).
- **Flat MC records, does not gate** (review question 1, option 1a). Passed
  over: search-256 as a required rung (it optimizes game wins, fails held
  cards, and is the most expensive stage), and dropping it (the derived band
  is a useful report axis).
- **No traces** (review question 2, option 2a). Dead `scenario_root` branches
  are deleted rather than rewired. Passed over: native hand edits for
  replayable positions (deferred below).
- **Terminal goals preferred, board predicates allowed, game win always
  passes** (review question 3, option 3a). Passed over: terminal-only goals,
  which would rule out "hold the counter" positions decided before the game
  ends.
- **Villain is a short script, then the native heuristic.** Suite truth depends
  on `HEURISTIC_VERSION`; it is in the identity.
- **Calibration thresholds** (ρ ≥ 0.8 / refute < 0.6, 16 checkpoints) are this
  plan's numbers, not the brief's.
- **No engine change and no training-loop hook.**

## Review findings (2026-11-30 concept review) and where they went

All adopted into the design above unless deferred:

- `key=true` fails on `pass`, `decline` and multi-step combat; post-trap play
  undefined → `tactic_steps`, `allow_prefixes`, `win_then`, adversary trap proof.
- `band`/`revision` stored on the position → derived band; `review(attempt=)`.
- Checkpoints trained closed; open flat MC refuses closed → closed setup
  everywhere; flat MC via `closed_flat_mc_scores`, recorded only.
- Six-verb string DSL mixes granularities → one-decision typed `Choice`.
- Only `checkpoint_scenarios.py` writes `scenario_root` → delete the branches
  in `sim/replay.py:186-206`, `sim/supervision.py`, `sim/native_game.py`,
  `eval/game.py` (confirmed by grep: those four plus the deleted module and
  its test are the only references).
- One seed name for two variances → deal vs solver seeds.
- Shared mutable `PyHeuristic` across forks; duplicate heuristic builder;
  `multiprocessing` spawn; per-decision `check_decks` → fresh native heuristic
  per game, `build_code_player`, `ChildProcess`, per-position admission.

## Deferred findings

- **Hand moves in `GameStateEdit`.** Add journaled `ClearHand`/`MoveToHand`
  variants (`managym/src/flow/state_edit.rs`, replay, Python bindings) and move
  tactics off `scenario_*`. Gives one mutation surface and keeps provenance,
  so a failing position exports `GameSnapshot.to_replay_json()` and opens in
  Academy. Not needed for MTG-535; a separate engine Task.

## Affected surfaces

- `scenario_root` branches deleted from `manabot/sim/replay.py:186-206`,
  `sim/supervision.py`, `sim/native_game.py`, `eval/game.py`. Traces recorded
  against S1–S5 roots stop replaying; none is tracked.
- `manabot/env/target_practice.py:18` and `tests/verify/test_seat_balance.py:31`
  import observation helpers from `verify/scenarios.py`; the helpers they use
  move with them (`manabot/tactics/observe.py`), unchanged in behavior.
- `manabot/verify/competency.py`: the `scenarios` subcommand and
  `run_scenario_suite` go; the `micro` suite stays.
- Docs written up front (read before Pass 1; update if calibration fails or
  interface details shift):
  - `docs/evaluation.md` (`#tactics-suite`, `#beyond-win-rate`, `#ownership`)
  - `manabot/README.md` (`manabot.tactics` package entry and tactics pointer)
  - `docs/academy.md` (removed constructed scenario root trace note)
  - `README.md` (updated tactical scenarios reference)
  Settled CLI/JSON details documented there:
  - Family slugs: `combat_math`, `lethal`, `holding_instants`, `sequencing`,
    `blocking`, `resource_timing`.
  - `score` accepts `--checkpoint <path>` or `--solver <random|heuristic|checkpoint:<path>>`,
    `--out <dir>`, and `--workers <int>` (default 4).
  - `validate [path ...]` is read-only by default (all suite positions when
    omitted), accepts `--attempt` / `--max-attempts` (defaults 1 / 3), and
    writes accepted entries to `manabot/tactics/admitted.json` only with
    `--admit`.
  - `calibrate --checkpoints <map.json> --out <dir>` reads a JSON list of
    `{"label", "group", "update", "checkpoint", "held_out_win_rate"}`.
  - `Choice` and `Goal` JSON records discriminate on `"kind"`.
- `tests/test_package_boundaries.py` Torch-free list: `manabot.tactics` modules
  other than the CLI root.
- `experiments/reports/exp-09-control-competency.md` is frozen evidence and is
  not edited.

## Absent and error states

- Choice matches no legal action, or several → validation error naming the
  choice and the offered actions.
- Deck not world-legal, card undefined → build error, review `abandon`.
- Checkpoint fails admission or overflows capacity on a position → that
  position is `failed` for that solver, excluded from its means, and counted in
  the report header; a run with any `failed` exits non-zero.
- Belief / decision-memory checkpoints: unsupported, as today (injection clears
  history), reported as such rather than scored.
- `admitted.json` missing a position or holding a stale digest → `score`
  refuses that position.

## Operational boundary

- `score`, one checkpoint, whole suite: ≤120 s wall, 4 workers, laptop CPU.
- `validate`, one position: ≤60 s (adversary and the recorded flat-MC rung
  dominate; exp-02 measured ~113–163 ms per flat-MC decision).
- No test over five minutes: the test suite replays controls and a
  three-position ladder; the full ladder and adversary run from the CLI.
- No GPU, no rental, no induced load.

## Security

Calibration reads checkpoints from R2 with Doppler-injected credentials;
nothing is written outward except the calibration result bytes through
`manabot.data publish`. No `lf security-review` needed.

## Exclusions

- Engine injection of phase, stack, mana pool or library order.
- Wiring the readout into the self-play loop or Etude report pages.
- Belief-aware or decision-memory positions.
- An agent authoring loop; this ships the contract such a loop consumes.
- Release or promotion decisions, which stay with paired tournaments.

## What goes

- `manabot/verify/scenarios.py`: `Scenario`, `SCENARIOS`, the five tracker
  classes, `ScriptedVillain`, `build_scenario_env`.
- `manabot/verify/scenario_validation.py`, `manabot/verify/checkpoint_scenarios.py`.
- `competency.py`: `run_scenario_once`, `run_scenario_suite`,
  `aggregate_scenario_results`, the `scenarios` subcommand.
- `tests/verify/test_checkpoint_scenarios.py`,
  `tests/training/test_scenario_validation.py`, the scenario half of
  `tests/verify/test_competency.py`.
- Survives: the observation helpers, the micro suite, `HeuristicPlayer`, exp-09's
  report, the `scenario_*` engine surface.

## Passes

1. **Constructed-position proof and scoring** (`b123ea7d0`). The three TLA fixtures proved in 3–30 nodes per deal. Two CPU probes of retained `w160l8` update 2000 wrote byte-identical `.runs/tactics-pass1/run-{1,2}/results.json` in 0.592 and 0.596 s for ten deals. It solved lethal and combat and missed the held instant on all eight deals.
2. **Admission, CLI, and CPU workers** (`f9a303e63`). The lethal position is admitted at 2/32 random solves. Combat and held-instant were rejected at 11/32. The held-instant ladder took 37.1 s for eight deals. The retained checkpoint solved the admitted position and wrote byte-identical JSON and Markdown on two runs, with the timed CLI run taking 1.79 s.
3. **Suite and legacy removal** (`aedbd67da`, `3be8ddc3d`). Both admission batches accepted all 36 positions on 120 deals. The four-worker `w160l8` update-2000 smoke took 4.62 and 4.09 s and returned byte-identical JSON and Markdown (16/36, including 0/6 holding instants). Nine final focused tests passed.
4. **Calibration** (`99b043256`, `3c7c174b0`). The frozen suite scored all 16 retained checkpoints in 55.05 s with four CPU workers. Update 0 ranked last in each size, and ρ was 0.233 for `w64` and 0.731 for `w160l8`, refuting the prediction at the `w64` threshold. The `w160l8` update-2000 score matched the preceding pass's two identical smoke runs. The report and published evidence are ready for review. The suite is uncalibrated for ranking checkpoints.

## Status after decision pass 1 (2026-11-30)

All four Done-when items are backed by commits: 36 admitted positions
(`admitted.json`), the timed byte-identical `w160l8` smoke, the calibration
report with its failed rank agreement, and S1–S5 removed. No implementation
work remains. Pass 4 did not tune positions after scoring, as the plan
required.

Open for review (not an implementation step): the brief made rank agreement an
acceptance gate, and the calibration refuted it (ρ 0.233 `w64`, 0.731
`w160l8`; update 0 last in both). `docs/evaluation.md:912` says the suite is
uncalibrated for ranking checkpoints. Two ways forward, neither taken here:
ship the suite as a competency diagnostic, which is what the docs now say, or
hold the PR until a revised suite is authored and recalibrated under a new
committed paragraph on fresh checkpoints. Note that within-size late ranks are
also noise in the tournament (`w64` flat after update 1000).
