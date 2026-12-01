# MTG-535 — Verified tactics suite (win-or-lose replan)

## Outcome

A checkpoint gets a CPU competency readout on puzzles whose answer is a fact
about the game: the right play **forces a win against every villain reply**,
and each tempting wrong play **loses to some villain reply**.

```sh
uv run python -m manabot.tactics score --checkpoint <policy.safetensors> --out .runs/tactics
uv run python -m manabot.tactics validate manabot/tactics/positions/<category>/x.json
```

The report header keeps saying what the suite is: fast training feedback and
competency diagnosis, not a substitute for paired tournaments.

## Direction (ship-review, 2026-11-30; full text in `scratch/direction.md`)

> "i think its a lot stronger if its always set up as win or lose the game to
> start, an we should try to push that as far as we can. eventually i can
> iagine hitting limits but its harder to be confient that its measuring
> something correctly then. palying your 2 drop instead of holding up quench on
> 2 forexample is usually going to be correct"

> "send it back. make the plan be more ambitious to design harder puzzles that
> are provably correct. study old starcity games articles, patrick chapin
> writings, mtg the puzzling etc to generate ideas. Aim for 10 categories of at
> least 10 puzzles each. ok to require up to ~100 cards to be built to make it
> work, though clearly we want some set we can launch with"

## Done when

1. ≥100 admitted positions, ≥10 in each of the 10 categories below, every goal
   `win_by(turn)`, every admission backed by a two-sided proof (below).
2. The **launch subset** — positions built only from TLA cards, scoreable by
   the retained `tla_trophies_colab` checkpoints — holds ≥40 positions covering
   ≥8 categories, and is admitted and frozen before the full suite.
3. `score` is byte-identical twice in a row; launch subset ≤120 s and full suite
   ≤300 s wall on the laptop CPU with 4 workers (`w160l8` update 2000).
4. A new calibration report scores the frozen launch subset on the 16 retained
   checkpoints under a committed paragraph written before scoring, pass or fail.
   The old `experiments/reports/tactics_calibration.md` stays as frozen evidence.
5. `docs/evaluation.md#tactics-suite`, `manabot/README.md` and the CLI help
   describe categories, the win-only goal and the two-sided proof.
6. Up to ~100 new card definitions, each in its first printing's set file with a
   directed test, only where the catalog needs them.

## What exists (HEAD `60ea709ef`, branch passes 1–4)

`manabot/tactics/` works: typed `Position`/`Choice`, build by `scenario_*` +
`edit_game_state`, hero-only exhaustive adversary (`proof.py`, 200k nodes)
against a **fixed** villain (script, then native heuristic), cook check over a
`tactic_steps` window, random/heuristic/flat-MC ladder, pure `review`,
`admitted.json`, `ChildProcess` scoring, calibration CLI. 36 positions in 6
families (26 `win_by(1)`, 10 board-predicate). S1–S5 deleted. Calibration
refuted: ρ 0.233 `w64`, 0.731 `w160l8`; every checkpoint 0/6 on
`holding_instants` (`experiments/reports/tactics_calibration.md`).

What the work taught: a fixed heuristic villain makes "the trap loses" a fact
about the heuristic, not the game, and board predicates (`absent`,
`life_at_least`) encode author opinion — `hold_quench_for_the_creature` marks
the normal play (develop the two-drop) wrong. Both are what the direction
rejects.

## Design changes

### Two-sided proof (replaces the fixed-villain adversary)

AND-OR search to the horizon: hero nodes need one winning child, villain nodes
need every child to win. Every villain decision is universally quantified —
blocks, activations, priority passes — so the heuristic no longer decides
truth.

- **Win**: the root position is a forced win (`win_by(turn)`); the reference
  `win` line is the principal variation shown to readers, not the proof.
- **Trap**: after each trap, the proof finds a villain refutation (a villain
  strategy under which no hero continuation wins). Its line is evidence.
- **Cook**: any root move within `tactic_steps` outside `allow_prefixes` that
  also forces a win is `unintended_line`.
- Over node budget → `adversary_incomplete` (`modify`). Budget starts at
  200k/position; pass 1 measures what horizons fit.
- `HEURISTIC_VERSION` leaves the suite identity (the heuristic only appears in
  the recorded ladder).

### Information-fair construction rules (enforced by `validate`)

A forced win must be decidable from what the hero sees:

- **Villain hand is empty**; every villain threat is public (board, activated
  abilities, graveyard). Holding-up puzzles make the threat a visible attacker
  or ability, so a wrong tap-out loses to it.
- **Each library is one basic land type** beyond the setup cards, so draws are
  deterministic and one deal seed replaces the 8-seed draw machinery
  (deleted).
- Violations are `abandon` reasons (`hidden_villain_card`, `nonuniform_library`).
  Puzzles that need a known villain hand are deferred (below).

### Position record shrinks

`Goal` becomes `win_by(turn)` only: `alive_at`, `absent`, `life_at_least`,
`and` and `checks_board` are deleted. `Villain` (script/then) and `win_then`
go; the proof plays both sides. `family` becomes `category` with the 10 slugs
below. `prelude`, `tactic_steps`, `allow_prefixes`, `traps` (≥1), `note`,
`horizon_turns` stay. A puzzle that cannot be stated as win-or-lose is not
admitted; reintroducing a non-terminal goal needs a named hard limit recorded
here first.

### Scoring against the refuting villain

A checkpoint plays hero greedily; the villain plays the proof's adversary
(search-backed: picks a refutation when the hero's state is lost, else any
fixed-order move). Solved = hero wins by the horizon. So a checkpoint is
credited only for lines that actually force the win, including conversion
after the key move. Score-time search reuses the admission node budget; over
budget is `failed`, not a miss.

### Categories (10 × ≥10)

Grounded in the literature the direction names; pass 2 verifies citations and
mines puzzle ideas.

| slug | skill | source ideas |
| --- | --- | --- |
| `lethal` | find exact lethal through blockers, removal, evasion, pump | Possibility Storm, Duelist puzzle columns |
| `race` | who's the beatdown: attack or hold back by counting both clocks | Flores, "Who's the Beatdown?"; Chapin, *Next Level Magic* |
| `alpha_strike` | all-in only when the crackback is not lethal | SCG combat articles |
| `blocking` | double blocks, chump allocation, surviving to win the crackback | SCG / Chapin combat |
| `combat_tricks` | trick timing: before blocks, after blocks, in response | SCG limited articles |
| `holding_up` | keep mana for a visible threat when tapping out loses | Chapin on playing around |
| `threat_assessment` | which creature to remove / target decides the game | Chapin, "threat assessment" |
| `sequencing` | land, spell, trigger and attack order (prowess, landfall, ETB) | SCG sequencing articles |
| `mana` | which lands to tap, exact colored mana, holding a color | Possibility Storm |
| `stack` | respond on the stack, order triggers, sacrifice in response | Possibility Storm, *MTG: The Puzzling* (verify) |

The 36 existing positions are re-proved and re-filed into these slugs; the 10
board-predicate positions are rewritten as win-or-lose or deleted.

## Passes

1. **Two-sided proof and win-only record.** Built and admitted 26 TLA positions in `6e1f4179f`.
2. **Puzzle catalog.** Built in `568c3b557` with 140 sourced candidates, 102 TLA-only, and 28 missing definitions ranked by coverage.
3. **Launch subset and calibration.** Froze 40 TLA positions across ten categories and the prediction in `7c3a0c93e`. [Calibration result](../experiments/reports/tactics_win_or_lose_calibration.md).
4. **Cards.** Added ten first-printing definitions, renewed 40 launch admissions, and admitted the first broader-catalog position in `da2f3ecac`.
5. **Blocking and holding up mana.** Froze the calibration roster in `24882d5ee` and admitted 19 positions in `0c30dfa94`, bringing blocking to 11 and holding up to 10.
6. **Race and alpha strike.** Admitted eight race and six alpha strike positions in `a05b7e211`, bringing both categories to ten.
7. **Complete the remaining categories.** Admitted 31 positions (eight combat tricks, eight stack, seven threat assessment, six mana, two sequencing) with the `target_ability` choice; 105 positions, every category ≥10.

## Choices made for review

- **Villain universally quantified, not heuristic.** Passed over: keeping the
  heuristic villain with more puzzles — it is what made traps "lose" only to a
  weak opponent.
- **Empty villain hand + uniform basic libraries.** Passed over: chance/hidden
  nodes in the proof (hero cannot see them, so a forced win could depend on
  information the solver lacks).
- **Score against the refuting villain**, so conversion counts. Passed over:
  scoring only the key move in the window (cheaper, but credits a right move
  that never wins).
- **Launch subset = TLA-only.** This matches the retained cohort's training
  and calibration scope. The world-bound checkpoints can score the wider
  catalog for a timing check.
- **Calibration thresholds kept** (ρ ≥ 0.8 predicted, < 0.6 refutes, update 0
  last), new report file because the suite is a new question.

## Pass 1 findings and open checks

- All 25 convertible one-turn positions passed on the synced card catalog.
  One of the ten board-predicate positions became the three-turn
  `blocking/dont_block_inspector`. Its two traps end in villain wins on turn
  two. The other nine board-predicate positions and one with an initially
  hidden villain spell were removed. The current corpus has 13 lethal, seven
  sequencing, four mana, one combat tricks and one blocking position.
- The one-turn admissions visited 16–8,254 nodes. Extending
  `burn_the_blocker` and `hold_pump_until_blocks` to turn two took 120 and 42
  nodes. At turn three they took 147 and 752 nodes and exposed winning traps
  and alternate openings. The admitted turn-three blocking puzzle took 263
  nodes. Wide two- and three-turn trees remain unmeasured.
- The heuristic misassigned a reach blocker in a regression fixture and let
  lethal through. The two-sided proof found the legal split block and rejected
  the reference win. The proof uses mixed-seat variations and tests cooks at
  hero choices on the authored prefixes.
- Four-worker scoring of retained w160l8 update 2000 took 17.24 s and 13.43 s
  on the synced engine. Both runs solved 15 of 26 with zero technical failures
  and wrote byte-identical JSON and Markdown under
  `.runs/tactics-win-or-lose/score-1` and `score-2`. This was a scoring smoke.
- Pass 2 should check each candidate against the eligible world pool and TLA
  Limited membership. Favor tactical depth through narrow reply trees and
  timely crackbacks. The decision proof assumes deterministic effects through
  the deadline, so leave chance-dependent designs outside the initial corpus.

## Pass 2 findings and authoring handoff

- All ten categories have 14 concepts. The engine's suite deck checks give
  102 TLA-only, two with existing non-TLA cards, and 36 needing at least one
  new definition. All 118 definition keys used by TLA-only rows appear in
  each of the 16 retained checkpoint writer catalogs. No new position was
  admitted or scored in this pass.
- Start pass 3 in `manabot/tactics/CATALOG.md#launch-targets`. The current
  corpus needs at least 14 additions and three more categories. Race, alpha
  strike, holding up, and threat assessment each have ten TLA concepts.
  The catalog gives a starting candidate for each. Keep boards narrow and
  prefer terminal villain refutations on turn two.
- Keep mana traps within native manual payment offers. A particular stack
  ability can be targeted by the engine, but `choices.subjects` names spells
  on the stack. Prefer other candidates when an authored line cannot rely
  on a skipped singleton target. Split second and Master Warcraft also
  entail rules work. Start the later card pass with the highest-coverage
  definitions for rows actually selected.
- Rosewater's *Magic: The Puzzling* is verified in *The Duelist* #2. Its
  published solution uses life gain to fund a self-damaging ability and two
  damage sources to clear a blocker. Both patterns informed TLA candidates.

## Pass 3 findings and card handoff

- The 14 new positions reached all 10 categories, and the 26 original
  admissions compare equal to their pass-1 records. The new proofs used
  24–8,104 nodes. Six traps prove villain wins on turn two. The other
  eight miss the one-turn deadline. The highest random solve count was
  6 of 32.
- The 16 retained checkpoints completed all 640 position scores. Update 0
  placed strictly last in both groups. The `w64` correlation of 0.295
  refutes the prediction. `w160l8` reached 0.667. The two four-worker score
  runs took 64.03 and 14.56 seconds and wrote byte-identical reports.
- Use the missing-definition table in `manabot/tactics/CATALOG.md` to pick
  the card batch. A catalog change invalidates every existing admission
  digest. Rebuild once with the selected cards, reprove the launch
  positions on the changed catalog, and preserve the calibration's
  original commit and suite identity.

## Pass 4 findings and full-suite handoff

- The ten first printings clear every card dependency for eight more catalog
  candidates. The 347-card TLA Limited pool retained its format identity.
  Seething Song and Swords to Plowshares also supply the existing prepared
  copies, whose learning tokens matched before and after the change.
- All 40 launch positions passed on the rebuilt catalog. The seed, proof
  node count, random result, and heuristic result matched on every position.
  Flat Monte Carlo moved `counter_grants_trample` into `search_solvable` and
  `seven_point_haste` into `beyond_flat_mc`. An independent CLI validation
  reproduced both changes. The refreshed launch suite identity is
  `c9eff96b3b82e11f50cbf2826491cc48a982b403010d5bb7e1efbd9c6bbd44ce`.
- `threat_assessment/the_blocker_should_become_small` is outside TLA. The
  proved Diminish line wins and both traps end in villain wins on turn two.
  Admission visited 3,143 nodes and random solved zero of 32.
- Two four-worker scores on all 41 positions with the retained `w160l8`
  update-2000 checkpoint took 7.91 s and 5.19 s. The reports matched byte for
  byte. Both solved 20 with zero failures. All 40 launch action lines and
  solve results matched the earlier run. This timing uses 41 positions.
- The ten directed card tests, native observability and printing checks,
  refreshed Academy fixture tests, the pinned pilot replay, and the tactics
  admission checks passed. The full card-shell conformance check goes to CI.

## Pass 5 findings and authoring handoff

- The prior card-batch validation files and both 41-position scores were
  present. Both prior reports compared byte for byte, and their recorded wall
  times were 7.91 s and 5.19 s. All 41 prior position results, including the
  action lines, matched the expanded score.
- All 19 additions win on turn three in their reference lines. Of 30 traps,
  27 have a turn-two villain win and three miss the deadline. Proofs visited
  12–27,541 nodes. Random solved at most six of 32. Flat Monte Carlo solved
  seven positions. The pass needed no new cards.
- The 60-position suite scored twice with `w160l8` update 2000 on four CPU
  workers in 22.34 s and 32.02 s. Both runs solved 31 with zero failures and
  emitted byte-identical reports and action lines. The 40-position launch
  roster kept identity `c9eff96b3b82e11f50cbf2826491cc48a982b403010d5bb7e1efbd9c6bbd44ce`.
- Next use `manabot/tactics/CATALOG.md#race` and `#alpha_strike`. A few legal
  replies can stretch the proof when a creature becomes an attacker at any
  priority stop. The Treetop Village position uses a starting tapped Forest
  and a turn-two land drop so the relevant activation opens on turn two.

## Pass 6 findings and authoring handoff

- Both 60-position reports from pass 5 were present and matched byte for byte.
  All 41 earlier card-batch rows matched the pass-5 report. The 60 prior
  admissions and the frozen 40-position launch roster stayed identical.
- The 14 additions used existing cards. The reference lines win on turns one
  (three), two (one), and three (ten). Of 17 traps, 16 end in a turn-two
  villain win and one in a turn-one villain win after Azula's life loss.
  Proofs visited 56–11,232 nodes. Random solved at most four of 32, and flat
  Monte Carlo solved 12 of 14.
- Authored `trigger` choices bind the visible source and an optional
  zero-based match index. Azula and Appa exercise choosing between
  simultaneous triggers. This selector places a pending trigger in order.
  Ability targets on the stack still need a separate selector.
- Four-worker scores on all 74 positions with the retained `w160l8`
  update-2000 checkpoint took 63.12 s and 79.40 s. Both solved 36 with zero
  failures and wrote byte-identical results and reports. All 60 prior rows
  matched, including their action lines. Focused replay, trap and trigger
  checks passed. The full card-shell conformance check stays with CI.
- Start pass 7 in `manabot/tactics/CATALOG.md` at `#combat_tricks`, `#stack`,
  `#threat_assessment`, `#mana`, and `#sequencing`. Use the existing
  card definitions first. Keep proof trees small enough to score after a
  policy departs from the reference line.

## Pass 7 findings

- `target_ability` names a stack ability by controller and visible source;
  `stack/pick_the_lethal_trigger` tests it against two simultaneous triggers.
- Four-worker scores of all 105 positions with retained `w160l8` update 2000
  took 41.70 s and 31.70 s, solved 41 with zero failures, and wrote
  byte-identical JSON and Markdown (`.runs/tactics-complete/score-a`, `score-b`).
  The TLA launch subset scored in 11.58 s and kept identity
  `c9eff96b3b82e11f50cbf2826491cc48a982b403010d5bb7e1efbd9c6bbd44ce`.
- Every Done-when item is built. Delete `scratch/` in the pre-land commit.

## Deferred findings

- **Hand moves in `GameStateEdit`.** Journaled `ClearHand`/`MoveToHand` so
  positions keep replay provenance and open in Academy. Separate engine Task.
- **Known villain hand.** Puzzles about playing around a specific card need a
  reveal surface (hero observation of a revealed hand card). Engine + policy
  input change; separate Task.

## Unchanged from the shipped design

Closed decklists (`MatchConfig(world=WORLD_SETUP, decklists="closed")`),
build by `scenario_*` then `edit_game_state`, typed one-decision `Choice`,
`review(attempt=, max_attempts=)`, random ≤ 0.20 gate over 32 solver seeds,
heuristic and closed flat MC recorded, `ChildProcess` workers, technical
failures `failed`, no traces, no training-loop hook, no GPU.

## User-facing docs (drafted before pass 1)

Edited paths:
- `docs/evaluation.md` (`#beyond-win-rate`, `#tactics-suite`)
- `manabot/README.md` (tactics suite cross-reference)

Design questions exposed while writing the docs:
- **Selecting the launch subset on the CLI:** `--subset tla` uses the proven
  roster in `admitted.json` and checks that its decks pass TLA Limited. `all`
  remains the default for the complete suite.
- **Deck legality and flat-MC belief format outside TLA:** Full-suite positions
  built with non-TLA cards cannot require TLA set Limited decks
  (`suite_format()`). Should `validate` require ≥40 catalog cards plus uniform
  basic-land filler beyond setup (treating TLA Limited legality as the subset
  predicate), and what `Format` should `UniformDeckBelief` use for flat MC in
  the validation ladder on non-TLA positions?
- **Replaying `win` and `tactic_steps` across villain decisions:** With
  `villain.script`/`villain.then` removed, how should `validate` replay `win`
  (and `allow_prefixes` / `traps`) when villain receives a decision before
  `tactic_steps` hero choices finish (e.g., combat tricks cast after villain
  declares blockers)? Options: `win` lists both seats' choices along one
  principal variation (like `prelude`), villain steps in fixed action order
  during `win` replay, or `tactic_steps` only spans consecutive hero choices
  before a villain branch.
