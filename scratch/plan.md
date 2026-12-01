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

## What exists (HEAD `bcb50f598`)

105 admitted positions, 10 categories ≥10 each, two-sided proof, 10 new
cards, frozen 40-row TLA calibration (refuted: `w64` ρ 0.295, `w160l8`
0.667). Concept review found the scoring villain unsound (R1 below), so
Done-when 1, 3 and 4 hold only after pass 8.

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
(search-backed: picks a refutation when the hero's state is lost; while hero
still wins it poses the real threat, never a fixed-order move — R1). Solved = hero wins by the horizon. So a checkpoint is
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
7. **Complete the remaining categories.** 31 more positions with the `target_ability` choice; 105 positions, every category ≥10 (`bcb50f598`).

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

## Evidence kept from passes 1–7

- Proofs visited 12–27,541 nodes per position; random solved at most 6 of 32.
- The heuristic misassigned a reach blocker and let lethal through in a
  regression fixture; the two-sided proof found the split block.
- Pass 4 flat MC flipped `counter_grants_trample` and `seven_point_haste`
  between bands after an unrelated card addition (1-trial coin flip).
- Pass 7: two four-worker scores of all 105 positions with retained `w160l8`
  update 2000 took 41.70 s and 31.70 s, solved 41, zero failures,
  byte-identical (`.runs/tactics-complete/score-a`, `score-b`). Launch subset
  11.58 s, identity `c9eff96b3b82e11f50cbf2826491cc48a982b403010d5bb7e1efbd9c6bbd44ce`.
  These solve counts used the index-0 villain below and are not comparable to
  scores after pass 8.

## Concept review at `bcb50f598` (`scratch/concept-review.html`)

Recommended options taken (headless; each reversible until merge):

- **R1 (Q1a) Scoring villain throws games.** `refuting_action`
  (`proof.py:113-116`) returns action index 0 whenever hero still has a forced
  win. At priority that is often an activation: villain animates Treetop
  Village / pays waterbend with Flexible Waterbender at turn-2 upkeep, tapping
  its own attacker. A hero that never casts anything scores solved on
  `holding_up/keep_rings_for_the_manland` and
  `make_the_bolt_wait_for_the_pump` (11/105 overall per the review). Index 0
  disagrees with the authored villain move on 135 decisions in 56 positions.
  Fix: on the `win` prefix play `win`'s villain move; off it, play and cache
  the proved refutation when hero is lost; when hero still wins, prefer a
  reply that beats a passive no-spell hero, else `managym.Heuristic()`.
  Heuristic-only fallback was measured worse (passive hero solves 18/105).
  Regression test: a pass-and-attack hero loses both named positions on turn 2.
- **R2 (Q2a) Proof rule gaps.** `prove()` does not check
  `adversary(allowed).won` for `allow_prefixes`;
  `race/clear_the_reach_before_lifelink` `allow_prefixes[0]` loses on turn 2
  (240 nodes) — remove it and reject losing prefixes. CI
  (`test_checked_in_admissions_bind_current_positions_and_replay_wins`) only
  replays `win`; add a transposition cache to `adversary()` (sequential full
  proof is 76.8 s / 224,010 nodes) so CI re-proves wins, traps and prefixes.
  Collapse `Goal` + dead `horizon_turns` into `win_by: PositiveInt` (rewrites
  105 JSON files; schema boundary).
- **R3 (Q3a) Subset names.** 81 of 105 positions are TLA-Limited-legal, but
  `--subset tla` selects only the frozen 40-row `tla_launch` roster. Make
  `tla` derive from `deck_issues(position, tla=True)`; name the frozen roster
  `--subset tla-launch` with a writer, and add a dated line to
  `tactics_win_or_lose_calibration.md` mapping its command to `tla-launch`.
- **R4 (Q4a) Ladder.** Admission gates on `prove()` + 32-trial random; record
  heuristic and proof nodes (`band: heuristic_solvable | beyond_heuristic`).
  Drop the 1-trial flat MC from `validate` (80–100× the proof's cost); keep
  `score --solver flat_mc` on demand. `score --solver random` runs
  `RANDOM_TRIALS`.
- **R5 Evidence wire.** `target_ability` actions record `subjects=()` and
  `description=None` (`stack/pick_the_lethal_trigger`); `PlayedAction` emits
  raw integer `step`/`action_type`. Unify ability-target subjects into
  `action_evidence`, emit enum names; fold `AbilityTarget` into `Target` if it
  stays simple.
- **R6 Workers.** `run.py` launches `manabot.tactics.__main__:score_worker`
  (library → CLI); Torch hardcoded (`__main__.py:41`); `calibrate()` spawns
  64 cold workers sequentially (475 s). Move the worker into a library module,
  add `--backend {torch,mlx}` like `manabot.eval.local`, reuse one pool across
  checkpoints.

The frozen calibration reports stay unchanged except the dated R3 line; their
scores used the index-0 villain, which the dated line also records.

## Next passes

8. **Sound scoring and proof contract** — built in `5c793f900` + docs `9c7a78912`.
   Re-admitted 105 (110,687 proof nodes, was 224k; 54 heuristic_solvable / 51
   beyond). `answer_the_next_trigger` hit 7/32 random under the new villain;
   added a stunned Turtle-Duck decoy and a second trap (5/32). Identical
   permanents collapse into one target offer, so a duplicate decoy does nothing.
   `w160l8` u2000: 42/105 (41 before; none lost, `vigilant_flyer_pays_for_a_clock`
   gained), byte-identical twice, full 10.3 s, `tla-launch` 5.4 s, random 7.4 s.
   Passive hero solves 8/105, all "don't act early" puzzles or index-0
   target/mode prompts. No `tla_launch` writer was added (roster is frozen).
9. **Worker layering** (R6) if pass 8 leaves time; otherwise it is the pass.
   Re-time `calibrate` on the 40-row roster without re-reporting.

Then delete `scratch/` in the pre-land commit.

## Deferred findings

- **Hand moves in `GameStateEdit`.** Journaled `ClearHand`/`MoveToHand` so
  positions keep replay provenance and open in Academy. Separate engine Task.
- **Journaled setup for Academy replay** (review f6). `scenario_*` makes
  `to_replay_json()` fail on every position; 50/105 need a prelude (up to 23
  choices). Needs journaled hand/graveyard/exile edits in
  `managym/src/flow/state_edit.rs`, exposing `CreateToken`, `ready`,
  `attached_to`, `controller` on `Position.setup`. Merges with the hand-moves
  item above as one engine Task.
- **Recalibration on 81 TLA positions** (review f7). New report with a
  committed paragraph, scored against the pass-8 villain; ask whether
  38-basic shells explain the flat `w64` curve (ρ 0.295). Separate experiment.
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
