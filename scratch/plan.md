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

> "this is a good start but we definitely are goin to want a class of puzzles
> that involves playing around waht the opponent might have"

> "not as a follow upt aks, but just upate the plan and then launch a pursue
> graph when its done"

## Done when

1. ≥115 admitted positions: ≥10 in each of the 10 public-information categories
   (105 already admitted) **plus ≥10 in the new `playing_around` category**,
   every goal `win_by(turn)`, every admission backed by a two-sided proof
   (single-world for public info; multi-world dominance `∀ h ∈ H` for
   `playing_around`).
2. The **launch subset** — positions built only from TLA cards, scoreable by
   the retained `tla_trophies_colab` checkpoints — holds ≥40 positions covering
   ≥8 categories (already frozen at 40 across 10 categories) plus TLA-only
   `playing_around` positions so retained TLA checkpoints can be scored on
   playing-around behavior directly.
3. `score` is byte-identical twice in a row; launch subset ≤120 s and full suite
   ≤300 s wall on the laptop CPU with 4 workers (`w160l8` update 2000).
4. A calibration report scores the frozen launch subset on the 16 retained
   checkpoints under a committed paragraph written before scoring, pass or fail.
   The old `experiments/reports/tactics_calibration.md` and the frozen 40-row
   `experiments/reports/tactics_win_or_lose_calibration.md` stay as frozen
   evidence.
5. `docs/evaluation.md#tactics-suite`, `manabot/README.md` and the CLI help
   describe all 11 categories, the win-only goal, two-sided proof, and
   multi-world `playing_around` dominance.
6. Up to ~100 new card definitions total (10 built so far), each in its first
   printing's set file with a directed test, only where the catalog needs them.

## What exists (HEAD `21243bb10`, PR #672)

105 admitted public-information positions, 10 categories ≥10 each, two-sided
proof, 10 new cards, frozen 40-row TLA calibration (refuted: `w64` ρ 0.295,
`w160l8` 0.667; reproduced in QA at `eecd7a5ed` in 13 s). Passes 8–11 made
proof and scoring sound (41/105 on `w160l8` u2000 in 2.5–3.0 s on 4 CPU
workers; all 105 re-prove in 40 s / 110,689 nodes). Remaining scope added here:
the `playing_around` multi-world puzzle class.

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

- **Public-info positions (default):** villain hand is empty; every villain
  threat is public (board, activated abilities, graveyard). A single non-empty
  villain hand remains rejected (`hidden_villain_card`).
- **Multi-world `playing_around` positions (`∀ h ∈ H`):** see
  [Multi-world proof](#multi-world-proof-playing_around) below.
- **Each library is one basic land type** beyond the setup cards, so draws are
  deterministic and one deal seed is used (`nonuniform_library` rejects others).

### Multi-world proof (`playing_around`)

A `playing_around` position declares `villain_hands`: ≥2 distinct hands of
equal size (`setup.villain.hand` stays empty; the field exists exactly when the
category is `playing_around`). Each hand is one world. Everything below was
probed on HEAD `21243bb10` with Otter-Penguin against `[["Island"], ["It'll
Quench Ya!"]]`.

**World construction — one villain deck, unheld alternates parked.**
`decks.villain` contains the union of the hands (per-name maximum) plus the
board and one basic filler, so there is one decklist, one `matchup` and one
shuffle for every world. For world `h`, `build_position` injects the villain
battlefield first, then forces the unheld alternates into hand,
`scenario_clear_hand` (which moves a hand to the library bottom,
`managym/src/flow/scenario.rs:104`), then forces `h`. The alternates sit under
~30 filler cards, so the drawable library is still one basic type; passing to
turn 5 drew only Islands. No engine change. `nonuniform_library` checks
deck − board − union.
- Passed over: a separate villain deck per world. Its shuffle differs, so the
  villain's battlefield card ids differ in hero's viewer JSON (probe: ids
  69/59 vs 44/69) and a hero-view comparison would need id canonicalization.

**Hero's view is the same in every world — measured.** With that
construction the root `semantic_observation_json(HERO)` is identical across
worlds, and so are the default policy-input bytes
(`encode_policy_batch(ObservationSpace(), …).to_bytes()`). After hero casts and
villain passes, the villain holding Quench gets a priority decision the blank
villain does not; hero's next policy input is still byte-identical, and the
viewer JSON differs only in `identity.revision`, `decision.revision` and
`decision.fingerprint` (a decision counter, absent from policy input).
So the **hero view key** is the hero viewer JSON without `identity` and
without the decision's `revision`/`fingerprint`. Viewer JSON costs 0.35 ms
against 0.075 ms for `state_digest`.

**Why per-world proofs are not enough.** That same probe is the unsound case:
villain passes silently holding the counter, and hero's view equals the blank
world's. Running the existing perfect-information `adversary` once per world
lets the hero's continuation differ between states the hero cannot tell apart,
so it can "prove" a win no real player can execute. The plan's earlier
"common opening prefix, then per-world proof" is replaced by an
information-set search for the win and the cook check.

**Belief search (`∃` hero strategy on what hero has seen, `∀` world and
villain).** A belief is a set of plays, one or more per world, all at a hero
decision with the same hero view key (so the same offers). `belief_wins`:

- A singleton belief is the existing `adversary` (same table and budget).
- Any member already lost under `adversary` loses the belief (cheap prune).
- Otherwise some hero action index must work: apply it to every member,
  expand every villain choice in each to the next hero decision or the end
  (deduplicated by state digest), fail on any unsolved terminal, group the
  rest by hero view key, and require every group to win.
- Memo on the sorted member digests; every expansion counts against the
  position's one `NODE_LIMIT` (200k), so over budget stays
  `adversary_incomplete`.

Grouping only ever refines, so the hero has perfect recall. A memoryless
checkpoint is weaker than that hero; the puzzle's truth is the game-theoretic
one and the checkpoint is scored on whether it wins.

**What admission proves.**

- **Tested window.** `win`'s first `tactic_steps` choices, every
  `allow_prefixes` entry and every trap replay in every world as hero-only
  choices with equal hero view keys at each step (a `prelude` may hold villain
  moves; it must replay in every world to equal hero views). Otherwise
  `worlds_distinguishable` (fatal): the root is not one decision.
- **Win.** After the window the belief of all worlds wins (`win_failed`
  otherwise). The rest of `win` is the reader's variation in
  `villain_hands[0]` and must replay to a win there.
- **Trap.** After each trap, perfect information per world: it wins in ≥1
  world (`trap_never_wins`, modify — it is a plain blunder, not a
  playing-around test) and loses in ≥1 (`trap_wins` when it wins everywhere).
  Both are stronger than the belief statement and reuse `adversary`; the
  recorded refutation names the hand that beats it.
- **Cook.** No root departure from the prefixes has a belief win
  (`unintended_line`).
- Unequal sizes, fewer than two hands, duplicates or a hand on a
  non-`playing_around` position fail `Position` validation; a deck lacking the
  union is `build_error`.

**Scoring.** One trial plays every world from the same solver seed against
that world's existing `villain_reply`; solved iff every world is won. A miss
records the world it lost in, so the report says which hidden hand beat the
checkpoint. The random gate (≤0.20 over 32 seeds) and heuristic band use the
same all-worlds rule.
- Known limit: `villain_reply` judges "hero is lost" with perfect information
  per world. Outside the tested window a hero move that wins each world
  separately but has no single strategy for both is met by a villain who does
  not conceal optimally, so it can be over-credited. A solve is still a real
  win in every world. Passed over for now: a concealing villain driven by the
  belief refutation.

**Frozen identities survive.** `position_digest` hashes the whole model dump,
so a new field would restamp all 105 admissions and the `tla-launch` identity
`c9eff96b…`. The digest omits `villain_hands` when it is unset;
`admitted.json` loads unchanged for the 105.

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
(search-backed: plays the proved refutation when the hero's state is lost;
while hero still wins it plays a reply a passive hero cannot beat, else the
heuristic — never `win`'s villain moves, which `prove()` does not require to
threaten; F1). Solved = hero wins by the horizon. So a checkpoint is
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
| `playing_around` | multi-world strict dominance (`∀ h ∈ H`): win whether opponent holds a blank or instant removal / trick / counter / sweep | Chapin (*Next Level Magic* on playing around), SCG strategy articles |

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
- **Information-set proof for `playing_around`, not one proof per world.**
  Passed over: per-world AND-OR after a common opening move — cheaper, and
  unsound whenever villain can decline to reveal the card.
- **One villain deck with the unheld alternates parked on the library
  bottom.** Passed over: a deck per world (card ids diverge) and an engine
  edit to remove cards.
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

## Concept review at `b6a5565b1` (`scratch/concept-review.html`)

No in-scope findings: F1–F3 from the `71a82d726` review verified fixed in
pass 10 (plan-free `villain_reply`, one inference scope per checkpoint with
fail-closed `legal_argmax`, shared `first_losing_step` for `win` and
`allow_prefixes`; 105 positions re-prove in CI, 110,689 nodes). The only
unaligned concept is unjournaled `scenario_*` setup (Academy replay), already
a deferred engine Task below. Implementation is complete; next is ship-review.

## Next passes

8. **Sound scoring and proof contract** — `5c793f900`, docs `9c7a78912`.
9. **Worker layering** — `4d33f4249`; `calibrate` 40-row roster 310 s (was
   475 s, noisy load), ρ 0.667 / 0.295 unchanged; MLX = Torch on `w64` u0.
10. **Plan-free villain, one inference scope, uniform prefix proof** —
    `596911080`..`f75846e2b`. Four predicted random counts moved, heuristic
    none; `w160l8` u2000 41/105 twice byte-identical in 2.50 s / 2.95 s wall
    (4 workers; was 31.7–41.7 s), so Done-when 3 holds with wide margin.
    Launch-subset calibration (Done-when 4) still predates the F1 villain;
    rescoring it is the deferred 81-position recalibration experiment.
11. **QA at `eecd7a5ed`** (`scratch/qa.html`). After a main merge and
    extension rebuild: `calibrate --subset tla-launch` with the pass-10
    villain reproduced all 16 frozen rows (ρ 0.667 / 0.295) in 13 s;
    whole-suite `validate` 105 accepts, 110,689 nodes, 40 s.
12. **Multi-world proof, scoring and one admitted TLA position.** The pass
    that could prove the plan wrong: it shows a win-or-lose playing-around
    puzzle exists in TLA and that the belief search fits the node budget.
    `Position.villain_hands`, the `playing_around` category, world
    construction, hero view key, `belief_wins`, the admission rules and
    all-worlds scoring above; `validate` prints per-world evidence. Tests on
    constructed positions, one per new outcome: a position whose win needs to
    know the hand is `win_failed` although each world proves alone (the
    silent-pass case); `worlds_distinguishable`; `trap_never_wins`;
    `trap_wins`; a root move that wins every world is `unintended_line`;
    a solver that wins only the blank world scores unsolved; the 105 digests
    are unchanged. Admit the first position: *pay for the counter* (villain
    `{1}{U}` open, `[["Island"], ["It'll Quench Ya!"]]`; casting the lethal
    spell with two mana spare wins both worlds, tapping out for the extra
    spell first wins only against the Island).
13. **Author and admit the category (≥10, ≥6 TLA-only).** TLA villain
    instants that exist in the engine (fixture text checked): Firebending
    Lesson (2 to a creature), Lightning Strike (3 anywhere), Razor Rings (4 to
    an attacker or blocker), Airbender's Reversal (destroy an attacker),
    Heartless Act, It'll Quench Ya!, Octopus Form, Pillar Launch, Yip Yip!,
    Cunning Maneuver, Fancy Footwork, Azula Always Lies, and flash bodies
    Invasion Reinforcements and Ty Lee, Chi Blocker. Concepts to prove, each
    against a same-color land as the blank:
    - pump the attacker that survives the burn in response (toughness 3 vs
      Lesson, 4 vs Strike), not the bigger hit;
    - spread lethal across attackers so losing any one to Reversal / Razor
      Rings still kills, instead of one all-in body;
    - attack with enough to beat two flash chump blockers (Reinforcements);
    - keep a tapper's target or a second evasion source for Ty Lee;
    - pay for Quench (above) and bait it with the lesser spell first;
    - hold hexproof (Octopus Form) for the response instead of the extra
      damage it could add;
    - block so a villain pump (Pillar Launch, Yip Yip!, Cunning Maneuver)
      cannot make the attack lethal, then win the crackback;
    - burn the blocker only after villain's untap trick is spent (Fancy
      Footwork), and keep counters off a creature against Heartless Act;
    - three-hand positions (land, removal, trick) where one line beats all.
    Sweepers and bounce need cards outside TLA; add definitions only if a
    proved concept needs one (budget ~100, 10 used). No instant-speed TLA
    sweeper exists, so "don't overcommit" is a broader-catalog position or is
    dropped. Then: whole-suite `validate`; `score --subset tla` on `w160l8`
    u2000 twice byte-identical with the `playing_around` solve rate and the
    losing hands recorded here; `tla-launch` roster and identity untouched;
    `docs/evaluation.md#tactics-suite`, `manabot/README.md` and CLI help
    describe the eleventh category.

## Demo

```sh
uv run python -m manabot.tactics validate manabot/tactics/positions/playing_around/pay_for_the_counter.json
```

prints `accept` with the forced win over 2 worlds and, per trap, the world it
wins in and the hand and line that refute it.

```sh
uv run python -m manabot.tactics score --checkpoint <w160l8 u2000> --subset tla --out .runs/tactics
```

adds a `playing_around` row; each miss names the villain hand that beat the
checkpoint.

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
- **Belief-weighted EV playing-around puzzles (and revealed-hand puzzles).**
  Puzzles where playing around Card X genuinely *loses* in the blank-hand world
  (requiring a prior distribution over `H`, connecting to
  `OpponentDeckHypothesizer`), or where a specific villain card was explicitly
  revealed in hand (engine + policy-input reveal surface). Separate Task.

## Unchanged from the shipped design

Closed decklists (`MatchConfig(world=WORLD_SETUP, decklists="closed")`),
build by `scenario_*` then `edit_game_state`, typed one-decision `Choice`,
`review(attempt=, max_attempts=)`, random ≤ 0.20 gate over 32 solver seeds,
heuristic and closed flat MC recorded, `ChildProcess` workers, technical
failures `failed`, no traces, no training-loop hook, no GPU.

## User-facing docs

`docs/evaluation.md` (`#beyond-win-rate`, `#tactics-suite`) and
`manabot/README.md`, updated in `9c7a78912`.
