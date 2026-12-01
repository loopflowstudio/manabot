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

## What exists (HEAD `65f87f9d0`, PR #672)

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

A `playing_around` position declares `villain_hands`: ≥2 hands of equal size,
distinct as multisets (`setup.villain.hand` stays empty). The field is required
on `playing_around` and forbidden on the other ten categories (review Q2a).
Each hand is one world. Probes on HEAD `21243bb10` used Otter-Penguin against
`[["Island"], ["It'll Quench Ya!"]]`; the 65f87f9d0 concept review
(`scratch/concept-review.html`) re-probed and corrected the plan below.

**World construction — prelude once, then fork and deal at the root.**
`decks.villain` contains the multiset union of the hands plus the board and
one basic filler: one decklist, one `matchup`, one shuffle. `build_worlds`
injects the board, parks the whole union on the library bottom
(force into hand, `scenario_clear_hand`, `managym/src/flow/scenario.rs:104`),
runs `prelude` **once** with villain's hand empty, then forks the root per
world: clear hand, force `h`, and read hero's observation with
`scenario_refresh()` at a priority root or `decision_observation()` otherwise.
Root ids are equal by construction; equal canonical hero views are still
checked (`worlds_distinguishable`).
- Replaced: injecting `h` on turn 1 and replaying the prelude per world. Review
  probe (F3) on `take_the_small_hit_to_keep_the_lord` with
  `[["Forest"], ["Pillar Launch"]]`: world 1 stops at turn-1 villain priority
  (cast / pass) and the prelude's next choice fails to resolve.
- Passed over: a deck per world (card ids diverge) and an engine edit to
  remove cards.

**Hero view key — canonical, from `play.obs`.** Two states are one hero
decision iff everything hero observes is equal *up to renaming entity ids*.
`hero_view_key(play.obs)` hashes the viewer-visible fields with `card.id`,
permanent ids, stack object ids and every reference to them (focus,
attachments, events, offers) renamed by first appearance in a fixed traversal.
Raw ids leak: the review probe (F2) has villain's turn-2 land play take the
starting-hand Island (`card.id` 59) in world 0 and the drawn Island (56) in
world 1, so on turn 3 both stripped viewer JSON and native
`semantic_viewer_state_hash(HERO)` differ only in `opponent_permanents[2].card.id`
and split the belief, leaking the hand on every `win_by ≥ 3` puzzle. Building
the key from `play.obs` also avoids the 0.35 ms/node viewer-JSON round trip.
Earlier measurement still holds: at the root and after a silent villain pass,
default policy-input bytes are identical across worlds.

**Why per-world proofs are not enough.** Villain can pass silently holding the
counter and hero's view equals the blank world's. A per-world
perfect-information `adversary` lets hero's continuation differ between states
hero cannot tell apart.

**Belief search (`∃` hero strategy on what hero has seen, `∀` world and
villain).** A `Belief` is a tuple of world plays at one hero decision with one
hero view key. `belief_wins`:

- A singleton belief is the existing `adversary` (same table and budget); the
  105 public-information positions take only this path.
- Any member already lost under `adversary` loses the belief (cheap prune).
- Otherwise some hero action index must work: apply it to every member,
  expand every villain choice to the next hero decision or the end
  (deduplicated by state digest), fail on any unsolved terminal, group by hero
  view key, and require every group to win.
- On a loss it records the refutation: the losing group `V*` (or the unsolved
  terminal) and the villain choices reaching it, so scoring can replay it.
- Memo on sorted member digests; every expansion counts against the
  position's one `NODE_LIMIT` (200k); over budget is `adversary_incomplete`.

Grouping only refines, so hero has perfect recall. A memoryless checkpoint is
weaker; the puzzle's truth is the game-theoretic one.

**What admission proves** (Pass-10 contract carried onto beliefs, review F4/Q3a).

- **Tested window.** `win`'s first `tactic_steps` choices, every
  `allow_prefixes` entry and every trap replay as hero-only choices with equal
  hero view keys in every world; otherwise `worlds_distinguishable` (fatal).
- **Win.** `belief_wins` holds after every hero step of `win[:tactic_steps]`
  (`win_failed`). The rest of `win` is the reader's variation in
  `villain_hands[0]`: it replays to a win there and passes
  `first_losing_step` (no cooperative villain in the witness).
- **Allowed prefixes.** Each passes `belief_wins` after every step
  (`prefix_loses`).
- **Trap.** Per world with perfect information: wins in ≥1 world
  (`trap_never_wins`, modify) and loses in ≥1 (`trap_wins`). The recorded
  refutation names the hand that beats it.
- **Cook.** Walk the whole hero prefix tree to `tactic_steps` (not only root
  departures); any node outside `win`/`allow_prefixes` with a belief win is
  `unintended_line`.
- Unequal sizes, <2 hands, multiset duplicates, or a hand on another category
  fail `Position` validation; a deck lacking the union is `build_error`.

**Scoring — belief-synchronized, against a concealing villain (review F1/Q1a).**
A trial carries the belief, not independent worlds. At each shared hero view
the solver is called **once** and its index applied in every world. Villain
then plays, per belief:
- if `belief_wins` finds hero lost, the recorded refutation (worlds in `V*`
  follow the villain path that reaches it, concealing whenever concealing
  refutes);
- otherwise each world's existing plan-free `villain_reply`.
Worlds then partition by hero view key; a singleton continues on the
existing single-world loop. Solved iff every world is won. Over budget is
`failed`. One `DealResult` per trial with an optional per-world outcome field
naming the lost hand, so `Aggregate.trials` is unchanged. The random gate
(≤0.20 over 32 seeds) and heuristic band use the same rule.
- Replaced: independent per-world `villain_reply`. It over-credits a
  proved-losing root move: when each world wins alone, villain does not
  conceal, `passive_rollout` reveals the card, and the checkpoint branches.

**Frozen identities survive.** `position_digest` omits `villain_hands` when
unset, so introducing `villain_hands` preserves the 105 public admissions
and the frozen `tla-launch` roster identity. `Proof`/`Reason` gain optional per-world fields (winning and refuting
hand per trap).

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
- **One villain deck; prelude once, then fork and deal each hand at the
  root.** Passed over: injecting hands before a per-world prelude (crashes on
  villain instant stops, F3), a deck per world (card ids diverge) and an
  engine edit to remove cards.
- **Canonical hero view key with alpha-renamed entity ids.** Passed over:
  stripped viewer JSON or `semantic_viewer_state_hash` (both leak `card.id`
  after a turn-2 land play, F2).
- **Belief-synchronized scoring against a concealing villain** (review Q1a).
  Passed over: independent per-world `villain_reply` — cheaper, but credits
  proved-losing moves when the villain reveals the card it should hide.
- **`villain_hands` only on `playing_around`** (Q2a). Passed over: allowing it
  on any category — no schema change later, but blurs the public-information
  categories. A file-format boundary once positions are checked in.
- **Witness tail checked with `first_losing_step` in `villain_hands[0]`**
  (Q3a). Passed over: replay-to-win only.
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

## Concept review at `181e5aed3` (`scratch/concept-review.html`, built suite)

Machinery sound; all ten hidden-hand positions survive the probes; scoring
groups give byte-equal logits at every root. Two concepts misalign. Headless
choices took the recommended 1a / 2a / 3a (also in `scratch/questions.md`).

- **F1 — decklist disclosure (fix, pass 14).** `play.py:69-79` plays
  `decklists="closed"`; the retained cohort trained open (`MatchConfig`
  default, `manabot/infra/config.py:236`). Probe: `--subset tla`, `w160l8`
  u2000, closed 39/91 vs open 40/91, 7 of 91 positions flip. All ten authored
  `villain_hands` equal the hands derivable from `decks.villain` minus the
  board. **Choice 1a, for review:** score open; replace `villain_hands` with a
  hidden-card count (`villain_hand: PositiveInt`) whose worlds are derived from
  the villain decklist less its setup cards. Passed over 1b (keep authored
  list + coverage check: two owners of one fact) and 1c (stay closed: known
  train/test mismatch in every score). Irreversible once PR #672 merges (file
  field name; disclosure of published scores).
- **F2 — "that play loses" has three meanings (fix, pass 14).** Traps judged
  per world with the hand face up (`proof.py:543-562`): constructed
  `opposite_removal` after Cunning Maneuver wins both worlds alone but its
  belief is refuted, so as a trap it is falsely `trap_wins`. Cook check ignores
  `recent_events`; scoring reads them. **Choice 3a:** win/allowed prefixes hold
  for the hero without events (as now); a trap or unlisted move must fail for
  the belief hero *with* events (`refute`), never per world; "tempting" stays
  "wins ≥1 world outright". Key `Search.beliefs` by view as well as digests.
  Probe: re-proving all ten with events keeps every one accepted (nodes move
  on five, e.g. 872→815). Passed over 3b (status quo).
- **F3 — key "Lost hand" on hidden cards, not category (fix, pass 14).**
  `render_report` shows the column when a row has hidden cards / lost hands.
  Validator tying hidden cards to `playing_around` stays (2a).
- **F4, F5** → Deferred findings.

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
12. **Multi-world proof, scoring, two admitted TLA positions** — `4f891850a`.
    `pay_for_the_counter` (246 nodes, random 4/32, heuristic solves) and
    `keep_the_flyer_out_of_a_pumped_block` (turn-2 blocks after a prelude,
    hidden Yip Yip!; 872 nodes, random 1/32, beyond heuristic). Findings for
    pass 13:
    - `recent_events` leak the hand: skip_trivial drops villain's priority
      stop only when it holds nothing castable, so event batches differ by
      world (live on the flyer position, turn 3). The proof key omits them
      (conservative); scoring groups by the key with events, as the policy
      reads them.
    - Priority makes most "silent pass" lines rebuttable: hero gets priority
      after any villain response, so baiting wins. Real dominance tests sit
      where hero commits before villain acts — blocks, attacks, tapping out
      at sorcery speed, the last spell before a deadline.
    - Waiting is usually a legal delay; list `pass` in `allow_prefixes` or
      the cook check flags it (pay_for_the_counter does).
    - Not yet built: a directed test where every world wins alone but the
      belief loses (no TLA construction found in this pass); the trap/scoring
      tests cover concealment against the real position instead.
    - Fork deals the hand on top of what villain already holds (prelude
      draws stay), not clear-then-deal.
13. **Complete the hidden-hand category** — `41747e69f`. Eight added, ten
    total, all TLA-legal. The category covers flash blockers, an untap with
    reach, Razor Rings' excess-damage lifegain, opposing burn, pump targeting,
    hexproof, protection on a blocker, and Ruinous Waterbending on turn two.
    No new card definitions were needed. The opposite-removal regression
    proves a win in each hand by itself and a refutation in the shared belief.

14. **Open decklists, derived worlds, one losing-play rule** (review F1–F3).
    - `matchup()` drops `decklists="closed"`; report header and
      `docs/evaluation.md#tactics-suite` / `manabot/README.md` say open.
    - `Position.villain_hands` → `villain_hand: int` (count, `playing_around`
      only); `Position.worlds()` derives distinct hands from `decks.villain`
      minus every villain setup card. Delete the equal-size / multiset /
      non-empty validators, `hand_union` and the deck-lacks-copies check.
      Rewrite the ten position files; re-admit them (digests move; none are in
      `tla-launch`). The 105 public digests and the `tla-launch` identity
      `ad3f2918…` must not move; public ladder rows may, re-recorded by
      `validate`.
    - `prove_worlds`: trap loss and cook via `refute` on the belief with
      `events=True`; per-world search only for "wins ≥1 world"; memo keyed by
      view. Directed test: `opposite_removal` Cunning Maneuver as a trap is
      accepted (not `trap_wins`).
    - `render_report` "Lost hand" keyed on hidden cards (F3).
    - `closed_flat_mc_scores`: drop from `Baseline` or switch to the open
      sampler (simpler: drop).
    - Dated line in both frozen calibration reports: taken under closed
      decklists, which the cohort never trained with.
    - Check: whole-suite `validate` (115 accept), `score --subset tla` twice
      byte-identical on `w160l8` u2000, focused `tests/tactics`.
    Teaches: how much of the 44/115 moves under open lists, and whether any
    playing_around position was relying on the author's narrower hand list.

## Pass 13 evidence

- Whole-suite `validate` accepted all 115 positions in 113,371 nodes. Deal
  seeds, node counts and ladder results match all 115 stored admissions.
  All 107 prior admissions match the entry commit `04a28b3fe`, including the
  40-row `tla-launch` roster and its identity
  `ad3f29185bfb9cb922c08afb50d55e0d8de71719f034c14b1444d2119f6f60d3`.
- `w160l8` update 2000, CPU Torch, four workers, SHA-256
  `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`.
  `tla` solved 39/91 in 2.30 s and 2.83 s. `all` solved 44/115 in 3.17 s
  and 3.97 s. Each pair produced byte-identical `results.json` and
  `report.md`. `tla-launch` solved 20/40 in 1.76 s.
- `playing_around` solved 3/10 in both scopes. Lost hands from the reports
  (each names a world where the checkpoint missed the deadline).

  | Position | Lost hand |
  | --- | --- |
  | `deny_the_rings_excess_damage` | Razor Rings |
  | `fly_over_the_protected_blocker` | Octopus Form |
  | `keep_the_flyer_out_of_a_pumped_block` | Yip Yip! |
  | `leave_quench_for_the_sweeper` | Ruinous Waterbending |
  | `pay_for_the_counter` | Island and It'll Quench Ya! |
  | `pump_the_attacker_that_survives_burn` | Mountain |
  | `reserve_burn_for_the_burn_spell` | Firebending Lesson |

- The validation output and score reports are under `.runs/tactics-pass13/`.
  Focused pytest ran 26 checks, including the opposite-removal regression
  and all ten hidden-hand admission proofs.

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
- **Recalibration on the TLA positions** (reviews f7, 65f87f9d0 F7,
  181e5aed3 F5). New report with a committed paragraph over 81 public-info +
  the TLA `playing_around` positions, scored open against the current villain
  (the frozen ρ values used a decklist block the cohort never trained
  without); ask whether
  38-basic shells explain the flat `w64` curve (ρ 0.295). The frozen 40-row
  report stays. Separate experiment.
- **Score checkpoints with decision memory or belief features** (review
  F4). `score_checkpoint` refuses them, so the models most likely to play
  around a card cannot be scored. Needs decision records fed along the scored
  line, including across the pre-fork prelude. Separate Task.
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
`manabot/README.md`: updated for the ten public-information categories in
`9c7a78912`, and pre-updated for `playing_around` (category table,
belief-synchronized scoring and `Lost hand` column on subsets with
`playing_around`, `villain_hands` schema and `pay_for_the_counter.json`
example, world-forking `prelude` rule, hero-only tested window, information-set
proof / per-world trap checks, and `trap_never_wins` /
`worlds_distinguishable` reasons). Pass 12 should match `report.md`'s
conditional `Lost hand` column (four-column table kept on `tla-launch`) and
per-world `validate` / `results.json` evidence.
