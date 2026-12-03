# Open questions (MTG-535)

Assumptions taken with nobody present; each is reversible.

- "Taskforge" appears nowhere in the repository or `/Users/jack/src`. The plan
  implements the brief's own description (author → validate → review, controls,
  ladder, adversary). If Taskforge has a spec format worth matching, the
  `Position` record is the one place to change.
- "Marin's `mini840` subset-winner finding", "Ryan's belief/counterfactual
  replay loops" and a `medium` screen by that name are not in the repository or
  wave memory. The docs statement will say the suite does not replace paired
  tournaments without citing a finding it cannot point to. A link would let it
  cite one.
- Calibration target: the plan ranks against recorded win rate versus the
  heuristic (`tla_trophies_colab.md` L101–123) at 8 updates per size, with
  ρ ≥ 0.8 predicted and ρ < 0.6 refuting. Those numbers are the plan's.
- S1–S5 are deleted rather than kept as a legacy family. Old traces with an
  S1–S5 `scenario_root` stop replaying; none is tracked.
- Concept review questions 1–3 took the recommended options (flat MC recorded
  not gated; no traces, delete `scenario_root`; terminal goals preferred,
  game win always passes). Reversible until positions are authored in pass 3.
- The villain falls back to the native heuristic, so a heuristic version change
  requires revalidating the suite.
- No training-loop hook: `score` is a command and a function only.
- Pass 1 uses an existing cp313 extension from the MTG-534 checkout with
  identical engine and card sources. The checkpoint came from the local
  MTG-529 cache with its recorded SHA-256. The fixture smoke uses the scoring
  function while the CLI requires the admission work in pass 2.
- Pass 2 promoted the existing lethal fixture as the first suite position.
  Validation considers seeds 0–255 in order and skips deals where native
  forced pass skipping crossed the injection point. A bounded draw search on
  the first eligible deal selects one or eight proved deals. Flat MC budgets
  eight sampled decks with 32 rollouts each per decision.
- Pass 3 used the four-per-family floor instead of requiring equal family
  sizes. The suite has six blocking, seven combat math, six holding-instants,
  six lethal, four resource-timing and seven sequencing positions. Both
  rejected pass-2 fixtures remain regression cases, and harder authored
  positions now test the same skills.
- Pass 4 treats a tie for the lowest solve rate as failing the update-0
  criterion. Relative checkpoint paths are based on the cohort JSON directory.
  A measured refutation writes results and exits successfully. An incomplete
  cohort writes failure details and exits non-zero.
- The compression pass uses the retained four-worker `w160l8` update-2000
  JSON and Markdown as the byte-for-byte check on scoring.

## Replan (2026-11-30, win-or-lose direction)

- Pass 2 kept the ten category slugs. The catalog uses the original
  *Magic: The Puzzling* column in *The Duelist* #2 and Rosewater's later
  accounts. The concepts adapt mechanics to the current engine and rules.
- Launch subset target (≥40 TLA positions over ≥8 categories) and full-suite
  score budget (≤300 s) are the plan's numbers.
- Villain hand empty and uniform basic libraries are construction rules taken
  so a forced win never depends on hidden information. Reversible: chance
  nodes could be added to the proof later.
- Scoring plays against the proof's refuting villain, not the heuristic.
- `family` renames to `category`; the old calibration report stays frozen and
  the new one gets its own file.
- Docs drafted `--subset all|tla` (default `all`, with `tla` derived from TLA
  set Limited deck legality) for `score` and `calibrate`, and assumed non-TLA
  positions require ≥40 catalog cards with uniform basic-land filler. Both are
  reversible in pass 1/4.
- Pass 1 replays each authored line as native choices by either seat. The
  tested window counts hero choices along the supplied variations. The proof
  chooses continuations when villain takes a reply that has no authored
  variation. Allowed prefixes and traps end on the hero choice they test.
- The goal turn is the proof and scoring deadline. A trap refutation can be a
  deadline miss. The rewritten blocking position also proves actual game loss
  on both authored traps. Prefer immediate game losses when authoring defenses.
- Full-catalog flat Monte Carlo uses scoped Limited over the eligible engine
  pool. TLA positions use the TLA booster pool as before.
- Uniform starting libraries remove draw variance from the injected deal.
  Catalog candidates should avoid effects that introduce consequential
  randomness later, such as shuffling a nonuniform library. The proof branches
  on decisions and does not enumerate chance events. The existing native search
  witness exposes RNG changes but takes about 3 ms per boundary on the checked
  build, too costly for checking each of the 200,000 proof nodes.
- Catalog card scope uses the suite's Limited checks, including eligible Source
  Material reprints. Missing-definition priority counts every candidate that
  requires a card, with sole-dependency count as the first tiebreaker. Pass 3
  can substitute cards or reject a concept based on the proof.
- Pass 3 selected 14 additions using proofs and the solver ladder before
  opening any of the retained checkpoints for scoring. Reversal against
  Rough Rhino Cavalry covered holding up mana. Aang's Iceberg specifies a
  nonland permanent, so it cannot answer the animated Treetop Village in the
  catalog proposal. Broader Villages boards took longer to explore.
- The fight-for-mana candidate proved its win and trap, but its flat
  Monte Carlo validation was still running when the menace candidate passed.
  The launch uses the complete menace admission. The fight candidate stays
  in the catalog.
- The frozen sweep position's note calls the Inspector trigger the last
  point. It adds one damage before combat, and the Raider and Boulder
  already have six damage between them. The report keeps the frozen position
  digest used for scoring.
- The first card batch uses existing rules machinery for ten first printings.
  It was selected by candidate coverage and engine fit. Build more cards if
  the remaining category work needs them. The catalog carries the remaining
  18 dependencies and their coverage.
- Pass 5 stores the calibrated position keys in `admitted.json`. TLA Limited
  legality alone would have enlarged the calibrated roster as soon as a later
  candidate used TLA cards. The deck check still selects the flat Monte Carlo
  belief format.
- Pass 5 kept one extra blocking puzzle. The Waterbender's five toughness
  gives a survival-and-return line distinct from the split reach trade. The
  Shivan Dragon puzzle allows early Swords and shows the response to
  firebreathing. The late-response trap proves what the timing costs.
- Pass 6 used existing cards and adapted two concepts. The Soldier created by
  Cruel Administrator enters as a nonattacker, so Firebending Student supplies
  the Riot's mana instead. The Raven Eagle puzzle starts at waterbend
  payment before combat damage. Starting at priority let random solve 14 of
  32 because it could fire the Scroll early or pass repeatedly. The payment
  root tests which resources to spend and brought that result to three.

## Concept review at bcb50f598 (2026-11-30, headless)

- Took 1a, 2a, 3a, 4a. `win_by: PositiveInt` and `--subset tla` meaning are
  schema/CLI boundaries; both change before merge, so still reversible.
- The frozen calibration report gets a dated line (subset rename, index-0
  villain) rather than a rerun; rerun is a deferred experiment.

## Pass 8 (2026-11-30, headless)

- The scoring villain's "beats a passive hero" probe rolls out each villain
  reply with a hero that only attacks and passes against the native heuristic
  villain; the first reply where that hero misses `win_by` is chosen and kept
  as a plan. Simpler than recursing the probe; reversible.
- `score --solver random` uses solver seeds 0–31, the same as admission, so its
  per-position rate equals the recorded ladder.
- R3 "with a writer": no CLI writes `tla_launch`; the roster stays frozen in
  `admitted.json`. Add one only if a later roster is frozen.
- `answer_the_next_trigger` was hardened with a stunned Turtle-Duck decoy and
  a second trap instead of being replaced.

## Concept review at 71a82d726 (2026-11-30, headless)

- Took 1a, 2a, 3a. The plan-free villain changes scoring results (w160l8
  u2000 42→41) after the frozen calibration report; recorded as a dated
  line, not a rerun. The 81-position recalibration stays deferred.

## Kickoff for `playing_around` (2026-11-30, headless)

- The proof for `playing_around` is an information-set search, replacing the
  earlier "common opening prefix, then one proof per world". A probe showed
  villain can pass silently while holding It'll Quench Ya! and leave hero's
  policy input byte-identical to the blank world, so per-world proofs would
  admit wins that need knowledge of the hand.
- One villain deck holds every hand's cards; unheld alternates are parked on
  the library bottom with `scenario_clear_hand`. Assumes no position shuffles
  or digs the villain library inside its horizon (already a construction rule).
- Traps are judged per world with perfect information (wins in ≥1 world, loses
  in ≥1). New reason codes `worlds_distinguishable` (fatal) and
  `trap_never_wins` (modify) are the plan's names.
- Scoring keeps the per-world perfect-information villain; a concealing
  villain driven by the belief refutation is passed over and noted as a limit.
- TLA-only floor for the category is 6 of ≥10; the TLA positions join
  `--subset tla`, and the frozen 40-row `tla-launch` roster is not extended.
- `position_digest` omits `villain_hands` when unset so the 105 admissions and
  the `tla-launch` identity keep their bytes.

## Realign after the 65f87f9d0 concept review (2026-11-30, headless)

- Took 1a (belief-synchronized scoring with a concealing villain), 2a
  (`villain_hands` only on `playing_around`) and 3a (`first_losing_step` on
  the witness tail). 2a is a file-format boundary once positions are checked
  in; still reversible before merge.
- Pass 12 admits a second, prelude-based blocking position beside *pay for
  the counter* so the first slice exercises the turn-2 land-play and
  prelude-fork cases on a real puzzle.

## Write-docs for `playing_around` (2026-11-30, headless)

- Settled `report.md` miss reporting as a conditional fifth column (`Lost hand`)
  shown when the scored subset contains `playing_around` positions, preserving
  the four-column `report.md` bytes on `tla-launch` and other public-info-only
  subsets. Reversible in pass 12.

## Pass 12 (playing_around, headless choices)

- World fork adds the hidden hand to whatever villain holds after the prelude
  (its turn draws stay) rather than clearing the hand first; clearing would
  make villain's hand size disagree with the draws hero saw.
- The proof's hero view omits `recent_events` (they reveal whether villain
  had a priority stop); scoring partitions on the view with events, since
  the policy reads them. A checkpoint that reads the batching can therefore
  learn the hand after the tested window; admission does not rely on it.
- `DealResult.lost_hands` plus the first lost world's line replace "each
  world's outcome and action line" in results.json; docs updated.

## Pass 13 (hidden-hand catalog)

- All eight new positions use existing TLA cards. The sweeper puzzle uses
  Ruinous Waterbending on the opponent's turn, when both Islands must stay
  open for It'll Quench Ya! Pirate Peddlers keeps that position eligible for
  the retained TLA checkpoint.
- The opposite-removal test uses Heartless Act and Lightning Strike, each
  held until the hero picks a Cunning Maneuver target. A counter protects
  First-Time Flyer from the destroy mode. Sokka's toughness protects him
  from Strike. Each world has a winning target, and the shared belief loses.

## Realign after the 181e5aed3 concept review (2026-12-01, headless)

- Took 1a: score with open decklists (as the cohort trained) and derive
  hidden-hand worlds from a hidden-card count over the villain decklist,
  replacing authored `villain_hands`. Passed over 1b (authored list plus a
  coverage check) and 1c (stay closed). Irreversible once PR #672 merges:
  position file field name and the disclosure published scores used.
- Took 3a: traps and unlisted moves must lose to the belief hero who sees
  events; wins hold for the hero without events.
- Took 2a: hidden cards stay tied to `playing_around`; only the report
  column keys on hidden cards.

- Pass 14 found the retained Colab launch inherits closed disclosure at
  `82c5d1d1b7cf`. `experiments/tla_trophies_colab.py:53` calls
  `trophies.settings`, which sets `UniformDecks(decklists="closed")` in
  `experiments/tla_trophies.py:106`. Kept closed scoring and its flat MC
  baseline while proceeding with the hand representation and F2–F3.
- Derived hands start with the most plentiful residual card names, with
  ties broken by name. This preserves the blank-land reference variations
  and makes witness choice independent of JSON key order.

## Realign after the 0e2300063 concept review (2026-12-01, headless)

- Took 1a: keep closed lists and derived hands; add an admission check that
  no single unlisted format card makes a trap the better play. Passed over 1b
  (document the limit only) and 1c (open lists on hidden-hand positions).
- Took 2a: repair or replace `leave_quench_for_the_sweeper` (13 TLA cards
  favor its trap). Passed over 2b (keep, flagged).
- Took 3a: rename `villain_hand` → `villain_hidden_cards`. Irreversible once
  PR #672 merges (position file field name).

## Pass 15 implementation choices

- Used the suite's Limited legality mask for the probe. The 347-card TLA
  Limited pool includes 61 bonus-sheet cards beyond the earlier review's
  set scan. The broader catalog uses world Limited.
- Kept the sweeper position and set villain's life to two. Either surviving
  attacker can now deal lethal while tapping out still loses to the sweeper.

## Realign after the 0599f6377 concept review (2026-12-01, headless)

- Took 1a: plain `validate` always runs the format-card check on positions
  with hidden cards; `--admit` only records. Passed over 1b (skip note in the
  output; the `decision` field would still read accept) and 1c (leave).

## Compression choices (2026-12-01)

- Kept the dealt hand on each play as its world identity. The proof and scorer
  can name witnesses directly because the position generates each hand once.
- Kept the public cook diagnostic's full winning variation and the hidden-hand
  diagnostic's shared opening move when joining the two prefix traversals.
