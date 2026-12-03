# Instant creature removal timing

Keep `native-v4`. Both hold policies lost 2.50 percentage points to the
immediate comparison arm, and both paired 95% intervals fell below zero.
The frozen rule rejected both arms.

## Comparison

On matched TLA trophy deals, all three arms faced the same sampled
`tla_trophies_colab_500k_v2/w160l8@40902` checkpoint at update 2000 in
float32 on MLX. Each deal crossed decks and seats. The checkpoint's
sampling seed matched across arms for each leg.

- Hold casts for a declared opposing attacker or a worthy opposing
  end-step target. Immediate lethal retains its priority.
- Hold with exceptions adds active opposing attack triggers, a worthy
  target when the opponent has shown blue and has zero open mana, and
  profitable blocker removal at the start of own combat.
- The immediate arm shared the comparison's attack-trigger and blocker
  valuation changes. These changed two of 4,370 native-v4 smoke choices.

The [report](../experiments/reports/instant_removal_timing.md) records
the frozen prediction and USD 0 cap, results, timing counts, replay
examples, and selector cost. Reproduce the comparison at `fa10a1408`.
Local receipts are in `.runs/mtg672/held-out-160/` and `.runs/mtg672/train-4/`.

## Passes

1. `fa10a1408` froze the prediction after 48 replay-verified games,
   equal sampling seeds, and 15 hold-arm opponent end-step casts.
   Verification from `fd282d90a` passed 331 Rust and 255 Python tests
   in 90.849 s. The 45 directed Rust tests and public API check passed.
2. `b6ad083e7` recorded the completed held-out comparison. All 1,920
   games passed replay, checkpoint seeds matched, and the optimized
   arms met every latency budget. Verification from `0dd942648`
   passed 218 Python tests in 9.000 s.
3. Removed the timing arms, private comparison binding, arena adapter
   override, comparison command, and draft native-v5 docs. The
   retained selector and the sources it binds for `native-v4` match
   `664509d7c` byte-for-byte. The report points to the frozen scoring
   sources and the existing archive entries retain their identities.
   Verification from `25f3d6a48` passed 331 Rust and 255 Python tests
   in 37.957 s. The directed suite passed 40 Rust tests in 0.74 s and
   144 Python tests in 84.93 s. The public API check passed in 0.83 s.
   The rebuilt selector reproduced all 4,370 native-v4 choices across
   16 recorded smoke games in 5.93 s.

## Next pass (4): report limits and links

Concept review of `2ede8a308` agrees with the cleanup (`native-v4`, the
archive and every heuristic source match the base) and finds three gaps
in the record, all report or docs text. The frozen opening paragraph,
the verdict and every number stay.

## Review targets

1. `experiments/reports/instant_removal_timing.md` states the answer
   directly after the frozen paragraph: both hold arms lost 2.50 points
   and `native-v4` stays.
2. The report has a `## Limits` section reading the census: hold reserved
   no mana and ended games with 190 castable copies in hand (immediate:
   12); the shown-blue tapped-out exception in `EffectContext::window`
   (`impact.rs` at `fa10a1408`) has no step or turn condition, so hold
   with exceptions made 208 of 578 casts in its own upkeep/draw; one
   opponent checkpoint against which the heuristic wins about a third;
   instants only. It says the result rules out these two selectors, not
   held removal with mana kept up.
3. The report says the attack-trigger and blocker-relief valuation fixes
   were removed with the arms and are not on `main` (2 of 4,370 smoke
   choices changed; 216 vs 217 of 640 against the `native-v4` report,
   deals not confirmed identical).
4. `experiments/README.md` indexes the report (status, −2.50 points,
   USD 0), and `docs/engine.md` after line 668 adds one sentence linking
   it: two hold timings were compared and lost.

Review question 1 (how the Task ends): taking 1a, land the report as a
refutation of these two selectors and complete the Task. Alternative 1b
keeps the Task open for a corrected arm; passed over because a corrected
arm is new behaviour with its own prediction. Marked for `ship-review`.

## Deferred findings

- **File Task:** a hold arm that keeps mana up on its own turn, with the
  shown-blue exception limited to its own main phase after the land drop.
  Touches `priority::select`; new prediction. The census meets the
  pre-scoring follow-up condition (questions item 8). Review question 2
  recommends filing it.
- **Drop:** the two shared valuation fixes; no measured gain and they
  would need a version bump (review question 3a).
- Before deleting the branch after a squash merge, fetch `fa10a1408` once
  from a clean clone through the PR head ref so the reproduction commit
  stays reachable.
