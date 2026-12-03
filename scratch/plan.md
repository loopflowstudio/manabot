# Instant creature removal timing

Keep `native-v4`. Both hold policies lost 2.50 percentage points to the
immediate comparison arm, and both paired 95% intervals fell below zero.
The frozen rule rejected both arms.

The [report](../experiments/reports/instant_removal_timing.md) records the
comparison, limits and reproduction commands. The scoring source is
`fa10a1408`. Local receipts are in `.runs/mtg672/held-out-160/` and
`.runs/mtg672/train-4/`.

## Verification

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
4. `d2c8830a7` states the verdict after the frozen prediction, explains
   the timing limits and the dropped valuation fixes, and links the report
   from the experiment index and engine guide. Verification from
   `deb60aa2f` passed 218 Python tests in 9.049 s. A separate 0.08 s check
   verified the frozen paragraph, tables, reproduction commands, census
   counts and links.

## Review targets

Pass 4 met the concept review targets for the verdict, limits, original
valuation and report links.

## Ship review

The Task title promised a new heuristic version. The headless recommendation
is to land the report and close MTG-672. Ship review decides whether to
close it or keep it open for another arm.

- The recommended follow-up is a separate Task with a new prediction. It
  would change `priority::select` to reserve mana for held removal and
  limit the shown-blue exception to its own main phase after the land
  drop (concept review question 2).
- The two shared valuation fixes would require a version bump. The
  comparison showed no gain that warrants carrying them forward.
- Before deleting the branch after a squash merge, verify from a clean
  clone that the frozen source `fa10a1408` is fetchable through the PR head.
