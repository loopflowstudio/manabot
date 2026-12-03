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
