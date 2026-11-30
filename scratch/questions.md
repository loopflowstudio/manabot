# Questions and assumptions

Assumptions taken while planning with nobody present:

- `native-v4` replaces `native-v3` outright, following the v2 → v3 precedent;
  no permanently selectable v3. Irreversible once games are recorded under
  `native-v4` / `heuristic-cpu-v4`; stored v3 records stay readable.
- `compute_class_id` becomes `heuristic-cpu-v4`, owned beside the version in
  `manabot/sim/heuristic.py`.
- A 640-game result of 50–54% is reported as parity, since sampling noise is
  about ±2%; the brief's bar is ">50%".
- If the target is missed after loss-driven tuning, the stronger heuristic
  still lands with its measured score.
- Scoring runs locally (MLX/CPU, float32), not as an Etude-launched job.
- Concept review questions taken with the recommended answers: 1a (pass 1
  builds the prompt/knowledge boundary), 2a (`experiments/native_heuristic_v4.py`),
  3a (replace outright).

Pass 1 choices:

- Set the version and compute class before scoring so local benchmark records
  bind the new rules under their own identity.
- Run the heuristic through its scalar adapter inside the vector arena. Replay
  counts apply to the retained decisions of both seats. The four-game smoke
  returned the same 1–3 score as built-in stepping and captured both seats'
  rates. Scalar versus native stepping is also covered by directed parity tests.

- Kept v3 comparison speed separate from selector timing. For the balanced
  head-to-head result, replaced all four legs of one stalled deal with the
  next training deal, and retained the counts from the original sample.

Pass 2 choices:

- Estimate mana from visible untapped sources and the pool. Reserve fixed
  colored pips before hybrid pips. Flexible sources can appear in several
  capacities, and conditional or restricted mana can differ from the estimate.
  Native offers decide whether to make a play.
- Treat conditional effects and token bodies as partial expected value. Use
  typed target predicates where the observation can evaluate them. Score the
  actual target offers once the chooser reaches that prompt.
- Across the 16 pass 1 losses, the new selector changes 169 of 1,093 retained
  priority choices on the original positions. The passes change five early
  noncreature casts to creatures and add 17 activations where pass 1 passed.
  The losses cover the first five training deals.
- The offline `puzzles` command creates a fresh selector from viewer JSON
  and separate continuation frames. That JSON omits action-space focus, and
  a fresh selector lacks the running declaration plan. Check focus-dependent
  and mid-declaration cases against live replay before using puzzle scores
  to tune those rules.

Answered:

- Mulligans are surfaced: the opening hand is `ContinuationFrame.kind == 15`
  (`managym/src/flow/opening.rs:60`), keep/mulligan as `Modal`, bottoming as
  `LookAndSelect` with empty focus.

Open:

- The probe decks had no sideboards, so `Learn` frequency is unmeasured.

Pass 3 choices

- Used the first 64 training deals for matched measurements. Kept the
  tuned rules because they fix replayed choices and had a positive paired
  point estimate. The interval still includes a small regression.
- Limited the quoted Clue and scry rates to surfaced decisions in 128
  retained games. Live replay verified the focus-dependent target sample
  and the Pass 1 Glider Kids declaration.
- Kept the checkpoint's original observation limits for phase swaps and
  reran on eight deals after the 16-deal top-down capacity error.
- Timed thread CPU separately from selector wall time on the self-play
  repeat. The wall-time maximum remains the acceptance measure.

Pass 4 choices

- Scored the first 32 held-out deals, then the full 160, without tuning on
  either result. The four-leg outcomes for the first 32 matched exactly.
- Used the same first 32 deals for v4-vs-v3 and self-play timing. All 128
  head-to-head games finished on the original deals. Timing ran before
  the 160-deal scorer and recorded cold, warm and thread CPU samples.
- Removed the temporary v3 code after scoring. This changes the source
  digest used by the arena's sampling seeds, so the report pins the
  scoring revision for exact reproduction.

Post-implementation concept review (taken as recommended)

- 1a: fix F1–F4 (classifier precedence and constants, four-state polarity,
  combat state lifetime and cap, `build_code_player` version gate) in this PR;
  re-score only if the 32-deal held-out outcomes move. Passed over 1c (land the
  exact scored revision): the payment shadowing taps the best permanent as a
  cost and the version gate is documented but missing.
- 2a: land `native-v4` at its measured 33.0% against w160l8 (82.0% vs v3), as
  the plan's fallback says. Passed over 2b, another strength pass; that is
  separate work. Irreversible once games record under `native-v4`.
- 3a: file F5 (native replay counts and a Rust timing harness) and F6 (event
  clone removal) as Tasks after landing.

Pass 5 choices

- Shared the version check between registered and built-in code players.
  Bound the continuation and effect-execution readers to the heuristic's
  source identity. The changed digest gives the checkpoint a new sampling
  stream on the same deals.
- Replayed the earlier screen's recorded commands to compare choices on
  identical positions. The prior wheel reproduced every choice from the
  recorded heuristic seat. The revised wheel changed 27 of 514 target choices
  and two of 148 Waterbend choices. All 42 resolution payments and 14
  ChooseObject choices agreed. ManaUpfront did not surface in this sample.

Concept review at df7fedee2 (taken as recommended)

- 1a: fix F1 (drop `continuation.rs`/`effect_execution.rs` from the heuristic
  source bundle; typed `ChosenObjectAction`) and F2 (per-clause target effects,
  beneficial player targets) in this PR. Passed over 1b. F1 is irreversible once
  `native-v4` games are recorded: the source bundle becomes frozen identity.
- 2a: file F3/F4 (plan's F5/F6) as Tasks after landing.

Pass 6 choices

- Treat untapping a tapped land as a 0.6-point mana benefit. Keep the
  current combat valuation for untapping creatures.
- Keep shared scoring for programs that use the same target across effects
  or declare their target list outside the effect program.

Concept review at a71a3feeb (taken as recommended)

- 1a: land MTG-529 as-is; file F5 (native replay counts and Rust timing) and
  F6 (event clone removal) as Tasks after merge. Passed over 1c (another
  strength pass): the plan's fallback lands the measured 33.9%.

Compression pass

- Preserve the scored decision rules and tie-breaking. Refactoring the native
  sources changes the arena digest and sampling seeds. The report's pinned
  revision remains the reference for the measured scores.
