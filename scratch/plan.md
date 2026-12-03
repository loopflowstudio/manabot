# MTG-659 (PR 2): Offline Hand Prediction Over Public Facts vs. Own-Decision Keyframes

PR 2 of the `belief-and-search` Track 2 belief/memory plan, stacked on PR 1
(`MTG-558`, minimal viewer-safe public fact log at `50fa91531`). Standing
direction (ship review, 2026-12-02): "Let's get to the simplest, the most
minimal model and then I'll take a look."

## Outcome & Done When

One report answers the kill gate on strong `w160l8` closed self-play replays:
does what became public between my decisions help predict the opponent's
hand, and how much of the stream does it take? The history amounts nest:

`none` (current keyframe only) ⊂ `keyframes` (own decisions `O_1..O_t`) ⊂
`keyframes_plus_log` (+ public group headers, roles, passes) ⊂
`keyframes_plus_log_plus_boards` (+ commit board per group, factored `w64l2`
`ObjectEncoder`).

Each step is interesting only if the one before it moved. The first three
arms form the gate. A game-specific gain from the log would open the board
comparison. If the log ties the boards, PR 3 can drop intermediate
`PublicBoard` cuts in Rust.

**Done when:**
- The replay records, per seat, one history step per own decision: that
  decision's observation and `_public_groups(env, layout, viewer,
  since=cursor)` delta. Leak test: changing the actions after a root leaves
  its tokens byte-identical.
- One `HandHistoryPredictor` (one aggregator, one head) whose arm is a tuple
  of token sources; `none` is the same model with only the current keyframe.
  Deleting a losing source deletes one class.
- `experiments/offline_hand_belief.py` scores the gate arms on identical
  held-out `w160l8` roots: exact multiset NLL per unknown card, global, turn
  buckets and the four slices, `history_shuffled` controls, paired game
  bootstrap 95% CIs, the existing `OpponentHandPredictor` as a reference row.
- `experiments/reports/offline_hand_belief.md` opening paragraph (question,
  prediction, slice definitions, confounds, USD 10 cap) committed before the
  scored run; finalized with the `w160l8` result and the PR 3 recommendation.
- `scripts/public_api.py check` and `tests/test_package_boundaries.py` pass;
  `tests/public_api.json` unchanged.

## Acceptance Check (Demo)

```bash
uv run --no-sync python -m experiments.offline_hand_belief run \
  --policy heuristic --games 24 --held-out-games 8 --steps 40 \
  --device cpu --seed 0 --out /tmp/mtg659-smoke
```

Plays 24 + 8 closed TLA games, trains the three gate arms on identical roots,
prints the arm × (global, turn buckets, four slices) table with shuffled
controls and CIs, writes finite `scores.json`. The scored run is the same
command with `--policy w160l8` as an Etude L4 job (`--max-usd 10`; 600–1,200
train games, 128 held-out, 2,000 steps/arm). `heuristic` is the smoke path
only, not a scored table.

## Source of Truth

- Public stream: PR 1's `managym._managym._enable_public_facts` /
  `_public_groups(env, layout, viewer, since=0)`
  (`managym/src/python/observation_batch.rs:464`,
  `managym/src/agent/public_facts/groups.rs`).
- Replay walk, filter, hypothesis, target: `manabot/belief/hand_trajectories.py`
  (`HandTrajectoryRoot`, `extract_hand_trajectory`).
- Likelihood: `manabot.belief.hand_prediction` (`hand_conditions`,
  `hand_likelihood`, `physical_hand_nll`, `draw_hidden_hands`).
- Scoring: `experiments/hand_belief.py` (`score_held_out`,
  `shuffled_indices`, `score_table`, `materialized_count`, `turn_bucket`).
- Reference model: `manabot/backends/torch/hand_prediction.py`
  (`OpponentHandPredictor`, `HandHead`).
- Strong producer: `LARGE_40902.player(2000)` (`w160l8@40902` u2000), cached
  in `~/.etude/cache/` and loading via `load_checkpoint` on HEAD.

## Probe Results (kickoff, 2026-12-02)

- `w160l8` u2000 loads for inference on HEAD (`collection_overlap.py:5`'s
  failure is strict training resume only).
- MPS `live_tokens=True` raises a NestedTensor storage error (torch 2.15);
  MPS uses `bucketed_shapes=True, live_tokens=False`. Only matters for local
  smokes; the scored run is CUDA.
- 32 held-out `w160l8` games: decisions median 138 / p90 241 / max 393
  (~69 own per seat); groups median 145.5 / p90 222 / max 301; stored boards
  median 126.5; passes median 395.5. MPS 9.4 s/game, CPU 24.2 s/game, so
  journals go to L4 (<USD 2 expected).
- Every 1-based role `object` coordinate resolves through `ObservationSpans`
  to a definition with 0 misses (17/17 object roles, 1/1 player role).
- Slice coverage on 16 held-out games (3,088 roots): `open_mana_response`
  28.8%, `suspicious_combat` 6.0%, `missed_land_or_screw` 53.0% (narrowed to
  opponent turns 3–6), `explaining_away` 33.6%.
- Prior pilot observation effect was 0.0138 nats/card
  (`experiments/reports/hand_belief.md`): a null on `none` vs history is a
  live outcome.

## Design

### Replay records history steps (extend `hand_trajectories.py`)

An opt-in on `extract_hand_trajectory` enables public facts on the replay
and, at each own decision of each seat, appends
`HistoryStep(observation, delta)` where `delta =
_public_groups(env, layout, viewer, since=cursor[viewer])` and
`cursor[viewer] = delta["cursor"]`. `HandTrajectoryRoot` gains `step: int`
(index into its seat's steps). Self-play co-training leaves the option off;
saved buffers keep their shape. No end-of-game slice, no Python truncation,
no mirrored kind/role/choice IntEnums (arms embed raw integers). Capacity
overflow on a commit board skips that game's history roots and is counted
like `capacity_overflows`.

A commitment whose passes straddle a viewer decision appears as a
commitment group in one step and a pass run in the next: the view the
viewer had, and the input shape of PR 3's `Z_j = f(Z_{j-1}, O_j, Δ_j)`.

### One predictor, token sources (`manabot/backends/torch/hand_history.py`)

- `TokenSource` Protocol: a seat's steps → `[T, 64]` tokens plus each
  token's step index.
- Three sources: `KeyframeSource` (`O_j` through `ObjectEncoder(w64l2)`,
  pooled), `LogSource` (group header MLP; role tokens = definition embedding
  + role + ordinal + owner/kind embeddings + power/toughness/tapped; passes;
  its own public scalar features read by native column name), `BoardSource`
  (commit board through factored `w64l2` `ObjectEncoder` with role-tag
  scatter-add before attention, via one internal `ObjectEncoder` hook in
  `manabot/backends/torch/policy.py`, not in `__all__`).
- `HandHistoryPredictor`: sources → 2-layer causal Transformer → `K=4`
  readout queries → candidate-to-context cross-attention head, zero-init
  output so step 0 is the physical deal. Mask is `token.step <= root.step`.
  `none` = keyframe source restricted to the root's own step. One seat
  encodes once and serves all its roots.
- Loss and optimizer as `hand_prediction_fit.py` (hidden-size-weighted
  Rao-Blackwellized random-prefix CE, AdamW 1e-3/1e-4, clip 1.0), equal
  steps per arm.

### Experiment (`experiments/offline_hand_belief.py`)

Journal generation/reuse, the four slice predicates (computed here from the
stored steps, viewer-safe, definitions as probed and committed in the
report), matched-stratum `history_shuffled` (swap only the history tokens
with a different held-out game in the same `(turn, opp_lands, hidden_size)`
bucket, falling back coarser), contrasts `arm − none`, `arm − shuffled`,
each arm vs. the previous one, plus the `OpponentHandPredictor` reference
row. Scoring helpers imported from `experiments/hand_belief.py` (move them
to `manabot/belief/` if a cross-experiment import reads badly). Report
leads with one chart: nats/card by arm, overall and per slice.

## Choices taken headless (review these)

- **Per-decision delta reads (concept review Q1 → 1a).** Passed over: one
  end-of-game slice plus Python truncation (second owner of the grouping
  rule). Consequence: PR 2 measures "everything since the viewer last acted"
  as the delta; it does not measure the open-tail-group reading (open Q3 for
  PR 3).
- **Board writers (Q2 → 2a, conditional).** ⚠ Revisits the 2026-12-01
  decision that PR 2 compares the 4-query raw-object writer against factored
  `w64l2`. Plan: factored only, no pairwise `MLP([e_src, e_dst, e_dst −
  e_src])` messages, in the first scored pass; the 4-query writer is added in
  this PR only if boards beat the log (it is a latency choice, 0.83 vs 1.58
  ms, that matters only then). Pairwise messages come back if the log arm
  misses `suspicious_combat`. Ship review decides whether the writer
  comparison must run regardless.
- **`heuristic` (Q3 → 3a).** Smoke only; scored tables are `w160l8`.
- **Module name** `hand_history.py` (not `history.py`, which collides with
  `policy_history` / `ViewerHistory`).
- **One scored execution path:** Etude L4. No laptop fallback for the scored
  run.
- Kept from kickoff: shared causal Transformer aggregator (not GRU) across
  arms; pinned `LARGE_40902.player(2000)` as producer.

## Review targets

Concept review of the built branch (`b18cfd5b0`, `scratch/concept-review.html`)
found prior targets 1, 2, 4, 5 met; target 3 partly. It asks for no rerun and
changes no reported number. Pass 11 must make true:
1. **One join key (f1, headless choice 1a).** `HandTrajectoryRoot` is back to
   its `main` shape (no `viewer`, no `step`, no `-1` sentinels). `seats()`
   assigns roots to the seat whose steps contain `root.decision_index`;
   `tag_roots`, `history_prefix` and `root_ends` join on `decision_index`
   only. Passed over: 1b (`step: int | None`, always record `viewer`), which
   keeps two keys. Reverses the earlier "root carries `step`" target because
   readers ended up joining on `decision_index` once seats were merged.
2. **One instant-rich fact (f2).** A `Config` validator sets
   `instant_rich=True` when `policy == "planted"`; every reader uses that one
   field; `mana_at_pass` is computed for every root and
   `tag_roots(instant_readout=...)` is gone.
3. **Guide states the finding (f4).** `docs/belief-and-memory.md` Track 2
   item 2 says in about three sentences: on `w160l8` and `w384l8-qk` the log
   did not beat shuffled history; the planted hand-dependent control showed
   the harness recovers such a signal (−0.014 nats/card overall); PR 3 keeps
   keyframes and the board arm is deferred; link the report. Mechanism stays
   in module docstrings.
4. Leak test, smoke-sized tests for the experiment, `scripts/public_api.py
   check` and `tests/test_package_boundaries.py` pass; `tests/public_api.json`
   unchanged.

## Docs written before implementation

- `experiments/README.md` (`### Offline hand prediction over public facts`):
  prerequisites, local `heuristic` smoke command and expected output layout
  (arm × slice NLL table + per-arm paired contrast intervals), Etude L4 launch
  commands (`training_jobs()`), `--arms` subset selection, and `--journals <dir>`
  reuse for scoring Pass 3 on the same recorded games.
- `docs/belief-and-memory.md` (Track 2 item 2, `Offline hand prediction`):
  per-decision `HistoryStep(observation, delta)` capture, the four nested arms
  on `HandHistoryPredictor`, scoring slices/controls, and link to
  `experiments/README.md`.

## Passes

1. **History steps + log arms + smoke.** Built in `46125537e`, with the prediction committed in `b43c32eb1` and all 122 held-out smoke roots scored exactly across the three gate arms.
2. **Gate run.** Vast run `offline_hand_belief/offline_hand_belief@0` scored
   at `f1a3023a3`. The report gives the result and the journals are delivered.
3. **Diagnostics harness.** Built in `18f94451e` and the journal staging
   corrected in `e85eee26a`. Both paired heuristic controls passed the CPU smoke.
4. **w160l8 diagnostics.** Reported in `b18b19469` from the verified
   `w160l8-journal-diagnostics@0` artifact. Readouts over the current frame
   and the low hand sensitivity of tactical choices leave the board gate closed.
5. **QK deck-evidence fix and retry.** `f4a7ba28f` fixes seed 54 and adds the regression; the QK-only resume at `5eb0df23e` extracted 9,436 train and 2,011 held-out roots with zero overflows.
6. **QK hand-redraw diagnostics.** `e9c21b9e9` compares logged pass rates and
   choice changes on admitted redraws, with QK less sensitive on open-mana passes.
7. **QK scores and recommendation.** `d9ec4b348` records the verified result. Keep keyframes as the PR 3 baseline pending a game-specific public-log gain.
8. **Instant timing.** `b6ba1a241` verified all four frozen timing samples. None of the 927 casts occurred at end step.
9. **Expanded planted control and direct readout.** `b35016956` scored the paired smoke on identical deals. `860c9ba6a` fixed casts from opposing exile.
10. **Scored control and recommendation.** `136548f85` reports the verified full run, instant probabilities and cast timing. PR 3 keeps keyframes and defers testing commit boards.
11. **Concept-review cleanup (next).** f1 join by `decision_index` only, f2
    one instant-rich field, f4 guide states the finding. No rerun; frozen
    runs reproduce from their commits.

## Deferred findings

- **f3: `LogSource` hard-codes native enum sizes** (`nn.Embedding(7/8/7/4)`,
  `manabot/backends/torch/hand_history.py:107`). Owner is PR 1's
  `_public_groups` layout exporting cardinalities. File against PR 3's first
  fact-log change (export sizes, or drop the log source with the log).
  Review recommends keeping `LogSource`/`ChosenActionSource` in `manabot/`
  for PR 3 to retry (choice 2a over moving them into the experiment).
- Review notes, no change asked: `none` keeps a `current_only` path (n1);
  "teacher" names the journal producer and `teacher.safetensors` is a recorded
  Etude input (n2); `play_journals` and `sensitivity_policy` build the
  producer differently, so unify before measuring planted hand sensitivity
  (n3); keep `reuse_vast_journals` unless journals become atomic (n4).

- Three slices cover 29–53% of roots: broad subsets, not rare decisive
  moments. Keeping the probed definitions; narrowing them is a later
  analysis choice once the gate reads.
- Native export of group kind/role/choice names: only if a second reader
  needs names (concept review n1).
- MLX parity, `SlotGRU`, `VectorEnv` batching, search roots (PR 3);
  `ActorCritic` integration (PR 4).
- From PR 1 QA: engine gives priority in declare-blockers/damage with no
  attackers (CR 508.8), reproduced at `08818c023`; file as a bug Task.
  Lands played in v11 policy input: file a Task (PR 1 review f2).
