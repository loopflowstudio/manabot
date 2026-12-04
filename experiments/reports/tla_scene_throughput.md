# Scene L4 throughput and equal-time comparison on TLA

Can strictly behavior-preserving systems and kernel optimizations bring the
`w64l2` BF16 Scene policy to within 1.15× of v11's warm median active time per
retained row on the same NVIDIA L4 host on the 16-stream TLA frontier workload,
and how does optimized Scene compare with v11 in playing strength at equal
active training time and equal updates on held-out TLA deals? I predict
optimized Scene will reach a same-host warm median active time per retained row
of at most 1.15× v11 (targeting ≤ 4.5 ms/row at 16 streams) while preserving
numerical parity (≤ 1e-6 CPU float32, ≤ 2e-3 CUDA BF16 collection-vs-learner
before and after one fused Adam step) and existing Scene checkpoint
compatibility. A same-host warm median ratio above 1.15× after the planned
optimization passes, a parity failure, or an incomplete run refutes the
throughput prediction. Because no representation, weight, or learning-rule
changes are made, the equal-time and equal-update playing-strength comparison
is an exploratory measurement of Scene against v11 once training time is
matched. Whole-update active seconds include trajectory-length differences from
each family's self-play games (so throughput is judged per retained row while
strength pairing uses cumulative `Counts.training_seconds`), equal-time pairing
uses a one-sided 5% window, and whole-deal 95% bootstrap intervals are
conditional on the two trained seed pairs. The paid cost cap is USD 18 across
all passes: up to USD 1.50 for baseline L4 re-timing and CUDA profiling, up to
USD 3.50 for optimization and compile/probe benches, up to USD 10.00 for the
smoke and four L4 training runs, and local CPU float32 evaluation (or up to
USD 2.00 on `cpu32` if local wall time exceeds about an hour).

## Timing

[The experiment](../tla_scene_throughput.py) separates three quantities with
distinct denominators: same-host warm median milliseconds per retained row
(16 streams) for the ≤ 1.15× target, cumulative `Counts.training_seconds` at
each raw checkpoint for equal-time strength pairing, and launcher spend
recorded once against the USD 18 cap.

The timing job runs the pinned pre-R14 Scene scorer, the current Scene scorer,
and v11 serially on one L4. It reverses their order for the second block. Each
arm runs five updates per block and contributes updates 2–5 to the warm
median. `timing.json` keeps every update, the GPU UUID, host hardware, settings,
completed game counts and row counts. Active time is the sum of the top-level
collection and learning timers. The denominator is `rows`, the collected
learning batch size before advantage filtering.

A separate diagnostic run traces up to 16 admitted learner rows from update 2
for each family. Both Scene scorers use the same decisions and weights.
`profiles/` holds compressed Chrome traces and `sdpa_receipt.json` files
with the exact head widths, attention operators, transfer bytes and copies,
and operator times. Earlier rental figures from
[the parity study](tla_scene_parity.md) (`7.835–7.971 ms/row` Scene vs
`3.664–4.261 ms/row` v11 across separate hosts) are retained only as historical
context; the old scorer is re-timed on the same L4 alongside post-R14 Scene,
optimized Scene, and v11.

Wider execution-chunk probes (64, 128 and 256 rows) hold the logical minibatch
at 256 and keep 16 collection streams. The five-update `w160l8` Scene probe
uses a 64-row execution limit. The warm summaries show actual learner rows per
forward and optimizer step counts. These baseline arms run eagerly.

On December 3, the two-stream CPU smoke completed two games and collected
374 rows in each timing arm. Both Scene scorers agreed to `1e-6` on legal
log-probabilities and values for the same two rows and weights. All three
traces and SDPA receipts were readable. Warm L4 timing and CUDA dispatch
are pending placement. Spend was USD 0.

## Training

Strength runs use the unchanged 16-stream `tla_frontier.train_input_comparison`
recipe for both families on the 134 TLA trophy decks (`tla_frontier.corpus()`):
`w64l2`, BF16 CUDA, live-token v11, current-self play, both seats, complete
games, open decklists, four native workers, 16-row execution chunks,
`learning.minibatch_rows=None`, first-64 action overflow, and Scene's 1%
unreadable-game allowance. Two fresh matched seed pairs (`60903` and `60904`)
train on the same commit and L4 class, preceded by a 10-update L4 smoke
(`60901`) that verifies train-mode collection-vs-learner CUDA BF16 parity
(`atol=2e-3`) before and after one fused Adam step.

Both families export raw checkpoints densely (starting every 5 updates, sized
from the smoke). v11 trains through update 400; Scene trains through update 400
and any additional updates needed within the per-run cap to cover v11's
update-400 active seconds if Scene runs faster. Set `--scene-updates` when
launching the strength arms based on the measured training pace.

## Scoring

Every strength panel uses one frozen list of 64 deck-disjoint held-out TLA
deals from `experiments/data/mtg409/pools-v2/corpus.json` (SHA-256
`fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`, staged with
the evaluation job via `corpus_input()`): `held_out_deal(i)` for `i` in
`0..73` excluding `{5, 6, 8, 15, 26, 27, 30, 35, 38, 49}` (128 distinct main
decks with zero exact main-deck overlap against the training roster). Deals are
played with closed decklists and crossed over both decks and both seats (256
games per matchup), pinned to Torch CPU float32 for every arm so v11 is not
routed to a different backend, and verified with Command replay.

Three panels are scored per seed pair:

1. **Equal-time head-to-head** anchored on v11 `u200` and `u400` cumulative
   `Counts.training_seconds`. The Scene partner is the latest raw checkpoint
   satisfying `0.95 × budget ≤ partner seconds ≤ budget`; an unreached partner
   is reported missing, with no weight interpolation or score-based selection.
   An active Scene run must reach the anchor's time before its partner is seated.
2. **Equal-update head-to-head** comparing Scene `u400` against v11 `u400`.
3. **`native-v4` progress curves** at `u100`, `u200`, `u300`, `u400`, and the
   admitted equal-time partners, using seed-specific seatings on the same 64
   deals.

Each matchup reports attempted, valid, replayed, cutoff, and unreadable counts,
raw checkpoint SHA-256 digests, and whole-deal 95% bootstrap intervals
resampling the 64 deals per seed pair (both seeds shown separately).

## Running

Validate the experiment declaration and deck-disjoint schedule offline before
launching rentals, then render the report from Etude's job store:

```sh
uv run etude check experiments/tla_scene_throughput.py
uv run etude check experiments/tla_scene_throughput.py --stage timing
uv run etude launch experiments/tla_scene_throughput.py --rent bench-rp-l4 --source r2://manabot/jobs --quote --stage timing
uv run etude report experiments/tla_scene_throughput.py --source r2://manabot/jobs
```

`etude check` validates the training declarations and shows their cost ceilings.
The focused `tests/eval/test_tla_scene_throughput.py` checks the staged corpus,
deck disjointness, and the equal-time seating rule. Once runs and evaluations
complete, `etude report` draws the scores and training metrics. The L4 timings,
kernel/SDPA receipts, and launcher spend are recorded here alongside the results.

For a local wiring check, run a fresh two-stream CPU update per timing arm
and write the retained-minibatch traces.

```sh
ETUDE_HOME="$(mktemp -d)" uv run etude train experiments/tla_scene_timing.py --config '{"device":"cpu"}'
```
