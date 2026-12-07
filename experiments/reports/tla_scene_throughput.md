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

## Results

On the original matched L4 run, eager post-R14 w64l2 Scene took 3.202 ms
per collected row against eager v11's 3.824 ms, a ratio of 0.837×. The
later preparation trial applied numeric readings once per live node kind
across each execution chunk. Collection preparation fell 23–27% across
six workloads. Active time fell in both block orders in five workloads
and was inconclusive at w160l8 with 64 execution rows.

Scene scored 55.5%, 52.0%, and 51.6% at the three admitted equal-time
anchors. Two of the three deal-bootstrap intervals included 50%. The
fourth anchor lacked a Scene checkpoint inside the time window, and one
of the two equal-update results had an incomplete deal.

The original w64l2 L4 parity gate and checkpoint round-trip passed.
Later eager CUDA BF16 probes exceeded the critic value tolerance.
MTG-744 tracks the open w160l8 on-policy critic parity work.

## Timing

The timing job runs the pinned pre-R14 Scene scorer, the current Scene scorer,
and v11 serially on one L4. It reverses their order for the second block. Each
arm runs five updates per block and contributes updates 2–5 to the warm
median. `timing.json` keeps every update, the GPU UUID, host hardware, settings,
completed game counts and row counts. Active time is the sum of the top-level
collection and learning timers. The denominator is `rows`, the collected
learning batch size before advantage filtering. [Experiment declaration](../tla_scene_throughput.py)

December 4, 2026 timing worker update. Each arm, including v11, enters an
explicit eager forward scope in its child process. New `timing.json` entries
record `execution_mode: "eager"`. The frozen comparison used eager forwards
and predates the Inductor default for v11 CUDA training. The reported ratio
compares the two eager implementations.

The current timing job traces the first learner execution chunk from a separate
diagnostic update for each family. Both Scene scorers use the same decisions
and weights. The historical traces below probed up to 16 rows from the
admission prefix, which can span several original minibatch windows.
`profiles/` holds compressed Chrome traces and `sdpa_receipt.json` files
with attention operators, transfer bytes and copies, and operator times. New
receipts record `learned_head_dim` and `sdpa_head_dim`. The latter is the
actual Q/K/V input width observed in the diagnostic warmup. The old scorer
runs on the current engine alongside post-R14 Scene and v11.

Earlier rentals measured `7.835–7.971 ms/row` for Scene and
`3.664–4.261 ms/row` for v11 across separate hosts. Those readings provide
historical context. [Parity study](tla_scene_parity.md)

Wider execution-chunk probes (64, 128 and 256 rows) hold the logical minibatch
at 256 and keep 16 collection streams. The five-update `w160l8` Scene probe
uses a 64-row execution limit. The warm summaries show actual learner rows per
forward and optimizer step counts. These baseline arms run eagerly.

On December 3, the two-stream CPU smoke completed two games and collected
374 rows in each timing arm. Both Scene scorers agreed to `1e-6` on legal
log-probabilities and values for the same two rows and weights. All three
traces and SDPA receipts were readable. On December 4 UTC, the updated CPU
receipts recorded 16 learned features and 24 SDPA features per head for
both Scene scorers, and 16 learned and 16 SDPA features for v11.

### Same-host L4 results

On December 4 UTC, `tla_scene_throughput/timing@60901` completed all
13 timing readings at `01c7b73f35e3` on one RunPod L4 with an AMD EPYC 9254
and 5.1 effective vCPUs, Torch 2.15.0 and CUDA 13.2. Etude reported
approximately USD 0.20 in launcher spend. The worker delivered every output
and RunPod confirmed deletion of the dedicated rental.

Each arm contributed eight warm updates and 128 complete games to the
matched comparison. Timings are warm medians in milliseconds per collected row.
The phase medians are measured independently. Learner forward includes host
preparation and transfer.

| Scorer | Collected rows | Active | Collection prep | Collection inference and selection | Learner forward and loss | Learner backward and clipping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-R14 Scene | 29,417 | 4.431 | 0.502 | 1.450 | 1.049 | 1.034 |
| Post-R14 Scene | 28,520 | 3.202 | 0.389 | 0.767 | 0.878 | 0.871 |
| v11 | 28,406 | 3.824 | 0.194 | 1.164 | 0.975 | 1.037 |

Eager post-R14 Scene used **0.837×** v11's active time per collected row,
clearing both the ≤ 1.15× ratio and ≤ 4.5 ms/row targets. The ratios were
0.809× in the first block and 0.860× in the reversed block. Post-R14 Scene
used 28% less active time per row than the pinned pre-R14 scorer, with the
largest timed reduction in collection inference and action selection. Peak
CUDA allocation was 0.089 GiB for matched Scene and 0.360 GiB for v11.
On December 4 UTC, the measured eager scorer met the frozen throughput
prediction, so the planned scorer changes were retired.

| Probe | Execution row limit | Learner rows per forward | Adam steps over four warm updates | Active ms/row |
| --- | ---: | ---: | ---: | ---: |
| Scene w64l2 | 64 | 62.2 | 15 | 1.729 |
| Scene w64l2 | 128 | 122.2 | 15 | 1.721 |
| Scene w64l2 | 256 | 228.1 | 15 | 1.748 |
| v11 w64l2 | 64 | 62.1 | 16 | 1.922 |
| v11 w64l2 | 128 | 124.2 | 16 | 1.760 |
| v11 w64l2 | 256 | 240.7 | 16 | 1.932 |
| Scene w160l8 | 64 | 61.6 | 16 | 3.750 |

The w160l8 probe peaked at 0.741 GiB. The wider probes also change the
logical optimizer minibatch, so their gain over the matched recipe measures
the combined change. The 128-row probe was fastest for both families among
the three tested execution limits.

The w64l2 L4 BF16 train-mode collection and learner test passed before and
after fused Adam. The maximum legal log-probability error was `1.98e-5`
and the maximum value error was `0.001953125`. Across warm timing updates,
the largest selected behavior log-ratio error was `4.91e-4` with zero
nonfinite steps. The two Scene learner traces also passed the `2e-3`
comparison on the same 16 retained rows and weights
(`f593bbd1eb4160af3fd11d62d6e97fcfb4b06c9e7ac00353856a828bb824b995`).
All three w64l2 traces learned 16-wide heads and recorded two flash-attention
forwards and two backwards. Scene's `multiplicity_keys` pads its SDPA inputs,
so its traces dispatched 24-wide Q/K/V from 16 learned features; v11's SDPA
input was 16 wide. The width-20 probe (also 24-wide at SDPA) was timed and has
no dispatch trace.

Host preparation is the first remaining optimization candidate. It cost
0.389 ms/row in collection and 0.381 ms/row of CPU time in the learner
admission-prefix probe. The v11 admission-prefix probe measured 0.163 ms/row
for preparation. Scene already transferred 306,728 bytes in three copies.
Chunked GRU is the next candidate for wider batches. Two cuDNN recurrent
backward operators accounted for 1.295 ms of exclusive device time across the
traced 16 rows, while the 19 indexed updates accounted for 0.218 ms. Collection
printing-cache savings and the net effect of compilation remain unmeasured.

The Etude run retains `out/timing.json` (SHA-256
`b1634484b034f5f1133bc1ac9a085a0511d7083188ec6aedece0a4edbcc30e64`)
and all three `out/profiles/*/sdpa_receipt.json` and `learner.json.gz` pairs.
All seven output digests matched the delivered `out.json` manifest.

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

Both families export raw checkpoints every five updates. v11 trains through
u400. Scene trains through u500, and u400 remains the equal-update comparison
for both families.

On December 4 UTC, the Scene smoke on `08a6afaba524` completed ten updates and
logged 230.96 active seconds across 35,112 learner transitions. Its raw u10
checkpoint was 2,008,440 bytes with SHA-256
`03705e132cd26d0c322f7758725697e4a72f6a74da511283889e871936e46ce4`.
The setup's CUDA BF16 parity tests passed. The maximum legal log-probability
error was `2.03e-5` and the maximum value error was `0.001953125`.
The raw checkpoint reopened on Torch CPU float32 and passed all four Command
replays of held-out deal 0 against `native-v4`. Etude confirmed delivery, RunPod
confirmed deletion of the dedicated rental, and the launcher estimated
USD 0.07 in smoke spend.

The smoke averaged 22.40 active seconds per update from u5 to u10. On the
earlier matched L4, warm updates averaged 13.51 seconds for v11 and 11.63
for Scene. Applying that pace ratio to the new smoke projects a v11 u400
budget of about 10,410 active seconds, near Scene u465. Scene u500 leaves
35 additional updates on the five-update grid. At the smoke pace, u500 takes
about 3.11 active hours and leaves about eight minutes in its 3.25-hour job
window. Both families get the same window. RunPod quoted USD 0.69 per hour.
At the USD 0.70 hourly rental ceiling, a full window with 15 minutes of
startup fits its USD 2.45 per-run cap. The four windows reserve up to
USD 9.80 after the completed smoke. The Etude limit covers USD 10.00 of
training plus USD 0.20 from timing. The actual active clocks govern pairing.

All four strength runs completed on December 4 UTC at `25f1c26f513f`. Etude
delivered all 360 positive raw milestones. Each final checkpoint matched its
recorded digest and byte count, and RunPod confirmed deletion of the four
dedicated rentals. After training, Etude estimated cumulative launcher spend
of USD 2.36, including timing and the smoke.

| Run | Final raw checkpoint | Active seconds | Learner transitions | Raw SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `scene@60903` | u500 | 4,102.43 | 1,296,233 | `4493bd592d9f58ba7d1bff3785103402493903033078ad8f4c37fb8aabe36b21` |
| `scene@60904` | u500 | 4,692.12 | 1,295,095 | `1d02babb89b0b1ede8c3d3ed6f7adbea3432f83f832e8005185172f8da129a9c` |
| `v11@60903` | u400 | 4,387.57 | 1,104,687 | `1075de83d16c38a851947cef700c302fc311fbe0817f302c3347c7a6a094f12a` |
| `v11@60904` | u400 | 4,555.33 | 1,120,892 | `2aa13d8208f6860d413afce0ffb8184aba1d6c89530aebf2cd31809bc072129a` |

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
raw checkpoint SHA-256 digests and active clocks, and whole-deal 95% bootstrap
intervals resampling the 64 deals per seed pair. The admission table keeps
every v11 anchor, including its active clock, Scene's last active clock, and
the reason for any missing partner. When two comparison points name the same
checkpoint pair, Etude plays each deal once.

### Equal-time admission

Three of four anchors have Scene partners. Seed 60903's Scene run reached
93.5% of its v11 u400 budget at u500, below the 95% admission floor.

| Seed | v11 anchor | v11 raw checkpoint | Scene raw checkpoint | Last Scene clock | Admission |
| --- | --- | --- | --- | ---: | --- |
| 60903 | u200 | u200 at 2,201.68 s, `46adc2707747692f573456c91f8887cc9ba18d06bb7316b6191790b4b2f74a8f` | u250 at 2,188.08 s, `0800ea28fef53dcc6e1b6789f4ecd3b4df3a9977204ae0441eb187aaf81684bd` | 4,102.43 s | Admitted |
| 60903 | u400 | u400 at 4,387.57 s, `1075de83d16c38a851947cef700c302fc311fbe0817f302c3347c7a6a094f12a` | Missing | 4,102.43 s | No Scene raw milestone in the 5% window |
| 60904 | u200 | u200 at 2,486.64 s, `9b64522bbfabaf2e60acfdc478b06e21aa3029fc260e7711136056e6b900a890` | u235 at 2,444.76 s, `573c76d680eb22a763399f49d076f1c637487438180b07d15c86872fde1947d8` | 4,692.12 s | Admitted |
| 60904 | u400 | u400 at 4,555.33 s, `2aa13d8208f6860d413afce0ffb8184aba1d6c89530aebf2cd31809bc072129a` | u480 at 4,541.93 s, `3bdaf55fe944cb5fdb495d8e08f9b89758cc927b8c6929b20f8464cd8e1e4690` | 4,692.12 s | Admitted |

### Playing strength

At the u200 time anchor, Scene scored 55.5% on seed 60903 and 52.0% on
seed 60904. Scene scored 51.6% on seed 60904 at the u400 time anchor.
The interval cleared 50% for seed 60903 at u200 and included 50% at the
other two admitted anchors. At equal updates, Scene scored 49.2% on seed
60904. Seed 60903's equal-update score is incomplete because one leg
timed out in the sealed run. A later diagnostic retry hit v11's observation
capacity. Against `native-v4` at u400, both families scored between 15.6% and
16.4% across the two seeds.

Each score counts a win as one point and a draw as half a point. The
95% intervals use 2,000 bootstrap resamples of 64 whole four-leg deals
with seed 6510. They describe variation across deals for each fixed seed
pair. A point needs four valid legs with Command replay evidence for each
of its 64 deals. W/D/L counts wins, draws, and losses from the named
policy's side.
The Games column gives attempted, valid, and Command-replayed legs in the
supplying deals. Cutoffs count games with dropped policy offers, with the
number of dropped offers in parentheses. Unreadable counts Scene read
failures in the supplying deals.

#### Scene vs v11

| Seed | Comparison | Scene | v11 | Scene score (95% interval) | W/D/L | Games | Cutoffs (offers) | Unreadable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60903 | Equal time | u250 | u200 | 55.5% (50.4%–60.2%) | 142/0/114 | 256/256/256 | 0 (0) | 0 |
| 60903 | Equal time | Missing | u400 | — | — | 0/0/0 | — | — |
| 60903 | Equal updates | u400 | u400 | Incomplete (63/64 deals) | 117/0/138 | 256/255/256 | 0 (0) | 0 |
| 60904 | Equal time | u235 | u200 | 52.0% (46.5%–57.4%) | 133/0/123 | 256/256/256 | 0 (0) | 0 |
| 60904 | Equal time | u480 | u400 | 51.6% (46.5%–56.2%) | 132/0/124 | 256/256/256 | 0 (0) | 0 |
| 60904 | Equal updates | u400 | u400 | 49.2% (44.9%–53.1%) | 126/0/130 | 256/256/256 | 0 (0) | 0 |

#### Progress against `native-v4`

| Seed | Raw policy | Scene partner of | Score (95% interval) | W/D/L | Games | Cutoffs (offers) | Unreadable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60903 | scene u100 | — | 9.0% (5.5%–12.5%) | 23/0/233 | 256/256/256 | 0 (0) | 0 |
| 60903 | scene u200 | — | 13.3% (9.4%–17.6%) | 34/0/222 | 256/256/256 | 0 (0) | 0 |
| 60903 | scene u250 | v11 u200 | 14.8% (10.5%–19.5%) | 38/0/218 | 256/256/256 | 0 (0) | 0 |
| 60903 | scene u300 | — | 14.5% (10.2%–18.8%) | 37/0/219 | 256/256/256 | 0 (0) | 0 |
| 60903 | scene u400 | — | 16.0% (12.1%–20.3%) | 41/0/215 | 256/256/256 | 0 (0) | 0 |
| 60903 | v11 u100 | — | 9.0% (5.9%–12.5%) | 23/0/233 | 256/256/256 | 0 (0) | 0 |
| 60903 | v11 u200 | — | 14.1% (10.1%–18.4%) | 36/0/220 | 256/256/256 | 0 (0) | 0 |
| 60903 | v11 u300 | — | 17.6% (13.7%–21.9%) | 45/0/211 | 256/256/256 | 0 (0) | 0 |
| 60903 | v11 u400 | — | 16.4% (12.1%–21.1%) | 42/0/214 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u100 | — | 5.5% (3.1%–8.2%) | 14/0/242 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u200 | — | 11.7% (8.2%–15.2%) | 30/0/226 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u235 | v11 u200 | 16.0% (12.1%–20.3%) | 41/0/215 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u300 | — | 15.2% (10.9%–19.9%) | 39/0/217 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u400 | — | 15.6% (11.3%–20.3%) | 40/0/216 | 256/256/256 | 0 (0) | 0 |
| 60904 | scene u480 | v11 u400 | 16.8% (12.5%–21.5%) | 43/0/213 | 256/256/256 | 0 (0) | 0 |
| 60904 | v11 u100 | — | 9.4% (5.9%–13.3%) | 24/0/232 | 256/256/256 | 0 (0) | 0 |
| 60904 | v11 u200 | — | 14.1% (10.2%–17.6%) | 36/0/220 | 256/256/256 | 0 (0) | 0 |
| 60904 | v11 u300 | — | 15.6% (11.3%–20.3%) | 40/0/216 | 256/256/256 | 0 (0) | 0 |
| 60904 | v11 u400 | — | 15.6% (11.7%–19.5%) | 40/0/216 | 256/256/256 | 0 (0) | 0 |

#### Scored checkpoints

| Seed | Raw policy | Active seconds | Raw SHA-256 |
| --- | --- | ---: | --- |
| 60903 | scene u100 | 885.21 | `e1e8ab27831219437e4ac31f270ebf0cd73e8504338b68e1730066ad9f9f1fb2` |
| 60903 | scene u200 | 1,776.39 | `123bac792bcfc522a9647b903b3e1d61cd9807a2240922f7d77726883ece990f` |
| 60903 | scene u250 | 2,188.08 | `0800ea28fef53dcc6e1b6789f4ecd3b4df3a9977204ae0441eb187aaf81684bd` |
| 60903 | scene u300 | 2,624.67 | `abeee12f6206d5b63b4bf1f36450230ec75f6e209ac432745de6eb08cfbddd8d` |
| 60903 | scene u400 | 3,373.14 | `a4e1a55b351db4556837b273286b5b0d79a9bc39ffb1d0d5618cd19664c49e9b` |
| 60903 | v11 u100 | 1,167.40 | `c1ec8190fb3967319168d32e41b7a171c5dc7fbeebe39e1df5477023913cd2a2` |
| 60903 | v11 u200 | 2,201.68 | `46adc2707747692f573456c91f8887cc9ba18d06bb7316b6191790b4b2f74a8f` |
| 60903 | v11 u300 | 3,246.87 | `666a73b3733ff29b76a4cfc7a80ac81e3e8ae2588297d03ea8c5d8655b25ab22` |
| 60903 | v11 u400 | 4,387.57 | `1075de83d16c38a851947cef700c302fc311fbe0817f302c3347c7a6a094f12a` |
| 60904 | scene u100 | 992.50 | `fd1211cc77efc45d17f9d3b8f631cd1807a9fc598265fd1dace07d16ffbec6da` |
| 60904 | scene u200 | 2,024.45 | `9b0bf709dd4c1155bb017527922db1ebff82e65416c89a202115feb3ccb99099` |
| 60904 | scene u235 | 2,444.76 | `573c76d680eb22a763399f49d076f1c637487438180b07d15c86872fde1947d8` |
| 60904 | scene u300 | 3,074.22 | `7bbe13c01d7f917bd253ca9455def41968f53609ebc0a9cbcf1e7d7036b5f90c` |
| 60904 | scene u400 | 3,921.24 | `a1f214790cdd86397488b1e1fd543f71c6d4c2410b8b919821d9f77f3eff7b03` |
| 60904 | scene u480 | 4,541.93 | `3bdaf55fe944cb5fdb495d8e08f9b89758cc927b8c6929b20f8464cd8e1e4690` |
| 60904 | v11 u100 | 1,335.08 | `c67a5c6031b8085d1c3b8d7510f3eb56c1a28197d43f4eafd29b69c4e6f28bcc` |
| 60904 | v11 u200 | 2,486.64 | `9b64522bbfabaf2e60acfdc478b06e21aa3029fc260e7711136056e6b900a890` |
| 60904 | v11 u300 | 3,487.57 | `8fad34043297566481b612934588d6e68ec1b2e1a736069edf34d69079c4ad67` |
| 60904 | v11 u400 | 4,555.33 | `2aa13d8208f6860d413afce0ffb8184aba1d6c89530aebf2cd31809bc072129a` |

#### Evaluation receipts

On December 4 UTC, the local Apple M4 Max scored the four L4 runs on Torch
2.15.0 CPU float32 with Etude SDK 0.5.3. The scorer, engine, and inputs were
identical to `25f1c26f513f`. The scoring checkout `fa89a7ee3911` added only
report and scratch notes relative to that revision. Each seated checkpoint
matched its frozen digest and named `25f1c26f513f` as its writer.

Etude sealed 1,536 standing deals and their replay evidence in
`r2://manabot/jobs/tla_scene_throughput`, under run
`tla-scene-throughput-agents-v1-72817fda9529`. The renderer uses that run's
recorded seatings, checkpoints, outcomes and replay receipts. Those deals contain
6,144 attempted legs, 6,143 valid outcomes, and 6,144 successful Command
replays, including the interrupted leg. Scoring used local compute.

On December 4 UTC, leg 2 of seed 60903's equal-update deal 39 (deal seed
40939) reached the 120-second gameplay limit in the main pass and in the
isolated full-deal retry `tla-scene-throughput-recovery-01`. All four legs
of both attempts replayed. A second retry,
`tla-scene-throughput-recovery-02`, built the same engine source with
release optimization and reached `ObservationCapacity` at
`opponent_permanents 113 > 96`. The deal kept its original match key
`5beec510ab648d427f3cb42c7a6ab082b0f6c772dea3e913d4803be1f6f660bd`,
checkpoints, seeds, and time limit in both retries. The arena retains both
recovery runs as diagnostics. In the sealed scoring run, seed 60903 has
63 complete equal-update deals and three valid legs of deal 39. This limits
the frozen study to one complete equal-update seed pair.

## Running

Validate the experiment declaration and deck-disjoint schedule offline before
launching rentals.

```sh
uv run etude check experiments/tla_scene_throughput.py
uv run etude check experiments/tla_scene_throughput.py --stage timing
uv run etude launch experiments/tla_scene_throughput.py --rent bench-rp-l4 --source r2://manabot/jobs --quote --stage timing --job timing
```

`etude check` validates the training declarations and shows their cost ceilings.
The focused `tests/eval/test_tla_scene_throughput.py` checks the staged corpus,
deck disjointness, the equal-time seating rule, and complete-deal rendering.
Render the admission and strength tables and checkpoint ledger above from the
sealed Etude records with this read-only command. `etude report` draws the
training metrics.

```sh
doppler run -p manabot -c prd -- \
  uv run --no-sync --with 'etude-sdk[s3,eval]==0.5.3' python -m experiments.tla_scene_throughput \
  --source r2://manabot/jobs/tla_scene_throughput
```

For a local wiring check, run a fresh two-stream CPU update per timing arm
and write first-chunk learner traces.

```sh
ETUDE_HOME="$(mktemp -d)" uv run etude train experiments/tla_scene_timing.py --config '{"device":"cpu"}'
```

## December 4 L4 optimization

The preparation trial compares chunk-wide numeric readings with the eager
Scene preparer on one L4. Each arm plays complete TLA games with 16 streams.
The two model sizes each use execution limits of 16, 64 and 128 rows. The
16-row arms keep the original optimizer windows. The 64- and 128-row arms
use logical minibatches of 256. Compare the implementations within each
workload. The job alternates the order within pairs, then reverses the full
sequence. Update 1 warms each process and updates 2–5 supply the medians.

The `timing.json` receipt records actual rows, optimizer exposures and steps,
learner forwards, peak CUDA allocation, GPU UUID, and the active-time ratio
for each paired block. Collection and learner preparation use the same
collected-row denominator. Learner preparation and transfer are part of
the forward phase. A separate w160l8 admission-prefix probe captures the SDPA
width and attention dispatch outside the timed blocks. The job ceiling is USD 1.50
within the existing study budget. [Experiment metrics](../../docs/experiment-metrics.md#costs)

Etude admitted `tla_scene_throughput/timing-preparation@60905` on
December 4 UTC from `7b3d7c03928f`. The setup passed w64l2 train-mode
parity on CPU float32 and L4 BF16 before and after a fused Adam step. On the
L4, the largest legal log-probability error was `3.07e-5` and the largest
value error was `0.001953125`, both within `2e-3`. The CPU maxima were zero
and `2.38e-7`. The frozen `scene@60904` raw u500 checkpoint reopened with
chunk-wide preparation on CPU. The eager reader reopened the candidate's
resave with identical logits, values, parameter keys, and architecture metadata.

All 24 readings completed on the same NVIDIA L4 with an AMD EPYC 7542,
13.6 effective vCPUs, Torch 2.15.0 and CUDA 13.2. The eight warm updates
per arm contributed 329,012 collected rows across 1,544 complete games.
Warm self-play row counts differed even between repetitions of the same
implementation in four workloads. The two wider w64l2 workloads collected
identical counts in every paired update. Timings below are medians in
milliseconds per collected row. Each pair gives eager followed by chunk-wide
preparation, and the two ratios compare candidate to eager within each block.

| Model | Execution rows | Active ms/row | Block ratios | Collection prep ms/row | Learner prep and transfer ms/row |
| --- | ---: | ---: | ---: | ---: | ---: |
| w64l2 | 16 | 6.501 → 6.323 | 0.967 / 0.952 | 0.699 → 0.540 | 0.501 → 0.472 |
| w64l2 | 64 | 3.127 → 2.729 | 0.804 / 0.890 | 0.715 → 0.523 | 0.170 → 0.121 |
| w64l2 | 128 | 2.894 → 2.650 | 0.898 / 0.950 | 0.709 → 0.543 | 0.157 → 0.110 |
| w160l8 | 16 | 11.756 → 11.405 | 0.971 / 0.955 | 0.697 → 0.520 | 0.445 → 0.411 |
| w160l8 | 64 | 5.607 → 5.442 | 0.934 / 1.006 | 0.706 → 0.527 | 0.166 → 0.114 |
| w160l8 | 128 | 5.154 → 5.121 | 0.968 / 0.980 | 0.681 → 0.516 | 0.150 → 0.102 |

Collection preparation fell 23–27% in all six workloads. Active time fell
in both blocks in five workloads, with the largest gain at w64l2 and 64
rows. The w160l8 64-row comparison reversed with block order, so its
end-to-end result is inconclusive. The warm updates recorded zero nonfinite
values and a maximum selected behavior log-ratio error of `1.35e-3`.

The w160l8 admission-prefix probe used 64 retained rows. The model learned
20-wide heads and dispatched 24-wide inputs, with eight flash attention forwards
and eight backwards. Two cuDNN recurrent backward calls used 3.045 ms of
exclusive device time. The trace recorded 971,438 observation bytes
transferred in three copies.

Etude estimated USD 0.55 in launcher spend and RunPod confirmed deletion of
the dedicated rental. Etude verified the three delivered files against its
manifest. The GPU UUID was `d20638f0-59a6-b84b-d14c-0b5e6e56ee04`.

| Output | SHA-256 |
| --- | --- |
| `timing.json` | `871280469f16913ef72ec81ebc02f57cf8ca3a17dc04c132438d16e2c3e27cab` |
| `profiles/scene/sdpa_receipt.json` | `eab9089c1d5808a76f788df24c3a2ac48d6c571454da2b94820e6c4cc20ac8f5` |
| `profiles/scene/learner.json.gz` | `88b8b1edbdbf5388da58df7e6173ed57e20c3005866500ee9601915edf9e7a9d` |

Chunk-wide numeric readings now serve collection, learning and checkpoint
evaluation. The w160l8 64-row workload uses the same path because collection
preparation and learner preparation and transfer both improved. Its
end-to-end active-time effect remains uncertain. The original w64l2 RunPod L4
parity gate passed. The later eager probes show that CUDA BF16 on-policy
critic parity is still open at w160l8. MTG-744 (`bb3617`) owns that follow-up.
This study ends with the measured preparation change and the sealed
equal-time comparison.

December 4, 2026 follow-up. The fixed-row eager gate in
`tla_scene_throughput/bf16-parity@60909` uses a single L4 slot to check both
widths with chunk-wide numeric readings. It checks every legal
log-probability and value at `2e-3` BF16 tolerance before and after one
fused Adam step. The probe declaration is frozen at `53ea816a820c`.
RunPod had no L4 capacity and Colab declined a new assignment. Etude
admitted the probe on an existing shared Colab L4 under the USD 1.50
job cap (launch `15b8f4af10cc`, attempt `63dc965d90b9`).

Both widths failed the value tolerance before Adam, with eight of 16 rows
exceeding the bound at each width. The gate stopped before the first
optimizer step at either width.

| Model | Max legal log-probability error before Adam | Max value error before Adam | After Adam |
| --- | ---: | ---: | --- |
| w64l2 | 0.000019073486 | 0.0078125 | n/a |
| w160l8 | 0.000010251999 | 0.0048828125 | n/a |

The follow-up compared collection and learning on the promoted path. The
earlier w64l2 RunPod pass compared those paths at its own source revision
and on another L4. The follow-up did not isolate the cause of the discrepancy.
The numerical acceptance criterion for promotion is open.

The shared L4's GPU UUID was `7f451a4d-bda5-0e25-3687-4e749395456f`.
Etude estimated USD 0.00742 for the failed attempt and released its slot
on `colab-l4-4x-s3-09a2e876db02`. The probe used the existing rental.
Etude verified `bf16-parity.txt` against its recorded SHA-256
`1c973087f8fad5e710d1249cd8d6b843fcbaa21f4f294d415726c4bd4eef71eb`.

Defer a Rust packing trial. After adoption, the two measured preparation
phases total about 8–25% of active time across the grid. Those phases also
include vocabulary and program binding, numeric readings, and learner transfer.
A packing-specific profile would need to show how much of that time a native
path could save. The original paired job and per-row control live at the
recorded source revision `7b3d7c03928f`.

December 4, 2026 attribution probe. Use the same alternating post-cast and
opening priority rows and seed-609 weights to compare warmed collection, collection
given the learner's detached printing vectors, and learning with and
without gradients. If cached printing vectors account for the observed
gap, supplying joint vectors should bring every value within 0.002 of
the learner at both widths. A larger difference with fixed vectors
refutes that prediction. The job is capped at USD 1.50 on one L4 slot
and produces no throughput estimate.

On Colab L4 at `54409a2f9cdb`, the cached Island printing differed from
joint encoding by 1.30e-5 at w64l2 and 1.32e-5 at w160l8. Supplying
joint vectors removed the score differences. The first block's BF16 QKV
projection amplified the printing difference to 0.0078125 at each width.
Running the learner without gradients also produced the same scores. The
values below are before Adam. Each row represents eight identical fixture
positions, with the same legal action errors at every listed index.

| Model | Position indices (zero-based) | Learner value | Warmed collection value | Absolute error | Max legal log-probability error |
| --- | --- | ---: | ---: | ---: | ---: |
| w64l2 | 0, 2, 4, 6, 8, 10, 12, 14 | -0.1455078125 | -0.1494140625 | 0.00390625 | 3.8743e-6 |
| w64l2 | 1, 3, 5, 7, 9, 11, 13, 15 | -0.0206298828125 | -0.0218505859375 | 0.001220703125 | 4.1366e-5 |
| w160l8 | 0, 2, 4, 6, 8, 10, 12, 14 | 0.6875 | 0.6875 | 0 | 3.0696e-5 |
| w160l8 | 1, 3, 5, 7, 9, 11, 13, 15 | 0.7421875 | 0.73828125 | 0.00390625 | 0 |

Etude verified the full per-position and activation receipt
`bf16-parity.txt` for `tla_scene_throughput/bf16-attribution@60909`
(launch `409ba0abf907`, attempt `72605e5ed3dd`), SHA-256
`d22b24d315b27867b36b8d889bbe00f88a3a5ec1c79f2b22af132a3627d42c33`.
It ran Torch 2.15.0+cu132 on L4 UUID `7f451a4d-bda5-0e25-3687-4e749395456f`.
The prepared-row digest was
`2dc98a1c68a8cbebc138d8ad22c904ed1d2933c8db97c9e81488a0ca483d7ac7`.
The weight digests were
`666b12d7c85c7467a55cd22373ea4295bf1a1369150b082dc86f7a323b635268`
and `f6b739ca7765501f4f1a77fb2fc77f163b0991de92fd7b258cb4ba1a77d16aa7`,
respectively. Etude estimated USD 0.006 and released the occupied slot.

The repair probe at `4c2a1c1f5162` used the same rows and initial weights
on the same L4. The singleton and joint encodings received identical input
tokens for Island. The first observed difference was in the cuDNN packed
GRU. Disabling TF32 cut the state error from 9.75e-5 to 1.79e-7 at w64l2
and from 6.71e-5 to 1.49e-7 at w160l8.

| Model | Max legal log-probability error before Adam | Max value error before Adam | Max legal log-probability error after Adam | Max value error after Adam |
| --- | ---: | ---: | ---: | ---: |
| w64l2 | 1.9073e-6 | 0.0009765625 | 0 | 0 |
| w160l8 | 4.0770e-5 | 0.00390625 | n/a | n/a |

The w64l2 gate completed one fused Adam step with finite gradients and
parameters. The w160l8 gate stopped before Adam. Its separate diagnostic
still found a 0.00390625 value error in every odd-indexed row when
collection used the learner's detached printing vectors (learner
0.74609375, collection 0.7421875) and when the learner ran without
gradients (0.75). The even rows agreed at 0.6875. In the fixed-vector
control the first block's QKV and attention output projections agreed.
Its MLP differed by 0.00390625, and the first attention norm differed
by less than 5e-7. FP32 reductions on the path into the MLP are the next
operations to isolate. The remaining value difference with fixed printings
rules out a printing-only repair. The IEEE printing candidate was retired
and no throughput cells were rerun.

Etude verified `bf16-parity.txt` for
`tla_scene_throughput/bf16-ieee-printings@60909` (launch
`bfd0a483f9ae`, attempt `62ab3b83ee8c`), SHA-256
`4d1a204f6f8ba1f79658b427ee8c7170eec19ff74c9bf1fb56975323eb3b4ff0`.
Etude estimated USD 0.00528 and released the occupied slot. Both probes
reused an existing Colab rental. Their declarations remain at their source
revisions.

December 4, 2026 block attribution probe. With the same 16 prepared rows,
seed-609 w160l8 weights and one detached IEEE printing encoding, predict
that repeated eager forwards disagree within one grad mode and that
deterministic CUDA accumulation keeps every value within 0.002. A larger
value error under the deterministic control or repeatable outputs that
only differ across grad modes refute that attribution. Record inputs and
outputs around the first differing sublayer and replay its projection
with identical inputs. The one-slot L4 job is capped at USD 1.50 and
records the ordinary fused-Adam gate separately under its usual precision.

On the same Colab L4, the first repeated-forward difference was the
`index_add` in `ScenePolicy.pool_programs`. Its input states were identical.
The pooled output differed by up to `1.1920929e-7` within and across grad
modes. The block-0 MLP input differed by up to `4.7683716e-7` after
normalization. Both BF16 projections returned identical outputs on
replayed inputs. Deterministic CUDA removed every captured activation
difference. All four forwards under each setting produced identical
legal log-probabilities and values. The even rows read `0.6875` and the
odd rows `0.7421875` in both settings.

The fixed-printing rerun located a source of internal drift. Its eager
repeats did not reproduce Pass 10's value gap, so this run cannot establish
that changing program pooling alone repairs collection. With the usual
printing cache and precision, the ordinary gate stopped before Adam at
both widths.

| Model | Max legal log-probability error before Adam | Max value error before Adam | After Adam |
| --- | ---: | ---: | --- |
| w64l2 | 4.1365623e-5 | 0.00390625 | n/a |
| w160l8 | 3.0696392e-5 | 0.00390625 | n/a |

Etude verified the complete activation and per-position receipt
`bf16-parity.txt` for `tla_scene_throughput/bf16-block-attribution@60909`
at `0c3031952aed` (launch `705ee21327e5`, attempt `58062a628c21`),
SHA-256 `a2a4f8fec3469f263b2a52f28366468457e7a6a2ea6d2dd5ee4ff2c2fa01f473`.
The row and w160l8 weight digests matched Pass 10. Etude estimated
USD 0.00773 and released the shared L4 slot. The run produced no
throughput readings.

### Scene block compilation

Exploratory. Can Torch Inductor cut warm active milliseconds per collected
row by 10% on at least one of the six Scene workloads on an L4? The trial
compares message passing and the MLP compiled as one region against
eager execution, with the same chunk-wide preparation
in both arms. Jagged attention keeps its existing dispatch. The job repeats
the preparation trial's order and workload grid, starts with empty compiler
caches in each process, and bills the compile work against a USD 2.00 cap.
The receipt records compiler seconds and graph counts by update, plus the
estimated updates needed to recover the compile cost from warm savings.
Recompiles during updates 2–5 are visible in the same receipt as the warm
rates. A steady-state break-even estimate needs at least one update without
compilation and positive savings against the paired eager run.

The CPU smoke on `a8b03c564` collected 374 rows in two games per arm with
81 fused Adam steps and zero nonfinite values per arm. The compiled arm
recorded two graphs and zero graph breaks. A separate recorded CPU smoke
reopened the raw u1 checkpoint and replayed both complete games.

RunPod reported no capacity on the two study L4 templates. Colab returned
an L4 quote, then Etude's SSH endpoint timed out before launch admission.
On December 4 UTC, an isolated launcher reached Colab. Both assignment
requests for the frozen run returned HTTP 503, including the retry after
the account's active assignments fell to zero. RunPod, Vast and Lium
had no matching offers. Lambda did not list an L4. Etude acquired no machine
and committed USD 0.00 across these attempts.

December 4, 2026 placement update. Pass 7a and later throughput trials will
use RunPod RTX PRO 6000 Blackwell (`bench-rp-pro6000`), with RunPod L40S
(`bench-rp-l40s`) as fallback. The short compile probe uses a solo slot to
run paired eager and candidate arms on the same GPU in both orders after
CUDA BF16 parity passes. Etude quoted USD 6.0525 on `bench-rp-pro6000` at
USD 2.69/hour for the two-hour run limit plus a 15-minute startup allowance.
The single-attempt job cap is USD 6.06 within the USD 18 study cap.

The Blackwell trial stopped in its setup gate. Etude admitted
`tla_scene_throughput/timing-compile@60906` from `24c2f7f4e281` on December 4
UTC (launch `8e0499729dab`, attempt `ef1825e87c83`). Both CPU float32 cases
passed with zero log-probability and value error before and after fused Adam.
On the RTX PRO 6000 Blackwell Server Edition, both BF16 cases passed the
initial log-probability and value comparisons, then failed the gradient
comparison before the first optimizer step.

| Model | Largest absolute gradient error | Elements outside tolerance in the failing tensor | Absolute tolerance |
| --- | ---: | ---: | ---: |
| w64l2 | 0.00390625 | 2 of 576 | 0.002 |
| w160l8 | 0.00390625 | 3 of 160 | 0.002 |

Keep the Scene block eager. The gate stopped all six workloads before
self-play, leaving warm rates, recompiles and break-even unmeasured. Etude
estimated USD 0.10 in spend and confirmed deletion of rental
`bench-rp-pro6000-92e781a8d049` at 16:55:25 UTC.

Run these commands from a checkout at `24c2f7f4e281` to reproduce the
retired compile trial.

```sh
uv run etude check experiments/tla_scene_throughput.py --stage timing-compile
ETUDE_HOME="$(mktemp -d)" uv run etude train experiments/tla_scene_timing.py \
  --config '{"device":"cpu","compare_compile":true}'
```

December 4, 2026 follow-up. The rerun keeps the six paired workloads,
seed 60906, and two block orders. The new Etude address is
`tla_scene_throughput/timing-compile-bf16@60906`. Use `rtol=0.02` and
`atol=0.01` for compiled-versus-eager CUDA BF16 gradients to allow the
observed one-ULP rounding difference. CPU float32 still uses `1e-6`.
The CUDA BF16 forward and independent on-policy gates keep the `0.002`
absolute bound before and after fused Adam. The USD 6.06 single-attempt cap
covers the two-hour maximum plus startup within the USD 18 study cap.

The recorded two-stream CPU smoke on `f21f9290c84e` collected 283 rows,
ran 59 Adam steps with zero nonfinite values, and recorded two graphs, one
guard miss and zero graph breaks. Raw u1 reopened at SHA-256
`fbdb778aa3754a240db73f673780c02d849d4cbc7c64cab1153c38ee6a1f03c4`.
Both games replayed all 283 Commands.

Etude ran `f21f9290c84e` on RTX PRO 6000 Blackwell Server Edition
(launch `441a8ac9bf61`, attempt `b2f7fbd8ef44`). The independent eager
CUDA BF16 gate passed at both widths before and after fused Adam. Its
largest legal log-probability error was `8.1539154e-5` and its largest
value error was `0.00024414062`. The two CPU compiled cases also passed.
Both CUDA compiled cases hit Dynamo's eight-graph limit before reaching
the gradient comparison. Pytest reused one code-object cache across CPU
and CUDA and both widths. The last reported guards were an edge count
changing from 1 to 48 at w64l2 and a gradient-mode change on the first
w160l8 forward. The gate produced zero timing cells. Etude estimated
USD 0.10 and confirmed deletion of `bench-rp-pro6000-ce93f4e4b088` at
19:15:24 UTC.

The next setup resets Dynamo before each compiled parity case, matching
the separate worker processes that run the timing arms. It retains the
eight-graph limit and the same seed under
`tla_scene_throughput/timing-compile-isolated@60906`.

The isolated retry ran `0c1dc182dfb8` on RTX PRO 6000 Blackwell Server
Edition with Torch 2.15.0+cu132 (launch `ce00134d1824`, attempt
`0ed699c98f74`). Both CPU float32 compiled cases passed. With isolated
caches, both CUDA cases reached the gradient comparison. At w64l2, both
CUDA BF16 cases passed before and after fused Adam, including checkpoint
reopening. At w160l8, the compiled forward checks passed before Adam.
Eight of 204,800 gradient entries for `blocks.6.mlp.0.weight` exceeded the
combined `rtol=0.02`, `atol=0.01` bound before Adam. The largest absolute
difference was `0.01580810546875`. The independent eager case passed
before Adam and exceeded the forward value bound in eight of 16 rows after
Adam. The post-Adam value error matches the direct-packing trial below.

| Model | Eager collection-to-learner value error, before / after Adam | Compiled versus eager gradient error, before / after Adam |
| --- | ---: | ---: |
| w64l2 | 0.00024414062 / 0 | 0.00048828125 / 0.001953125 |
| w160l8 | 0 / 0.015625 | 0.01580810546875 / n/a |

The setup gates stopped all six workloads. Warm rates, timing-arm
recompiles and break-even remain unmeasured. Scene stays eager and the
compile trial is retired from the active declaration. Etude estimated
USD 0.23 for the isolated retry and confirmed deletion of
`bench-rp-pro6000-07112115d597` at 19:30:38 UTC. To reproduce the isolated
trial, run `uv run etude check experiments/tla_scene_throughput.py --stage timing-compile`
from `0c1dc182dfb8`.

### Chunked Scene GRU backward

Exploratory. Can 64-step packed GRU chunks reduce warm active milliseconds
per collected row by at least 5% in both block orders for at least one of
the six Scene workloads on RTX PRO 6000 Blackwell? The candidate carries
the live hidden state and its gradients between chunks and returns every
step for Scene's span pooling. Collection uses the same unchunked GRU in
both arms. Both arms use eager Scene blocks and chunk-wide preparation.
The GPU setup checks CUDA BF16 scores, gradients and checkpoint reopening
before timing. A parity miss or the absence of a repeatable 5% reduction
refutes the prediction. The one-hour run has a USD 3.37 launcher cap,
including startup, within the USD 18 study limit. RunPod L40S is the fallback.

On the M4 Max, CPU float32 legal log-probabilities and values agreed exactly
at both sizes before and after fused Adam. Every packed output, sorted final
state and gradient passed the direct recurrence comparison. The two-stream
CPU timing smoke completed 374 rows and 81 optimizer steps per arm. A
separate recorded candidate update at seed 60907 reopened raw u1
(`b9eef3f9c16cf92a324de7a33694c700e78c21adb4c5ea907e4fb27107a99f43`)
and verified both completed games across 523 recorded decisions. All smoke
updates had zero nonfinite values.

December 4, 2026. The setup gate stopped
`tla_scene_throughput/timing-recurrence@60907` before timing on RTX PRO 6000
Blackwell Server Edition. Etude ran commit `d60ee4099f3f` (launch
`b5b198e7cd88`, attempt `605ed2b096d9`). Its quote was USD 3.3625 for the
one-hour run plus 15 minutes of startup allowance. The direct CUDA packed
recurrence differed by `2.57909e-4` on step outputs at the `1e-6` tolerance,
with and without an initial state. The CUDA BF16 policy comparisons also
failed their own gates.

| Policy case | First failing comparison | Largest absolute error | Tolerance |
| --- | --- | ---: | ---: |
| w64l2, CUDA BF16 | Candidate vs eager gradient | 0.00400308 | 0.002 |
| w160l8, CUDA BF16 | Collection vs candidate learner value | 0.00292969 | 0.002 |
| w160l8, Linux CPU float32 | Candidate vs eager gradient after fused Adam | 0.000001073 | 0.000001 |

Keep eager recurrence for Scene. The six workloads produced no warm rates or
profiler traces. Etude estimated USD 0.06 in spend and confirmed deletion of
`bench-rp-pro6000-e49be2178876` at 17:09:24 UTC. The retired timing stage and
its exact gate remain at `d60ee4099f3f`, recorded by Etude under the run above.

### Scene attention multiplicity

Exploratory. Can a cheaper log-multiplicity bias reduce warm active
milliseconds per collected row by at least 5% in both block orders for
one of the six Scene workloads on RTX PRO 6000 Blackwell? Both arms use
chunk-wide preparation and eager recurrence. The unchanged control encodes
log-counts in extra FlashAttention key coordinates. Test a broadcast
additive bias, then cheaper assembly of the original coordinates if the
additive path fails parity. The refuting results are a parity miss or no
repeatable 5% reduction. A single one-hour run has a USD 3.37 cap including
startup, within the USD 18 study limit. RunPod L40S is the fallback.

The broadcast additive candidate (`40ac8dbaa`) passed the fractional-count and
native stacked-to-expanded score and gradient checks on CPU. It missed the
`1e-6` float32 policy gradient limit on the 16-row train-mode fixture.
The largest absolute gradient differences were `1.1920929e-6` at w64l2
before Adam and `5.7220459e-6` at w160l8 after one fused Adam step. Legal
log-probabilities agreed exactly. The largest value difference was
`4.7683716e-7`. This stopped the additive-mask candidate before GPU launch.
The trial spent USD 0.00 and produced no warm timings or traces.

The follow-up keeps the control's FlashAttention inputs and assembles each
padded query and key with a single concatenation. This removes the separate
full-width padding copy for each tensor. The test still measures 24-wide
FlashAttention at both model sizes. It isolates projection assembly from
attention kernel performance.

On the M4 Max, the direct-packing candidate agreed exactly with eager on
legal log-probabilities, values, and gradients at both policy widths before
and after fused Adam. The two-stream smoke processed 309 collected rows and
66 optimizer steps per arm with zero nonfinite values. The recorded arm
reopened raw u1
(`a297d6977f7e52132dbd711f29c1f9abe7ddf8666aafb1ef8339c08da25aa1ea`)
and replayed two complete games over 309 recorded decisions.

December 4, 2026. Etude ran `tla_scene_throughput/timing-attention@60908`
from `78f3c3cdcc75` on RTX PRO 6000 Blackwell Server Edition. Launch
`086ae02dcaab` quoted USD 3.3625 for the one-hour run and 15 minutes of
startup allowance. The setup gate on attempt `f6854ea2eeb2` passed nine
checks, including the w64l2 CUDA BF16 case before and after fused Adam.
The largest w64l2 gradient error was `5.7518482e-6`.

Before Adam, w160l8 CUDA BF16 candidate-to-eager errors peaked at
`1.0251999e-5` for legal log-probabilities, `0.00024414062` for values,
and `0.001953125` for gradients. After Adam, candidate-to-eager
scores passed, but collection-to-learner values differed by up to
`0.015625`, with eight of 16 rows outside the `0.002` limit. The cause
of that mismatch remains unmeasured.

Retain eager FlashAttention packing. The setup gate stopped all six
workloads before timing, leaving warm rates and profiler traces
unmeasured. Etude estimated USD 0.07 in spend and recorded deletion of
`bench-rp-pro6000-155051a8072d` at 17:29:07 UTC. The trial and its gate
are available at `78f3c3cdcc75`.

### Inductor on the prepared Scene board scorer

Exploratory. On seven concurrent jobs sharing one Blackwell (`06493130e705`,
commit `692e7b645c4b`, single writer per job, zero eval share, exact
`active_s == collection + learning`), the warm wall-clock overlap window
(`2026-12-06T23:27:19Z`–`23:53:16Z`) gives:

- `v11-w384l8-control` (u4–58, 55 updates): **0.618 ms/decision** ratio of
  sums (median 0.567, range 0.505–1.689; collection 0.333, `collect/model`
  0.070, `collect/prep` 0.058, learning 0.285). Updates u4 (36.3 s learn),
  u9 (83.2 s learn), and u10 (37.2 s collect) still include late Inductor
  recompilation spikes (`shared_effects.py` hit `recompile_limit=8` at
  `23:26:48Z`). Post-u10 (`u11–58`, 48 updates), settled v11 runs at
  **0.575 ms/decision** (median 0.563; collection 0.327, `collect/model`
  0.070, `collect/prep` 0.057, learning 0.248).
- `scene-w384l8-p2-m4` (u14–48, 35 updates): **0.930 ms/decision** (median
  0.916, range 0.811–1.084; 1.50× vs v11 u4–58, 1.62× vs settled v11 u11–58).
  Collection 0.745 (`collect/model` 0.337, `collect/prep` 0.198, encoding
  0.065, stepping 0.086); learning 0.185 (`learn/prep_and_transfer` 0.065).
- `scene-w384l8-p6-m4` (u12–46, 35 updates): **1.143 ms/decision** (median
  1.129, range 0.961–1.481; 1.85× vs v11 u4–58, 1.99× vs settled v11 u11–58).
  Collection 0.902 (`collect/model` 0.469, `collect/prep` 0.200, encoding
  0.064, stepping 0.103); learning 0.242 (`learn/prep_and_transfer` 0.066).

Models, execution row limits (`v11` 512 / unsplit collection vs Scene 256),
and self-play trajectories differ, and the packed host has no solo control,
so this gap does not estimate a compile speedup. It does show two dominant
unoptimized Scene costs totaling 64% of active time: `collect/model` (36–41%,
4.8×–6.7× v11) and preparation (`collect/prep` + `learn/prep_and_transfer`,
23–28%, 3.4× v11).

The trial at `719fbe6ae6` compiled only the prepared board scorer during CUDA
collection (`MANABOT_TORCH_COMPILE=1`). Printing encodes, learner execution,
and default Scene execution stayed eager. The one-attempt probe had a USD 3
cap including setup. Its pre-timing gate compared compiled and eager BF16
scores on identical prepared inputs, applying the `0.002` absolute critic
bound on the cold 16-row batch (and `1e-2` on regrouped and warm checks).

On December 7 UTC, Etude ran `scene_collection_probe/matched@40902` from
source snapshot `a2467b216780` on RTX PRO 6000 Blackwell Server Edition
(`114c5730b39b`, `GPU-ecdb0cf0-00d7-cb3a-3bc9-1f8bbce329e2`, AMD EPYC 9555,
`cpu.max=2720000 100000`, Torch `2.15.0+cu132`, Etude `0.5.1`; launch
`dbb5c8c486cc`, attempt `42ad43d39d66`). The p2 fixture passed before and
after one fused Adam step, including checkpoint reopen (`sha256`
`4aecb9d8...`): same-input critic error was `0.00192294` (Adam=0) and
`0.00196362` (Adam=1) on the full 16-row batch, `0.00236326` (Adam=0) and
`0.00088978` (Adam=1) regrouped, legal log-probability error stayed `0`–`9.07e-5`,
and Dynamo captured two unique graphs (separating the single-row attention
branch) with zero graph breaks. The p6 cold full batch stopped before Adam
and before calling `report_critic_roundoff`: all 16 tiled rows (8 copies of
2 observations) exceeded `0.002` with maximum critic difference `0.00235331`,
while legal log-probability error was `0.00002289` and Dynamo captured one
compiled graph with zero graph breaks (`fxgraph_cache_hit=1`,
`autograd_cache_hit=1`, `fail_on_recompile_limit_hit=True`).

Receipt audit classifies this probe as **inconclusive** rather than a
verified rejection of compilation. In the Blackwell allocation attempt logs
at `692e7b645c4b`, eager p6 BF16 already differs from float32 by
`0.00215654` (Adam=0) and `0.00235367` (Adam=1) and eager regrouped p6
differs by `0.00340764`; production Inductor-compiled `v11` differs from
eager BF16 on critic outputs by `0.00391` (`tla_compile.md`) and from
float32 by `0.00446`. The `0.002` cold-full critic limit was written for
identical eager kernels (`value error = 0`), whereas `assert_grouping_parity`
already uses `1e-2` when BF16 kernels or batch shapes differ. Because the
gate aborted before measuring compiled-vs-float32 roundoff, before any of
the ten matched timing cells, and before the preparation profile, warm
compile speedup, learning-trajectory digests, and preparation hotspots all
remain unmeasured. Scene remains eager on `main` until the follow-up pass
verifies compiled-vs-float32 critic roundoff alongside eager-vs-float32
(under the `1e-2` BF16 kernel-difference critic bound and `2e-3` log-prob
bound), runs the matched interleaved Blackwell timing cells, and profiles
and trims `CollectionScope._prepare` (`prepare_rows`, `prepare_nodes`,
`ProgramRanges`, packing, transfer).

Both gate logs and host details are in the run's `receipts.tar.gz`
(SHA-256 `c253bc1e9fc291d269df43449630de7f23afa76fe5ba50444b44b9adcd116b20`).
Etude reported about USD 0.15 for the rental and confirmed deletion of
`bench-rp-pro6000-5ea7fbdb6d14` at 00:31 UTC.

#### Follow-up on Blackwell

The follow-up keeps the `0.002` legal log-probability bound and uses the
existing `0.01` BF16 critic tolerance when eager and compiled kernels differ.
The eager same-kernel check is unchanged. It logs each scorer against the same
float32 reference and compares compiled collection to the eager learner before
and after fused Adam. Checkpoints still reopen with the eager model.

The first follow-up (`aa43142d45a6`, launch `bfd5fcb8f649`, attempt
`ab1fe7ff212e`) stopped before profiling or parity. The pinned Etude 0.5.1
worker rejected `etude train --source`. The receipt SHA-256 is
`6c5d9b8857f66a8687b600d163a257cfa2b471e4002af9320fe2f4d8c8fdb205`.
Etude estimated USD 0.19 for the machine and confirmed deletion. The corrected
launch uses `ETUDE_TRACK_DIR`. A two-stream CPU smoke on the same TLA corpus
wrote a preparation profile, the timed row, the per-tensor hashes, and the
completed-game ledger before renting again.

The corrected `scene_collection_probe_cells/matched@40902` ran snapshot
`9b68ecdcd97a` on one RTX PRO 6000 Blackwell (`21cbb40a6a91`,
`GPU-7dfe769e-24ab-5ad2-dc14-14e4d4f3eb5a`, AMD EPYC 9554 with
`cpu.max=2720000 100000` and `memory.max=188 GB`, driver `595.112.07`, CUDA
`13.2`, Torch `2.15.0+cu132`, Etude `0.5.1`, engine SHA-256 `33debdd8...`,
lock SHA-256 `a973f2c4...`, launch `d5b9467429db`, attempt `3129beb3073d`).
It kept the frozen TLA corpus (`fcf307a5...`) and 256 streams with zero eval
share and exact `coordinates/training_seconds == sum(collection + learning)` in
every cell. Nine three-update cells sealed timing and terminal digests. The
37.5-minute harness timeout interrupted the tenth cell, the second v11
control, before it sealed. The first v11 control hit `recompile_limit=8` during
u3 learning (`lrn` jumped 13.45 → 31.39 s). Use its two post-u1 readings as a
short observed range, not a settled baseline. Physical-host `host_load_1m`
ranged 6.8–97.6 across cells (peaking in cells 3, 6, 8, and 9), though CPU
phases varied by ≤6% and p2 block ratios were nearly identical (`0.809×` and
`0.813×`). The full receipt SHA-256 is
`000520e58ba4275ab4bbc5d3efde8cae263724e8d18d2a755341e5744539eb9e`.

Both Scene widths passed before and after fused Adam and reopened their
checkpoints. In the fixed-input comparison the maximum legal log-probability
error was `0.00008142` for p2 and `0.00006115` for p6. Maximum critic error
was `0.002363` and `0.002353`, respectively. Against the real eager learner,
compiled collection differed by at most `0.001964` on the p2 critic and
`0.002353` on p6. The original p6 cutoff missed ordinary kernel roundoff.
On that same cold input, the p6 critic was **closer** to float32 when
compiled (`0.001021` vs eager `0.002156`). Across all fixture cache and
regrouping cases, the compiled critic's maximum float32 distance was
`0.002348` for p2 and `0.002300` for p6. Each full-workload compiled Scene cell
captured six graphs with no graph breaks or recompile-limit hits; all five
recompiles occurred in u1 (zero in u2–u3). However, those six graphs come from
a `2 × 3` Cartesian product (`node_offsets.shape[0] == 2` × Dynamo 0/1/2+
specialization on `scene.node_values[2].size()[0]`), consuming 6 of 8 default
`recompile_limit` slots across four node-kind value tensors, and
`SceneInference.score_board` persists MegaCache after only the first graph.

Rates below are ratios of sums over updates 2–3 in each sealed process, in
milliseconds per environment decision (with collection model also reported in
milliseconds per vector step / inference call, since idle-tail length shifts
decisions per step). The timed cells used the original host preparer. Update 1
is excluded to show the post-warmup rate, not to assert steady state. Both
Scene timings have two interleaved processes per mode (four post-u1 updates).

| Scorer | Decisions/step | Active ms/dec (block spread) | Collection | Step / encode | Collection model (ms/step) | Collection prep | Learning (prep & transfer) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v11 w384l8 compiled (one cell) | 98.0 | 0.746 (0.600–0.897) | 0.359 | 0.090 / 0.030 | 0.156 (15.32) | 0.047 | 0.387 (0.015) |
| Scene w384l8 p2 eager | 96.1 | 0.797 (0.816 / 0.777) | 0.634 | 0.085 / 0.061 | 0.272 (26.15) | 0.180 | 0.163 (0.058) |
| Scene w384l8 p2 compiled | 99.5 | **0.646** (0.660 / 0.632) | 0.476 | 0.084 / 0.061 | 0.097 (9.64) | 0.182 | 0.170 (0.067) |
| Scene w384l8 p6 eager | 59.8 | 1.195 (1.148 / 1.243) | 0.979 | 0.096 / 0.069 | 0.570 (34.06) | 0.194 | 0.215 (0.066) |
| Scene w384l8 p6 compiled | 95.1 | **0.814** (0.790 / 0.841) | 0.589 | 0.092 / 0.066 | 0.204 (19.43) | 0.190 | 0.226 (0.075) |

Receipt audit separates real board-scorer speedups from trajectory-tail noise
at p6:

- **p2 (matched rows/call: 96.1 vs 99.5 decisions/step).** Board compilation
  cut collection model time by **63.1% per call** (`26.15 → 9.64 ms/step`,
  2.71×; 64.4% per decision) and active time by **19.0%** (`0.797 → 0.646
  ms/decision`, block ratios `0.809×` and `0.813×`, per-update spread eager
  `0.768–0.824` vs compiled `0.627–0.697`).
- **p6 (unmatched rows/call: eager 59.8 vs compiled 95.1 decisions/step).**
  Both eager p6 cells drew long tail games in u3 (967 and 1,199 steps; 78.0%
  and 83.7% idle slots vs compiled's 467–608 steps and 56.9–67.7% idle). The
  real per-call collection model reduction is **43.0%** (`34.06 → 19.43
  ms/step`, 1.75×; B1 `36.36 → 19.03`, B2 `32.19 → 19.87`), not 64%. At
  compiled p6's 95.1 decisions/step, eager's 34.06 ms/step projects to 0.358
  ms/decision for model (saving ~0.154 ms/decision), or **~16% active-time
  reduction** (`~0.97 → 0.814 ms/decision`), not 32%.
- **Cold vs warm-disk-cache u1 cost.** All ten cells shared
  `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`. Only Cell 3 (`p2:1`) ran cold
  (`fxgraph_cache_miss=6`, `u1=2.368 ms/decision`, +84.7 s vs eager, payback
  ~10–11 updates at ~8–8.6 s/update saved). Cell 4 (`p6:1`) hit Cell 3's
  identical-board FX cache (`fxgraph_cache_hit=6`, `u1=1.572`, +28.4 s), and
  repeated cells 7–8 hit both Inductor and autograd caches (`u1=1.404` /
  `1.204`, +18–19 s, payback ~2–3 updates).
- **Remaining bottlenecks and v11 gap.** Against v11's faster post-u1 update
  (`0.600`), compiled solo p2 is 1.08× and p6 is 1.36×; neither settled nor
  packed v11 equivalence is established, and solo w384l8 results do not
  extrapolate across the model ladder or to L4/L40S/packed hosts. Two large
  Scene bottlenecks remain:
  1. **Host preparation** (`collect/prep` + `learn/prep_and_transfer`):
     **0.249 ms/decision at p2 (39% of active time)** and **0.265 ms/decision
     at p6 (33%)**, 4.0×–4.3× v11's 0.062. The bulk-int patch trims ~11% of
     host prep (~0.02–0.03 ms/decision), leaving ~0.22–0.24 ms/decision in
     per-row Python `prepare_nodes` / `ProgramRanges` / `pack_nodes` loops
     (17.2 s of 23.8 s in `preparation.log`, with 11.9M `list.append` and
     876k `np.array` calls).
  2. **Eager, uncached `encode_programs` during collection:** compiled p6 is
     still **+9.8 ms/step** slower than compiled p2 (`19.43` vs `9.64 ms/step`,
     ~0.10 ms/decision, half of compiled p6's `collect/model`) despite sharing
     the exact same compiled 8-layer `_score_board`. On captured 234-row
     `prep-rows-8.npz`, `encode_program_tokens` re-runs **320 non-printing /
     sub-span sequences (10,998 tokens, max length 369)** eagerly through the
     6-layer program Transformer (44% exact sequence overlap even between two
     captures `prep-rows-7` and `prep-rows-8`).

Raw, EMA, and Adam tensor hashes and terminal game-ledger hashes differed
between eager and compiled cells, and also between same-mode eager repeats
(consistent with CUDA `index_add` non-determinism). Across all nine sealed
cells there were zero nonfinite counts, zero rejected or skipped steps, zero
legal underflows, and 772–775 complete games per cell with zero resource-limit
games; max behavior log-ratio error was `0.00175–0.00228` (p2 compiled) vs
`0.00195–0.00196` (p2 eager) and `0.00088–0.00149` (p6 compiled) vs
`0.00101–0.00136` (p6 eager), all below v11's `0.00391`. The matched runs
establish speed and bounded fixed-input numerical error, not bitwise training
equivalence or equal playing strength. Default CUDA BF16 Scene collection to
the compiled board scorer (`manabot/backends/torch/collection.py`). Learners,
CPU/MPS, and CUDA float32 remain eager. `MANABOT_TORCH_COMPILE=0` and
`eager_forward()` still select an eager comparison.

The untimed p6 preparation trace recorded 58,413 decisions over 828 forwards.
Within the instrumented 23.8 seconds, `prepare_nodes` accounted for 17.2
seconds including callees (8.00 s self time), with 2.81 seconds in
`ProgramRanges.native_reference`, 2.47 seconds in `ProgramRanges.table`, 1.99
seconds in `ProgramRanges.printing`, and 0.95 seconds in `pack_nodes` outside
that call. Converting native columns to Python integers in bulk before program
and word lookups produced 37 identical arrays per captured batch at eight sizes
from 2 to 234 rows (committed `manabot/scene/input.py` matches the benchmarked
script). The interleaved host replay was **10.3–18.8% cheaper** in every bucket
(`0.812×–0.897×`), including 33.41 vs 37.50 ms at 234 rows. Promote that
preparation change independently. The comparison excludes transfer and does not
measure the combined training rate after enabling both defaults.

Etude confirmed the last machine was deleted at 01:44 UTC and estimated
USD 1.79 for it, about USD 2.13 across the three probes.

#### December 6 host preparation replay

The Scene preparer now assembles node columns and rebases graph joins across
the selected chunk, instead of building one prepared graph per decision and
then concatenating them. It reads only selected native value slices and still
interns program and printing references in decision order. Collection and
learning use the same implementation.

An interleaved ABBA host-only replay (`old, new, new, old` × 5 rounds of four
calls after one warmup call) on an Apple M4 Max compared against the
bulk-integer preparer at `e9c328c7a3`. All 37 prepared arrays, dtypes and
checked schedule metadata matched on each of the eight Blackwell captures
from the receipt above. Median preparation time fell from 39.00 to 25.55 ms
at 234 rows (−34.5%) and from 32.29 to 22.37 ms at 128 rows (−30.7%). It
fell by 14.9–39.2% at 4–64 rows, and was unchanged at two rows (2.09 vs
2.07 ms). The log retained medians only without per-sample spread or host
load, and measures host preparation excluding transfer, Linux/EPYC CPU
behavior, and model execution. Keep the vectorized default. Combined
Blackwell throughput and the gap to a settled v11 control are still
unmeasured.

A separate paired CPU smoke ran a complete two-stream update of the tiny
Gray Ogre fixture (seed 609, width 16, one board layer; `host_load_1m` 23.2
and 24.8). Both arms collected 185 decisions across two games and took 41
optimizer steps. All 507 saved tensor digests (84 raw, 84 EMA, 337 learner,
2 sampling) plus game outcome and settings digests matched identically. The
first arm also paid cold engine and framework costs, so its per-phase
timings are a smoke receipt, not a throughput estimate.

Post-vectorization `cProfile` on the 234-row Blackwell capture
(`prep-rows-8.npz`, 20 calls = 28.9 ms/chunk, ~159k Python calls/chunk on
M4 Max) shows substantial residual Python overhead in `manabot/scene/input.py`:
`prepare_graph` accounts for 82.6% of total time — including list
`extend`/`append` and generator expressions (32.5%), `ProgramRanges.native_reference`
(19.5%, 7.7k calls/chunk), `ProgramRanges.printing` (13.6%, 10.7k calls/chunk),
and NumPy `_promote_fields` (9.8%, 466 calls/chunk from concatenating 234
structured-array slices of one `PackedScenes` batch) — while
`ProgramRanges.table` accounts for 16.9% (including 10.7% in uncached
`ProgramCatalog.bind`).

#### December 7 runtime program cache

Keep runtime program encoding uncached. The trial held pooled vectors from the
previous collection chunk, keyed by the full expanded program and span. It
repacked only the misses and restored the original row order before scoring.
Printing caching was unchanged. The 128- and 234-decision captures share 141 of
the larger batch's 323 contextual spans. Those hits avoided 3,483 of 10,998
contextual tokens, since a new span can still require encoding its full program.

Paired CUDA BF16 replay on one L40S (`0e81c1d77f2f`, SM 8.9, Torch
`2.15.0+cu132`, single attempt `9b5ba9dfb863`; GPU UUID not logged), using
the retained Blackwell TLA captures and w384l8 m4 at each program depth.
Each number is the median (and min–max spread) of four alternating
interleaved replays after discarding the first pair, with CUDA
synchronization bracketing each call. The timer includes host preparation
(with the vectorized preparer active), device transfer, and runtime and
printing program encoding for the 234-decision batch. It excludes the board
scorer, action selection, and learning.

| Previous chunk | p2 uncached → trial (post-warmup range) | p6 uncached → trial (post-warmup range) |
| --- | ---: | ---: |
| None | 47.22 → 47.40 ms (`46.52–58.84` vs `46.75–51.05`) | 79.56 → 79.65 ms (`79.18–79.79` vs `79.43–80.10`) |
| 128-decision capture | 31.76 → 35.65 ms (+12.3%, `31.65–31.90` vs `35.43–35.89`) | 49.15 → 53.25 ms (+8.4%, `49.10–49.28` vs `52.97–55.86`) |
| Identical 234-decision capture | 26.28 → 22.28 ms (−15.2%, `26.25–26.50` vs `22.17–22.46`) | 35.61 → 23.06 ms (−35.3%, `35.47–35.69` vs `22.95–23.34`) |

Because priming also warms the printing cache, the identical-capture row
isolates steady-state (printing-warm) cost on L40S at 234 rows: the
zero-encode trial spends ~22.3–23.1 ms in vectorized host preparation,
transfer, and cache lookup, while uncached adds ~4.0 ms at p2 and ~12.5 ms
at p6 for eager runtime `encode_programs` (+8.5 ms p6-vs-p2 gap on L40S,
consistent with the +9.8 ms/step gap on Blackwell). In the mixed partial
case, per-chunk cache keying and repacking added ~4 ms of CPU overhead,
producing non-overlapping slowdowns in all four post-warmup pairs at both
depths.

On the same GPU, both depths passed cold, partial and warm collection-to-learner
parity before and after a fused Adam step, then reopened the updated checkpoint.
Across the full and regrouped cases, legal log-probability errors were at most
0.0000927 (`9.27e-5`) and critic errors at most 0.00318 (`3.18e-3`); max
program-embedding delta in the timed replay was `<= 9.54e-7`. The mixed-cache
path lost time even with meaningful token reuse. The identical replay skips
encoding but does not establish that full hits are common in live collection.
Neither the capture replay nor the parity fixture measures packed training or
the 1.15× target against a settled v11 control.

Etude `scene_runtime_cache_probe/matched@40902` froze the trial and both captures
in `770d5ef11bc8`. The probe was quoted at USD 0.53 with a USD 0.72 cap. Its
outputs `p2.log`, `p6.log`, and `measure.log` contain the parity and paired
timing receipts.

### One compiled graph per attention path across node-kind counts

Exploratory same-host sequential replay on an L40S (`f1a736e2a2a1`, Torch
`2.15.0+cu132`, attempt `5ea22ab8cc8f`; GPU UUID not logged), with the same
w384l8-p6-m4 weights and CUDA BF16 board inputs. One and two native games
exercise the dense and jagged attention paths. Within each case, vary the
number of numeric rows for one node kind (0, 1, 4) by reassigning existing
rows without changing edges, attention sequences, or action slots. The trial
marks each kind's numeric matrix and its scatter destinations as sharing a
runtime row count. It changes neither the prepared layout nor eager execution.

| Scorer | Dynamo graphs | First call across all six shapes | Median warm board call (6-shape range) |
| --- | ---: | ---: | ---: |
| Unmarked, cold | 6 | 144.77 s | 3.477 ms (`3.443–3.761`) |
| Marked, cold | 2 | 58.43 s | 3.492 ms (`3.431–3.831`) |
| Marked, fresh process with MegaCache | 2 | 38.81 s | 3.511 ms (`3.433–3.529`) |

Cold wall time sums the first calls for all shapes, including Inductor and
the first cache write. Warm time takes the median of the six per-shape
medians (five synchronized calls each). The three modes ran sequentially in
separate subprocesses rather than interleaved, and `cold` saw `3.831/3.767 ms`
on `games=2 rows=0/1` before settling to `3.484 ms` at `rows=4` (`3.507–3.524 ms`
in `replay`), so warm latency is near parity within tiny-batch sequential
noise. No cell had graph breaks. Against eager BF16, the marked scorer's
maximum legal log-probability and critic errors were `0.0000254` and `0.00242`,
the same maxima as the unmarked scorer. Its critic was within `0.00236`
(`0.0023605`) of the float32 board reference, closer than eager BF16's
`0.00290` (`0.0028993`). This 1–2 game board-only fixture does not test
post-Adam collection-to-learner parity, the earlier Blackwell full-update
cold surcharge, 256-stream warm latency, or packed training throughput.

MegaCache loaded 54 artifacts into empty Inductor and Triton cache
directories. The two-game graph hit both the AOT and FX caches (`9.36 s` vs
`27.96 s` cold). The single-game graph still rebuilt, taking `29.44 s` versus
`30.45 s` cold. Cache replay is partial even though the cold process saved
both graphs before exit. Keep the shape annotation in the compiled collection
path. Time the combined defaults at p2 and p6 against a settled v11 control
before claiming the 1.15× target.

Etude `scene_column_shape_probe/matched@40902` froze the probe in
`47156e9942d6` and delivered `before.log`, `cold.log`, and `replay.log`
(all three SHA-256 verified against `out.json`: `f0a0c60f...`, `cc5a24ef...`,
`b710c983...`). It quoted USD 0.53 against a USD 0.64 cap.

### Packed Blackwell comparison stopped at host memory pressure

The follow-up `scene_collection_packed_probe/matched@40902` (snapshot
`eda0bd449f15`, attempt `16552f92e9ce`) joined the existing
`rp-pro6000-s8-da31f16992f9` Blackwell (`06493130e705`). Etude quoted USD
0.18 against a USD 0.45 cap. Slot admission did not account for available
host memory. The new process overlapped seven existing training jobs on the
64 GB minimum template; two co-located jobs exited 137 and the host's cgroup
recorded two OOM kills. The probe was cancelled (`exit_code=-15`, `out.json`
sealed zero files) and its remaining processes were stopped. No new machine
was rented. An open GPU slot does not establish enough host memory for
another training process and its cold compiler workers.

The v11 control completed six updates on live disk before cancellation
(`rows == environment_decisions == 173,754` across u4–u6, exact
`coordinates/training_seconds == collection + learning` on every update,
zero eval share, zero nonfinite/skipped/rejected steps). Updates 4–6 took
0.611 active ms/decision (0.554–0.683 across updates), or 66.74 ms/vector
step at 109.28 decisions/step. Dynamo hit the limit in the shared-effects
frame during update 5; the one full update after that event (u6) took 0.592
ms/decision and 66.14 ms/step. However, `host_load_1m` dropped monotonically
from `29.13` (u1) → `20.58` (u2) → `14.66` (u3) → `13.96` (u4) → `12.98`
(u5) → `12.18` (u6) as the two co-located jobs died on OOM, so these
unsealed readings reflect shrinking, unstable occupancy rather than steady
7–8 slot packing. In addition, the probe script scheduled a single
non-interleaved sequence (`v11 → p2:1 → p6:1 → p6:0 → p2:0`) without a
reversed second block. The probe stopped during the first compiled Scene
cell. Neither depth has matched throughput evidence for the combined
defaults, and the earlier solo Blackwell probe's second v11 control never
sealed. Cumulative launcher estimates across Passes 1–3 total ~USD 2.48–2.60
of the USD 3.00 Task cap. The 1.15× target and generalization beyond w384l8
remain unverified. Keep the separately verified defaults, avoid
`rp-pro6000-s8-da31f16992f9` while MTG-785 jobs run, and use an isolated or
RAM-headroom-verified host with a two-block interleaved schedule for the
next matched CUDA run.

### Contiguous host preparation and bounded token binding

The native writer appends each decision's graph together. Read a view over
consecutive rows from the same owner, without NumPy promoting and copying the
structured slices. Keep rebasing disjoint, reordered, or mixed-owner rows in
requested order. Intern full programs, edge spans and labels at their first use
with chunk-local lookups. Reuse only the integer word and number bindings of
recent runtime programs (2,048 entries per catalog). The policy still encodes
runtime programs with current weights on every call.

Host-only replay on the same M4 Max compared the candidate (`5cb7dbee31`) with
the vectorized preparer at `31762bdfe1`. Each fixed-shape sample averaged four
consecutive calls across five ABBA blocks (10 samples/arm); the warm fixed-shape
pass kept `bind_runtime` populated from the preceding parity check (100% cache
hit), while the cold pass cleared `bind_runtime` before every call. The
eight-shape ladder (2, 4, 5, 16, 32, 64, 128, 234 rows) used six interleaved
ABBA/BAAB blocks (12 samples/arm) and cleared `bind_runtime` before every
candidate ladder. Times are medians with min–max ranges in milliseconds; the
ladder sums all eight captures.

| Workload | Baseline wall | Candidate wall | Baseline CPU | Candidate CPU |
| --- | ---: | ---: | ---: | ---: |
| 234 rows, warm binding | 52.70 (24.98–74.70) | 32.34 (10.40–63.53) | 36.57 (21.93–47.83) | 23.57 (10.37–48.69) |
| 234 rows, binding cleared each call | 41.78 (32.31–108.18) | 34.14 (14.90–60.19) | 36.18 (25.13–59.18) | 27.85 (12.94–45.02) |
| Eight-shape ladder | 150.62 (114.58–223.74) | 122.87 (72.30–268.72) | 102.27 (97.47–109.99) | 72.52 (62.99–83.53) |

Receipt audit separates the clean ladder CPU gain from heavy local contention
(`host_load_1m` 44.49 / 43.41 in the paired smoke; 13,495 involuntary context
switches in the fixed-shape sweep, causing 3–6× wall and up to 4.7× `process_time`
swings from Apple Silicon P/E-core scheduling):

- **Eight-shape ladder (primary signal).** Process CPU time fell **29.1%**
  (`102.27 → 72.52 ms`) with **zero sample overlap** across all 12 pairs
  (`62.99–83.53` vs `97.47–109.99 ms`) and **6/6 block wins** (block CPU ratios
  `0.668×–0.754×`). Wall time fell **18.4%** (`150.62 → 122.87 ms`, 5/6 block
  wins, block ratios `0.630×–1.120×`); the lone wall loss in block 2 came from a
  `268.72 ms` wall spike whose CPU time was `69.98` vs `103.10 ms`. Each ladder
  recorded `662` hits and `523` misses (`55.9%` within-ladder reuse across 1,185
  runtime bindings), which does not establish live collection hit rates.
- **Fixed-shape captures (2–234 rows).** Warm-binding CPU medians fell in every
  bucket (`−7.7%` to `−43.3%`, winning `3/5–5/5` CPU blocks), including 2 rows
  (`1.91 → 1.35 ms`, 5/5), 64 rows (`11.74 → 8.28 ms`, 4/5), 128 rows
  (`17.53 → 16.18 ms`, 3/5), and 234 rows (`36.57 → 23.57 ms`, 4/5). Cold-binding
  234-row CPU median fell `23.0%` (`36.18 → 27.85 ms`, 3/5 CPU blocks, 2/5 wall
  blocks). Wide fixed-shape wall spreads do not establish a ≤15 ms target; keep
  the default based on the zero-overlap ladder CPU result rather than
  extrapolating fixed-shape wall medians to Linux/EPYC training.
- **Residual host-prep profile.** Post-change `cProfile` on the 234-row Blackwell
  capture (`prep-rows-8.npz`, 20 calls on M4 Max at `host_load_1m ~ 40.4`) shows
  total Python calls fell from ~159k to ~77.1k/chunk warm (~99.9k cold). With
  warm bindings, `prepare_graph` accounts for **88.4%** of `prepare_rows`
  (dominated by per-scene loops, `dict.get` 20k/chunk, `list.append`/`extend`
  23.2k/chunk, `full_reference` 6.9k/chunk, `.tolist()` 2.5k/chunk,
  `ProgramRanges.reference` 15.5%, and `PackedScenes.program` 7.5%) and
  `ProgramRanges.table` accounts for **10.4%** (**24.7%** cold, with `bind` at
  16.2%). Further material host-prep reductions would likely require moving graph
  and program-table assembly to Rust (`managym`) rather than additional Python
  micro-optimizations.

All 37 arrays, dtypes, and schedule metadata matched exactly on each of the
eight Blackwell captures. The reduced two-stream CPU update played two games and
185 decisions per arm (41 optimizer steps, 47 exposures), with 507 identical
tensor digests (84 raw, 84 EMA, 337 learner, 2 sampling) and identical
`game_outcomes` and `game_settings` hashes; its timings are smoke provenance
only because the baseline ran first in the same process and paid cold encoding
cost (`0.247` vs `0.030 s`). Focused tests (`tests/model/test_scene_vector.py`,
`tests/model/test_scene_compile.py`, 14 passed) verify nonzero-offset contiguous
slices against mixed owners in both card-frame layouts.

#### Scene collection status and deferred checks

Four behavior-preserving optimizations are wired into defaults: Inductor
compilation of the CUDA BF16 board scorer (`manabot/backends/torch/collection.py`),
dynamic per-kind node-value row counts (`manabot/backends/torch/scene_policy.py`),
and the bulk-integer, chunk-vectorized, contiguous-slice host preparer with
bounded integer token-binding reuse (`manabot/scene/input.py`). Previous-chunk
runtime span embedding caching was ruled out (`+8.4–12.3%` slower on mixed L40S
chunks), and co-locating an 8th process on the 64 GB shared Blackwell template
was ruled out after cgroup OOM kills.

No GPU was rented in this pass (~USD 2.48–2.60 of the USD 3.00 Task cap already
spent across earlier probes). The following remain **deferred** and are not
claimed verified: (1) matched two-block interleaved CUDA verification of all
combined defaults against a settled v11 control on a RAM-headroom-verified solo
or packed host (the 1.15× target vs settled v11 is unverified), (2) 256-stream
post-Adam parity and single-game MegaCache replay for `mark_unbacked` column
shapes, (3) compiling `encode_programs` on CUDA (residual `+9.8 ms/step`
p6-vs-p2 gap on Blackwell) or moving residual `prepare_graph` Python loops to
Rust if combined CUDA timing still shows host prep as dominant, and (4)
generalization beyond `w384l8` (`p2`/`p6`) across the model ladder, to L4/L40S,
and to paired playing-strength runs (same-mode CUDA training digests drift from
`index_add` non-determinism).
