# Own-turn trace decay on TLA trophies

**Exploratory, December 2 at 23:13 UTC.** Etude admitted seven of twelve Stage 1 arms. The control reached update 56 on the original L4. The higher per-decision policy λ (0.85) and the own-turn policy λ (0.50) each reached update 1 on the second L4. Four candidates await a G4 assignment after provider refusals. Etude rejected a quote without a per-job dollar cap for the next candidate. The control’s latest delivered raw checkpoint is update 50, at 15,185 active training seconds. Held-out strength, cast timing and critic calibration await update 100.

The candidates use the teacher-forward optimization in PR #700. The control began before that change. The matched-update comparison keeps the same training objective, while a matched-time comparison also reflects the difference in teacher computation. The first seven control updates below supply an early numerical-health and retention baseline.

## Question

On the stabilized `w384l8` TLA trophy self-play stack with policy-only kickstarting, does counting policy or critic trace decay (λ) in **own-turn rounds** rather than per mechanical decision:

1. Improve held-out playing strength head-to-head against the incumbent per-decision recipe and against the `native-v4` heuristic at matched updates and matched active training time?
2. Reduce Main 1 spell-casting impatience—increasing Main 2 and opponent-turn casting when both casting and passing are legal—without hurting critic calibration or playing strength?
3. Benefit further from softening the global actor advantage filter from top-quartile (`0.75`) to top-half (`0.50`) if an own-turn setting advances past screening?

The motivation is credit attenuation across multi-decision turns. At the incumbent per-decision policy λ = 0.50, eight mechanical decisions inside one turn carry only `0.50^8 = 1/256` of a later surprise. At λ = 0.50 per own turn, all decisions within one round (own Main 1, combat, own Main 2, and the following opponent turn) keep weight `1.0`, and decay applies only when the learning seat starts a new own turn (including extra turns), so crossing two own-turn starts carries `0.25`. Including a higher per-decision policy arm (`0.85`) separates horizon length from the turn-based clock unit.

Stage 1 and Stage 2 are exploratory screening and branching stages. Stage 3 confirmation requires committing a finding paragraph (finalist, expected numeric effect, refuting result, strongest confound, matching clocks, remaining cap, and paired deals) before scoring its first confirmation game.

## Method

### Model, recipe, and own-turn clock

All arms are declared in [`experiments/tla_turn_lambda.py`](../tla_turn_lambda.py) and share the stabilized `w384l8` scalar-critic architecture: width `384`, `8` attention layers, `6` heads, FFN width `1536`, focus FiLM, stream normalization, QK normalization, and logit z-loss `0.0001`. CUDA training uses BF16, one epoch, and 256-row minibatches. The critic trains on every row; the actor keeps the global top quartile of absolute advantage (`advantage_quantile=0.75`, subject to the `0.01` floor). Both seats sample TLA trophy decks independently from the same training split.

Every stage is a prefix of the same planned 400-update schedule. Policy-only kickstarting from the frozen `w160l8` update-2000 teacher (`tla_trophies_colab_500k_v2/w160l8@40902`) starts at `policy_weight=0.2` and fades linearly to exact `0.0` over `200` updates (`value_weight=0.0`). Every job saves raw checkpoints every `50` updates. Rollout collection records the acting seat's round for each decision. `DampedPolicyLearning` configures `policy_lambda_clock` and `value_lambda_clock` independently (`"decision"` or `"own-turn"`). Both default to `"decision"` and each estimator uses the round count only when its clock is set to `"own-turn"`.

### Adaptive three-stage sweep

| Sweep family | Arms | Policy trace decay | Critic trace decay |
| --- | ---: | --- | --- |
| Per-decision control and horizon check | 2 | 0.50 or 0.85 per decision | 0.80 per decision |
| Own-turn policy decay | 4 | 0.30, 0.50, 0.70, or 0.85 per own turn | 0.80 per decision |
| Own-turn critic decay | 3 | 0.50 per decision | 0.50, 0.70, or 0.85 per own turn |
| Own-turn policy and critic decay | 3 | 0.30, 0.50, or 0.70 per own turn | 0.50, 0.80, or 0.85 per own turn (paired) |

1. **Stage 1 — Screen to update 100 (1,200 scheduled updates).** Train all 12 arms on seed `40902` in two-slot pairs on Colab L4 (`colab-l4-4x-s2`, or `colab-g4-s4` only if its quote fits the remaining cap). Rank the 11 candidates by head-to-head score against the matched control and retain at most five candidates plus control. Break unresolved adjacent ties using paired `native-v4` score, then cast-timing patience and critic calibration. Keep both single-clock families represented when their strongest members are competitive, using an optional update-150 extension (`+50` updates per selected arm) only if needed to resolve which family survives.
2. **Stage 2 — Extend and branch to update 300.** Continue the control and the strongest two survivors from their saved end-of-run state via `etude continue` (restoring optimizer, collector, counters, and absolute kickstart schedule). Use a fourth slot to combine the strongest policy-only and critic-only settings by branching from the selected policy-only parent, comparing it against the parent's unchanged continuation. If that combination already won Stage 1, use the branch slot to lower `advantage_quantile` to `0.50` and measure pass-priority retention directly. Record parent run, branch point, settings, and clocks. Select one finalist for confirmation, or end the sweep as exploratory if none merits more training.
3. **Stage 3 — Fresh-seed confirmation to update 400 (1,600 fresh updates).** Before the first confirmation score, commit a finding paragraph naming the finalist, prediction, refutation, confound, clocks, remaining cap, and paired deals. Train the finalist and control from scratch on both independent seeds `57201` and `57202` on matched hardware, reporting each seed's paired result alongside the pooled result.

### Separating skill, deck strength, rules, exposure, and compute

- **Policy-only evaluation (no search):** All held-out games evaluate raw sampled checkpoints with no search assistance, scored on the owned `mini-r2` pool (`$0.00` marginal rental cost).
- **Deck strength and seat order:** Every comparison uses the same 32 held-out TLA trophy deck pairs (deal seeds `40900–40931`) played in four crossed seat/deck legs (128 games per seed per checkpoint), cancelling deck strength and play/draw order within each deal. Differences are paired by deal with deal-clustered uncertainty intervals; independent training seeds are the replication unit for any method claim. All invalid, truncated, or missing games stay in the denominator as missing.
- **Rules invariance:** Game rules are unchanged relative to the incumbent. The own-turn clock adds only a per-seat integer round counter to rollouts, and cast-timing counts are read-only evaluation reducers.
- **Exposure and clocks:** Comparisons report matched updates alongside actual learner decisions and active training seconds. Equal-time head-to-head comparisons reuse the matched-update games when active training seconds agree within 15% of the longer run, and otherwise pair against the nearest bracketing control checkpoint within the same 15% tolerance.
- **Patience and actor retention:** On priority decisions where both casting a spell and passing priority are legal, report casts divided by offers separately for own Main 1, own Main 2, and the opponent's turn, plus Main 1's share of own main-phase casts, pooling counts and showing denominators. Measure actual actor retention from training `selection_groups`, summing retained and eligible rows over terminal-distance bins separately for `pass_priority` and `cast_spell`.
- **Critic calibration:** At each promotion read, run the frozen MTG-566 value-calibration probe (`1a9d996c4`) on the first 16 held-out deals per checkpoint (four crossed self-play games per deal), converting scalar value `V` to win probability `(V + 1) / 2` and comparing Brier score and 20-bin expected calibration error by deal, alongside game coverage, truncated games, and decision-row counts.

## Results

### 1. Held-out playing strength (vs incumbent control and `native-v4`)

Etude recorded zero update-100 checkpoints and zero evaluation runs at the latest inventory. The control’s update-50 policy is available for bracketing training time once a candidate reaches the screen.

### 2. Cast timing patience, actor pass retention, and critic calibration

Held-out cast timing (Main 1 vs Main 2 and opponent-turn cast rates) and the MTG-566 critic-calibration probe await scored update-100 checkpoints. On the control run's first `7` sealed training updates (`368,704` eligible learner rows, `92,178` retained at the exact `25.00%` global top-quartile target), global `|A|` filtering already under-samples `pass_priority` (`19.1%` retained) relative to `cast_spell` (`22.5%`) and combat declarations (`27.3–27.8%`), matching the direction of asymmetry that motivated MTG-572, while `play_land` has the lowest retention (`13.0%`). These counts come from early training updates on one seed while kickstarting is near full weight (`0.200 → 0.194`), not from held-out evaluation games.

| Decision type (control updates 1–7, seed `40902`) | Retained rows | Eligible rows | Retention rate |
| --- | ---: | ---: | ---: |
| Pass priority | `17,688` | `92,783` | `19.1%` |
| Cast spell | `9,181` | `40,742` | `22.5%` |
| Play land | `4,133` | `31,715` | `13.0%` |
| Declare attacker | `13,412` | `49,141` | `27.3%` |
| Declare blocker | `4,657` | `16,727` | `27.8%` |
| Activate ability | `8,174` | `30,715` | `26.6%` |
| Choose target | `6,456` | `17,657` | `36.6%` |
| All decision types combined | `92,178` | `368,704` | `25.0%` |

### 3. Training pace, numerical health, and compute cost

Across the control's first `7` sealed updates on the shared two-slot Colab L4, active training averaged `325.5` seconds/update (`2,872` games/hour, `161.8` decisions/second, `6.18` ms/decision; `2,278.7` active seconds total across `1,818` games and `1,444` optimizer steps). Pace improved as average game length shortened from `228.7` decisions/game at update 1 (`360.5` seconds/update, `2,576` games/hour) to `167.8` decisions/game at update 7 (`266.5` seconds/update, `3,553` games/hour; updates 6–7 averaged `267.4` seconds/update, `3,514` games/hour, and `5.99` ms/decision). Learning consumed `84.3%` of active time (`1,921.3` s) versus `15.7%` for collection (`357.4` s), with the frozen teacher forward pass alone accounting for `53.6%` of active training time (`1,221.1` s)—a cost that drops to zero once kickstarting finishes at update 200 in Stages 2 and 3.

Training remained numerically healthy through update 7: `0` nonfinite values, `0` rejected steps, `0` skipped steps, `0` legal-probability underflows, and `0` empty actor batches. Critic explained variance rose from `0.356` (update 1) to `0.837` (update 7) while teacher policy KL dropped from `0.636` to `0.204`; memory stayed flat (`3.17–3.24` GiB host RSS, `4.64–5.67` GiB peak allocated CUDA, `7.29` GiB peak reserved VRAM). At updates 6–7's pace (`~6.9` active hours for the remaining 93 updates) or the 7-update average (`~8.4` hours), reaching update 100 sits right against the worker's `2026-12-03 02:07 UTC` deadline. At the 19:09 UTC read, total commitment stood at `$1.80` of the `$25.00` cap (`~0.88 CU` / `~$0.09` accrued through update 8 on the shared L4 rental).

| Stage / activity | Runs finished | Held-out games | Measured pace | Cost / commitment (USD) | Status |
| --- | ---: | ---: | --- | ---: | --- |
| Local CPU execution check (u1 + clock-switch u2) | 1 check | `0` | Unscored CPU check | `$0.00` | Passed offline |
| Stage 1 — 12-arm u100 screen (seed `40902`, Colab) | `0 / 12` | `0` | `325.5` s/update avg (`2,872` games/hr, `6.18` ms/dec); `267.4` s/update at u6–7 (`3,514` games/hr) | `$12.60` committed | Three training, four awaiting G4 assignment, five awaiting admission |
| Stage 2 — 4-path u300 extend and branch | `0 / 4` | `0` | Not yet measured | `$0.00` | Not started |
| Stage 3 — 2-seed u400 confirmation (`57201`, `57202`) | `0 / 4` | `0` | Not yet measured | `$0.00` | Not started |
| **Total vs experiment cap** | **7 admitted** | **`0`** | — | **`$12.60` of `$25.00`** | **23:13 UTC, December 2** |

## What they support

- **Implementation checks and early GPU stability:** All 17 GitHub Actions checks passed on the software PR head `11f1354b7`. On the experiment branch synced with `main`, 139 focused training and evaluation tests passed, including independent actor and critic clocks, per-seat rounds in native games, and cast-timing counts. The public API snapshot matched and Etude validated the experiment's stage definitions offline. The local CPU continuation and the 32-deal job selection checks are recorded below. On the shared Colab L4, the `w384l8` control recorded zero numerical faults, flat memory footprint, and rising critic explained variance (`0.356 → 0.837`) through update 7.
- **Early control actor-filtering baseline (exploratory):** On the control's first 7 updates, top-quartile global filtering retains `pass_priority` (`19.1%`) less often than `cast_spell` (`22.5%`) and combat decisions (`27.3–27.8%`), confirming that pass under-sampling appears early in kickstarted `w384l8` training as well as in the `w160l8` motivating probe.
- **What cannot be concluded:** These runs provide zero empirical evidence on whether own-turn trace decay, higher per-decision policy λ, or softened actor filtering improves or harms held-out playing strength, Main 1 / Main 2 / opponent-turn cast patience, critic calibration, or long-run GPU throughput.

## Recommendation

1. **Keep the incumbent default unchanged.** Per-decision λ (`0.50` policy, `0.80` critic) and global top-quartile actor filtering remain the default until Stage 1–3 held-out evidence is collected and reviewed.
2. **Finish control to u100 and use existing L4 capacity as slots open.** Check delivered state near or after the `2026-12-03 02:07 UTC` worker deadline and resume `tla_turn_lambda/control@40902` under the same run ID if it ends short of update 100. Refill freed Colab slots through the end of their rentals, using the experiment-wide budget. The five outstanding candidates require Etude to admit a Colab job with its per-job dollar cap omitted.
3. **Score update 100 on owned `mini-r2` before promoting.** After each eligible checkpoint is delivered, run policy-only 32-deal evaluation on `mini-r2`, verify complete 32-deal coverage (`128` games per matchup, keeping any missing games in the denominator), and rank arms by the Stage 1 criteria.
4. **Enforce the `$25.00` cap at every promotion.** Check live quotes and remaining headroom before Stage 2 and Stage 3; if fresh-seed confirmation cannot fit within the remaining budget, close the sweep as exploratory and keep the incumbent.
5. **What would change this recommendation:** Only replicated fresh-seed Stage 3 evidence (seeds `57201` and `57202` at update 400, paired across the 32 crossed deals) showing a clear playing-strength gain—or matched strength with substantially better cast patience and unharmed critic calibration at acceptable compute cost—would justify changing the default trace clock or actor filter.

## Caveats

- **Early coverage (no held-out games yet):** The retention and numerical summaries above cover the first seven control updates on one seed. Early throughput, critic explained variance, and training-batch retention cannot answer the playing-strength or held-out cast-timing questions.
- **Worker-window tightness and shared-L4 contention:** At `267–326` seconds/update on a two-slot L4 shared with `tla_fdn_champion/w384l8@65501`, the early estimate at update 7 was another `6.9–8.4` active hours against the `02:07 UTC` worker deadline, and active pace depends on co-tenant GPU load as well as game length.
- **Early teacher overlap at update 100:** Stage 1 stops halfway through the 200-update linear kickstart fade, while every arm is still receiving teacher pull (and paying the `~54%` teacher-forward time overhead). An early screen leader can lose its edge once kickstarting reaches zero, which is why control must be carried through update 300 in Stage 2.
- **Shared history in Stage 2 branches:** Continued and branched Stage 2 paths inherit their Stage 1 parent's update-100 weights, optimizer state, and seed `40902`; only Stage 3's fresh runs on seeds `57201` and `57202` provide independent replication.
- **Behavioral timing confounds:** Shifts in Main 1, Main 2, or opponent-turn cast rates can arise from changes in spell availability, curve, or game length rather than better timing. Timing rates must always be read alongside paired strength, pooled denominators, draws, and critic calibration on the same deals.
- **Rental window and hardware matching:** The currently rented Colab L4 (`colab-l4-4x-s2-6cbfb10af1ab`) expires `2026-12-03 14:45 UTC`. Refresh quotes before launching, record exact hardware for active-time comparisons, and repeat any cross-hardware comparison (`colab-g4-s4` vs `colab-l4-4x-s2`) on matched hardware in Stage 3.

## Appendix: Run ledger, receipts, and launch commands

### Dated change log

- **2026-12-02 (local CPU check, commits `11f1354b7` / `80c0c4f03`):** A local CPU smoke run with the trophy corpus and `w160l8@40902` u2000 teacher saved `u1`. A child continuation restored its optimizer and collector, switched `value_lambda_clock` from `own-turn` to `decision`, and saved `u2`. Etude's offline evaluation check selected the parent's `u1` and the child's `u2` for 32 deals each. These were unscored execution checks (`$0.00`).
- **2026-12-02 18:05 UTC (quote and merge check, commit `ace24b666`):** Etude quoted `USD 2.80` for the first two `u100` arms (`control` and `decision-085`, seed `40902`) sharing the existing Colab L4 (`colab-l4-4x-s2`). Etude reported zero training and evaluation runs and `USD 0.00` committed against the `USD 25.00` experiment limit. Ordinary merge of [PR #706](https://github.com/loopflowstudio/manabot/pull/706) returned HTTP 405 because GitHub still expected `Tests Result`, even though the check passed on head `11f1354b7` in [CI run `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081). Auto-merge is enabled.
- **2026-12-02 18:09 UTC (report verification):** Re-checked Etude and GitHub state: `etude runs --experiment tla_turn_lambda` returned `0` runs, `etude limits` confirmed `$0.00 of $25.00 committed`, `colab-l4-4x-s2-6cbfb10af1ab` remained available (rented until `2026-12-03 14:45 UTC`), and PR #706 remained open (`mergeable: true`, `mergeable_state: blocked`, `auto_merge` squash enabled) with all 17 check-runs on `11f1354b75d38993c83144eb4a6397ab4cc0bca7` (`Tests Result` included) completed with `success`.
- **2026-12-02 18:30 UTC (Stage 1 launch):** The immediate launch encountered a busy scheduler lock and recorded no run. Queuing the same control succeeded on `colab-l4-4x-s2-6cbfb10af1ab`, alongside `tla_fdn_champion/w384l8@65501`. Etude reported update 1. The L4 is a shared, existing rental.
- **2026-12-02 18:59 UTC (control telemetry):** Etude’s sealed u1–u5 rows recorded 279,417 learner transitions in 1,743.84 active training seconds, with zero nonfinite values, rejected steps or skipped steps. R2 listed the raw u0 policy. At the observed pace u100 would take about 9.7 active hours, longer than the worker window ending December 3 at 02:07 UTC. A new G4 quote had no price until assignment. No additional machine was rented.
- **2026-12-02 19:09 UTC (report refresh from R2 sealed blocks):** Read sealed updates `1–7` of `tla_turn_lambda/control@40902` (attempt `55dc128b4ac1`) from `r2://manabot/jobs/tla_turn_lambda/`: `1,818` completed training games, `368,704` learner transitions, `1,444` optimizer steps in `2,278.67` active training seconds (`325.5` s/update average; `267.4` s/update across u6–7 as games shortened from `228.7` to `167.8` decisions/game; `1,221.11` s in `teacher_forward`), with zero numerical faults. Confirmed R2 state snapshot `out/state/save-00000005` and raw u0 checkpoint (`c6c258ce...`). Live Etude status reported update `8` (`~0.88 CU` / `~$0.09` accrued, `$1.80` of `$25.00` committed); PR #706 remained open. No new run was started.

- **2026-12-02 23:05 UTC.** The named G4 acquisition (`colab-g4-s4-e08c7e5055ab`) ended without a rental after Colab returned HTTP 503. The two candidate runs below share the new L4 through Etude. The immediate paired launch encountered a scheduler lock, then queueing the same pair succeeded. Candidate source includes PR #700 (`037af29bc`), which skips teacher forwards on rows excluded from the actor loss. The change preserves the update objective. Its realized timing in this sweep will come from each run’s active seconds.

- **2026-12-02 23:13 UTC.** Etude admitted the three value-only arms and the central combined arm together on the G4 supply. Its acquisition log records repeated HTTP 503 responses. Before the four workers start, neither the machine timer nor a transient `renting` status establishes an allocation. The two L4s have four occupied slots, including one from the FDN experiment. Keep Colab rentals through their windows. Future Colab jobs omit individual dollar limits, with the USD 25 aggregate limit still in force. The live scheduler rejected an uncapped quote for `policy-070` on `colab-l4-4x-s2` before placement. [Etude admission task](loopflow://etude/task/9865bd) · [Etude immediate-launch lock task](loopflow://etude/task/93ff2a)

### Run ledger and identities

| Item | Identifier / commit | Cost (USD) | Notes |
| --- | --- | ---: | --- |
| Stage 1 control | `tla_turn_lambda/control@40902` (attempt `55dc128b4ac1`) at `f4986ef3964f23a749e6fb0ece2282eb3ada4ed3` | `$1.80` committed (`~$0.09` accrued at u8; final pending) | Running on `colab-l4-4x-s2-6cbfb10af1ab`; target u100, raw checkpoints every 50 updates; `save-00000005` stored in R2 |
| Stage 1 higher per-decision policy λ | `tla_turn_lambda/decision-085@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Paired on `colab-l4-4x-s2-4ba83352fc2f`, rental through 2026-12-03 11:55 UTC |
| Stage 1 own-turn policy λ | `tla_turn_lambda/policy-050@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Same L4 and seed, target u100 |
| Stage 1 value-050 | `tla_turn_lambda/value-050@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Queued on `colab-g4-s4`, awaiting provider capacity |
| Stage 1 value-070 | `tla_turn_lambda/value-070@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Queued on `colab-g4-s4`, awaiting provider capacity |
| Stage 1 value-085 | `tla_turn_lambda/value-085@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Queued on `colab-g4-s4`, awaiting provider capacity |
| Stage 1 both-050-080 | `tla_turn_lambda/both-050-080@40902` at `1a3eb1b1ffa6738ef6938245a7f2f28fa347b3ec` | Final pending | Queued on `colab-g4-s4`, awaiting provider capacity |
| Control u0 raw policy | `r2://manabot/jobs/tla_turn_lambda/control@40902/out/policies/00000000-raw.safetensors` | — | SHA-256 `c6c258ce9ca6b6deeb8483be7952ddcfcb1080af4937bd03d13bd77e13cc16cf` (`106,746,722` bytes) |
| Software PR branch (`jack/mtg-572-own-turn-clock`) | `11f1354b75d38993c83144eb4a6397ab4cc0bca7` | `$0.00` | [PR #706](https://github.com/loopflowstudio/manabot/pull/706), [CI `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081) |
| Experiment design commit | `80c0c4f032b8785752351925f9fa6dce07eb4fa3` | `$0.00` | Added `experiments/tla_turn_lambda.py` and initial report |
| Pre-launch quote commit | `ace24b6665b176dd3736c9205cb8a52562af78a3` | `$0.00` | Recorded `$2.80` Colab L4 quote and PR #706 block |
| Frozen teacher checkpoint | `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` | — | SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37` (`27,688,498` bytes) |
| Frozen MTG-566 calibration probe | `1a9d996c4eec333ce17bed6cb7974303554e804c` | — | `experiments/value_calibration.py` |
| Available training rental | `colab-l4-4x-s2-6cbfb10af1ab` (`colab-l4-4x-s2`) | — | L4, 2 slots, rented until `2026-12-03 14:45 UTC` (worker deadline `2026-12-03 02:07 UTC`) |
| Evaluation pool | `mini-r2` (owned) | `$0.00` | Policy-only 32-deal evaluation (`DEALS=32`) |

### Launch and continuation commands

The original declarations specified 12 hours and USD 1.80 per screen job, and 22 hours and USD 4.00 per confirmation job. The seven admitted screen runs used the original caps. Subsequent declarations keep the time bounds and one attempt, omit individual dollar caps and use the stored USD 25 experiment limit.

Stage 1 screen quote and evaluation from the launch revision. A single-job quote can request a fresh rental even when two jobs quoted together fit the existing L4. The training launch uses the Etude experiment limit set with `--max-usd`. Submit the evaluation command when a promotion checkpoint is available.

```sh
uv run etude limit set tla_turn_lambda --max-usd 25
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --revision "$(git rev-parse HEAD)" --stage screen --job policy-070 --seed 40902 --updates 100 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage evaluate --pool mini-r2 --source r2://manabot/jobs
```

Stage 2 unchanged continuation and value-clock branch examples (substitute the Stage 1 winner and value λ):

```sh
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300 --config '{"value_lambda_clock":"own-turn","value_lambda":0.7}'
```

Stage 3 fresh-seed confirmation quote/launch (run `--job control` and `--job finalist` separately; add `--winner-advantage-quantile 0.5` if the filtered branch wins):

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage confirm --job finalist --winner-policy-clock own-turn --winner-policy-lambda 0.5 --winner-value-clock own-turn --winner-value-lambda 0.7 --updates 400 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
```

Frozen MTG-566 value-calibration probe on `mini-r2` (fixed-lambda filtering simulations inside the probe are separate from actual training `selection_groups` retention counts):

```sh
git fetch origin 1a9d996c4eec333ce17bed6cb7974303554e804c
git show 1a9d996c4:experiments/value_calibration.py > /tmp/tla_value_calibration.py
PYTHONPATH=. uv run --extra mlx python /tmp/tla_value_calibration.py run --checkpoint "$checkpoint" --out-dir "$output" --held-out-deals 16 --roots-early 0 --roots-mid 0 --rollouts 0 --seed 202601
```
