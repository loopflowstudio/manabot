# Own-turn trace decay on TLA trophies

**Exploratory, Stage 1 in progress.** The per-decision control started from branch commit `f4986ef3964f` on the existing Colab L4. By 19:01 UTC on December 2, Etude reported update 7 of 100 and USD 1.80 committed against the shared USD 25 limit. The other L4 slot was running a separate experiment. Held-out scores and promotion decisions await the u100 checkpoints.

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

Every stage is a prefix of the same planned 400-update schedule. Policy-only kickstarting from the frozen `w160l8` update-2000 teacher (`tla_trophies_colab_500k_v2/w160l8@40902`) starts at `policy_weight=0.2` and fades linearly to exact `0.0` over `200` updates (`value_weight=0.0`). Every job saves raw checkpoints every `50` updates. `DampedPolicyLearning` configures `policy_lambda_clock` and `value_lambda_clock` independently (`"decision"` or `"own-turn"`), defaulting to `"decision"` so existing recipes keep their behavior.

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

At the first training update, zero u100 checkpoints and zero held-out games were available.

### 2. Cast timing patience, actor pass retention, and critic calibration

Over control updates 1–5, the actor retained 11,278 of 65,302 pass-priority rows (17.3%) and 7,342 of 30,383 cast-spell rows (24.2%), summed across terminal-distance bins. These counts cover training actions from one seed. Cast timing on held-out deals and critic calibration await scored checkpoints.

### 3. Execution verification and compute cost

The local CPU check exercised teacher loading, continuation with a clock switch, and offline evaluation discovery. Etude then started the control on the rented L4. The run ledger distinguishes active commitments from final costs.

| Stage / activity | Runs completed | Scored games | Measured pace | Spend / quote (USD) | Status |
| --- | ---: | ---: | --- | ---: | --- |
| Local CPU execution check (u1 + clock-switch u2) | 1 check | 0 | Unscored CPU check | `$0.00` | Passed offline |
| Stage 1 — 12-arm u100 screen (seed `40902`) | 0 / 12 | 0 | 349 active seconds/update through u5 | See experiment commitment below | Control running, 11 arms pending |
| Stage 2 — 4-path u300 extend and branch | 0 / 4 | 0 | Not yet measured | `$0.00` | Not started |
| Stage 3 — 2-seed u400 confirmation (`57201`, `57202`) | 0 / 4 | 0 | Not yet measured | `$0.00` | Not started |
| **Total committed vs experiment cap** | **1 active** | **0** | — | **`$1.80` of `$25.00`** | **18:30 UTC, December 2** |

## What this supports

- **Operational readiness:** The own-turn round counter, independent `policy_lambda_clock` / `value_lambda_clock` trace recursion, cast-timing evaluation reducer, adaptive experiment script, teacher loading, clock-switching `etude continue` restoration, and offline 32-deal evaluation job selection all execute cleanly. All 17 GitHub Actions checks on the software PR head (`11f1354b7`), including `Tests Result`, passed in CI run `46933725081`.
- **What cannot be concluded:** This report provides zero empirical evidence on whether own-turn trace decay, higher per-decision policy λ, or softened actor filtering changes playing strength, Main 1 / Main 2 / opponent-turn cast patience, pass-priority retention, critic calibration, or GPU training throughput.

## Recommendation

1. **Keep the incumbent default unchanged.** Per-decision λ (`0.50` policy, `0.80` critic) and global top-quartile actor filtering remain the default until Stage 1–3 evidence is collected and reviewed.
2. **Use the existing L4 as slots open.** Launch the remaining Stage 1 arms from the same source revision. The initial live quote placed the control on the existing rental and requested a new rental for `decision-085`. Only the control was submitted.
3. **Score u100 on mini-r2.** After each eligible checkpoint is delivered, submit the evaluation pass and verify the 32 crossed deals before ranking arms.

4. **Enforce the `$25.00` cap at every promotion.** Check live quotes and remaining headroom before Stage 2 and Stage 3; if fresh-seed confirmation cannot fit within the remaining budget, close the sweep as exploratory and keep the incumbent.

## Caveats

- **Early coverage:** Training has started. The first five updates give an early throughput estimate. Playing strength and cast timing require held-out games.
- **Early teacher overlap at update 100:** Stage 1 stops halfway through the 200-update linear kickstart fade, while every arm is still receiving teacher pull. An early screen leader can lose its edge once kickstarting reaches zero, which is why control must be carried through update 300 in Stage 2.
- **Shared history in Stage 2 branches:** Continued and branched Stage 2 paths inherit their Stage 1 parent's update-100 weights, optimizer state, and seed `40902`; only Stage 3's fresh runs on seeds `57201` and `57202` provide independent replication.
- **Behavioral timing confounds:** Shifts in Main 1, Main 2, or opponent-turn cast rates can arise from changes in spell availability, curve, or game length rather than better timing. Timing rates must always be read alongside paired strength, pooled denominators, draws, and critic calibration on the same deals.
- **Rental window and hardware matching:** The currently rented Colab L4 (`colab-l4-4x-s2-6cbfb10af1ab`) expires `2026-12-03 14:45 UTC`. Refresh quotes before launching, record exact hardware for active-time comparisons, and repeat any cross-hardware comparison (`colab-g4-s4` vs `colab-l4-4x-s2`) on matched hardware in Stage 3.

## Appendix: Run ledger and launch commands

### Dated change log

- **2026-12-02 (local CPU check, commits `11f1354b7` / `80c0c4f03`):** A local CPU smoke run with the trophy corpus and `w160l8@40902` u2000 teacher saved `u1`. A child continuation restored its optimizer and collector, switched `value_lambda_clock` from `own-turn` to `decision`, and saved `u2`. Etude's offline evaluation check selected the parent's `u1` and the child's `u2` for 32 deals each. These were unscored execution checks (`$0.00`).
- **2026-12-02 18:05 UTC (quote and merge check, commit `ace24b666`):** Etude quoted `USD 2.80` for the first two `u100` arms (`control` and `decision-085`, seed `40902`) sharing the existing Colab L4 (`colab-l4-4x-s2`). Etude reported zero training and evaluation runs and `USD 0.00` committed against the `USD 25.00` experiment limit. Ordinary merge of [PR #706](https://github.com/loopflowstudio/manabot/pull/706) returned HTTP 405 because GitHub still expected `Tests Result`, even though the check passed on head `11f1354b7` in [CI run `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081). Auto-merge is enabled.
- **2026-12-02 18:09 UTC (report verification):** Re-checked Etude and GitHub state: `etude runs --experiment tla_turn_lambda` returned `0` runs, `etude limits` confirmed `$0.00 of $25.00 committed`, `colab-l4-4x-s2-6cbfb10af1ab` remained available (rented until `2026-12-03 14:45 UTC`), and PR #706 remained open (`mergeable: true`, `mergeable_state: blocked`, `auto_merge` squash enabled) with all 17 check-runs on `11f1354b75d38993c83144eb4a6397ab4cc0bca7` (`Tests Result` included) completed with `success`.

- **2026-12-02 18:30 UTC (Stage 1 launch):** The immediate launch encountered a busy scheduler lock and recorded no run. Queuing the same control succeeded on `colab-l4-4x-s2-6cbfb10af1ab`, alongside `tla_fdn_champion/w384l8@65501`. Etude reported update 1. The L4 is a shared, existing rental.

- **2026-12-02 18:59 UTC (control telemetry):** Etude’s sealed u1–u5 rows recorded 279,417 learner transitions in 1,743.84 active training seconds, with zero nonfinite values, rejected steps or skipped steps. R2 listed the raw u0 policy. At the observed pace u100 would take about 9.7 active hours, longer than the worker window ending December 3 at 02:07 UTC. A new G4 quote had no price until assignment. No additional machine was rented.

### Run ledger and identities

| Item | Identifier / commit | Cost (USD) | Notes |
| --- | --- | ---: | --- |
| Stage 1 control | `tla_turn_lambda/control@40902` at `f4986ef3964f23a749e6fb0ece2282eb3ada4ed3` | Final cost pending | Target u100, raw checkpoints every 50 updates |
| Software PR branch (`jack/mtg-572-own-turn-clock`) | `11f1354b75d38993c83144eb4a6397ab4cc0bca7` | `$0.00` | [PR #706](https://github.com/loopflowstudio/manabot/pull/706), [CI `46933725081`](https://github.com/loopflowstudio/manabot/actions/runs/46933725081) |
| Experiment design commit | `80c0c4f032b8785752351925f9fa6dce07eb4fa3` | `$0.00` | Added `experiments/tla_turn_lambda.py` and initial report |
| Pre-launch quote commit | `ace24b6665b176dd3736c9205cb8a52562af78a3` | `$0.00` | Recorded `$2.80` Colab L4 quote and PR #706 block |
| Frozen teacher checkpoint | `r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` | — | SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37` (`27,688,498` bytes) |
| Frozen MTG-566 calibration probe | `1a9d996c4eec333ce17bed6cb7974303554e804c` | — | `experiments/value_calibration.py` |
| Available training rental | `colab-l4-4x-s2-6cbfb10af1ab` (`colab-l4-4x-s2`) | — | L4, 2 slots, rented until `2026-12-03 14:45 UTC` |
| Evaluation pool | `mini-r2` (owned) | `$0.00` | Policy-only 32-deal evaluation (`DEALS=32`) |

### Launch and continuation commands

Per-job admission bounds are 12 hours (`$1.80` cap) for screen jobs and 22 hours (`$4.00` cap) for confirmation jobs, with `max_attempts=1`.

Stage 1 screen quote and evaluation from the launch revision. Select one pending arm with `--job` when only one slot is free. The training launch uses the Etude experiment limit set with `--max-usd`. Submit the evaluation command when a promotion checkpoint is available.

```sh
uv run etude limit set tla_turn_lambda --max-usd 25
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --revision f4986ef3964f23a749e6fb0ece2282eb3ada4ed3 --stage screen --job decision-085 --seed 40902 --updates 100 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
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
