Exploratory TLA trophy sweep to learn whether counting policy or value trace decay in own turns improves held-out strength and the timing of casts when passing is legal.

## Screen and successive halving

The control uses per-decision λ of 0.50 for the policy and 0.80 for the critic. All arms use the stabilized w384l8 scalar critic architecture, six heads, FFN width 1536, focus FiLM, stream normalization, QK normalization and logit z-loss of 0.0001. CUDA training uses BF16, one epoch and 256-row minibatches. The critic trains on every row. The actor keeps the global top quartile of absolute advantage, subject to the 0.01 floor. The two seats sample TLA trophy decks independently from the same training split.

A policy λ of 0.50 per decision carries only 1/256 of a later surprise across eight decisions. At 0.50 per own turn, the same eight decisions carry the full surprise if no new own turn starts. Crossing two own-turn starts carries a quarter. The higher per-decision arm tests whether a longer horizon alone is enough.

The stages share a planned horizon of 400 updates. Policy-only kickstarting from w160l8@40902 u2000 starts at weight 0.2 and fades linearly over 200 updates. The value weight is zero. A screen stopping at u100 is still learning from the teacher. An early winner can lose its advantage after the fade, which is the strongest reason to retain the control through u300. Every job saves raw checkpoints every 50 updates.

| Group | Number of arms | Policy λ | Value λ |
| --- | ---: | --- | --- |
| Decision | 2 | 0.50 or 0.85 per decision | 0.80 per decision |
| Policy | 4 | 0.30, 0.50, 0.70 or 0.85 per own turn | 0.80 per decision |
| Value | 3 | 0.50 per decision | 0.50, 0.70 or 0.85 per own turn |
| Both | 3 | 0.30, 0.50, 0.70 per own turn | 0.50, 0.80, 0.85 respectively, per own turn |

1. **Screen at u100.** Train all 12 arms with seed 40902. Rank the 11 candidates by head-to-head score against the matched control. Retain at most five candidates plus control. If deal-paired uncertainty leaves adjacent candidates unresolved, prefer the one with a better paired native-v4 score. Then use the patience and value readings below. Keep both single-clock families represented when their strongest members are competitive. Use u150 only to resolve an ambiguity that would change which family survives.
2. **Extend and branch to u300.** Continue control and the strongest two survivors. Use one additional slot to combine the strongest policy-only and value-only settings, branching from the selected policy-only parent. Compare that branch with the unchanged continuation of the same parent. If that combination already won, use the branch to lower its advantage quantile to 0.50 and measure pass retention directly. Record parent run, branch point, settings and clocks. Branches share their parent's training history and seed. Choose one configuration for confirmation, or end the screen if none merits more training.
3. **Confirm at u400.** Before the first confirmation score, commit a finding paragraph identifying the finalist, its expected numeric effect and refuting reading, strongest confound, matching clocks, remaining cap and paired deals. Train the finalist and control from scratch with both independent seeds 57201 and 57202. Show each seed's paired result alongside the pooled result. The control remains the default pending review of confirmation strength, calibration, patience and cost.

## Measurements

- **Strength.** Evaluate raw sampled policies on mini-r2 against native-v4 and head-to-head against the same-seed control. Use the same 32 held-out deck pairs (deal seeds 40900–40931) in four crossed seat/deck legs each. Report the number of complete pairs and all invalid or missing legs. Pair differences by deal and give deal-clustered intervals. Training seed is the independent unit for a method claim.
- **Clocks.** Compare at equal updates and report the actual learner decisions and active training seconds. For equal-time head-to-heads, first reuse the matched-update pairing if active seconds agree within 15% of the longer run. Otherwise use the nearest trained control checkpoint once its saved times bracket the candidate, with the same tolerance. Report both updates and seconds, including missing comparisons. Identical pairings contribute one set of games.
- **Patience.** On priority decisions offering both a cast and a pass, report casts divided by offers separately for own Main 1, own Main 2 and the opponent's turn. Report Main 1's share of the two own main phases' casts. Pool the underlying counts and display the denominators. A change in spell availability or game length can move these rates. Compare with strength on the same deals. For actor selection use the actual training update's `selection_groups`, summing retained and eligible rows over terminal-distance bins separately for `pass_priority` and `cast_spell`.
- **Critic calibration.** At each promotion read, use the MTG-566 value-calibration probe on the same first 16 held-out deals per checkpoint, four crossed self-play games per deal. Convert scalar value to win probability with (V + 1) / 2. Compare Brier score and 20-bin expected calibration error against realized outcomes, by deal. Report game coverage, truncated games and the number of decision rows. A lower Main 1 share is more persuasive alongside competitive strength and stable or improved calibration. Draws and changed decision mixes should be visible in the readout.

## Execution

One Etude experiment label, `tla_turn_lambda`, carries a **USD 25 total cap** across all stages, evaluation and retries. Stage 1 is 1,200 scheduled updates. The optional u150 tie-break adds 50 per selected arm. Stage 2 spends only the remaining updates to u300 on the four selected paths. Stage 3 adds 1,600 fresh updates. Check the launcher's quotes and remaining limit at each promotion. If confirmation cannot fit, record the screen as exploratory and keep the incumbent. The 12-hour screen job ceiling and 22-hour confirmation ceiling include slack for variable game lengths. The per-job caps are admission bounds. Record actual costs from Etude.

Set the limit before submitting paid work. Submit in available slot pairs on the already rented Colab L4s. The seed selector keeps screen launches training-only. The same file accepts `--arm-group decision|policy|value|both`, `--job`, `--updates` and `--checkpoint-every`. The only training rentals for this sweep are `colab-l4-4x-s2` and `colab-g4-s4`. Use the G4 only if its quote fits the remaining limit. Record the hardware for active-time comparisons and repeat cross-hardware comparisons on matched hardware for confirmation.

```sh
uv run etude limit set tla_turn_lambda --max-usd 25
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage screen --arm-group decision --seed 40902 --updates 100 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage evaluate --pool mini-r2 --source r2://manabot/jobs
```

Remove `--quote` for the selected training jobs. The evaluate stage declares only evaluation work. For Stage 2, extend the selected parent from its saved end-of-run state. The next two commands illustrate an unchanged continuation and a sibling with a value-clock change. Substitute the measured winner and value λ. Each child restores the parent optimizer, collector and counters, and keeps the absolute kickstart schedule.

```sh
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300
uv run etude continue --run tla_turn_lambda/policy-050@40902 --until updates=300 --config '{"value_lambda_clock":"own-turn","value_lambda":0.7}'
```

For Stage 3, set both lambda values and clocks to the selected combination and use `--winner-advantage-quantile` if the filtered branch advanced. Select `--job control` and `--job finalist` in separate training launches so the mini-r2 pool handles scoring.

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts etude launch experiments/tla_turn_lambda.py --stage confirm --job finalist --winner-policy-clock own-turn --winner-policy-lambda 0.5 --winner-value-clock own-turn --winner-value-lambda 0.7 --updates 400 --checkpoint-every 50 --rent colab-l4-4x-s2 --source r2://manabot/jobs --quote
```

Run the existing calibration probe on mini-r2 for each checkpoint at the read, with the same sampling seed. The frozen probe is available from the MTG-566 calibration branch at commit `1a9d996c4`. Its fixed-lambda filtering simulations are separate from the actual actor-retention counts above.

```sh
git fetch origin 1a9d996c4eec333ce17bed6cb7974303554e804c
git show 1a9d996c4:experiments/value_calibration.py > /tmp/tla_value_calibration.py
PYTHONPATH=. uv run --extra mlx python /tmp/tla_value_calibration.py run --checkpoint "$checkpoint" --out-dir "$output" --held-out-deals 16 --roots-early 0 --roots-mid 0 --rollouts 0 --seed 202601
```

On 2026-12-02 a local CPU smoke run with the trophy corpus and u2000 teacher saved u1. A child restored its optimizer and collector, switched the value clock from own turns to decisions, and saved u2. Etude's offline evaluation check selected the parent's u1 and the child's u2 for 32 deals each. These were unscored execution checks.

On 2026-12-02 at 18:05 UTC, Etude quoted USD 2.80 for the first two u100 arms (`control` and `decision-085`, seed 40902) sharing the existing Colab L4. Etude reported zero training and evaluation runs and USD 0.00 committed against the USD 25 experiment limit. The launch awaits the software merge. GitHub rejected the ordinary merge because it still expected `Tests Result`, even though the check passed on head `11f1354b7`. [Software PR #706](https://github.com/loopflowstudio/manabot/pull/706) · [CI run](https://github.com/loopflowstudio/manabot/actions/runs/46933725081)
