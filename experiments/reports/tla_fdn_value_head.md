**Finding design.** Does a categorical win/draw/loss (WDL) critic improve play and value calibration over the scalar critic at value λ = 0.80 on the 50/50 TLA+FDN recipe? Train both heads from scratch on independent seeds 66901 and 66902, pairing arms within seed. Compare their raw policies at update 400 on the same 32 held-out trophy deals per set, crossing seats and decks four ways. Use update 200 as the end-of-kickstart diagnostic. Complete-game batches can produce different numbers of learner decisions at the same update, making exposure the strongest confound. Record those counts and training seconds at both milestones. Promote WDL only if its head-to-head and calibration gains repeat on both seeds at comparable exposure and its measured decision throughput holds up. Otherwise retain scalar. Colab training and retries share a hard **$6.00** cap. All scoring runs on owned `mini-r2` at $0 rental cost.

**Prediction.** At update 400 I expect WDL to score 52% head-to-head averaged equally over sets and seeds, with an absolute Brier improvement under 0.005. A score at or below 50% refutes the predicted playing advantage. This small predicted effect may leave the choice unresolved.

## Training and readout

Use the standing `tla-v3` w384l8 model with QK-RMSNorm, logit z-loss 0.0001, policy λ = 0.50 and the same filtered actor/critic rows in both arms. Each seat independently selects FDN or TLA with equal probability, then a uniform playable training deck from that set. Half of games are cross-set in expectation. The joint `fdn_vs_fdn_tla/fdn-tla@40902` u800 teacher supplies only policy targets, with weight 0.2 fading linearly to zero over 200 updates. Both arms use the same 2,000-update learning-rate schedule and stop at 400, retaining raw checkpoints every 100 updates.

At u200 and u400 play WDL against the same seed's scalar head, then play each arm against native-v4 and the joint teacher. The five pairings use identical deals within each set. This schedules 5,120 strength games across seeds, sets and checkpoints. Score wins as 1, draws as ½ and losses as 0. Use complete four-leg deals and report missing legs, replay verification failures and the common deal count. Plot each seed and set separately.

For calibration, sample each checkpoint's policy against native-v4 on the same crossed deals in a separate diagnostic. Read the acting seat's expected game score at each decision it takes. Clip the scalar forecast $(1+V)/2$ to [0, 1], and use $P(\mathrm{win})+P(\mathrm{draw})/2$ for WDL. Compare each forecast with its realized game score. Report mean squared error (Brier) and 20-bin, equal-width expected calibration error (ECE) separately for FDN and TLA. Policies can reach different positions from the same deal, so this measures calibration on each policy's own play. Save the decision rows to support paired comparisons.

For each seed, average its two set estimates with equal weights. Resample whole deals within each set, carrying all four legs, decisions and both arms together, to obtain paired 95% bootstrap intervals. Use only deals complete for both arms when comparing calibration. Favor WDL at u400 if **each seed** has a lower head-to-head interval bound above 50%, lower Brier and ECE, and at least the scalar arm's learner decisions per training second. Require both endpoints to have learner-decision counts within 5% of one another for that seed and comparable GPU type and concurrent load for throughput. A missing seed, unmatched exposure or incomparable timing leaves the promotion question open. U200 and the common-opponent scores help explain an endpoint difference.

## Execution

Fetch the two manifest corpora and set the experiment ceiling before launching. Use Etude SDK 0.5.3 for the launcher. Submit paired arms to `--rent colab-l4-4x-s3` when a Colab VM slot is available behind MTG-655 and MTG-572. The `colab-g4-s8` template is also eligible if the quote fits the same ceiling. Keep both arms of a seed on the same hardware class. Each run declares a $1.50 allowance and a five-hour window. Adjust `--hours` to the quoted window before launch and Etude can resume the same run address within the remaining budget. Record actual launcher cost. Run the two training commands below first with `SEED=66901`, then with `SEED=66902` when capacity permits. Selecting a seed keeps the rental launch scoped to training.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json experiments/data/mtg540/pools-v1/corpus.json
uv run --with 'etude-sdk==0.5.3' etude limit set tla_fdn_value_head --max-usd 6
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --quote
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED"
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --stage evaluate --pool mini-r2
```

On `mini-r2`, fetch the same two corpora. Run the following for each raw u200 and u400 checkpoint and set, setting `CHECKPOINT`, `SET` (`fdn` or `tla`) and a distinct `OUTPUT` directory. The diagnostic at commit `1a9d996c4e` supplies the game collector and reliability calculation. The experiment supplies the held-out deals for each set.

```sh
diagnostic_dir=$(mktemp -d)
git show 1a9d996c4e:experiments/value_calibration.py > "$diagnostic_dir/value_calibration.py"
PYTHONPATH="$diagnostic_dir" uv run --extra mlx python -m experiments.tla_fdn_value_head "$CHECKPOINT" "$SET" "$OUTPUT"
```

## Run record

- 2026-12-04 UTC. Colab refused both immediate placements for seed 66901 with HTTP 503. Etude recorded L4 launch `16030c581c7c` and G4 launch `e1f339d7e9bb` as failed admissions. Neither acquired a machine or started training.
- 2026-12-04 04:14 UTC. Etude queued `tla_fdn_value_head/scalar@66901` and `tla_fdn_value_head/wdl@66901` on `colab-l4-4x-s3` at commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3`. Each run showed $0.00 at queue time. The experiment limit showed $3.00 committed against the $6.00 ceiling.
- As of 04:18 UTC, Colab had refused three further L4 assignments for the queued pair. Etude confirmed no machine acquired on each attempt. R2 contained no checkpoints for the experiment. Seed 66902 awaits capacity. Neither seed has a scored deal or training health measurement.
