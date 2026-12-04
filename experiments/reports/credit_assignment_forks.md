# Credit assignment from the TLA/FDN champion

Does changing the actor trace help a trained policy learn when to cast and
when to pass? This exploratory comparison starts each fork from the same
`tla_fdn_champion/w384l8@65501` update-400 policy. The design excludes
kickstarting, uses the parent's `actor_critic` filter scope, and holds its
update-400 learning rate and damping coefficient constant. Each seat
independently draws TLA or FDN with equal probability.

Warm-Adam training requires the digest-pinned update-400 learner milestone.
The retained parent outputs contain its raw and EMA policies, and the
update-400 rolling save is absent from the run's R2 location. The current
declaration binds the raw policy from weight-only QA. It starts Adam fresh.
Pin the learner milestone as the training input before running the
warm-Adam comparison. Evaluation continues to use the parent's raw policy.

Wave 1 measures the control-to-control noise floor and the effect of the raw
own-turn trace. Wave 2 compares own-turn λ = 0.00, 0.10 and 0.50 while fixing
selection on decision λ = 0.50. It also tests action-type stratification and
a longer critic trace separately. Wave 3 tests phase-segment λ = 0.70 with
the same fixed selection trace. The [offline probe evidence](#offline-probe-evidence)
records the filter imbalance and paired continuation results behind the design.

The [Etude declaration](../credit_assignment_forks.py) selects these arms with
`--wave wave1`, `--wave wave2` or `--wave wave3`. The nine initial runs have a
combined declared cap of $16.20. Default evaluations use +50 and +100, +200
if continued, and the run's final policy. Run held-out evaluation on the
owned `mini-r2` pool with `--stage evaluate --pool mini-r2`. Each set uses 128 paired deals (512 games)
per comparison against `native-v4` and, where available, `fork-control-a` at
the same update. The timing KL curves average by decision across four parent
self-play legs on each of 16 deals per set. The parent generates the same rows
for every fork, and `mini-r2` scores their logits in bf16.

Local QA completed one CPU update of `fork-segment-070` and exercised the
timing callback on one TLA deal. Local `etude smoke` fails to deliver the
declared R2 checkpoint input. The QA update used `etude train --job` with
local CPU settings and the pretrained input. The experimental waves and
`mini-r2` tournaments are pending.

## Offline probe evidence

Both completed probes used the raw update-400 policy identified above.
Its SHA-256 is
`d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f`.
See [the probe CLI](../../docs/learning.md#comparing-clocks-offline) for
checkpoint setup and small CPU examples.

### Filter replay

The replay ran from source `72034f24f17eb5b0b674767c4d212910601fb27f` on
`mini-r2`, using Python 3.13.14 and MLX 0.32.4. The native extension's
SHA-256 was `b6688a13d11537c2e10cd50840625bb395d84695077d970c958a94ffeb64912e`.
The command used the staged checkout and its virtual environment.

```sh
PYTHONPATH=. .venv/bin/python scripts/credit_assignment_probe.py filter-replay \
  --checkpoint .runs/qa679/parent/00000400-raw.safetensors \
  --population tla-fdn --backend mlx --device mps --precision bf16 \
  --streams 256 --transitions 64 --seed 67901 --out-dir evidence/filter-replay
```

Collected 16,384 rows in 234.36 seconds with a peak memory footprint of
11.52 GB. The batch covers 3,488 observed own-turn rounds with 4.70 decisions
per round (10.58 weighted by decision). Batch cuts account for 94.44% of
trajectory endings. The held-out corpus has 873 TLA and 1,655 FDN pools.
The retained summary at `.runs/qa679/mini-r2-full/filter-replay/summary.json`
has SHA-256 `d7c4fbbb361312ed21308fe17f4c092b655d511ce8c434821f01870610824380`.

Each filter cell gives the retained percentage of 6,142 sampled priority
passes and 2,315 sampled spell casts, in that order.

| Trace | Advantage SD | Scale on decision-0.50 rows | Global | Decoupled | By action type | By round position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decision-0.50 | 0.0986 | 1.0000 | 11.9% / 38.4% | 11.9% / 38.4% | 25.0% / 25.0% | 15.1% / 38.4% |
| decision-0.85 | 0.1514 | 0.7571 | 12.3% / 35.1% | 11.9% / 38.4% | 25.0% / 25.0% | 14.3% / 36.8% |
| own-turn-0.00 | 0.1713 | 0.8065 | 22.1% / 30.7% | 11.9% / 38.4% | 25.0% / 25.1% | 21.3% / 29.9% |
| own-turn-0.10 | 0.1732 | 0.7922 | 22.1% / 30.8% | 11.9% / 38.4% | 25.0% / 25.0% | 21.1% / 30.5% |
| own-turn-0.30 | 0.1819 | 0.7552 | 22.1% / 30.6% | 11.9% / 38.4% | 25.0% / 25.0% | 20.7% / 31.4% |
| own-turn-0.50 | 0.1991 | 0.7033 | 21.4% / 31.4% | 11.9% / 38.4% | 25.0% / 25.1% | 20.6% / 31.7% |
| phase-segment-0.50 | 0.1421 | 0.8387 | 18.6% / 31.3% | 11.9% / 38.4% | 25.0% / 25.1% | 19.2% / 32.2% |
| phase-segment-0.70 | 0.1590 | 0.7836 | 20.1% / 29.8% | 11.9% / 38.4% | 25.0% / 25.0% | 20.4% / 30.4% |
| game-turn-0.50 | 0.1685 | 0.7729 | 19.5% / 32.3% | 11.9% / 38.4% | 25.0% / 25.0% | 19.5% / 32.3% |
| game-turn-0.70 | 0.1921 | 0.7093 | 20.4% / 31.1% | 11.9% / 38.4% | 25.0% / 25.0% | 20.4% / 31.4% |
| non-pass-0.50 | 0.1188 | 0.9524 | 27.4% / 27.0% | 11.9% / 38.4% | 25.0% / 25.0% | 30.2% / 25.6% |

The global decision-0.50 filter kept 83 of 535 Main 1 passes with a
castable spell (15.5%), 36 of 186 in Main 2 (19.4%) and 117 of 955 on the
opponent's turn (12.3%). With action-type stratification, castable-pass
retention still varied by phase. Under global selection, own-turn 0.50
kept 25.4% of the Main 1 opportunities and 10.9% on the opponent's turn.
Phase-segment 0.70 kept 16.6% and 21.8% respectively.

### Advantage scales

The 2026-12-03 fork direction specifies the reported Phase 0d ratios for
this parent in `ADVANTAGE_SCALES`. The Phase 0d raw output is unavailable.
The 16,384-row replay measured the ratio of mean absolute decision-0.50
advantage to mean absolute advantage for each trace on the same rows kept
by the decision-0.50 filter.

| Trace | Declared (Phase 0d) | Recorded replay | Declared vs. recorded |
| --- | ---: | ---: | ---: |
| own-turn-0.00 | 0.7478 | 0.8065 | −7.3% |
| own-turn-0.10 | 0.7291 | 0.7922 | −8.0% |
| own-turn-0.30 | 0.6808 | 0.7552 | −9.9% |
| own-turn-0.50 | 0.6122 | 0.7033 | −13.0% |
| phase-segment-0.70 | 0.7166 | 0.7836 | −8.6% |

### Paired branch probe

The completed Phase 0c summary records MLX bf16 on MPS with the same raw
checkpoint and held-out TLA/FDN pools. All 1,920 pairs completed across 120
roots, with 40 roots per timing bucket. The retained
`manabot.h100-training/scratch/phase0c-655-u400/summary.json` has SHA-256
`d8c62728a7cba5f6fe332706e4b5e70f0817da441aa64c97bb6a411dca3a385e`.

Set `CHECKPOINT` to the local raw policy. This command uses the settings
recovered from the summary.

```sh
uv run --extra artifacts --extra mlx python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint "$CHECKPOINT" \
  --population tla-fdn --backend mlx --device mps --precision bf16 \
  --streams 16 --seed 67901 --roots 120 --rollouts 16 \
  --out-dir evidence/branch-probe
```

| Timing | Roots | Pairs | Q(cast) − Q(pass) | Paired SE | Win delta (pp) | Paired SE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main 1 | 40 | 640 | +0.0156 | 0.0566 | +0.78 | 2.83 |
| Main 2 | 40 | 640 | -0.0313 | 0.0331 | -1.56 | 1.66 |
| Opponent turn | 40 | 640 | -0.0906 | 0.0297 | -4.53 | 1.48 |
| Overall | 120 | 1,920 | -0.0354 | 0.0241 | -1.77 | 1.21 |

Estimator errors are in signed outcome units. Bias squared, variance and
MSE use squared units and pool the cast and pass branches.

| Trace | Bias | Bias squared | Variance | MSE | Sign agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| decision-0.50 | -0.0212 | 0.1197 | 0.0036 | 0.1232 | 35.8% |
| decision-0.85 | -0.0225 | 0.0846 | 0.0136 | 0.0982 | 34.2% |
| game-turn-0.50 | -0.0274 | 0.0741 | 0.0235 | 0.0976 | 35.8% |
| game-turn-0.70 | -0.0220 | 0.0515 | 0.0419 | 0.0934 | 41.7% |
| non-pass-0.50 | -0.0198 | 0.1053 | 0.0085 | 0.1138 | 35.0% |
| own-turn-0.00 | -0.0328 | 0.0898 | 0.0219 | 0.1117 | 40.8% |
| own-turn-0.10 | -0.0313 | 0.0837 | 0.0228 | 0.1065 | 40.0% |
| own-turn-0.30 | -0.0274 | 0.0695 | 0.0282 | 0.0977 | 39.2% |
| own-turn-0.50 | -0.0220 | 0.0516 | 0.0431 | 0.0947 | 41.7% |
| phase-segment-0.50 | -0.0277 | 0.0896 | 0.0117 | 0.1013 | 33.3% |
| phase-segment-0.70 | -0.0237 | 0.0707 | 0.0204 | 0.0911 | 35.0% |

Phase-segment 0.70 had the lowest pooled MSE, 0.0911 versus 0.1232 for
decision 0.50. Own-turn 0.50 and game-turn 0.70 tied for the highest sign
agreement, 41.7% versus 35.8%, with about 57% lower squared bias. Main 1
and Main 2 estimates were each within one paired standard error of zero.
The sample distinguishes estimator trade-offs on these roots. The forked
training comparison is needed to measure the effect on learned play.

The separate 500-root attempt last reported progress at 05:54 PST on
December 4 and had no recovered summary when SSH stopped responding.
