# Phase 0 credit-assignment probe

Source `72034f24f17eb5b0b674767c4d212910601fb27f`. The raw u400 policy from `tla_fdn_champion/w384l8@65501` matched SHA-256 `d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f`. The filter replay uses the held-out TLA/FDN corpora, Python 3.13.14 and MLX 0.32.4 bf16 on owned `mini-r2` (`mini-heart.local`). The staged source, native extension and inputs are under `/private/tmp/mtg679-72034f24.Ecne7EAL` on the mini. The native extension matches SHA-256 `b6688a13d11537c2e10cd50840625bb395d84695077d970c958a94ffeb64912e`. Set `PYTHONPATH=.` there and use its `.venv/bin/python` for the commands below.

## Filter replay

```sh
.venv/bin/python scripts/credit_assignment_probe.py filter-replay \
  --checkpoint .runs/qa679/parent/00000400-raw.safetensors \
  --population tla-fdn --backend mlx --device mps --precision bf16 \
  --streams 256 --transitions 64 --seed 67901 --out-dir evidence/filter-replay
```

Collected 16,384 rows in 234.36 seconds with a peak memory footprint of 11.52 GB. The batch covers 3,488 observed own-turn rounds with 4.70 decisions per round (10.58 weighted by decision). Batch cuts account for 94.44% of trajectory endings. The held-out corpus has 873 TLA and 1,655 FDN pools. The raw JSON is at `.runs/qa679/mini-r2-full/filter-replay/summary.json` with SHA-256 `d7c4fbbb361312ed21308fe17f4c092b655d511ce8c434821f01870610824380`.

Each filter cell gives the retained percentage of 6,142 sampled priority passes and 2,315 sampled spell casts, in that order.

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

The global decision-0.50 filter retained 11.9% of passes and 38.4% of casts. It kept 83 of 535 Main 1 passes with a spell castable (15.5%), 36 of 186 Main 2 passes (19.4%), and 117 of 955 opponent-turn passes (12.3%). Action-type stratification brought the overall pass and cast rates to 25.0% each, while castable-pass retention still varied by phase. Under global selection, own-turn 0.50 kept 25.4% of the Main 1 opportunities and 10.9% on the opponent's turn. Phase-segment 0.70 kept 16.6% and 21.8% respectively. The trace and filter choices change which decisions get trained. The paired branch probe measures agreement with continuation outcomes separately.

## Paired branch probe

The completed Phase 0c summary contains 120 roots, 40 per timing bucket,
and 16 paired continuations per root. All 1,920 pairs completed. It records
the same pinned raw checkpoint SHA-256, held-out TLA/FDN pools, MLX bf16 on
MPS, 16 streams and seed 67901. The retained
`manabot.h100-training/scratch/phase0c-655-u400/summary.json` has SHA-256
`d8c62728a7cba5f6fe332706e4b5e70f0817da441aa64c97bb6a411dca3a385e`.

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
The December 4 shipping direction uses the completed Phase 0c and filter
replay results for code review.
