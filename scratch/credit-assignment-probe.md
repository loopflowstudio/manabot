# Phase 0 credit-assignment probe

Source `72034f24f17eb5b0b674767c4d212910601fb27f`. The raw u400 policy from `tla_fdn_champion/w384l8@65501` matched SHA-256 `d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f`. Both probes use the held-out TLA/FDN corpora, Python 3.13.14 and MLX 0.32.4 bf16 on owned `mini-r2` (`mini-heart.local`). The staged source, native extension and inputs are under `/private/tmp/mtg679-72034f24.Ecne7EAL` on the mini. The native extension matches SHA-256 `b6688a13d11537c2e10cd50840625bb395d84695077d970c958a94ffeb64912e`. Set `PYTHONPATH=.` there and use its `.venv/bin/python` for the commands below.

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

The global decision-0.50 filter retained 11.9% of passes and 38.4% of casts. It kept 83 of 535 Main 1 passes with a spell castable (15.5%), 36 of 186 Main 2 passes (19.4%), and 117 of 955 opponent-turn passes (12.3%). Action-type stratification brought the overall pass and cast rates to 25.0% each, while castable-pass retention still varied by phase. Under global selection, own-turn 0.50 kept 25.4% of the Main 1 opportunities and 10.9% on the opponent's turn. Phase-segment 0.70 kept 16.6% and 21.8% respectively. The trace and filter choices change which decisions get trained. Whether those changes improve agreement with continuation outcomes remains open until the branch run.

## Paired branch probe

The earlier verified QA sample had 12 roots and 48 complete pairs. The reported 120-root follow-up has no raw output in this checkout.

```sh
.venv/bin/python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint .runs/qa679/parent/00000400-raw.safetensors \
  --population tla-fdn --backend mlx --device mps --precision bf16 \
  --streams 32 --roots 500 --rollouts 16 --seed 67901 --out-dir evidence/branch-probe
```

The full run started at 11:49 PST on December 3. At the last reachable check at 05:54 PST on December 4, the process was active after 18 hours and 4 minutes and had yet to write `summary.json`. At 06:03 PST the original SSH connection timed out. Subsequent SSH checks over LAN IPv4 and IPv6 failed, and the mini was offline on Tailscale. The local `branch-probe/run.log` contains the connection timeout. Process exit and any remote result after the last reachable check are unknown.

The full-scale branch data are still missing. The filter replay establishes different pass and cast retention under the tested filters. It leaves open whether any trace gives a better cast-versus-pass estimate. Recover `evidence/branch-probe/summary.json` from the staged directory if the run settled. If the process exited and the summary is absent, rerun the command above on the owned mini. Keep #722 in draft pending the phase estimates and all 11 trace comparisons.
