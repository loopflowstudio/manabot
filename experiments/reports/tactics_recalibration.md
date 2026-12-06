# TLA tactics recalibration: 91 positions, deck-shell ablation, non-land-draw probe

Does the full 91-position TLA tactics suite rank training checkpoints in the same order as full games against the heuristic? **For `w160l8`, yes: Spearman ρ = 0.93 (95% position-bootstrap interval 0.52–0.98), up from 0.67 on the 40-position launch roster. For `w64`, no: ρ = 0.01 (−0.25–0.82).** `w64` solves 27–31 of 91 positions at every update from 100 to 2000 while its held-out win rate climbs from 60% to 85%. Its authored 38-basic deck shells do not explain the flat curve: swapping in real 17Lands decklists moved two positions net across all eight `w64` checkpoints and left ρ at 0.01. The non-land-draw probe found zero trap reversals in 12,390 substitutions, so villain's unseen draws are not hiding broken proofs. The whole run cost USD 0 and 208 seconds on a laptop CPU.

## Method

We scored 16 retained raw checkpoints from `tla_trophies_colab_500k_v2` (training seed `40902`; `w64` and `w160l8`; updates 0, 100, 200, 400, 700, 1000, 1500, 2000) plus `random` and `heuristic` baselines on `--subset tla`: 81 public-information positions across ten categories and ten `playing_around` hidden-hand positions, all against the plan-free concealing villain, with closed decklists and greedy argmax on CPU float32 Torch. Each checkpoint's ranking was compared with its recorded held-out win rate against the heuristic ([held-out progression](tla_trophies_colab.md#full-checkpoint-progression-u0u2000)), the same comparison as the [40-position calibration](tactics_win_or_lose_calibration.md).

Two companion measurements ran from the same commit:

- **Deck-shell ablation.** The authored positions give hero a decklist padded to 38 basics, which the closed-decklist observation still exposes through hero's own `main_counts`. The `tla-shell` arm replaces 17–21 excess basics with spells from the best-matching real 17Lands TLA trophy deck, parked at the library bottom so board, hand, draws through `win_by`, villain worlds and seeds stay identical. Encoded observations were diffed on all 91 positions; only the decklist tokens changed.
- **Non-land-draw probe.** On all 36 single-world positions where villain draws (14 with a prelude draw into hand, 22 with a later draw before `win_by`), every legal TLA Limited card absent from villain's deck (347-card pool) replaced the unseen basic, and the solver checked at 200,000 nodes whether the proven winning line breaks while a trap line now wins.

The interval is a 4,000-draw bootstrap over the 91 positions, holding checkpoints fixed. It captures which positions are in the suite, not seed-to-seed training variance; each size has one training seed.

## Results

### Rank agreement with full games

| Model | Positions | ρ (91) | 95% interval | ρ, updates 100–2000 only | ρ (40-position launch) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `w160l8` | 91 | **0.93** | 0.52–0.98 | 0.89 | 0.67 |
| `w64` | 91 | **0.01** | −0.25–0.82 | −0.49 | 0.30 |

Update 0 scored strictly last in both sizes. Split by category set, `w160l8` holds up on both the 81 public-information positions (ρ 0.93) and the ten `playing_around` positions (0.88). `w64` reaches 0.20 and 0.08. Pooling all 16 checkpoints gives ρ 0.63, and 0.46 without update 0. At matched updates the suite does separate the sizes: at update 2000 `w160l8` solves 41 of 91 to `w64`'s 29, matching the 89.0% vs 84.7% held-out order.

### Per checkpoint, both deck shells

| Model | Update | 38-basic shell | 17Lands shell | Δ (points) | Held-out vs heuristic |
| --- | ---: | ---: | ---: | ---: | ---: |
| w160l8 | 0 | 0/91 | 0/91 | +0.0 | 10.9% |
| w160l8 | 100 | 23/91 | 23/91 | +0.0 | 60.9% |
| w160l8 | 200 | 26/91 | 26/91 | +0.0 | 73.4% |
| w160l8 | 400 | 28/91 | 28/91 | +0.0 | 79.7% |
| w160l8 | 700 | 36/91 | 36/91 | +0.0 | 83.9% |
| w160l8 | 1000 | 29/91 | 29/91 | +0.0 | 87.8% |
| w160l8 | 1500 | 32/91 | 33/91 | +1.1 | 88.4% |
| w160l8 | 2000 | 41/91 | 39/91 | −2.2 | 89.0% |
| w64 | 0 | 9/91 | 8/91 | −1.1 | 9.4% |
| w64 | 100 | 31/91 | 31/91 | +0.0 | 60.2% |
| w64 | 200 | 29/91 | 29/91 | +0.0 | 68.0% |
| w64 | 400 | 31/91 | 31/91 | +0.0 | 72.7% |
| w64 | 700 | 27/91 | 29/91 | +2.2 | 77.2% |
| w64 | 1000 | 30/91 | 30/91 | +0.0 | 80.1% |
| w64 | 1500 | 28/91 | 29/91 | +1.1 | 83.4% |
| w64 | 2000 | 29/91 | 29/91 | +0.0 | 84.7% |

Across 1,456 paired position scores, the realistic shell gained 7 positions and lost 6. Sixteen checkpoint-position root actions changed. `w64`'s ρ went from 0.012 to 0.013. The heuristic solves 47 of 91 (52%), more than any checkpoint, even though every checkpoint from update 100 on beats it in full games.

### Category heat matrix (38-basic shell)

`w64`'s plateau is broad, not one weak category: from update 100 on, no category moves by more than three positions (`playing_around` ranges 2–5 of 10; most stay within one). `w160l8`'s late gains come mostly from blocking (3/8 → 8/8), sequencing (3 → 6 of 10) and lethal (4/14 at updates 200–700, 6/14 at 2000). Neither size solves more than 2 of 8 `combat_tricks` or 1 of 3 `stack` and `holding_up` positions at any update. The full matrix, including `random` and `heuristic` rows, is in `matrix-38basic/report.md` and `matrix.html` in the published data.

### Non-land draws

| Draw kind | Positions | Pairs | Still wins | Win broken, no trap wins | Trap reversals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prelude draw into hand | 14 | 4,819 | 4,801 | 18 | 0 |
| Later draw before `win_by` | 22 | 7,571 | 7,558 | 13 | 0 |

Zero errors and zero node-limit stops. The 31 broken wins sit on seven positions, almost all burn (Lightning Bolt, Lightning Strike, The Last Agni Kai, Searing Blood) killing a key creature. In those worlds no line wins, so the position's intended answer still dominates the trap. The 592 prelude pairs that MTG-535 could not measure are now all covered.

## What the results support

1. **The 91-position suite is a usable training-progress signal for `w160l8`-class models.** Going from 40 to 91 positions lifted ρ from 0.67 to 0.93. The interval's lower end (0.52) still clears zero comfortably.
2. **It is blind to whatever `w64` improves after update 100.** That is not a decklist artifact: the shell ablation rules out the most specific out-of-distribution explanation we had. The likelier reading is that `w64`'s later full-game gains come from things the suite does not test, such as mana development, tempo, long-game card selection and avoiding blunders across many turns. Another possibility is that the smaller model plateaus on single-decision tactics and wins through the rest of the game. Both readings say tactics solve rate alone will not rank small-model checkpoints.
3. **The suite's single-world proofs hold up against the format's non-land cards.** No proof flips to favoring a trap on any of the 36 draw-capable positions.

## Recommendation

- **Use `--subset tla` (91 positions) as the tactics instrument for TLA checkpoints, and read it per category alongside paired tournaments rather than as a scalar ranking.** The 40-position launch roster stays only for reproducing the earlier calibration. `docs/evaluation.md` now points at this result.
- **Keep the authored 38-basic shells.** The realistic shell changes nothing measurable, and the authored decks are simpler to admit and audit. No change to the admitted suite.
- **Keep the admission probe as it is.** It needs no later-draw extension. The full later-draw sweep found nothing, so the extra admission cost would buy no protection.
- **Wire the heat matrix into the TLA trial template once Manabot moves to `etude-sdk>=0.6.0`.** `etude.Scenarios` and `etude.report.Scorecard` shipped only in 0.6.0 ([Etude PR #170](https://github.com/loopflowstudio/etude/pull/170)). This branch still pins 0.5.1, and the upgrade is a repository-wide infrastructure migration that does not belong in an experiment PR. When it lands, `manabot/eval/tla_control.py` (which backs `experiments/tla_trial_template.py`) should schedule `subset="tla"` scoring at each evaluated checkpoint and declare one `Scorecard` panel of checkpoint × category. Until then, `python -m manabot.tactics matrix` produces the same matrix by hand.

## Caveats

- One training seed per size. This calibrates the instrument along two frozen trajectories. It is not a multi-seed claim about model sizes.
- The bootstrap interval only resamples positions. With eight checkpoints and late held-out win rates 1–3 points apart, one or two flipped positions can reorder neighbors. `w160l8` update 1000 (29/91) below update 700 (36/91) is such a case.
- Injected turn-one boards with empty graveyards are still out of distribution after fixing the decklist tokens.
- The held-out win rates come from the earlier tournament against the heuristic, not from a new paired run.

## Appendix: committed question and expectation

Committed at `dc7ef60cfb` before scoring:

> Does the full 91-position TLA tactics suite (`subset="tla"`: 81 public-information positions across 10 categories plus 10 `playing_around` hidden-hand positions), scored against the current plan-free concealing villain, rank the retained closed-decklist `tla_trophies_colab_500k_v2` raw checkpoints (`w64` and `w160l8`, training seed `40902`, updates `0, 100, 200, 400, 700, 1000, 1500, 2000`) in the same order as their recorded held-out full-game win rates against the heuristic ([held-out progression](tla_trophies_colab.md#full-checkpoint-progression-u0u2000)), and do the authored 38-basic hero deck shells explain `w64`'s flat tactics curve in the frozen 40-position `tla-launch` calibration ([earlier calibration](tactics_win_or_lose_calibration.md): `w64` ρ = 0.295, `w160l8` ρ = 0.667)? We compare every checkpoint at identical update numbers (`u0–u2000`, CPU float32 Torch, greedy argmax, closed decklists, single training seed `40902` per size) across paired positions under two decklist conditions: the unmodified admitted 91-position suite (`38-basic`, suite identity `5ee4da047fadde9098c377111129998de84bf55d075e939b84506f8045726bbb`, `admitted.json` SHA-256 `1c60dd92d4d30fa54f16b10c1a487b7361a7fc853e556994d73d3fef88c7c13c`) versus a paired `tla-shell` control that replaces hero's excess basic lands (17–21 copies) with non-overlapping spells from real 17Lands TLA trophy decks (`experiments/regimes/tla-frontier-c5fba4-w64.json`) parked on `library_bottom` so board state, hand, prelude, draws through `win_by`, villain worlds, and forced-win lines stay identical while only hero's observed `main_counts` decklist tokens move in-distribution. Alongside those two arms and a policy × category heat matrix (`random`, `heuristic`, and all 16 checkpoints), we close the single-world non-land-draw probe from the MTG-535 concept review by substituting every legal TLA Limited card outside villain's deck (347-card pool) into villain's unseen card on all 36 draw-capable single-world TLA positions (14 prelude-draw `root_hand` positions with the candidate parked on `library_bottom` during prelude to eliminate the 592 previously unmeasured pairs, plus 22 `later_draw` positions with `win_by > turn`) at the full 200,000-node admission budget. The strongest confounds are that only one training seed (`40902`) exists per model size (instrument calibration along two frozen trajectories, not a multi-seed method claim), injected Turn-1 boards with empty graveyards remain out-of-distribution even after fixing `main_counts`, and discrete flips on 1–2 positions can reorder nearby late updates whose held-out heuristic win rates sit within 1–3 percentage points. The cost cap is **USD 0** (local CPU, `workers=4`, expected wall time < 5 min, expected peak RSS < 2 GiB using retained R2 checkpoints). Our expectation — without setting a pre-run verdict bar — is that expanding from 40 imbalanced positions to all 91 balanced TLA positions reduces count noise and nudges `w160l8` rank correlation modestly above `0.667` with update 0 strictly last in both sizes; if hero's 38-basic `main_counts` shell is a major driver of `w64`'s flat curve, `tla-shell` should lift `w64`'s late-update solve rate and rank correlation noticeably relative to `38-basic`, whereas flat `w64` scores under `tla-shell` will rule out decklist shells as the primary cause; and the non-land-draw probe should find zero or near-zero trap reversals across the 14 `root_hand` positions while clarifying whether Turn-2 draws on the 22 `later_draw` positions introduce any unlisted-card trap reversals.

## Appendix: Etude template wiring status at commit time

`loopflowstudio/etude` PR #170 (`ed189b31`, Task `34651b`: `etude.Scenarios`, `etude.Scenario`, and `etude.report.Scorecard` on `Environment` / `Report`) merged after `v0.5.3` and shipped only in **`etude-sdk==0.6.0`**. `manabot` is currently locked to `etude-sdk==0.5.1` (`pyproject.toml`, `uv.lock`), and upgrading to `0.6.0` is a separate repository-wide `infra` migration (removing `launcher.sqlite`, `etude.controller.*`, `etude.eval.resources`, `etude-sdk[s3]`, and `etude-sdk[eval]` in favor of Etude Server). Per experiment discipline (*keep reusable `manabot/` and `infra` prerequisites separate from experiment runs*), the `etude-sdk>=0.6.0` upgrade and reusable `manabot/eval/tactics_eval.py` wiring into the standing TLA template (`experiments/tla_trial_template.py` / `manabot/eval/tla_control.py`, superseding legacy frozen `experiments/tla_frontier.py`) are deferred to follow that `infra` upgrade PR; this experiment completes the standalone policy × category tactics heat matrix (`manabot.tactics.matrix`) and the full 91-position TLA recalibration, shell ablation, and non-land-draw probe.

## Appendix: commands

1. Fetch the 16 retained Colab checkpoints and cohort map (skipping any already cached):

```sh
doppler run -p manabot -c prd -- \
  uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg535/tactics-calibration
mkdir -p .runs/tactics-calibration
cp experiments/data/mtg535/tactics-calibration/checkpoints.json .runs/tactics-calibration/

for model in w64 w160l8; do
  directory=".runs/tactics-calibration/checkpoints/$model"
  mkdir -p "$directory"
  for update in 0 100 200 400 700 1000 1500 2000; do
    file=$(printf '%08d-raw.safetensors' "$update")
    if [ ! -f "$directory/$file" ]; then
      doppler run -p manabot -c prd -- \
        uv run --extra reports etude fetch "tla_trophies_colab_500k_v2/$model@40902" \
        "policies/$file" "$directory"
    fi
  done
done
```

2. Run all three evaluations (91-position recalibration + heat matrix, paired 38-basic vs realistic 17Lands `tla-shell` ablation, and 36-position single-world non-land-draw probe):

```sh
uv run --no-sync python -m experiments.tactics_recalibration all \
  --checkpoints .runs/tactics-calibration/checkpoints.json \
  --out .runs/mtg-680-recalibration --workers 4
```

The bootstrap intervals and pooled correlations above were computed from the published `matrix-38basic/results.json` (per-position `solved` per checkpoint) and the held-out rates in `summary.json`.

## Appendix: execution record

- **Committed revision:** `dc7ef60cfbfa88a7c6f02f2c4f1c165c774cc09b`
- **Etude run ID:** None (local CPU run on Apple M4 Max, 128 GiB host RAM; no Etude rental created or used)
- **Launcher / compute cost:** USD 0.00 (cap USD 0.00)
- **Wall time and peak memory:** 208.22 s wall time (54.47 s recalibration + heat matrix, ~41 s shell ablation, 112.56 s non-land-draw probe), peak RSS 2.05 GiB (`2,197,487,616` bytes) across `workers=4` (`torch` CPU float32).
- **Coverage:**
  - `matrix-38basic` / `calibration-38basic`: 18 policies (`random`, `heuristic`, 8 `w160l8`, 8 `w64`) × 91 positions = 1,638 position scores, 4,459 deals, **0 failed**.
  - `matrix-tla-shell` / `calibration-tla-shell`: 16 checkpoints × 91 positions = 1,456 position scores, 1,456 deals, **0 failed**, 0 seed changes, `decklists`-only encoded-observation diff verified on all 91 positions.
  - `non_land_probe`: 12,390 / 12,390 pairs across all 36 draw-capable single-world TLA positions (14 `root_hand`: 4,819 pairs; 22 `later_draw`: 7,571 pairs; 45 no-draw single-world positions skipped) at `NODE_LIMIT=200,000`, **0 errors**, **0 node limits**, **0 trap reversals** (31 `win_broken_no_trap_wins` across 7 positions).
- **Published evidence:** 14 files published via `manabot.data publish` under `experiments/data/mtg680/tactics-recalibration/` and recorded in [data.manifest.json](../data.manifest.json) (`summary.json` SHA-256 `1b846fdb3ab5f94a9c7683704c532ddacd7f0cc790e6d5b1b7a61d6c5f96357e`, `matrix-38basic/results.json` SHA-256 `6ad815b5aab6a577ce8a6d46b03381e3fecf4da8c9da3e451d8cb5211081930b`, `shell_ablation.json` SHA-256 `79f1b09fec9413c084a6f2f50b426ce18b2f90fe5fa549db14bcd25245d0fad4`, `non_land_probe.json` SHA-256 `5346fca911a2300ebbf4a5bb0e234858ae34b66ff2fea941bb91fac4e7144d86`).

### Operational notes

- 2026-12-06: Checkpoint retrieval used the host `etude` CLI (`etude-sdk 0.5.3`) instead of the repo venv's `etude-sdk 0.5.1` because `~/.etude/launcher.sqlite` requires `etude >= 0.5.3`; all 16 retained `tla_trophies_colab_500k_v2` checkpoints passed digest verification.
- 2026-12-06: Fixed `shell_score_worker` IPC pickling (`7b89d21a2e`: send plain tuple payloads instead of `__main__.ShellVariant`), `summarize_shell_comparison` root-action comparison (`9d941fc9c5`: compare `PlayedAction` semantic fields instead of missing `.label`), and suspended-choice `root_hand` prelude roots (`dc7ef60cfb`: swap hand card at the priority decision before `prelude[-1]` on `combat_tricks/untap_for_a_second_block`), then ran `experiments.tactics_recalibration all` end-to-end from `dc7ef60cfb` with exit code 0.
