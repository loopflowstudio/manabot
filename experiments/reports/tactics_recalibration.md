# 91-position TLA tactics recalibration, 38-basic shell ablation, and non-land-draw probe

Does the full 91-position TLA tactics suite (`subset="tla"`: 81 public-information positions across 10 categories plus 10 `playing_around` hidden-hand positions), scored against the current plan-free concealing villain, rank the retained closed-decklist `tla_trophies_colab_500k_v2` raw checkpoints (`w64` and `w160l8`, training seed `40902`, updates `0, 100, 200, 400, 700, 1000, 1500, 2000`) in the same order as their recorded held-out full-game win rates against the heuristic ([held-out progression](tla_trophies_colab.md#full-checkpoint-progression-u0u2000)), and do the authored 38-basic hero deck shells explain `w64`'s flat tactics curve in the frozen 40-position `tla-launch` calibration ([earlier calibration](tactics_win_or_lose_calibration.md): `w64` ρ = 0.295, `w160l8` ρ = 0.667)? We compare every checkpoint at identical update numbers (`u0–u2000`, CPU float32 Torch, greedy argmax, closed decklists, single training seed `40902` per size) across paired positions under two decklist conditions: the unmodified admitted 91-position suite (`38-basic`, suite identity `5ee4da047fadde9098c377111129998de84bf55d075e939b84506f8045726bbb`, `admitted.json` SHA-256 `1c60dd92d4d30fa54f16b10c1a487b7361a7fc853e556994d73d3fef88c7c13c`) versus a paired `tla-shell` control that replaces hero's excess basic lands (17–21 copies) with non-overlapping spells from real 17Lands TLA trophy decks (`experiments/regimes/tla-frontier-c5fba4-w64.json`) parked on `library_bottom` so board state, hand, prelude, draws through `win_by`, villain worlds, and forced-win lines stay identical while only hero's observed `main_counts` decklist tokens move in-distribution. Alongside those two arms and a policy × category heat matrix (`random`, `heuristic`, and all 16 checkpoints), we close the single-world non-land-draw probe from the MTG-535 concept review by substituting every legal TLA Limited card outside villain's deck (347-card pool) into villain's unseen card on all 36 draw-capable single-world TLA positions (14 prelude-draw `root_hand` positions with the candidate parked on `library_bottom` during prelude to eliminate the 592 previously unmeasured pairs, plus 22 `later_draw` positions with `win_by > turn`) at the full 200,000-node admission budget. The strongest confounds are that only one training seed (`40902`) exists per model size (instrument calibration along two frozen trajectories, not a multi-seed method claim), injected Turn-1 boards with empty graveyards remain out-of-distribution even after fixing `main_counts`, and discrete flips on 1–2 positions can reorder nearby late updates whose held-out heuristic win rates sit within 1–3 percentage points. The cost cap is **USD 0** (local CPU, `workers=4`, expected wall time < 5 min, expected peak RSS < 2 GiB using retained R2 checkpoints). Our expectation — without setting a pre-run verdict bar — is that expanding from 40 imbalanced positions to all 91 balanced TLA positions reduces count noise and nudges `w160l8` rank correlation modestly above `0.667` with update 0 strictly last in both sizes; if hero's 38-basic `main_counts` shell is a major driver of `w64`'s flat curve, `tla-shell` should lift `w64`'s late-update solve rate and rank correlation noticeably relative to `38-basic`, whereas flat `w64` scores under `tla-shell` will rule out decklist shells as the primary cause; and the non-land-draw probe should find zero or near-zero trap reversals across the 14 `root_hand` positions while clarifying whether Turn-2 draws on the 22 `later_draw` positions introduce any unlisted-card trap reversals.

## Etude template wiring status (Scope 1 & 2)

`loopflowstudio/etude` PR #170 (`ed189b31`, Task `34651b`: `etude.Scenarios`, `etude.Scenario`, and `etude.report.Scorecard` on `Environment` / `Report`) merged after `v0.5.3` and shipped only in **`etude-sdk==0.6.0`**. `manabot` is currently locked to `etude-sdk==0.5.1` (`pyproject.toml`, `uv.lock`), and upgrading to `0.6.0` is a separate repository-wide `infra` migration (removing `launcher.sqlite`, `etude.controller.*`, `etude.eval.resources`, `etude-sdk[s3]`, and `etude-sdk[eval]` in favor of Etude Server). Per experiment discipline (*keep reusable `manabot/` and `infra` prerequisites separate from experiment runs*), the `etude-sdk>=0.6.0` upgrade and reusable `manabot/eval/tactics_eval.py` wiring into the standing TLA template (`experiments/tla_trial_template.py` / `manabot/eval/tla_control.py`, superseding legacy frozen `experiments/tla_frontier.py`) are deferred to follow that `infra` upgrade PR; this experiment completes the standalone policy × category tactics heat matrix (`manabot.tactics.matrix`) and the full 91-position TLA recalibration, shell ablation, and non-land-draw probe.

## Planned commands (`experiment-run`)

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
