# TLA tactics suite calibration

Does the frozen tactics suite rank checkpoints the way the held-out TLA trophy tournament does? Across eight retained raw checkpoints per model size (`w64` and `w160l8`, seed 40902, at updates 0, 100, 200, 400, 700, 1000, 1500, and 2000), the prediction is Spearman ρ ≥ 0.8 within each size between overall tactics solve rate and the recorded win rate against the heuristic. A ρ < 0.6 for either size or update 0 failing to rank last in either size refutes the prediction. The cost cap is USD 0 for laptop CPU and R2 reads, with no rented compute. The admitted suite was frozen at `a92ea0bd8529f78e05a37eaea013e884474a33b6c6bab6497074f7c91a859637` before calibration.

## Result

2026-12-01. The recorded tactics scores used closed decklists. The retained Colab cohort also trained with closed decklists, inherited from the trophy training settings at `82c5d1d1b7cf`.

**Calibration failed.** Update 0 had the lowest solve rate in each size.
The `w64` rank correlation was below the refutation threshold. The `w160l8`
correlation fell between the refutation threshold and the prediction.

| Model | Spearman ρ | Update 0 last | Result |
| --- | ---: | --- | --- |
| `w64` | 0.233 | Yes | Refuted |
| `w160l8` | 0.731 | Yes | Below prediction |

| Update | `w64` tactics | `w64` vs heuristic | `w160l8` tactics | `w160l8` vs heuristic |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3/36 (8.3%) | 9.4% | 1/36 (2.8%) | 10.9% |
| 100 | 13/36 (36.1%) | 60.2% | 11/36 (30.6%) | 60.9% |
| 200 | 12/36 (33.3%) | 68.0% | 11/36 (30.6%) | 73.4% |
| 400 | 14/36 (38.9%) | 72.7% | 7/36 (19.4%) | 79.7% |
| 700 | 11/36 (30.6%) | 77.2% | 12/36 (33.3%) | 83.9% |
| 1000 | 13/36 (36.1%) | 80.1% | 8/36 (22.2%) | 87.8% |
| 1500 | 13/36 (36.1%) | 83.4% | 14/36 (38.9%) | 88.4% |
| 2000 | 12/36 (33.3%) | 84.7% | 16/36 (44.4%) | 89.0% |

The `w64` update-400 checkpoint had the highest tactics score in its group.
Its tournament win rate was 12.0 percentage points below update 2000. At
update 2000, `w160l8` led on tactics (16/36 against 12/36), on win rate against
the heuristic (89.0% against 84.7%), and in the direct matchup against `w64`
(61.2% over 639 games). The suite remains uncalibrated for ranking checkpoints.
[Held-out tournament results](tla_trophies_colab.md#full-checkpoint-progression-u0u2000)

## Evidence and reproduction

The calibration ran on scoring commit `3c7c174b091cfee0fdee5e96da10aba5d77d0fcc`,
with four CPU workers and no rented compute. It took 55.05 seconds wall
time. Each of the 16 checkpoints completed all 36 positions and 120 deals
with no technical failures. Each position contributed equally to the
overall solve rate, averaging over its proved deals first. Spearman ρ used
average ranks for ties and the win rates as recorded in the tournament table.
The suite and admissions are unchanged since the freeze. The SHA-256 of
`admitted.json` is `89b68ca73f64e099ef372baf44810684910865d1ba81bdb6717d95e010a42157`.

The checkpoint map and full action-level results, including SHA-256 for
each checkpoint, are recorded under `experiments/data/mtg535/tactics-calibration/`.
[Experiment data manifest](../data.manifest.json)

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
    doppler run -p manabot -c prd -- \
      uv run --extra reports etude fetch "tla_trophies_colab_500k_v2/$model@40902" \
      "policies/$file" "$directory"
  done
done

uv run python -m manabot.tactics calibrate \
  --checkpoints .runs/tactics-calibration/checkpoints.json \
  --out .runs/tactics-calibration/score --workers 4
```
