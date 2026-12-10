# TLA win-or-lose tactics calibration

Does the 40-position TLA launch suite rank the retained raw checkpoints in the same order as held-out tournament win rates against the heuristic? Across eight updates (0, 100, 200, 400, 700, 1000, 1500, 2000) from training seed 40902 per model size, the prediction is Spearman ρ ≥ 0.8 within each of `w64` and `w160l8`, with update 0 strictly last in both sizes. A ρ < 0.6 in either size or update 0 tying or beating any later update refutes the prediction. The cost cap is USD 0 using local CPU and retained checkpoints. The launch suite identity is `23be7d5633f8b892f8abea63ca8fd312994d2bcd3f4c20088a833bec797898a4` and the SHA-256 of `admitted.json` is `8c29924e971f2ad4e07e0bc7b87493550d80a1456a208ecb3369e9d3a72e4ba3`.

## Result

2026-12-01. The recorded tactics scores used closed decklists. The retained Colab cohort also trained with closed decklists, inherited from the trophy training settings at `82c5d1d1b7cf`.

The calibration refuted the declared prediction.

| Model | Spearman ρ | Update 0 strictly last | Result |
| --- | ---: | --- | --- |
| `w160l8` | 0.667 | Yes | Below prediction |
| `w64` | 0.295 | Yes | Refuted |

| Update | `w64` tactics | `w64` vs heuristic | `w160l8` tactics | `w160l8` vs heuristic |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4/40 (10.0%) | 9.4% | 0/40 (0.0%) | 10.9% |
| 100 | 20/40 (50.0%) | 60.2% | 15/40 (37.5%) | 60.9% |
| 200 | 17/40 (42.5%) | 68.0% | 14/40 (35.0%) | 73.4% |
| 400 | 20/40 (50.0%) | 72.7% | 11/40 (27.5%) | 79.7% |
| 700 | 17/40 (42.5%) | 77.2% | 18/40 (45.0%) | 83.9% |
| 1000 | 19/40 (47.5%) | 80.1% | 13/40 (32.5%) | 87.8% |
| 1500 | 20/40 (50.0%) | 83.4% | 17/40 (42.5%) | 88.4% |
| 2000 | 18/40 (45.0%) | 84.7% | 20/40 (50.0%) | 89.0% |

Each position contributes one solve or miss. The launch corpus has 14 lethal
positions and eight sequencing positions. Blocking and holding up mana have
one position each, so those categories give individual diagnostics.
Use paired tournaments for promotion decisions.
[Held-out tournament results](tla_trophies_colab.md#full-checkpoint-progression-u0u2000).

## Evidence and reproduction

The positions and scoring code ran from
`7c3a0c93e8cd3c94fa59058d214bc32cdf13bc13`. The 16 checkpoints completed
all 40 positions with zero technical failures. Each checkpoint SHA-256 matched
the earlier calibration. The four-worker run used an Apple M4 Max CPU and
took 475.45 seconds wall time. Rented compute cost USD 0.

Two consecutive four-worker `score` runs on the retained `w160l8` update-2000
checkpoint took 64.03 and 14.56 seconds. Their JSON and Markdown
matched byte for byte, and both solved 20 of 40.

The frozen sweep note calls the Inspector's damage the last point. The
Raider and Boulder already deal six, and the Inspector adds one before
combat. The proof and score use the native game outcome.

The action-level results have SHA-256 `39c060741085574bd16527716d6650cbbaecd392812df26c6b0e551daf191cca`.
[Experiment data manifest](../data.manifest.json).

Use the cohort map and checkpoint cache from the earlier calibration.
[Checkpoint retrieval commands](tactics_calibration.md#evidence-and-reproduction).

```sh
uv run python -m manabot.tactics calibrate \
  --checkpoints .runs/tactics-calibration/checkpoints.json \
  --subset tla --workers 4 \
  --out experiments/data/mtg535/tactics-win-or-lose-calibration
```

2026-11-30: `--subset tla` now selects every TLA-legal position (81 of 105);
this roster is `--subset tla-launch`, so the command above reads
`--subset tla-launch` at later revisions. These scores used a scoring villain
that played native action index 0 whenever the hero still had a forced win,
which could tap its own attacker. Later revisions play the authored threat, so
these scores are not comparable to theirs. On the retained `w160l8`
update-2000 checkpoint, the full 105-position suite went from 41 to 42 solved,
with no solve lost.

2026-11-30: The 42nd solve above was false. That villain replayed the authored
`win` line's villain moves, which admission never requires to threaten; on
`race/vigilant_flyer_pays_for_a_clock` it spared Momo instead of attacking with
the Cat-Owl. The scoring villain now chooses from the current state alone
(proved refutation, else a reply a passive hero cannot beat, else the
heuristic). Re-admission moved four random counts and no heuristic count. Two
consecutive four-worker scores of all 105 positions on the same checkpoint
solved 41, matched byte for byte, and took 2.50 and 2.95 seconds wall time with
one inference scope per checkpoint.
