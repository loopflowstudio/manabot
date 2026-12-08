# Native heuristic attack planning and timing

Do attack planning, printed combat-trigger accounting, or waiting for better
spell windows improve native heuristic play against `native-v4`? The training
screen runs each of the eleven candidate rules against all-off on 471 TLA and
471 FDN trophy-pool deals per rule. Each four-game deal crosses decks and seats
with closed decklists and the first 64 actions. Any selected combination gets a
separate held-out comparison. Intervals resample whole deals and are conditional
on these pools. Head-to-head gains need not generalize to trained policies or
Forge. The games run serially on local CPU through the Rust `bench_heuristic`
example, with a compute budget of USD 0.

## Training results

Keeping mana open for a payable reactive spell was the only lever whose
95% interval was entirely above 50% in either format. It scored 50.96%
on TLA and 49.79% on FDN, where the interval included 50%. Freeze
`open_mana` alone for the held-out comparison. These scores come from
screening eleven levers on the same training deals. Strength still
needs confirmation on both held-out formats.

| Lever | TLA score (95% interval) | FDN score (95% interval) |
| --- | ---: | ---: |
| `reply_losses` | 50.05% (49.10%–51.01%) | 50.37% (49.42%–51.33%) |
| `attack_ties` | 50.21% (49.89%–50.58%) | 49.84% (49.63%–50.05%) |
| `wide_search` | 49.52% (49.04%–50.00%) | 49.73% (49.20%–50.27%) |
| `combat_triggers` | 49.95% (49.84%–50.00%) | 50.27% (50.00%–50.58%) |
| `trick_timing` | 49.84% (49.15%–50.53%) | 50.00% (49.68%–50.32%) |
| `removal_timing` | 48.62% (47.51%–49.73%) | 50.00% (48.89%–51.11%) |
| `own_end_step` | 50.00% (50.00%–50.00%) | 50.05% (50.00%–50.16%) |
| `sweeper_patience` | 49.95% (49.84%–50.00%) | 50.05% (50.00%–50.16%) |
| `flash_ambush` | 49.47% (48.67%–50.21%) | 50.16% (49.36%–50.96%) |
| `open_mana` | 50.96% (50.11%–51.75%) | 49.79% (49.04%–50.58%) |
| `doomed_sacrifice` | 50.00% (50.00%–50.00%) | 50.00% (50.00%–50.00%) |

On TLA, delaying removal increased the share of spells cast on the
opponent's turn from 3.2% to 6.6%, while scoring 48.62%. Wider attack
search declared fewer offered attackers in both formats, down from
38.87% to 38.49% in TLA and from 46.41% to 45.81% in FDN.

The screen completed 41,448 games with zero draws. Each lever saw
888 distinct TLA pools and 907 distinct FDN pools. The release build
at `101961109a` ran on an Apple M4 Max using the corpora in
`experiments/data.manifest.json`. The 128-game pilot peaked at 221 MiB
RSS. The full screen peaked at 297 MiB and took 277 seconds of wall time
across the eleven runs.
