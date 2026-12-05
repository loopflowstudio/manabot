# Ability coverage sweep report

## Baseline (Pass 1, `c805f25dd7`)

`semantic_conformance coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`, debug build, M4 Max:
1,843 cases / 170,964 commands, **0 failures**, `not_run` empty, 108 s wall, 94 MB peak RSS.

Standard rows include reprints (`cards_printed_in`). Computed from the full report with
`.lf/scratch/sweep/per_set.py`; the `fdn` row matches a scoped `--sets fdn` run exactly.

| scope | definitions | resolved/rated | stacked_never_resolved | never_reached | applied |
|---|---|---|---|---|---|
| all | 1911 | 1422/2330 (61.0%) | 3 | 905 | 134/218 |
| vow | 321 | 207/382 (54.2%) | 1 | 174 | 8/31 |
| fra | 285 | 244/386 (63.2%) | 0 | 142 | 34/42 |
| hob | 193 | 161/265 (60.8%) | 0 | 104 | 7/11 |
| tla | 294 | 279/431 (64.7%) | 0 | 152 | 11/21 |
| fdn | 517 | 329/551 (59.7%) | 1 | 221 | 44/65 |
| vow,fra,hob,tla,fdn | 1581 | 1208/1986 (60.8%) | 2 | 776 | 104/170 |

`stacked_never_resolved` (catalog): `rix.fanatical_firebrand` activated 0, `zen.felidar_sovereign` triggered 0
(game-ending resolution attribution, questions.md #4), `vow.lantern_of_the_lost` triggered 0. Triage in Pass 2.
