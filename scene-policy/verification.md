# Hosted Scene verification

The public checkpoint SHA-256 is
`2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8` and
the byte count is 76,535,328. Staging retained the prior
`tla-trophies-tau-x2-1000` entry and `tla-trophies-v2` deck pool byte for
byte at the JSON entry level.

## Staged catalog

`play_smoke.py` drives the `managym play` launch over `/ws/play`, submits
human choices, and reads the recorded opponent decisions. The checkout used
a debug extension and the published 0.3.3 static UI mount.

| Client and backend | Cold opening | Human commands | Opponent decisions |
| --- | ---: | ---: | ---: |
| Checkout, MLX | 22.48 s | 16 | 32 |
| Checkout, Torch CPU | 8.08 s | 16 | 32 |
| PyPI 0.3.3, MLX | 20.19 s | 16 | 32 |
| PyPI 0.3.3, Torch CPU | 17.52 s | 16 | 32 |

All four runs verified the Scene cache hash and size. On the checkout, both
warm opponent catalogs selected `manabot` and reported Scene search support.
The 0.3.3 wheel supports raw Scene play and its warm catalogs report Scene
search unavailable.

On the checkout, `--opponent manabot --decklists open --search
'{"rollouts":64,"depth":12}'` settled six human commands and 16 opponent
decisions on each backend. Five decisions per backend hit the rollout target
at depth 12. Trace evaluator identities recorded MLX bf16 and Torch CPU
float32.

For `0.3.0`–`0.3.2`, a cold default launch downloads the checkpoint and
exits with `setup.invalid`. Versions 0.3.0 and 0.3.1 report a v1 versus v11
mismatch. Version 0.3.2 reports that the Scene architecture receipt differs
from its model configuration. A second launch against the warm cache plays
Heuristic. The explicit v11 opponent on each of these releases verified its
own checkpoint and settled 16 human commands.

The first 0.3.3 smoke reports contain a final assertion from a test-harness
filter that confused the descriptor ID with the checkpoint hash. The
corrected warm catalog documents and the trace action counts are in
`wheel-0.3.3-*-warm-catalog.json` and `wheel-0.3.3-*-decisions.json`.

On the checkout, `--opponent search-64` settled six human commands and
recorded ten scored opponent decisions per device. Neither native-search
cache contained the Scene checkpoint. The explicit v11 opponent settled
16 human commands and 34 opponent decisions on each checkout backend.

## Production catalog

The old public bytes matched `index.prev.json` immediately before the
conditional R2 write. The public production catalog now matches
`index.staged.json` byte for byte (SHA-256
`38620330196f1ce3759a917b00dcd1737f8164928881e17520192e13af5e6756`,
ETag `9a0be825b1e25524cc5ef05d138092ce`, public cache lifetime 300 seconds).
It selects `w256l12-p6.2026-12-10@u1500-ema` and retains the v11 entry
and the same deck pool.

With `ACADEMY_POLICIES_URL` unset and fresh caches, checkout MLX and CPU
each completed 16 human commands and 32 opponent decisions. Both independently
verified the checkpoint hash and byte count, and their warm catalogs confirmed
search support. The receipts are `production-{mlx,cpu}-default.log`.
After those checks, staging was removed and verified HTTP 404. The
production catalog was fetched again and still matched the staged bytes.

## Release metadata

The wheel behavior is documented in `12ef50d357`. Version 0.3.4, lockfiles,
and mirrored release notes are in `626f913d3f`. The tagged version check,
lock checks, notes comparison, focused release-tool suite (46 tests), and
public API check passed. The release workflow builds and verifies the
packaged frontend, Python distributions, and clean wheel installs after
PR publication. Tag the merged commit and verify both PyPI releases and
the matching GitHub Release before completing the Work.
