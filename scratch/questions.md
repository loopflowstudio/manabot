# MTG-514 open questions and assumptions

- Assumed a USD 5 L4 rental is fine without asking (MTG-497/506 used the same
  cap; standing guidance covers runs under USD 3–25 with `--max-usd`).
- Apple timings need a quiet M4 Max. Assumed the build measures when the host
  is quiet and otherwise reports L4 only, marking Apple arms pending, rather
  than pausing another Task's run.
- Took the concept review's recommendations headlessly (2026-11-28): measure
  managed first and build waves only if queue wait stays above 15%;
  `agents_for(..., max_batch=)` instead of raising shared `AGENTS*`; CUDA
  precision default by head width. Review at ship.
- Card-evidence gzip level (`manabot/sim/card_evidence.py`): lowering it
  changes new content-addressed blob SHAs (old blobs still verify). Planned
  only if it costs more than 2% of wall; confirm at ship that no cross-revision
  byte comparison depends on it.
- Checked `scripts/public_api.py`: neither `manabot.eval.agents` nor
  `manabot.eval.vector` is in `PUBLIC_MODULES`, so `agents_for` and
  `play_pairings` changes need no `tests/public_api.json` record.
- `eval_throughput --runner managed --slots N` (exposed by `write-docs`):
  Etude spawns game workers that import the `play_many` callback by name, so
  `experiments.tla_trophies.play_many` cannot take a closure. Assumed default
  managed runs pass `experiments.tla_trophies.play_many` directly and
  non-default `--slots` / replay-worker sweeps use an importable callback in
  `experiments.eval_throughput` reading sweep env vars.
- Reported the first-to-last observed peak batch as the steady-state window.
  If the peak is unique or Etude records only direct-inference totals, the
  window is unavailable. Managed CLI runs default to 128 deals, while local
  CLI runs keep 32.
- Used eight slots for the smaller-vector arm so the slot ceiling bound
  below Etude's initial grant of 11 four-leg deals per worker.
- Used gzip levels 6 and 1 to compare a moderate reduction and the fastest
  compression setting against the current level 9 in the same managed run.
- Reused the L4 rental through RunPod's PTY proxy when its stock image needed
  OpenSSH for SCP. The measured source, native build, and SDK came from the
  archived checkout and its lockfile.
- Concept review 2026-11-28 questions taken headlessly: 1a (row-weighted
  mean + p50/p90 replaces peak-to-peak `steady_state`), 2a (keep separate
  arenas; managed builds no local specs), 3a (keep optional `max_batch`,
  document default 32). Review at ship.
