# MTG-527 — Move evals to Etude's synchronous `play` / `play_batch` pool

## Outcome

Every Manabot evaluation runs as a plain synchronous function in Etude's
persistent worker pool (Etude PR #161, branch
`jack-heart/e8ab7d-simplify-eval-api`). Each worker loads and caches its own
checkpoints; the `Agents` / `Forward` / `MatchStream` / `play_many` /
`play_scalar` layer is gone, and so is every Manabot shape that only existed to
fit it. An experiment author writes `def play(match)` or
`def play_batch(matches, emit)` and nothing about agents.

This branch stays unmerged while `etude-sdk` resolves from a git branch
("which btw i still dont want to happen until i review"; "Do NOT merge while
pointing at a git branch"). Publishing Etude `v0.5.1` and flipping the pin to
`etude-sdk>=0.5.1` / `==0.5.1` (plus `.github/workflows/release.yml:202`'s
`etude-sdk[eval,s3]==0.5.0`, `scripts/release/validate.py:98`, and
`tests/infra/test_release.py`) is a later step of this Task, after the smoke and
review, not part of the passes below.

## Demo

```bash
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/mtg527/managed-m4-w160 \
  --runner managed --precision bf16 --deals 128 \
  --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
```

No `--device`: the workers must pick MLX from `ETUDE_EVAL_DEVICE=metal` alone.
Etude prints `etude: eval: 2 workers on metal for … (default), 1 bucket, 128
matches`; the summary reports 512 replay-verified games, games/hour, and the
per-worker `BatchReport` aggregates in the same schema as `--runner vector`.

## Findings that shape the plan

- **Lock.** A `[tool.uv.sources]` git source on the branch resolves as
  `etude-sdk v0.5.0`; no version-spec edit is needed for staging. The branch
  head moved from `afe64c66` to `ae1444ff` (one docs commit, "Document eval
  concurrency layers"); lock whatever the branch head is and record the SHA.
- **31,000 games/hour vs the merged pool.** 33,000 is the pre-`--workers`
  independent-process figure (`experiments/reports/eval_throughput.md:112`);
  the merged `--runner vector --workers 2` panel measured 27,181 / 27,584 on a
  loaded host (`:72-74`). Under 31,000, one same-hour `--runner vector
  --workers 2` run is the reference that separates Etude overhead from drift.
- **Smoke shape matches the standalone recipe.** Metal default is 2 workers;
  one checkpoint and one function make one bucket; each worker gets one
  `play_batch` of 64 deals (`etude/eval/schedule.py`, `_WAVE = 64`).
- **Functions cross a process boundary by name.** Workers import the assigned
  function; every `play` / `play_batch`, test fixtures included, must be an
  importable top-level sync `def`. Direct `active.play(...)` in pytest spawns
  real workers.
- **Configured seats arrive as `CheckpointPlayer`s** carrying their config;
  `etude.eval.records.restore` only where an experiment seats its own composed
  record.
- **Scalar evals lose shared inference**: one checkpoint copy per worker,
  matches one at a time. Not measured here.
- **Routing notes for PR #161** (verified by the built-code review):
  `_WAVE = 64` (`etude/eval/schedule.py:138`) drains the vector at each wave
  boundary above `64 × workers` deals; CUDA worker count ignores VRAM
  (`etude/eval/pool.py:90-95` vs `workers.py:55-56`); Apple Silicon always
  opens a metal lane with no CPU-lane override (`etude/eval/resources.py:101`).

## Design (concept review 2026-11-29, recommended options taken)

The review's root finding: the old plan deleted Etude's `Agents` /
`MatchStream` imports but re-implemented their shapes inside Manabot. The
design below drops them instead.

**One forward type.** `agent_loader.load_with_precision` returns
`Logits = Callable[[Prepared[np.ndarray]], np.ndarray]` (already defined at
`agent_loader.py:37`), masking illegal actions once — no `list[object]`
envelope, no single-element wrap/unwrap, no extra `.copy()`. `Sampler`,
`ResidentPolicy`, `PolicyCache` and `eval_precision_profile.py` hold `Logits`.
`ForwardError(checkpoint, message)` lives in `agents.py`, keeping the
`.checkpoint` attribute `tests/eval/test_vector_eval.py:1025` reads; it is
raised outside the `except` block so no traceback pins evicted weights.
Native `AgentError` / `PanicException` stay unwrapped on the scalar path.
`manabot.policy.batching.concatenate` stays for the precision profile's replay.
*Passed over:* re-declaring 0.5.0's `ModelForward` locally (dead multi-request
slicing; `BoundForward` depends on the deleted `rows=` keyword).

**Downward module DAG.** `agent_loader` → `agents` → (`benchmark`, `duel`,
`card_evaluation`) → `pairing` → `vector` → `batch_play` → `workers`.

- `agents.py` owns `CheckpointInputs`, `PolicyCache`, `VerifiedCheckpoint`,
  `ResidentPolicy`, `checkpoint_digest` (moved from `batch_play.py`, replacing
  the duplicate `checkpoint_reader` metadata cache), `Sampler(forward:
  Logits)`, `ScalarSampler(sampler, inputs)` (its duplicate `logits` field
  goes), `build`, `policy_cache(device, capacity)` (moved from `workers.py` so
  direct `play_batch` callers do not import the temporary pool),
  `resident_policies()` and `scalar_players(match)`.
- `resident_policies()` is the one piece of process state: a module-level
  `tuple[EvalTarget, PolicyCache] | None` keyed by the resolved target, so a
  test that switches `MANABOT_EVAL_DEVICE` gets a fresh cache.
- `scalar_players(match)` never touches `resident_policies()` /
  `select_device()` for a code-only match (keeps code-only workers Torch-free,
  `tests/fixtures/evaluation_callbacks.py:118`); for checkpoint seats it reads
  every checkpoint first, then loads each with `active=` the match's keys so
  seat 1's load cannot evict seat 0.
- `pairing.play_pairing` takes `Sequence[GamePlayer]`; its
  `isinstance(agent, ScalarSampler)` duck-typing goes.
- `batch_play.py` keeps `BatchReport` and gains
  `play_deals(matches, emit, spec_for)`: resolve each `PairingSpec` (emit spec
  errors per match), then `play_batch(..., policies=resident_policies())`.
- `workers.py` is only the standalone `--runner vector` pool, with zero
  production eval callers so it deletes cleanly later.
*Passed over:* `resident_policies` / `scalar_players` in `workers.py` — an
import cycle (`benchmark`/`card_evaluation` → `workers` → `pairing` →
`benchmark`/`card_evaluation`) and production evals tied to the temporary pool.

**Synchronous vector runner owns capacity.** `vector.play_pairings(batch:
Sequence[(Match, PairingSpec)], policies: PolicyCache, …)` is a generator that
groups pending deals by `frozenset[PolicyKey]`, respects `policies.capacity`,
sizes the vector from `len(batch)`, runs host admission before
`policies.forward(ref, precision, active=active_keys)`, releases a match's
reservation once its last leg finishes gameplay, and yields `(match, Result)`.
Forwards are called in turn; replay futures are `concurrent.futures` waited
with `FIRST_COMPLETED`. Still Torch-free (`PolicyCache` imports no framework).
Must keep passing `test_five_policies_fit_through_four_resident_slots` and
`test_load_failure_releases_capacity_for_the_waiting_deal` (a failed load is
never held, so the waiting deal is admitted on the next pass). A backend
forward error drops only matches on that `(checkpoint, precision)`, emits their
`ForwardError`, and backfills.
*Passed over:* a plain `Sequence` without capacity holding (breaks bounded
residency), or keeping `MatchSource` / `BatchMatches` / `on_admitted` /
`grants_paused` / `BoundForward(policy=None)` as an inverted callback.

**Device.** `select_device()` precedence: explicit argument,
`MANABOT_EVAL_DEVICE`, `ETUDE_EVAL_DEVICE` (`metal` → `mlx` when the MLX extra
and Metal are usable, else `mps`; `cuda`, `cpu` as named; unknown value →
`ValueError` naming the variable), then first available. `eval_throughput
--runner managed` exports `MANABOT_EVAL_DEVICE` only when `--device` is passed
explicitly, and `summary.json` records the device the workers actually used.
*Passed over:* rejecting `--device` on the managed runner.

**Managed telemetry.** `eval_throughput --runner managed` runs an importable
`play_sweep(matches, emit)` that calls `play_deals` and writes each wave's
`BatchReport` JSON (tagged with worker identity, e.g. `ETUDE_EVAL_WORKER_INDEX`
or PID) under `--output-dir`; the parent folds multiple waves from the same
worker before passing per-worker `BatchReport`s to `vector_metrics()` so
`workers`, `play_games_per_hour`, `policy_load_seconds` and
`process_peak_rss_bytes` stay per-worker even when `--deals > 64 × workers`.
Slot/replay overrides travel by environment.
*Passed over:* calling `tla_trophies.play_batch` and reporting wall clock only.

**Other choices, for review**

- *Kept the standalone pool* (`eval_workers`, `serve`, `play_shards`,
  `shard_batch`, `recommended_workers`) as `--runner vector`: the smoke's
  reference arm and the VRAM-aware CUDA sizing Etude lacks. Deleting it is a
  deferred finding.
- *`--max-batch` removed* from `eval_throughput` with no replacement.

## Surfaces

| Surface | Change |
| --- | --- |
| `pyproject.toml`, `uv.lock` | git source for `etude-sdk` (staging only) |
| `manabot/eval/agent_loader.py` | `Logits`-returning loaders; `ETUDE_EVAL_DEVICE`; `load`, `load_tf32`, `load_bf16` go |
| `manabot/eval/agents.py` | `ForwardError`, `PolicyCache` & co., `resident_policies`, `scalar_players`; delete `AGENTS*`, `agents_for`, `play_scalar`, `local_forward`, `game_players`, `checkpoint_reader` |
| `manabot/eval/pairing.py` | `Sequence[GamePlayer]`, no `etude.eval.agents` |
| `manabot/eval/vector.py`, `batch_play.py` | synchronous capacity-owning `play_pairings`; `play_deals`; `MatchSource`, `LocalMatches`, `BatchMatches`, `BoundForward` go |
| `manabot/eval/workers.py` | standalone pool only, rewired to the new `play_batch` |
| `manabot/eval/benchmark.py`, `duel.py`, `card_evaluation.py` | `def play(match): return play_match(match, scalar_players(match))` |
| `experiments/tla_trophies.py` | `play_batch = play_deals` with `pairing_spec`; `EvalJob(play_batch=…)`; `tla_trophies_floor` / `_kickstart` / `_colab` follow via `held_out_jobs` |
| `experiments/eval_throughput.py` | managed runner on `active.play_batch(play_sweep)`; per-wave `BatchReport`s; honest `--device`; drop `Batch`, `GameReport`, `PlayMany`, `--max-batch`, `managed_metrics`, `count_vector_games` |
| `experiments/{tla_frontier,elemental,elemental_play,mana_taps,opponent_memory}.py` | sync `play(match)`, no `agents=` |
| `experiments/{llm_claude,llm_qwen}.py` | call `play_match` directly (never used agents) |
| `experiments/etude_execution.py` | measured load moves into an importable sync `play` |
| `experiments/eval_precision_profile.py` | sync `play_pairings` over `Logits` |
| `tests/fixtures/evaluation_callbacks.py` and consumers | importable sync callbacks |
| `tests/eval/test_{vector_eval,batch_play,etude_agents,eval_throughput,experiment_files,elemental_play,etude_player_migration,card_evaluation}.py` | follow the sync API (`test_card_evaluation.py` callbacks at 233/261/289/535/840/1062; `test_etude_player_migration.py:33`) |
| `AGENTS.md`, `docs/evaluation.md`, `docs/experiments.md`, `docs/training.md`, `docs/development.md`, `manabot/README.md`, `manabot/backends/README.md`, `manabot/backends/mlx.md`, `.lf/qa/evaluation.md` | **Docs written first (`write-docs`):** `play(match)` / `play_batch(matches, emit)`, worker-owned loading, `ETUDE_EVAL_DEVICE`, `#etude-evaluation` anchor (`experiments/README.md` needed no edit) |
| `experiments/reports/eval_throughput.md` | one dated smoke section; `--max-batch` lines marked as the 0.5.0 runner |

Must keep working: stored 0.5.0 tournaments resume (match keys, seating keys,
`Deal.precision` exclusion at float32, environment config); retained arena
evidence under `ETUDE_OUTPUT_DIR`; replay verification of every game; the
Torch-free boundary of `vector.py` and game children
(`tests/test_package_boundaries.py`); `PUBLIC_MODULES` unchanged (no
`manabot/eval` module is published).

Error states: a match whose spec, admission, load, forward or finalization
fails is emitted as its exception exactly once; other deals continue. Worker
crashes are Etude's to retry.

## Passes

1. **Managed smoke path** in `37205fcf9`. M4 Max replayed 512 games at
   11,035 games/hour in Etude and 9,523 in the same-hour standalone reference
   (different arenas, so different games: 45,434 vs 44,505 decisions).
2. **Scalar migration** in `37205fcf9`.
3. **Docs and guards** in `18c893de8` and `37205fcf9`.
4. **Built-code review fixes (next).** From the concept review of
   `a89d8af85` (`scratch/concept-review.html`); headless picks 1a (all four
   now) and 2a (reject cross-lane `--device`), marked for ship review.
   - *F1 one arena, one device authority* (`experiments/eval_throughput.py`):
     `play_sweep` uses its own `sweep_pairing_spec` with `arena=ARENA`
     (`"eval-throughput"`), not `tla_trophies.pairing_spec`, so scalar, vector
     and managed play the same games. `run_managed` removes an ambient
     `MANABOT_EVAL_DEVICE` when `--device` is omitted; an explicit `--device`
     outside Etude's lane (`etude.eval.resources` accelerator: `mlx`/`mps` on
     metal, `cuda` on cuda, `cpu` on cpu) is a CLI error. *Passed over (2b):*
     translating `--device cpu` to `CUDA_VISIBLE_DEVICES=""` on CUDA —
     platform-specific and Apple Silicon still has no CPU lane.
   - *F2 one `Emit`*: delete `manabot/eval/batch_play.py:23`'s alias; use
     `etude.eval.result.Emit`; make `play_deals` / `play_batch` generic in
     `Match[C]` so `docs/evaluation.md:433-444`'s signature type-checks; drop
     the second `require_distinct_matches` in `play_deals`.
   - *F3 vector leftovers* (`manabot/eval/vector.py`): `forward_logits`
     re-raises `etude.errors.RetryRequested` before wrapping into
     `ForwardError` (scalar parity); `open_vector` sizes from remaining work
     (held + pending), not `len(batch)`. Add a test for each.
   - *F4 cached scalar reads*: scalar callers (`benchmark.py`,
     `experiments/{opponent_memory,mana_taps,elemental_play,tla_frontier}.py`)
     pass `read=resident_policies().read` when a checkpoint seat exists (one
     helper in `agents.py`), so a deal no longer re-hashes the checkpoint. No
     module-global cache in `read_checkpoint_inputs`
     (`test_two_checkpoints_match_scalar_and_stay_verified_across_batches`).
   - Rerun the M4 Max smoke with both arms same-hour on the shared arena and
     check leg-for-leg parity (actions/digests); replace the report's
     different-games caveat with the result.
   Teaches: whether Etude's pool overhead remains once both arms play
   identical games.

## Validation and delivery

- `uv lock --check` resolves Etude PR #161 at
  `ae1444ff2883f87dfea17edf13ff2a52a623353e`. The source grep finds no
  removed Etude eval APIs. `agents=` still names the arena's internal game
  players in calls such as `evaluate(..., agents=...)`.
- The M4 Max smoke selected MLX via Etude's Metal worker environment. Focused
  tests exercise the MPS fallback and device override. The measured rate fell
  short of the 31,000 target with host load varying across the two arms.
- Offline `etude check` passes for changed experiment declarations and the
  downstream trophies, snapshots and utilization declarations. Throughput,
  precision profiling and Elemental play are helper modules without Etude
  declarations. Focused eval tests exercise their entry points.
- Public API, Torch-free imports and targeted arena tests are checked locally.
  Full suites belong to CI.
- Ship review has the smoke result, PR #161 routing observations and the
  temporary git source. Open the PR unmerged through delivery. The published
  dependency pin and merge require the Etude release and review.

## Exclusions

Publishing Etude 0.5.1 and the pin flip; scalar-eval throughput tuning; CUDA
measurement; changing vector slot or replay defaults; converting stored 0.5.0
results; deleting the standalone pool. No auth, secret or deployment surface;
`lf security-review` is not needed.

## Deferred findings

- **One eval process pool.** Once Etude 0.5.1 is published and its pool matches
  `--runner vector` on M4 Max and CUDA (with VRAM-aware worker and wave sizing
  fed back to PR #161), delete `manabot/eval/workers.py`, its tests and
  `eval_throughput --runner vector`. Small self-contained PR because pass 1
  leaves `workers.py` with no production callers.
