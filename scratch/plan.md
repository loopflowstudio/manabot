# MTG-523: Manabot-owned batched evaluation with independent workers

## Outcome

Someone evaluating checkpoints on one machine runs one command and gets the
fastest measured recipe for that machine: K independent Manabot processes, each
loading its own policy and stepping its own 64-slot vector, with no inference
crossing a process boundary. The same in-process runner is a plain synchronous
function `play_batch(matches, emit)` that a simplified Etude worker contract can
call directly. `experiments/reports/eval_throughput.md` opens with a table of
the maximum-throughput recipe per reference machine.

Etude 0.5.0 managed evaluation (`play_many`, `agents_for`, `--runner managed`)
keeps working unchanged.

## What exists (read at `a1d4667d9`)

- `manabot/eval/vector.py::play_pairings` is the vector runner: an async
  generator over a `MatchSource`, already Torch-free, already gathering each
  round's rows per checkpoint key into one forward, with native heuristic
  seats, backfill and background replay threads. `LocalMatches` feeds it from
  a list. Nothing here needs rewriting.
- A checkpoint opponent is admitted (`admit_active_match` reads
  `inputs.get("opponent")`, `step_round` groups by `checkpoint_key`), but
  **no vector test seats two checkpoints**; every test in
  `tests/eval/test_vector_eval.py` plays checkpoint vs heuristic. Policy vs
  policy is unproven, not known-broken.
- `manabot/eval/agent_loader.py::load_with_precision(ref, precision, device=)`
  returns the synchronous forward (MLX or Torch; bf16 cast and catalog cache
  happen at load). It is a backend composition root already. Nothing caches
  loaded policies; Etude owns residency today.
- `experiments/eval_throughput.py::run_local` is the only place that joins
  the two (load once, `local_forward`, `LocalMatches`, `asyncio.run`). It is
  one process. `--deals N` takes the first N deals; there is no way to shard.
- The 2026-11-29 K-worker numbers in the brief were plain independent
  processes at `cbf310414`. No script or summaries for them are retained on
  this machine, so the M4 Max rows are re-measured with the shipped command.
- `manabot/sim/child.py::ChildProcess` launches a child without the parent's
  `__main__` and with single-threaded library pools. The engine has no rayon,
  so that environment does not slow native stepping.
- Each deal retains under `<output>/arena/<match.key>/`; keys are disjoint, so
  workers can share one output directory.
- Etude 0.5.0 already pickles `Match` to game processes and `Result` back
  (`etude/eval/game.py`: `Grant`, `Outcome`), so both cross a
  `ChildProcess` connection.
- This checkout has no `.venv`, no engine extension, no corpus and no trained
  policy. The build starts with `uv sync --locked --extra dev --extra
  evaluation --extra artifacts --extra mlx`, the release engine build from
  AGENTS.md, and the two fetches in the report's Reproduce section.

## Design

Revised after `scratch/concept-review.html` (2026-11-29). The review's single
cause: the first sketch kept Etude's old process seam (string callback, per-arena
checkpoint reader, checkpoint-only grouping) inside a runner Manabot now owns.

### `manabot/eval/batch_play.py` (framework-free)

```python
type LoadPolicy = Callable[[CheckpointRef, EvalPrecision], ModelForward]

class PolicyCache:
    """One resident checkpoint = verified host inputs + loaded device forward.
    Invariant: at most `capacity` forwards held, keyed (sha256, precision);
    bytes are verified (sha256 + size) before any weights load."""
    def __init__(self, load: LoadPolicy, capacity: int = 4,
                 on_evict: Callable[[], None] | None = None) -> None: ...
    def read(self, ref: CheckpointRef) -> CheckpointInputs: ...   # a CheckpointReader
    def forward(self, ref: CheckpointRef, precision: EvalPrecision) -> ModelForward: ...
    loads: int
    load_seconds: float

@dataclass(frozen=True)
class BatchReport:
    matches: int
    seconds: float
    play_seconds: float
    load_seconds: float
    forward_seconds: float
    forward_rows: tuple[int, ...]
    process_peak_rss_bytes: int    # ru_maxrss normalized (bytes macOS, KiB Linux); process lifetime

def play_batch(
    batch: Sequence[tuple[Match, PairingSpec]],
    emit: Callable[[Match, Result | Exception], None],
    *, policies: PolicyCache, slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS, output_dir: Path | None = None,
) -> BatchReport
```

- A ref without `artifact.sha256`/`size_bytes` is rejected by `read`, emitted
  as that match's error; nothing reaches the device.
- `play_batch` feeds `play_pairings` a lazy `MatchSource` whose `take(limit)`
  verifies inputs and fetches forwards only for matches being admitted, with
  `target_matches = len(batch)` so small shards open no idle slots. Resident
  policies are bounded by the active window, not the batch. Load errors are
  emitted directly. The generator is drained under `aclosing`.
- `on_evict` lets the backend loader release allocator caches
  (`mx.clear_cache()` / `torch.cuda.empty_cache()`); `serve` supplies it.
- Specs are resolved by the caller (see `eval_workers`), so `play_batch`
  takes `(Match, PairingSpec)` pairs.

### `manabot/eval/vector.py` changes (small, both backward compatible)

- `play_pairings(..., read: CheckpointReader | None = None)`: defaults to
  today's `checkpoint_reader(2 * slots)`; `play_batch` passes
  `policies.read`, so warm batches do no disk hashing.
- `step_round` groups samplers by `(checkpoint_key, precision)` (precision from
  the match's `PairingSpec`), and forward errors match on the same key. Managed
  play has one precision per worker, so its grouping is unchanged.

### `manabot/eval/workers.py`

```python
def recommended_workers(device: EvalTarget, *, cpus: int, deals: int, legs: int,
                        slots: int, accelerator_bytes: int | None = None) -> int
def usable_cpus() -> int      # affinity, then cgroup cpu.max, then os.cpu_count

@contextmanager
def eval_workers(count: int, *, device: EvalTarget, slots: int = VECTOR_SLOTS,
                 replay_workers: int = REPLAY_WORKERS, output_dir: Path,
                 cache: int = 4) -> Iterator[PlayBatches]
# PlayBatches = Callable[[Sequence[Match], Emit, Callable[[Match], PairingSpec]], list[BatchReport]]

def serve(connection: Connection, ...) -> None   # ChildProcess target, composition root
```

- `play(matches, emit, spec_for)` resolves `spec_for` once per match in the
  parent (a failing spec is emitted at once) and ships pickled
  `(Match, PairingSpec)` shards (`managym.Deck` has `__reduce__`). Children
  never parse the corpus.
- `count == 1` runs `play_batch` in the parent with one `PolicyCache`; no
  child, no caller branch. Both paths run the same function.
- Sharding: group matches by their sorted checkpoint-key set; with ≥ K groups
  assign whole groups to workers (largest first, least-loaded worker); with
  fewer, split each group evenly across workers. A one-checkpoint run is
  round-robin as measured.
- A child that exits mid-batch: its unfinished matches are emitted as errors
  naming the exit code; sends are guarded against `BrokenPipeError`/`OSError`;
  any dead child is respawned before the next `play()` call. Leaving the
  context closes every child.

Worker default:

| Device | K | Basis |
| --- | --- | --- |
| `mlx` | 2 | M4 Max and M1 both peak at K=2–3; K=4 regresses on M4 Max |
| `cuda` | `min(4, cpus // 3, VRAM // 3 GiB)`, at least 1 | L4 16 vCPU: K=4 best, 1.89 GB RSS per process |
| `mps` | 1 | "MPS … doesn't multiplex processes" (exp-07) |
| `cpu` | `min(cpus, deals)` | brief: "K=N_cpus on CPU-only"; 64-row batching barely helps CPU (MTG-497) |

Accelerator targets are also capped at `legs // slots` (at least 1); CPU is
not. VRAM is read without creating a CUDA context in the parent (`nvidia-smi
--query-gpu=memory.free`, falling back to `torch.cuda.get_device_properties(0)
.total_memory` only if that fails); `workers.py` stays Torch-free.

### `experiments/eval_throughput.py`

- `--workers K` for `--runner vector`; default `recommended_workers`. Rejected
  for `scalar` and `managed`. Vector default deals becomes 128; scalar stays 32.
- The vector branch of `run_local` always goes through `eval_workers` with
  `spec_for = specs.__getitem__` over `local_pairings` (keeps float32 match
  keys across precisions and `arena="eval-throughput"`).
- Summary gains `workers`, `play_games_per_hour` (games over the slowest
  worker's `play_seconds`; excludes start-up and load skew, stated in the
  report), `process_peak_rss_bytes` per worker, `policy_load_seconds`
  (`max(r.load_seconds)` across workers, avoiding summing overlapping clocks).
  `games_per_hour` stays end to end. `stage_metrics` is computed only for
  K=1; K>1 reports `worker_forward_seconds` (sum, like managed's
  `background_forward_seconds`) and never derives `other_arena` from it.
- Scalar and managed runners untouched.

### Etude adapter (documented, not built)

The future Etude `play_batch(matches, emit)` is a worker-scoped factory called
once when the Etude worker starts (e.g. `batch_player(spec_for=..., device=...,
cache=4)` returning a closure that owns its `PolicyCache`), never a
module-level `partial`. Written into `docs/evaluation.md`; no code until
Etude's contract exists.

### Report and docs

- `experiments/reports/eval_throughput.md` opens with **Maximum-throughput
  evaluation recipes**: one row per machine × model (M4 Max, Mini M1, RunPod L4
  × `w160l8`, `w384l8`): backend, precision, K, slots, replay threads, games/hr
  (end to end and play), RSS per process, command. A note says how a row is
  replaced.
  - M4 Max: measured in this Task with the shipped command.
  - Mini and L4 `w384l8`: the brief's 2026-11-29 numbers, labelled as
    independent processes at `cbf310414` before `--workers` existed.
  - L4 `w160l8`: MTG-513 single-process float32 (12,099 games/hr); K>1 unmeasured.
  - Below the table, the brief's K sweep and Etude 0.5.0 managed comparison.
- `docs/evaluation.md`: `--workers` in the CLI section and option table;
  replace "The `vector` and `scalar` runners use one process" and the "32
  local" default; short section on `play_batch`, `eval_workers` and the Etude
  adapter shape. (Written ahead of implementation in `docs/evaluation.md` and
  `manabot/README.md`; `experiments/reports/eval_throughput.md` waits for
  Pass 3 measurements.)
- `.lf/wave/infrastructure/MEMORY.md`: one entry for the K-worker finding.

### Docs written ahead of implementation

- `docs/evaluation.md` (updated `--runner vector` CLI section, option table,
  default worker table, `summary.json` fields, Ownership, and added
  `### In-process batched evaluation`)
- `manabot/README.md` (updated `### Managed evaluation inference` to reference
  `manabot.eval.batch_play` and `manabot.eval.workers`)
- Design details settled from writing the docs:
  - `recommended_workers` takes `deals: int` alongside `legs: int` (with
    `accelerator_bytes: int | None = None`) so the CPU cap `min(cpus, deals)`
    is expressible without guessing legs per deal.
  - `summary.json` reports `policy_load_seconds` as `max(r.load_seconds)` across
    workers so parallel load durations are not summed as wall time.

## Choices made for review

- **"Local evaluation" = library runner + throughput CLI, not
  `manabot.eval.local`** (its key names `policy-cpu-one-thread-one-pass`).
  Review agreed (Q6a). A general fast local CLI is deferred below.
- **Precision collisions fixed in `vector.py` grouping** (Q2a) rather than
  partitioning batches by precision inside `play_batch` (Q2b): one-line key
  change, keeps mixed batches in one vector.
- **Dead workers respawn before the next call** (Q5a) rather than failing the
  pool: a ladder survives one crash; the crashed batch still reports errors.
- **Locality sharding** over a pull queue; a slow worker leaves a tail that the
  end-to-end number includes. Post-build review (2a): contiguous balanced
  slices by `(checkpoints, precision)` replace bin-pack/round-robin; passed
  over whole-group bin-packing with fallback (2b), which still starves workers
  on skewed groups.
- **Residency is enforced at admission (1a)**, not by per-round lookup.
  Passed over sequential waves per capacity (1b: drains the vector between
  waves) and documenting `cache ≥ working set` (1c: silent reload cliff).
- **Stat-based invalidation stays (5a)**; passed over the immutable-path
  contract of `agents.checkpoint_reader` (5b), which would stop catching a
  locally rewritten checkpoint.
- **No paid rental.** CUDA default tested as a pure function; the
  `nvidia-smi` path is unverified on a GPU in this Task.

## Acceptance check

On the M4 Max, after the fetches:

```bash
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/mtg523/w384-default
```

prints a summary with `device: mlx`, `precision: bf16`, `workers: 2`,
`deals: 128`, `games: 512`, `replay.passed: true`, and `games_per_hour` above
the same command with `--workers 1` run in the same session (brief: 26,119 vs
22,443). The same pair with
`--checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors` shows the
trained `w160l8` gain (brief: 33,000 vs 24,243). Host load is recorded in each
summary; other Graphs on the laptop can depress absolute numbers.

## Absent and error states

- Unknown or unavailable device, unsupported precision: rejected before the
  output directory is created (existing behavior, kept).
- `--workers` below 1, or with `scalar`/`managed`: argument error.
- Checkpoint fails to load in a worker: each affected match is emitted with
  the exception; the throughput CLI raises naming the deal.
- Worker process dies: its unfinished matches are emitted as errors naming the
  exit code; other workers finish; the pool is closed on exit.
- A deal that fails replay: emitted as an exception by `play_pairings`
  (existing), surfaced unchanged.

## Exclusions

- Etude's `play_batch` contract itself and removing `play_many` /
  `agents_for` compatibility (follow-up after the Etude change).
- Changing `manabot.eval.local`, `benchmark.py`, `duel.py` or any stored
  evaluation identity.
- A dynamic work queue, cross-worker batching, or sharing one GPU context.
- New paid measurements on L4; re-measuring the Mini.

## What goes

- `experiments/eval_throughput.py`: `ForwardCall`, `timed_forward`, the
  `forwards.jsonl` receipt and `local_metrics`' per-call file write (replaced
  by `BatchReport`); the single-process vector branch of `run_local`.
- `docs/evaluation.md`: the "one process" sentence and the "32 local" default.
- Must survive: `play_pairings`' signature and behavior, `tla_trophies.play_many`,
  `agents_for`, the managed runner and its env-override sweep, replay receipts
  under `arena/<key>/`, `tests/public_api.json` (no published module changes;
  the new modules define no `__all__`).

## Passes

1. **Done in `bfe8e94ce`.** Two-checkpoint CPU play matched all four scalar action streams, digests and endings with passing replay; the warm batch performed no additional loads or hashes. Mixed-precision routing, LRU eviction and invalid receipts passed.
2. **Done in `fe7e52c73`.** One and two CPU workers matched actions, digests and endings and reused warm policies. A killed child reported its unfinished deal and was replaced. The local vector, scalar and Etude 0.5.0 managed CLI smokes replayed all 16 games.
3. **Done in `b16b0455a`.** Two-worker MLX defaults beat one worker at both widths, and all 3,584 games from seven release arms passed Command replay. Seeded MLX traces matched across worker counts, while trained bf16 trajectories varied across runs. The report, guide, and Wave memory now carry the results.

4. **Next: review fixes from the post-build concept review** (`scratch/concept-review.html`, 2026-11-29 10:40, at `3a209d0d3`; options 1a–5a taken headless). Verified in code: `bind_forward` re-fetches `policies.forward` every round (`batch_play.py:153`), `play_batch` feeds an ungated `LocalMatches` (`:182`), `_inputs` shares the GPU cap (`:88`), `shard_batch` groups by checkpoint key only (`workers.py:94`), `cuda_memory_bytes` sits in `experiments/eval_throughput.py:75`. One pass, all in `manabot/eval/batch_play.py`, `manabot/eval/workers.py`, `experiments/eval_throughput.py`, `docs/evaluation.md` and their tests:
   - **Capacity-gated admission (1a).** Replace `LocalMatches` in `play_batch` with a `MatchSource` that admits a match only while active `(sha256, precision)` keys stay within `policies.capacity`, preferring matches whose keys are resident, returning `[]` when full (vector.py already pauses grants), and releasing keys when the match's outcome is yielded. Bind each admitted match's forward once; no per-round `forward()`/`stat()`. Reject a match needing more than `capacity` keys and duplicate `match.key` with `ValueError`. Load weights only after the match passes the host checks that can be run before admission, or document why not. Cap `_inputs` separately (`max(capacity, 2 * slots)`), time cold `read` inside `load_seconds`, and record `forward_rows`/`forward_seconds` only for successful forwards. Test: a 5-checkpoint batch at `capacity=4` loads each policy once (`loads == 5`) and never exceeds four resident; a 2-checkpoint match at `capacity=1` is rejected.
   - **Sharding (2a).** Group by `(sorted checkpoint keys, precision)`, sort groups by key, slice contiguously into `count` shards differing by at most one deal. Tests: fp32+bf16 of one checkpoint on K=2 puts each precision on its own worker; 2 checkpoints on K=4 gives 2 workers each; 120+8 on K=2 gives 64/64; same input order yields the same assignment.
   - **Lifecycle (3a).** Spawn all children before sending any shard; on pool exit close each connection, join with a short timeout, then `close()` stragglers; reject duplicate `match.key` in `eval_workers.play`.
   - **CUDA probe (4a).** Move `cuda_memory_bytes` into `manabot/eval/workers.py`, query the first `CUDA_VISIBLE_DEVICES` entry (else `-i 0`), call it from the throughput CLI and the `docs/evaluation.md` library example. Keep the mocked test.
   - **Flaky test (5a).** `test_unverified_checkpoint_never_loads[replaced-file]` replaces via atomic rename (new inode) instead of a same-inode equal-length overwrite.
   - Re-run the focused eval tests, `scripts/public_api.py check`, `tests/test_package_boundaries.py`, and one short CPU K=2 throughput smoke with replay. Measured recipe numbers stand unless sharding of a one-checkpoint run changes (it should not: one group splits contiguously like round-robin by count).

The public API and focused package boundary checks passed in pass 2, along
with the mocked CUDA sizing query. Release run summaries, replay receipts
and `arm-parity.json` are under `.runs/eval-throughput/mtg523/`. Broader
suites and live CUDA verification are deferred to CI or review.

## Done when

- The default throughput command on Apple Silicon starts two workers and
  finishes 512 replay-verified games faster than `--workers 1`.
- `play_batch(matches, emit, …)` plays checkpoint vs heuristic and checkpoint
  vs checkpoint in one process, and a second batch naming the same checkpoint
  does not reload it.
- The report opens with the recipe table, each row carrying its command and
  an honest source for its number.
- Managed Etude 0.5.0 runs, the public API check and the package boundary
  tests pass unchanged.

## Deferred findings

- **General fast local evaluation CLI** (concept review): K-worker evaluation
  for arbitrary matchups / checkpoint-vs-checkpoint outside the TLA throughput
  experiment. Needs its own compute envelope name and output contract; a
  separate Task, leaving `manabot.eval.local` unchanged.
- **Wire `tla_trophies` to Etude's future `play_batch(matches, emit)`**
  reusing the worker-scoped `PolicyCache`: needs Etude's contract first.
