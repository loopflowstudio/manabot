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

### `manabot/eval/batch_play.py` (framework-free)

```python
type LoadPolicy = Callable[[CheckpointRef, EvalPrecision], ModelForward]

class PolicyCache:
    """Loaded policies by (checkpoint sha256, precision), least recently used
    evicted past `capacity`. Invariant: at most `capacity` policies are held
    by the cache; a policy in use stays alive through its caller's reference."""
    def __init__(self, load: LoadPolicy, capacity: int = 4) -> None: ...
    def forward(self, ref: CheckpointRef, precision: EvalPrecision) -> ModelForward: ...
    loads: int            # for reports and tests
    load_seconds: float

@dataclass(frozen=True)
class BatchReport:
    matches: int
    seconds: float            # whole call
    play_seconds: float       # after policies are loaded
    load_seconds: float
    forward_seconds: float
    forward_rows: tuple[int, ...]   # one entry per forward call
    peak_rss_bytes: int

def play_batch(
    matches: Sequence[Match],
    emit: Callable[[Match, Result | Exception], None],
    *,
    spec_for: Callable[[Match], PairingSpec],
    policies: PolicyCache,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
    output_dir: Path | None = None,
) -> BatchReport
```

`play_batch` resolves each checkpoint player's forward from the cache
(precision from `spec_for(match).precision`), wraps it to count rows and
seconds, builds seats with the existing `build`/`local_forward`, and drains
`play_pairings` over `LocalMatches` with `asyncio.run`, calling `emit` as each
deal settles. A batch may name more checkpoints than the cache holds: the batch
keeps its own references, and the cache trims afterwards. No "homogeneous"
precondition is enforced. A load failure is emitted as that match's exception;
other matches play.

The cache is passed in, never a module global. Whoever owns the process owns
the cache: the worker child below, or (later) the module that hands Etude its
`play_batch`.

### `manabot/eval/workers.py`

```python
def recommended_workers(device: EvalTarget, *, cpus: int, accelerator_bytes: int | None) -> int
def usable_cpus() -> int      # affinity, then cgroup cpu.max, then os.cpu_count

@contextmanager
def eval_workers(
    count: int, *, spec_for: str,           # "module:function", imported in the child
    device: EvalTarget, slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS, output_dir: Path, cache: int = 4,
) -> Iterator[Callable[[Sequence[Match], Emit], list[BatchReport]]]

def serve(connection: Connection, ...) -> None   # ChildProcess target
```

`eval_workers` starts `count` children and yields a `play(matches, emit)`
function. Each call deals the matches round-robin (`matches[i::count]`), sends
one shard per child, and relays `(match key, Result | error)` messages to
`emit` as they arrive (`multiprocessing.connection.wait`), returning one
`BatchReport` per child. Children stay alive between calls with their
`PolicyCache`, so a ladder's consecutive batches reuse loaded policies. A child
that exits mid-batch yields an error for each of its unfinished matches; the
call never hangs. Leaving the context closes every child.

`serve` is the composition root: it imports
`agent_loader.load_with_precision`, builds one `PolicyCache`, and loops on
batches. `count == 1` in the experiment calls `play_batch` in the parent
process instead; both paths run the same function.

Worker default (`recommended_workers`), from the brief's panel:

| Device | K | Basis |
| --- | --- | --- |
| `mlx` | 2 | M4 Max and M1 both peak at K=2–3; K=4 regresses on M4 Max |
| `cuda` | `min(4, cpus // 3, free VRAM // 3 GiB)`, at least 1 | L4 16 vCPU: K=4 best, 1.89 GB RSS per process |
| `mps` | 1 | "MPS … doesn't multiplex processes" (exp-07); not in the brief's panel |
| `cpu` | `cpus` | brief: "K=N_cpus on CPU-only" |

K is also capped at `legs // slots` (at least 1), so a small batch does not pay
for processes it cannot fill. Free CUDA memory is read in `agent_loader`
(`torch.cuda.mem_get_info`), keeping `workers.py` Torch-free.

### `experiments/eval_throughput.py`

- `--workers K` for `--runner vector`; default `recommended_workers` for the
  selected device. Rejected for `scalar` and `managed`.
- Vector default deals becomes 128 (same as managed); scalar stays 32.
- `run_local`'s vector branch calls `play_batch` or `eval_workers`. Summary
  gains `workers`, `play_games_per_hour` (games over the slowest worker's
  `play_seconds`), `peak_rss_bytes` per worker, `policy_load_seconds`;
  `games_per_hour` stays end to end, including process start and load. Batch
  size statistics come from `BatchReport.forward_rows` across workers.
- The scalar and managed runners are untouched.

### Report and docs

- `experiments/reports/eval_throughput.md` opens with **Maximum-throughput
  evaluation recipes**: one row per machine × model (M4 Max, Mini M1, RunPod L4
  × `w160l8`, `w384l8`) with backend, precision, K, slots, replay threads,
  games/hr (end to end and play), RSS per process, and the command. A short
  note under it says how a row is replaced when a faster recipe is measured.
  - M4 Max rows: measured in this Task with the shipped command.
  - Mini and L4 `w384l8` rows: the brief's 2026-11-29 numbers, labelled as
    independent processes at `cbf310414` before `--workers` existed.
  - L4 `w160l8`: no K-worker measurement exists. The row carries the MTG-513
    single-process float32 value (12,099 games/hr) and says K>1 is unmeasured.
  - Below the table, the K sweep and the Etude 0.5.0 managed comparison from
    the brief, as a new dated section.
- `docs/evaluation.md`: the throughput CLI section and option table gain
  `--workers`; "The `vector` and `scalar` runners use one process" is
  replaced; a short section describes `play_batch` and `eval_workers`.
- `.lf/wave/infrastructure/MEMORY.md`: one entry for the K-worker finding.

## Choices made for review

- **"Local evaluation" means the library runner plus the throughput CLI, not
  `manabot.eval.local`.** That CLI is a deadline-bounded CPU check whose
  evaluation key names `policy-cpu-one-thread-one-pass`; routing it through
  GPU bf16 workers would change what its stored results mean. Passed over:
  adding `--workers` there.
- **Workers persist across batches** (a context manager) rather than a
  one-shot fan-out, so the checkpoint cache earns its place in our own runner
  before Etude's contract lands.
- **Static round-robin shards**, as measured, over a pull queue. A slow worker
  leaves a tail; the report's end-to-end number includes it.
- **No `play_batch` attribute is added to `experiments/tla_trophies.py`.**
  Nothing would call it until Etude's contract exists; the adapter is a
  `partial` over `play_batch`.
- **No paid rental.** The CUDA default is tested as a pure function and is
  unverified on a GPU in this Task.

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

1. **Runner and cache, proven on two checkpoints.** `batch_play.py` with
   `PolicyCache` and `play_batch`; tests in `tests/eval/test_batch_play.py`
   on a small CPU float32 checkpoint: (a) results equal `play_pairings` for
   checkpoint vs heuristic; (b) **checkpoint A vs checkpoint B** completes
   four legs, passes replay and matches scalar `play_pairing`; (c) two
   consecutive batches load each policy once; (d) a fifth checkpoint evicts
   the least recently used. This pass can prove the plan wrong: if two
   checkpoints in one vector do not replay, the fix belongs in `vector.py`
   before anything else.
2. **Workers and CLI.** `workers.py`, `--workers`, summary fields; tests in
   `tests/eval/test_eval_workers.py`: K=2 float32 results equal K=1 for the
   same matches through real `ChildProcess` children, a killed child reports
   its matches, `recommended_workers` table by device; the existing
   `tests/eval/test_eval_throughput.py` argument tests extended.
3. **Measure and write.** M4 Max arms (`w384l8` and trained `w160l8`, K=1, 2
   and default; one CPU arm at default K to check the brief's CPU rule against
   its 6,215 games/hr scalar figure), the report table and section, docs, Wave
   memory.

Checks before delivery: `uv run python scripts/public_api.py check`,
`uv run --extra dev pytest tests/test_package_boundaries.py
tests/eval/test_batch_play.py tests/eval/test_eval_workers.py
tests/eval/test_eval_throughput.py tests/eval/test_vector_eval.py -q`.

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
