# Infrastructure Wave memory

## CI job budgets (38ef25, reconciled 2026-11-12)

Measure job start to job end on the target runner, including installation and
build. `docs/development.md` owns the ordinary Ubuntu PR budget of eight
minutes; Engine Budget retains its same-runner reference comparison and is
exempt. The macOS nightly has no such budget. In Task 38ef25, main's slowest
Integration job was 1443 s. PR #506 run 43337105047 at `1fc4e1b24` passed
with every ordinary job at or below 349 s. Its exact merged push,
43341403551 at `60664d149`, kept every ordinary job below 480 s but failed
the live experiment/notebook fixture's training resource deadline (129 passed,
one failed). Engine Budget passed in 685 s. The bounded fixture then passed
Ubuntu debug/xdist in run 43345024882 at `4db5cd64b`, but its experiment job
took 549 s, exceeding the target. CPU Torch dispatch 43348710097 at
`a1efea11b`, including main's mana-payment optimization (#504), then passed:
ordinary max 406 s, Integration max 350 s. Green tests and a met job budget
are separate obligations; this dispatch supplies both, but PR-event and
successful post-merge verification of the repair remain outstanding.

- Inspect setup before adding shards: `uv sync` built the engine in release,
  then `maturin develop` built it again in dev. Syncing all needed extras with
  `--no-install-package managym`, building once and retaining `UV_NO_SYNC=1`
  removed the duplicate while keeping native debug assertions. Cache paths
  must follow the action's actual directory; `~/.cache/uv` never hit here.
- Bound complete-game smoke work by streams/games, not just the transition
  floor. Two streams retained the real-worker one-update size check. For an
  orchestration fixture that does not require complete-game training, the
  existing one-seat `exact-quota` collector bounds learner rows while live
  monitoring still completes games. The experiment fixture repair pins one
  update and asserts all four receipts contain 16 learner transitions, with
  120-second resource guards. The comparison passed Ubuntu debug/xdist in
  151.70 s; temporarily restoring the old workload failed the new assertion
  locally (`610 == 16`). Four real attempts and live monitoring remain.
  The failed run does not identify the expired clock or separate collection
  time from scheduling; a larger allowance alone is no timing evidence.
- Match dependencies to the runner before retaining large caches. Run
  43345024882 restored a pruned uv cache but downloaded about 2.8 GiB of
  CUDA Torch/NVIDIA/Triton wheels per Integration job; one install took 181 s
  against peers' 17–18 s. Integration now selects the existing locked CPU
  Torch with `--no-default-groups --group play-runtime` and setup-uv defaults;
  wheel-retention overrides were removed. All six installs in 43348710097
  took 5–6 s with Torch `2.15.0+cpu`, no NVIDIA/Triton log entries and
  unchanged model/evaluation pass and skip counts. This establishes CPU CI
  coverage, not GPU admission. Python unit then took the same selection on
  both `uv sync` and `uv run` (plain `uv run` re-syncs the CUDA default):
  dispatch 43353030839 cut it from 210 to 104 s with equal counts. Academy
  Integration still uses the default runtime (install 18–20 s).
- Parallel tests need isolated files/ports and injected time at scheduling
  boundaries. A 30-second future wait failed beside other workers; the final
  admission fixture releases the gate in its injected sleep instead. The
  five-minute test watchdog belongs in each xdist worker, not its controller.
- Keep timing margin: unchanged evaluation-long tests varied from 153 to
  249 s across two CI runs. The successful six-group layout used four logical
  workers; earlier two-worker groups remained over budget.

Coverage: read Infrastructure's complete objective and memory and listed its
directory on 2026-11-12; there were no immediate child directories or child
memories. No other Wave memory was read in this reconciliation.

## Training throughput and experiment delivery (b015d5, reconciled 2026-11-11)

Jack Heart said "keep going" after "I recommend repairing BF16, lengthening the
packed cells, and completing the missing measurements." The bounded continuation
belongs to b015d5's protocol; software delivery does not complete its experiment.
The live plan and spending/admission limits belong there, not in this memory.

- **CPU autocast is not CUDA admission.** The original BF16 size ladder failed
  before training on A4000/L4/A40 at a Float/Half semantic-card join, despite CPU
  checks. Normalize destination/source dtypes without detaching gradients, prove
  float32 parity, and admit the actual CUDA worker plus checkpoint reload before
  multiplying rentals. C1's A40 regression and two-update BF16 worker passed,
  but its post-worker validator rejected `cuda:0` before checkpoint reload.
  After prospective freeze, repaired-source admission `537b2f764bba` passed the
  regression, two BF16 CUDA updates and ordinary checkpoint reload on 2026-11-10.
  The earlier failed execution remains failed; offline reload did not admit it.
  Successful execution still establishes no reduced-precision learning equivalence.
- **Admission fixtures must reflect worker receipts.** A synthetic `cuda` string
  missed the worker's indexed `cuda:0`. Parse device type and test real-shaped
  receipts plus the ordinary checkpoint loader, retaining malformed/non-CUDA,
  unhealthy-run and corrupt-byte rejection. Audit retained bytes without
  changing their failed execution status; freeze repairs prospectively.
- **Completed packed jobs can yield no valid packing measurement.** All seven
  original packed cells lacked three overlapping post-warmup updates per seed.
  Budget for startup/finish skew, retain exact included ordinals and use matched
  solo ordinals. Longer attempts need prospective identities; insufficient
  overlap is not evidence of a crossover. C1/C2 later supplied valid overlap;
  C2's large-model packed seeds each supplied 6–7 matched updates. Keep failed
  and short attempts in accounting rather than replacing their evidence.
- **Aggregate throughput and one seed's progress are different objectives.**
  C2's one-host A40 comparison measured about 1.30×/1.32× two-seed aggregate
  gains at w160l8/a384l8, with slower per-seed updates. Four w160l8 seeds bought
  about 7% more decisions/hour than two but 1.88× per-seed latency; its admission
  threshold crossing was provisional. Four a384l8 seeds failed the memory rule;
  three were never tested, so two is not an established physical ceiling.
  In the 2026-11-11 closeout, Jack Heart said "but i will say its probably
  reasonable to still do 1x seed sometimes", then "i think that should be the
  default ,but not e taht we can do 2 seeds". The maintained recommendation
  defaults to one seed per GPU, with packing an explicit aggregate-work option.
  Frozen runs and recipes are unchanged.
- **Hardware labels do not isolate hardware effects.** Earlier small-model
  receipts showed 1.6–1.8x host variation on the same GPU label; later solo size
  measurements favored different GPUs at different sizes. Preserve CPU class,
  source, world, input, precision and host identity. The Elemental ladder's v6
  input uses effective hashed records even when the model setting says catalog;
  separate TLA catalog timings cannot supply its whole-update multiplier.
- **A steady-state rate is not a rental bill.** Reserve setup, idle, failed
  attempts and unresolved liability. Original cleanup encountered provider 429s;
  termination requests needed provider deletion confirmation. Cost estimates
  remain labelled until invoices reconcile.
- **Unknown acquisition state must stop retries.** C2's selector treated a failed
  database read as refusal and acquired three extra idle pods. Their $0.504125
  posted cost remains charged to C2 even though the overall cap held. Reconcile
  provider state before another acquisition; command success alone also missed
  refused creates in C1. All four C2 pods have retained deletion evidence.

Evidence: `experiments/training-update-time.md` and the manifest-backed
`experiments/data/training-throughput-b015d5-v1/report.md`, especially repaired C1
and C2. Original step 3 still has no a384l8 result or admissible packed comparison;
later cohorts do not rewrite it. Neither TF32 nor BF16 health establishes learning
equivalence. Exact closeout quotes are retained at
`3c169916e2d642b5ead16aa303b979232635a63f:scratch/questions.md`.

## Training/evaluation performance workflow (4ceb1d, 2026-11-11)

The Task brief quotes Jack Heart's focus as "how fast can we get learning to
happen" and "inference during training time: basically training speed, inference
speed, per size of model". `experiment-performance` addresses collection,
inference, learner and evaluation cost with same-machine controls and behavior
evidence. Native engine work stays in `engine-performance`; Coverage keeps its
shared `engine-optimization` graph. `docs/workflows.md` owns the routing and
commands. Workflow installation grants no campaign or spending authority, and
software delivery cannot complete a parent scientific experiment.

Instrumented CPU/operator probes are attribution, not ordinary CUDA throughput.
Separate scientific evidence is needed when precision, policy lag or batch
composition changes. Task 855bff owns the standing size-ladder benchmark;
use its shipped command once available rather than duplicating it in this workflow.

Small inference batches need not indicate a serving limit: complete-game
collection idles streams that reach their closure target while other games finish.
Read `StageRecord.idle_stream_steps` alongside inference rows/calls; older receipts
default that counter to zero and cannot establish absence of idle slots. Changing
closure to improve batching also changes sampling and needs learning evidence.

Coverage: this Graph's reconciliation found no immediate Infrastructure child
directories or child memories on 2026-11-11. Related Experiments memory was read
through the shared-effect section (including performance, delivery and accounting)
and the training failure recovery discussion. Other sections were not read in this
pass, and that memory was not curated. Its v7 batching traces do not establish a
hashed-v6 speedup.

## Staged Etude launches (3dca91, 2026-11-17)

- `etude launch --max-usd` is a cumulative ceiling for the experiment, including
  earlier spending. With USD2.95 already committed, the planned USD7.20 trunk
  quote selected only one of three trunks; a cumulative USD10.20 selected all
  three. Each stage's ceiling is the prior spend plus that stage's caps.
- A second stage that reads a first stage's published run must take the attempt
  record whose producer status is `completed`, not require exactly one
  `attempts/*/training/run.json`. Otherwise a trunk that was retried and then
  completed can never be branched from. Etude merges relaunches of one launch
  name and seed into one run, so one-run-per-seed checks still hold.
- A no-supply quote refusal (A40 at USD0.59/h, none available) is a result to
  record, not a reason to queue.

## Stacking performance wins (MTG-506, 2026-11-28)

In MTG-506 ship-review, Jack Heart noted: "we need to make sure we are stacking
wins, and wins need to be on by default" (after both MTG-497 and MTG-506
benchmarked Apple Silicon evaluation in `float32` rather than `bf16` and left
`eval_throughput.py --precision` defaulting to `float32`).

The rule for evaluation benchmarks and defaults lives in the
[repository guide](../../../AGENTS.md#experiments).

## Managed evaluation batching (MTG-514, 2026-11-29)

Etude SDK 0.5.0 merged requests up to its configured row limit and passed
through larger prepared requests from individual workers. With a 32-row
limit the L4 reference reached 44 rows. Increasing the limit to 128 raised
the row-weighted mean from 33.72 to 103.53 and left warm wall time near 65
seconds. The 64-slot arms filled and drained each worker's assigned legs.
Only the eight-slot arm exercised backfill. Queue wait remained under 5%.
Repeating the reference after checkpoint loading warmed up resolved an
apparent gain above 2%. The [128-deal panel](../../../experiments/reports/eval_throughput.md#managed-batching-mtg-514)
keeps the run procedure, replay evidence, and defaults.

## Independent evaluation workers (MTG-523, 2026-11-29)

On the M4 Max release engine, the throughput CLI's two-worker MLX bf16 default
raised end-to-end throughput from 23,078 to 27,181 games/hour on trained
`w160l8` and from 18,302 to 25,294 on seeded `w384l8`. Explicit two-worker
runs reached 27,584 and 20,895. Each arm played and Command-replayed all 512
games. Seeded actions, state digests and endings agreed across MLX arms.
Trained trajectories varied even between the two-worker runs. Record both
replay verification and cross-run trajectory agreement when comparing these
recipes.

Process the same checkpoint bytes and deals at 64 slots and two replay
threads per worker. Keep end-to-end wall time separate from the slowest
worker's play time, and retain load averages alongside the rates. Mini and
seeded L4 recipes still cite independent-process measurements from
`cbf310414`. The trained L4 multi-worker rate remains unmeasured.
[Paired evaluation throughput](../../../experiments/reports/eval_throughput.md#maximum-throughput-evaluation-recipes)

## Rust build capacity (MTG-587, 2026-12-01)

Keep the 16-core, 128 GiB M4 Max as the default for three or more open
Tasks and stagger heavy builds when they overlap. Target seeding saved a
median 4.24 s per pair (arm medians 59.75 s cold, 52.11 s seeded) from fresh
checkout to a directed TLA pass after a state and card edit; on an unedited
checkout it cut 11.87 to 5.10 s. The Python
crate split cut a warm binding edit's `maturin develop` from 34.90 to 8.54 s.
The retained state-and-card workload still took a median 46.15 s, 225.86 CPU-s,
4,440 MiB peak RSS and a 3.13 GiB target. At that measured rate, three such
builds would demand 14.7 of 16 core-equivalents and four would demand 19.6.
This is a capacity estimate from serial runs. Peak RSS comes from system
`time`, and target `du` includes cloned files. The laptop had 111 GiB free at
closeout. [Worktree receipts](../../../docs/benchmarks/worktree-seeding.md) ·
[Rebuild receipts](../../../docs/benchmarks/engine-rebuild.md)

The full seeded state-and-card verifier took 234.18 s and 944.24 CPU-s on
one M4 Max run, averaging 4.0 core-equivalents through checkout and receipt.
One-minute load rose from 16.23 to 60.64. This is the workload to allow for
when scheduling rules and state verification. The paired timings above cover
one card test. Keep staggering overlapping heavy builds.
[Full verification sample](../../../docs/benchmarks/engine-rebuild.md#seeded-state-and-card-verification)

Use `mini-heart` as the first option for sustained local overflow after
freeing space, matching the laptop's Rust toolchain and installing the nested
target hook and shared sccache. Start with one heavy build on the 8-core,
16 GiB M1. Two would demand 9.8 core-equivalents at the laptop's measured rate,
and the mini's last snapshot had 27 GiB free and no sccache. A 10 GiB cache and
two 3.13 GiB targets alone would leave about 11 GiB for other growth. Confirm a
second build only after measuring wall time and memory pressure there.

Use hourly Modal for occasional Linux overflow if needed. Linux builds warm
their own cache. Keep macOS extension checks local. At the published
non-preemptible Sandbox rates, a request of 4 physical cores and 16 GiB costs
USD 0.95184 per hour at the request floor. Revisit a dedicated Linux host when
recurring measured spend reaches its monthly price or remote cache persistence
would materially reduce build time. OVHcloud's 8-core, 64 GB Advance-2 with two
960 GB NVMe drives lists USD 198/month and USD 198 setup. That is about 208
Modal sandbox-hours a month, or 416 in the first month, before credits, taxes,
or usage above the request. These are price crossovers. The mini and rented
hosts have no build timings, and Ubuntu Rust Tests timing remains for CI.
[Modal pricing](https://modal.com/pricing) ·
[OVHcloud US Advance](https://us.ovhcloud.com/bare-metal/advance/)
