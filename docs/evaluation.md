# Evaluating manabots

Evaluation measures strength from outside the training loop, and its scores
never reach the loss. The unit of measurement is a deal, two players are
compared on the same deals from both seats with both decks, and only finished
games that replay exactly count. This guide covers that contract first, then
the anchors, the bounded ways we probe for weaknesses, and the tools.
Training-time monitoring that calls this machinery is in
[training.md](training.md#monitoring); reading reports is in
[experiment-metrics.md](experiment-metrics.md).

- [One deal](#one-deal)
- [What counts](#what-counts)
- [Anchors and ratings](#anchors-and-ratings)
- [Beyond win rate](#beyond-win-rate)
- [What we know](#what-we-know)
- [Quick local evaluation](#quick-local-evaluation)
- [Comparing measurements across revisions](#comparing-measurements-across-revisions)
- [Etude evaluation](#etude-evaluation)
- [Search evaluation](#search-evaluation)
- [Continuing an evaluation](#continuing-an-evaluation)
- [Performance evidence](#performance-evidence)
- [Card data](#card-data)
- [Real-game value lens](#real-game-value-lens)
- [Tactics suite](#tactics-suite)
- [Frozen-policy attacks](#frozen-policy-attacks)
- [LLM players](#llm-players)
- [Forge external evaluation](#forge-external-evaluation)
- [Open direction](#open-direction)
- [Ownership](#ownership)

## One deal

A deal is one seeded shuffle. Two players meet on it four times, swapping decks
and seats, so the luck of the draw and the advantage of going first cancel in
the comparison. With mirrors, each player also pilots each deck against itself,
for eight legs.

![A seeded deal is played four times between two players, swapping decks and seats, and only finished, replay-verified games are scored, with uncertainty from resampling whole deals.](images/evaluation-deal.svg)

The seed of every game is derived from the arena name, content suite, deal and
participant role (`candidate` or `opponent`) via `derive_player_seed` in
[`manabot/eval/pairing.py`](../manabot/eval/pairing.py) (derivation id
`pairing-deal-role-v1`):

```python
identity = canonical_sha256(
    {
        "derivation": "pairing-deal-role-v1",
        "arena": spec.arena,
        "content_suite": spec.matchup.content_suite,
        "deal": deal,
        "participant": participant,
    }
)
return int(identity[:16], 16)
```

Because the seed reads neither player's bytes, precision nor registration, an
opponent plays the same random stream against every candidate on a deal (for
paired initial-versus-final comparisons) and `bf16` / `tf32` share `float32`
seeds. Each leg's game id is `f"{spec.arena}:{match.key}:{deal}:{leg}"`.
Historical records retain `arena-pair-deal-player-v1`; trajectories of stored
games are always reproduced by replaying their `GameRecord`, never by
re-deriving seeds.

- Legs of one deal are not independent samples. Uncertainty is a paired-deal
  bootstrap over whole deals (`bootstrap_mean_interval` in
  [`manabot/eval/results.py`](../manabot/eval/results.py)), and a single deal
  has none.
- Repeating a deal seed is not a new sample.
- Held-out deals never reach training. A run's selection rule is
  `last-complete-raw`, never the best evaluation, so no result is picked by
  looking at the test.

## What counts

Only terminal, replay-verified games score, and a terminal draw scores one
half. Crashes, timeouts, truncations, command caps and failed replays keep
`valid=False` and `score=None` in `plays` (`eligible=False`, `win=None` in
`card_plays`), retain their failing `GameRecord` under `failures/` when an
output directory is set, and never earn credit. A cohort with an unscored game
is rejected rather than quietly trimmed, while card evaluation admits each leg
individually so sibling valid legs still count.

Uncertainty resamples whole deal blocks rather than individual games.

- A replay verifies recorded actions in a fresh scalar engine
  (`managym.replay.walk`) and matches pre/post state digests and winner. Replay
  verifies exact execution, not that two devices compute the same policy.
- An infrastructure failure requests an Etude retry. It is never a player's
  forfeit; invalid native games keep null scores and their failure evidence.
- Game-level intervals describe one checkpoint's evaluation noise. A claim
  about a training method needs independent training seeds
  ([experiments](experiments.md#how-a-claim-gets-made)).

## Anchors and ratings

Working anchors are the rule-based `heuristic` player and frozen checkpoints.
Select `--opponent heuristic` for local head-to-head evaluation or
`Code(name="heuristic", config={"version": "native-v4", "max_actions": 64})` in
an Etude benchmark. Vector evaluation seats the built-in heuristic natively
through the [native heuristic rules](engine.md#built-in-heuristic) with one
heuristic instance per game so step-local declaration plans match training's
native opponent. New heuristic seats use `version="native-v4"` (compute class
`heuristic-cpu-v4`) and bind the native rule sources under
`managym/src/agent/heuristic/`, native policy driver (`player_policy.rs`),
Python bindings (`heuristic_bindings.rs`), and adapter as their source
identity. The `managym` wheel includes engine sources at their original package
paths, so installed validation hashes the same paths and bytes as a checkout.
Results recorded against earlier heuristic versions (`native-v3`, `native-v2`
and the Python heuristic) retain their original identity.
A changed anchor identity needs a new version, never a relabeling of old games.
Etude keys a `Code` player by name and config. Set `config={"version":
"native-v4", "max_actions": 64}` for a new built-in heuristic tournament with
a 64-action cap. Paired-deal admission rejects a missing or different version
(including `native-v3`) with an error directing you to use a new tournament.
The throughput probe declares this version and size. Run the current heuristic
under new tournament and seating identities. Use the revision that wrote an
existing tournament to resume it.
The code anchors `scripted_greedy` (`Code(name="scripted_greedy")`) and
`random` (`Code(name="random")`, `manabot.sim.anchors`, frozen v1 sources)
remain admissible for diagnostics and baseline learning regression, not as
working strength anchors. Head-to-head
[tournaments](../experiments/reports/head-to-head.md) play chosen checkpoints
against each other on shared deals.

Any rating belongs to one tuple of content suite, information boundary, compute
class and arena version, and never crosses those boundaries; one anchor fixes
the origin, so differences carry meaning and the absolute number doesn't. The
full contract, including why the payoff matrix stays visible and why search
players sit in their own compute class, is the
[skill rating contract](../manabot/RESEARCH.md#skill-rating-contract).

## Beyond win rate

A win rate can rise while a specific skill is missing. Beside paired win rate:

- **[Real-game value lens](#real-game-value-lens)** (`manabot.eval.value_lens`,
  `scripts/run_value_lens.py`) separates reducible critic error from future draw
  and sampling variance on held-out roots stratified by game progress, and
  re-scores candidate checkpoints on identical cached roots.
- **[Tactics suite](#tactics-suite)** scores admitted win-or-lose tactical
  positions across eleven skill categories (lethal, race, alpha strike,
  blocking, combat tricks, holding up, threat assessment, sequencing, mana,
  stack, and multi-world playing around),
  each verified by a two-sided proof against every legal opponent reply. It
  provides fast training feedback and competency diagnosis, not a substitute for
  paired tournaments on release decisions, and must not be pooled with full-game
  ratings.
- **[Frozen-policy attacks](#frozen-policy-attacks)** trained an attacker
  against a frozen checkpoint under a declared budget and prediction (retired
  from `main`). A failed attack never certifies equilibrium; the result is a
  lower bound on exploitability from the attacks we can afford.

## What we know

- **The anchor itself moves.** Revising the `heuristic` player on 2026-10-24
  raised it from 18.3% to 62.0% as UR against MTG-183's update-1,750 GW over
  300 held-out games, and from 10.8% to 34.3% across all ten Elemental decks
  over 400 games, without slower decisions
  ([heuristic strength](../experiments/reports/heuristic-strength.md)). Ratings are
  pinned to an anchor version.
- **Matchup tables measure the pilot and the cards.** A four-card swap moved a
  matchup by 55 points ([exp-08b](../experiments/reports/exp-08b-ancestral-dose.md)).
- **A matched-budget exploiter reached 23.5–26.0%** against the distilled
  student in an earlier world, so it was not farmable at that budget; stronger
  attackers were untested ([exp-11](../experiments/reports/exp-11-curriculum-exploitability.md)).
- **An N-game evaluation once played one deal.** A seed bug made every game
  replay the same shuffle, and the seat-advantage claims built on it were
  retracted ([F1 and F3](../paper/understanding.md)). Derived seeds and replay
  verification are the response.

## Quick local evaluation

Train the two-update local recipe, then score its final EMA policy against the
native heuristic on the selected Allies/Lessons setup using
`manabot.eval.head_to_head`:

```sh
uv run etude train manabot/recipes/local.py
uv run python -m manabot.eval.head_to_head \
  --candidate ~/.etude/track/local/out/policies/00000002-ema.safetensors \
  --opponent heuristic \
  --deal-seed 101 --out .runs/local-check
```

```text
~/.etude/track/local/out/policies/00000002-ema.safetensors: 1/1 deals, score 0.500
evidence: .runs/local-check
```

The local recipe writes under `$ETUDE_HOME/track/local` when `ETUDE_HOME` is
set. If `local` already exists, use `--experiment NAME` to train another run
and replace `local` in the checkpoint path with that name.

- `--candidate` and `--opponent` accept any local policy file (`.safetensors`,
  or `.pt` from an earlier revision) or code anchor (`heuristic`,
  `scripted_greedy`, `random`; `--opponent` defaults to `heuristic`). Repeat
  `--candidate` to compare multiple checkpoints against the same opponent on
  shared deals (for example initial vs. endpoint).
- Repeat `--deal-seed` for more paired deals; `--include-mirrors` plays all
  eight legs; `--matchup` takes an `AuthoredMatchup` JSON for another admitted
  roster, or a `DeckMatchup` JSON of two deck lists. A checkpoint that recorded
  exact decks must already admit that setup; nothing is converted. A checkpoint
  that recorded none, such as a TLA frontier run, plays only a `DeckMatchup`.
- `--device` (`cuda`, `mlx`, `mps`, `cpu`) defaults to automatic selection via
  `select_device()`; `--precision` defaults to `float32`, or pass `bf16` /
  `tf32` explicitly. `--workers` sets Etude's evaluation worker processes.
- `--game-seconds` and `--max-commands` bound each game. Failed legs write their
  `GameRecord` JSONL under `$ETUDE_OUTPUT_DIR/arena/<match>/failures/` when that
  variable is set; every played leg is still stored inside its Etude evidence
  blob.
- Re-running against the same `--out` directory plays only the deals not yet
  delivered there, whichever deals the earlier run named. A deal is delivered
  once every leg has a score; a deal that failed outright, or stored a timed-out,
  truncated or replay-failed leg, is played again under the same match.

Local head-to-head runs the same vectorized `manabot.eval.vector.play_pairings`
engine, in-memory `managym.replay.walk` verification, and Etude `Result` tables
(`plays`, `behaviour`, `card_plays`, `card_counts`, `cards` + blobs) as
launched benchmarks, without renting hardware or touching the network. Exit 0
means every requested deal completed with valid replayed games; 1 means an
incomplete or failed deal.

Python callers invoke `head_to_head` directly (which is also how
`manabot.recipes.baseline` and `manabot.verify.learning_regression` score
initial and endpoint checkpoints against `Code(name="random")`):

```python
from pathlib import Path

from etude.eval.records import Code, checkpoint_player

from manabot.eval.head_to_head import head_to_head

scores = head_to_head(
    Path(".runs/local-check"),
    candidates=[checkpoint_player(initial_ref), checkpoint_player(final_ref)],
    opponent=Code(name="random"),
    deals=(101, 102, 103, 104),
)
# [DealScore(candidate=CheckpointPlayer(...), deal=101, legs=(0.0, 1.0, 0.0, 1.0)), ...]
```

Each returned `DealScore(candidate, deal, legs)` is read back from Etude's
`plays` table through `statsdb`.

## Comparing measurements across revisions

Seat an older checkpoint alongside its comparator in the same evaluation on
one revision to compare them directly. Etude reports can also line up existing
measurements across revisions when the opponent identity, decks, deals,
decision settings and choice of raw or averaged policy match. Throughput
comparisons also require the same machine. For a comparison within the
training corpus, verify that both runs trained on the evaluation matchups by
the selected updates. A matchup outside a checkpoint’s corpus measures transfer.
See [training corpus](observation-and-model.md#what-a-checkpoint-is-bound-to).

Check the revisions between the measurements for a declared change that
affects the metric. Pinned-pilot recordings give the reason for a change in
what a stored policy computes. Engine Budget records the reason its reference
moved, and the heuristic source hash binds the native rules. When a relevant
change intervenes, measure both participants on the same revision.

Etude keys a `CheckpointPlayer` by its checkpoint bytes and flat seat options
(`Player.config`), never mutable producer metadata such as `writer_revision` or
`stored_programs`, so resumed tournaments keep stable participant keys across
code revisions. Provenance fields (`writer_revision`, `stored_programs`) remain
in the checkpoint container metadata and in historical receipts.

Score early learning on the raw learner. An averaged export can still be
close to initialization while the raw policy is improving.

## Etude evaluation

Etude runs every evaluation as a plain, importable top-level synchronous
function inside its persistent worker pool: `play(match)` for one match at a
time (`EvalJob(play=...)`) or `play_batch(matches, emit)` for vectorized waves
(`EvalJob(play_batch=...)`). Etude owns the worker processes,
checkpoint-locality bucketing, retries and performance records; each worker
loads and caches its own checkpoints through `manabot.eval.agents`.

Torch and MLX workers can seat a private Scene checkpoint and a v11 checkpoint
in the same paired deal (or two Scene checkpoints with different encoders or
layouts). Each checkpoint reads the native decision of its own seat.
The two policies must agree on action capacity, overflow and own-decision
capture. Automatic selection checks whether MLX can score every seated
checkpoint: Scene checkpoints, supported v11 checkpoints, and mixed Scene-vs-v11
deals prefer MLX on Apple Silicon. Non-safetensors checkpoints and v11
checkpoints with a `ModelConfig` field outside the MLX forward's supported set
off its default use CUDA where available, then MPS or CPU (Etude's Metal lane
uses MPS or CPU for these deals). An explicit `--device mlx` request on an
unsupported checkpoint fails at admission naming the portable-checkpoint
requirement or the unsupported field. Automatic batch results record the
backend and device used for each deal.

TLA trophy evaluation sets `play_batch=play_batch` on its `EvalJob` and
declares precision on each deal's config (`Deal.precision`). `play_deals`
resolves each deal's `PairingSpec` and emits spec and device errors for the
affected matches. It groups the remaining deals by their selected device and
plays each group with that device's resident policy cache.

```python
from collections.abc import Sequence

from etude.eval.records import Match
from etude.eval.result import Emit

from experiments.tla_trophies import Deal, pairing_spec
from manabot.eval.batch_play import play_deals


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)
```

A caller can supply its own cache to run the entire wave on a chosen device.
Every maintained evaluation callback runs through `play_deals` (which delegates
to `manabot.eval.vector.play_pairings` over one `RecordedVectorEnv` per worker).
`admit_pairing` admits any pair of `(CheckpointPlayer | Code, CheckpointPlayer | Code)`
— checkpoints (including `local_update` search, `blank_decision_memory`, and
per-seat `mana_payment` overrides flat in `Player.config`) and code anchors
(`heuristic` with `version="native-v4"`, `scripted_greedy`, `random`), with no
`PlayerRegistration` blob in `Player.config`. Code-only matches build their
seats without initializing a device.

Each worker runs one vector at a time with a configurable slot ceiling
(default 64). It sizes each vector from the remaining legs and backfills
finished slots as deals complete. When a seat is the built-in
`heuristic` (`Code(name="heuristic", config={"version": "native-v4", ...})`),
the vector runner seats it natively with its declared `max_actions` cap (for
example `("agent", "heuristic:64")` or `("heuristic:64", "agent")`). Every
active slot against the heuristic therefore surfaces only checkpoint decisions
and contributes a row to each round's forward batch. Python code seats
(`scripted_greedy`, `random`) run as `("agent", "agent")`, keeping one
code-player instance per game so per-game state persists across decisions.

The vector runner groups v11 observations by `(checkpoint_digest, precision)`,
prepares one host batch per key per round (including seats that blank decision
memory), and calls the worker's cached synchronous `Logits` forward
(`Prepared[np.ndarray] -> np.ndarray` of float32 masked logits). It owns
policy-cache capacity directly: grouping pending deals by checkpoint set,
preferring already-resident policies, reserving a deal's policies until its
last leg finishes gameplay, and releasing capacity so waiting deals admit
cleanly (a failed load is never held). A deal encodes at the larger row budget for each
limit across its seated checkpoints. For example, a 512-fact control plays a
2,048-fact candidate at 2,048. Deals can share a vector when their resulting
layout, action overflow and decision-memory capture settings match. Each seat
keeps its trained mana settings by default. To compare live payment modes,
seat the same checkpoint twice with different `CheckpointPlayer.config`
values. Etude keys the participants by checkpoint bytes and config. Each
replay records the payment mode of each seat.

```python
from etude.eval.records import CheckpointPlayer

auto_seat = CheckpointPlayer(checkpoint=u1868_ref, config={"mana_payment": "auto"})
manual_seat = CheckpointPlayer(checkpoint=u1868_ref, config={"mana_payment": "manual"})
```

[Checkpoint compatibility](observation-and-model.md#observation-limits-and-compatibility)

When a leg finishes, the slot writes one `LegContext`
(`manabot.sim.card_evidence.LegContext`) to `record.context["evaluation"]` and
submits the in-memory `GameRecord` to background replay threads
(`concurrent.futures`, waited with `FIRST_COMPLETED`, while `managym.Env`
releases the GIL during `reset`, `step`, and `state_digest`) while the main
loop continues stepping active slots. `settle_leg` runs a single
`managym.replay.walk(record, capture_cards=True)` pass with
`manabot.eval.behaviour.Play()`, encodes the gzipped `GameEvidence` blob in
memory, and `pairing_result` assembles the Etude `Result` (`plays`, `behaviour`,
`card_plays`, `card_counts`, `cards`, and blobs) with zero `/dev/shm` scratch
files or per-deal disk round-trips. The runner yields each `(match, Result)`
as its replay completes and pauses new leg seating while settled games waiting
in replay reach the vector's slot count. If all live legs finish at that limit,
the runner keeps the idle vector open until a replay completes. A checkpoint
forward failure drops only the matches using that `(checkpoint, precision)`
and backfills. The runner emits a `ForwardError` for ordinary failures and
preserves `RetryRequested` for Etude to reschedule those matches.

For a local Etude run, pass the callback to `active.play_batch(play_batch)`.
To evaluate throughput on the held-out trophy deals through Etude's worker
pool, fetch the corpus and a trained checkpoint, then run the probe with a
fresh output directory. See the
[artifact commands](../experiments/reports/eval_throughput.md#reproduce).

```bash
uv run python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/w160 \
  --runner managed --precision bf16 --deals 128 \
  --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
```

```text
etude: eval: 2 workers on metal for … (default), 1 bucket, 128 matches
```

On Apple Silicon with MLX installed and no `--device` flag, Etude sets
`ETUDE_EVAL_DEVICE=metal` and each worker selects MLX bf16, playing 128 deals
(512 replay-verified games) in 64-deal waves. Each worker steps its games, runs
inference and verifies replay in the same process. Pass `--runner vector` (the
default) to run the same deals through Manabot's standalone worker pool, or
`--runner vector --workers 1` to compare a single worker on the same deals in a
fresh output directory.

Both runners use the `eval-throughput` arena and derive the same game seeds for
each deal (`pairing-deal-role-v1`). For trace comparisons, use
`--precision float32` and keep the runner and worker count fixed.

| Option | Default and meaning |
| --- | --- |
| `--runner` | `vector` (default, standalone Manabot workers) or `managed` (Etude persistent worker pool via `active.play_batch`). |
| `--device` | With `--runner managed`, Etude picks the lane. The worker default ignores ambient `MANABOT_EVAL_DEVICE` and selects MLX on Metal when it can score the checkpoint, then MPS or CPU. Explicit choices must belong to Etude's lane (`mlx` or `mps` on Metal, `cuda` on CUDA, `cpu` on CPU). With `--runner vector`, device selection reads `MANABOT_EVAL_DEVICE`, then `ETUDE_EVAL_DEVICE`, then picks the first available compatible device in the order CUDA, MLX, MPS, CPU. |
| `--workers` | Vector only. Maximum standalone Manabot workers. Defaults by device are below. On `--runner managed`, Etude sizes its pool from the host's hardware (overridable with `ETUDE_EVAL_WORKERS`). |
| `--deals` | `128` by default. Each deal uses two distinct held-out pools. The corpus supports 436 deals from 873 playable pools. |
| `--checkpoint` | Use a local v11 or Scene `.safetensors` policy. Omitting it generates the seeded v11 `w384l8` checkpoint. `--random-width 160` selects `w160l8`. |
| `--precision` | `auto` uses the checkpoint shape and available hardware. Pass `float32` or `bf16` to select either explicitly. |
| `--layout padded` | Vector only, v11 checkpoints only. Use full observation capacities for a reference comparison. Omit it to select the device layout automatically. |
| `--profile-inference` | Vector only. Write per-worker forward phases and counters to `performance.json`. CUDA diagnostics synchronize each forward. |
| `--slots` | Up to 64 game slots per vector worker by default. |
| `--replay-workers` | Two replay threads per vector worker by default. |

When `--workers` is omitted on `--runner vector`, `recommended_workers` picks
the worker count from the resolved target:

| Device | Default `--workers` |
| --- | --- |
| `mlx` | `2`, capped at `max(1, legs // slots)` |
| `cuda` | `min(4, cpus // 3, VRAM // 3 GiB)` (at least `1`), capped at `max(1, legs // slots)` |
| `mps` | `1` |
| `cpu` | `min(cpus, deals)` |

`usable_cpus()` uses process CPU affinity or `os.cpu_count()` and applies any
lower cgroup v2 `cpu.max` quota. On CUDA, `cuda_memory_bytes()` queries free
VRAM via `nvidia-smi` on the first GPU in `CUDA_VISIBLE_DEVICES`, or GPU 0
when unset. If the query fails, it uses
`torch.cuda.get_device_properties(0).total_memory`.

The CLI writes and prints `summary.json` alongside the `arena/` diagnostics.
It records game counts, end-to-end `games_per_hour`, the `device` workers
actually used, resolved `precision`, replay verification and host load averages
at the start and end. It reports mean rows per forward; when per-call batch
sizes are available, `row_weighted_mean_rows` gives the mean batch size
experienced by a policy row, and `p50_rows` and `p90_rows` describe the
distribution across calls. Both `--runner vector` and `--runner managed`
aggregate per-worker `BatchReport` metrics into the same summary schema:
`workers`, `play_games_per_hour` (games divided by the slowest worker's
`play_seconds`, which excludes process startup and policy-load skew),
per-worker `process_peak_rss_bytes` (process-lifetime high-water RSS in bytes,
normalized across macOS and Linux), and `policy_load_seconds` (the slowest
worker's time verifying cold checkpoint inputs and loading weights).
Single-worker runs report `stage_seconds` and `largest_stage`
(for one vector worker, `other_arena` includes any wait for replay).
Multi-worker runs report `worker_forward_seconds` (the sum of overlapping
worker forward durations) and omit `stage_seconds` and `other_arena`. In vector
and managed runs, `background_replay_seconds` sums replay durations across
workers, which can overlap each other and gameplay. Each live decision round
divides its elapsed time among the active slots. A game's budget and recorded
execution time use its share. The Etude run deadline covers admission, replay
and result delivery too.

Vector evaluation, pooled search, and Academy open fixed weights
through `PolicyEvaluator`. Its v11 layout defaults to the fastest measured
layout for the device. CUDA buckets observation shapes and packs live
attention tokens. CPU and MLX trim unused columns, and MPS buckets attention
columns and live fact rows. Use `experiments/eval_throughput.py --layout padded`
to benchmark with full observation capacities. The [matched L4 trial](../experiments/reports/eval_throughput.md#trained-tla-checkpoints-on-runpod-l4-mtg-693)
records the throughput and paired game outcomes for both CUDA layouts.

Each forward projects the observed rows and reuses the catalog on the device.
The forward profile records host preparation and the nested transfer, model,
synchronization, readback and mask phases where the backend exposes them.
CUDA event durations and transfer counts sit beside the host timers. Use
unprofiled runs for the games/hour comparison and separate profiled runs for
phase and transfer diagnostics. Paired Etude results record the resolved
layout, precision, compilation, device and backend for each checkpoint seat in
`Result.execution`. Scene uses its native graph rows (`PreparedScene`) through
`load_scene_evaluator` on Torch or MLX (with `layout=None`). MLX Scene seats
record `compiled=true` for the bucketed board trunk.
[Scene profiling on M4 Max](../manabot/backends/mlx.md#scene-profiling-on-m4-max)

The [M4 Max synchronous worker smoke](../experiments/reports/eval_throughput.md#etude-synchronous-worker-smoke-mtg-527-november-29-2026)
records the managed and standalone measurements and their host load.

On the M4 Max release panel, both two-worker MLX bf16 runs at each width
finished 512 replay-verified games faster than the one-worker reference.
The seeded `w384l8` traces matched across all MLX arms. The trained
`w160l8` passed replay in every arm and its recorded trajectories varied
between runs. See the measurements and Apple Silicon and RunPod commands in
[maximum-throughput evaluation recipes](../experiments/reports/eval_throughput.md#maximum-throughput-evaluation-recipes).

Under the earlier Etude 0.5.0 agent-server runner on an L4, 64 slots, a 32-row
merge limit and two replay threads delivered about 28,000 games/hour across 128
held-out deals
([historical managed batching panel](../experiments/reports/eval_throughput.md#managed-batching-mtg-514)).

### In-process batched evaluation

`manabot.eval.workers` keeps the standalone multi-process pool behind
`--runner vector` so a caller can run the same batched evaluation without Etude.
Open a pool once to reuse its resident checkpoints across batches. Supply
`spec_for(match)` to resolve a deal's `PairingSpec` and `emit(match, outcome)`
to receive its `Result` or exception on the caller's thread.

```python
from pathlib import Path

from manabot.eval.agent_loader import select_device
from manabot.eval.workers import eval_workers

with eval_workers(2, device=select_device(), output_dir=Path(".runs/eval-batch")) as play:
    reports = play(matches, emit, spec_for)
```

The parent rejects duplicate match keys, resolves each spec once and balances
the deals in contiguous shards ordered by checkpoint set and precision. A bad
spec goes directly to `emit`. Workers write failing `GameRecord` logs under
`<output_dir>/failures/*.jsonl` (or all games when `keep_game_logs=True`). If a
worker exits, its unfinished deals emit errors with the exit code, the other
workers finish, and the next batch can start a replacement. One worker runs
directly in the caller's process.

Each completed shard or wave returns a `BatchReport` with its match count,
elapsed seconds, load and play durations, forward seconds and row counts for
successful calls, and process-lifetime peak RSS in bytes.

For direct single-process use, pass the resolved deals and a process-local
policy cache from `manabot.eval.agents`:

```python
from pathlib import Path

from manabot.eval.agents import policy_cache
from manabot.eval.batch_play import play_resolved, resolve_pairings

policies = policy_cache("cpu", capacity=4)
report = play_resolved(
    resolve_pairings(matches, emit, spec_for),
    emit,
    policies=policies,
    output_dir=Path(".runs/eval-batch"),
)
```

`PolicyCache` (`manabot.eval.agents`) verifies local checkpoint size and
SHA-256 before loading weights. It retains host metadata for at least two seats
per slot and keeps warm entries when a later batch uses fewer slots. Its weight
limit is `capacity` forwards keyed by digest and precision. Admission prefers
resident policies, reserves them until their deal settles, and evicts the least
recently used idle policy when space is needed. An invalid receipt or a deal
requiring more policies than capacity emits a match-local error. Small batches open only the slots their legs need. Checkpoint opponents and
heuristic opponents share one vector. When active paired-deal legs include a
`local_update` search seat, `play_pairings` gathers the root priors in the
ordinary checkpoint batch and pools the waiting worlds by policy, precision
and depth. One `managym.search.rollout_values` call advances each group.
Each ply has one policy and critic forward, split at the rollout row limit.
Paired legs and their Command replays use the same recording and verification
as ordinary checkpoint seats.

Give an Etude checkpoint player a `local_update` config to seat it with
search in this arena.

```python
from etude.eval.records import checkpoint_player

searcher = checkpoint_player(ref).model_copy(
    update={
        "config": {
            "local_update": {
                "worlds": 16,
                "depth": 12,
                "decision_seconds": 5,
                "prior_floor": 0.01,
                "sampling": "physical_deal",
            },
        }
    }
)
```

Pooled search requires `sampling="physical_deal"` and compact rollout evidence
(the default). It draws worlds from open decklists with the same sampler as
Academy. The checkpoint must have a signed-outcome critic and take
observation-only inputs. The optional prior floor defaults to zero. If it leaves
one offer, search commits that offer without drawing worlds. You can specify
`worlds` rollouts per searched offer or a `rollouts` target per decision. Search
divides the target by the number of offers that survive pruning and rounds the
world count up. The search settings live in `Player.config["local_update"]` and
the game record keeps the committed action and its state digest.

`resident_policies()` keeps one process-local `PolicyCache` keyed by the
resolved `EvalTarget`, so switching `MANABOT_EVAL_DEVICE` in a test gets a
fresh cache. `policy_cache(device, capacity)` constructs a cache wired to
`load_with_precision` and the backend allocator's eviction hook. To supply your
own loader, construct `PolicyCache(load, capacity, on_evict)` where
`load(ref, precision)` returns an evaluator that prepares its own native
rows, accepts a host `Prepared` batch, and exposes its execution settings.
Search uses the evaluator's critic and logits. Checkpoint choices use its
logits. Both can share one copy of the weights.

Vector games record compact decision annotations carrying only runner-owned
facts: actor, revision, `player_id`, `player_seed`, `player_decision_ordinal`,
`policy_rng_seed`, and `latency_seconds`. They omit per-decision
`frame_sha256`, `chosen_offer`, and `action_space_kind` (the recorded state
digest binds the action space and the recorded action index binds the choice).
For a native-heuristic leg, the game record holds only surfaced checkpoint
actions, digests, and annotations: replay recomputes heuristic turns between
surfaced checkpoint decisions and binds them with the next surfaced digest and
final digest. `decisions`, per-player latency, and `max_commands` count
surfaced checkpoint decisions. Readers check `frame_sha256`, `chosen_offer`,
and `action_space_kind` when present in historical records and accept compact
records without them. Academy Replay shows the checkpoint's recorded decisions
and the heuristic's reconstructed choices, each from the seat that made it.

`manabot.eval.agent_loader.load_with_precision(checkpoint, precision, device=...)`
returns a `PolicyEvaluator` at the declared precision. Calling it on a host
`Prepared` batch returns masked float32 logits. Its `forward(batch)` returns
both masked logits and critic values. Academy uses the same checkpoint
loaders.
`select_device()` resolves the target in order: explicit argument,
`MANABOT_EVAL_DEVICE`, `ETUDE_EVAL_DEVICE` (`metal` → `mlx` when the MLX extra
and Metal are usable and MLX can score the checkpoint, else `mps`; `cuda` and
`cpu` as named; unknown values
raise `ValueError` naming the variable), then the first available device in the
order CUDA, MLX, MPS, CPU (skipping MLX when a checkpoint is non-safetensors or
is a v11 checkpoint that sets an unsupported `ModelConfig` field off its
default). Install MLX for Apple Silicon Metal with `uv sync --extra mlx`.
[MLX Metal evaluation](../manabot/backends/mlx.md)

Loading an MLX policy casts its fixed weights once to the declared dtype. v11
pre-encodes the card catalog and runs attention eagerly in both precisions.
Scene caches card rules on demand and runs a shape-bucketed compiled board
scorer. The worker prepares the inputs and calls the forward. The checkpoint
sampler uses each decision's recorded seed for NumPy PCG64 sampling.

Use `manabot.eval.agent_loader.recommended_eval_precision(device, model)` when
authoring an experiment off-GPU. It chooses from the device family and model shape.

| Device | Recommended precision |
| --- | --- |
| CUDA | bf16 for v11 with attention enabled, hidden width ≥160 and head width divisible by 8. Otherwise float32. |
| MLX | bf16 at hidden width ≥160 (v11 `hidden_dim` or Scene `width`). Otherwise float32. |
| MPS, CPU | float32 |

On the L4, 32-, 40- and 48-wide bf16 heads used memory-efficient SDPA.
20- and 36-wide heads fell back to math SDPA and ran slower than float32.
The shared CUDA and MLX width floor keeps `w64` in float32.
[L4 evaluation precision profile](../experiments/reports/eval_precision_profile.md)

On the M4 Max, eager MLX bf16 improved median throughput over compiled float32
by 46% on the trained `w160l8` and 37% on the seeded `w384l8`. On MPS, bf16
changed throughput by −2% and +3%, with overlapping ranges.
[Full-game precision panel](../experiments/reports/eval_throughput.md#full-game-precision-defaults-mtg-513)

At runtime, `resolve_eval_precision(device, model)` falls back to float32 if
`bf16_supported(device)` is false. Explicit bf16 requires CUDA bf16 support,
MLX with Metal, or MPS on macOS 14.0 or newer.

A checkpoint with a decision-memory encoder has its log prepared with the
observation. A seat whose player config holds `blank_decision_memory: True`
plays the same bytes with the log zeroed at every decision, registered as a
distinct player. [Reliance comparison](observation-and-model.md#whole-game-decision-memory).

`pairing_result(match, spec, settled)` returns the shared Etude `Result`
carrying `plays`, heuristic `behaviour` counts, and [card data](#card-data)
tables and blobs. Every maintained evaluation entry point returns this one
`Result`.

Checkpoint compute classes follow the declared precision and `numpy-pcg64-v1`:
float32 uses `etude-policy-f32-auto-v1` as the trace-parity reference, and
bfloat16 uses `etude-policy-bf16-auto-v1`. Compare bfloat16 across devices by
score and count matching traces separately. The paired runner uses the same
player seeds (`pairing-deal-role-v1`) across precision settings.
Historical trophy declarations use
`tla-trophies-held-out-32` and their original heuristic. Resume those
tournaments from the revision that wrote their games. For a fresh tournament,
choose a precision and heuristic version while authoring the experiment.
Write both as literals and pass them to `held_out_jobs` and `report` so the
tournament keeps its name when the recommendation or current heuristic changes.

```python
from experiments.tla_trophies import held_out_jobs, report as trophy_report

PRECISION = "bf16"
HEURISTIC_VERSION = "native-v4"


def eval_jobs(state):
    return held_out_jobs(
        state.runs, precision=PRECISION, heuristic_version=HEURISTIC_VERSION
    )


def report():
    return trophy_report(precision=PRECISION, heuristic_version=HEURISTIC_VERSION)
```

The example suits CUDA models with 48-wide attention heads. It selects
`play_batch` with per-deal `"bf16"` precision, tournament name
`tla-trophies-held-out-32-native-v4-bf16`, and per-deal
`etude-policy-bf16-auto-v1` compute-class labels. The environment and heuristic seat
both record `native-v4`. On CUDA, the recommendation for `w160l8` (20-wide
heads) and `w64` is `"float32"`, which would give this declaration the name
`tla-trophies-held-out-32-native-v4`. Any other precision requires a heuristic
version.

**Failure.** The game loop checks `game_seconds` between decisions and enforces
`max_commands`. The vector runner holds live `GameRecord`s in memory, writes
`LegContext` to `record.context["evaluation"]` when a leg closes, and writes
`<output_dir>/failures/*.jsonl` for any failed leg (or all games when
`keep_game_logs=True`). Native `AgentError` and PyO3 `PanicException` during
construction, opening settlement or stepping isolate to the failing leg and
poison only that slot. The invalid score-null row names the acting seat when
the native receipt supplies one (`game_error_seat`). If a Python code seat hits
a native error while choosing an action, the runner records a crash for that
player and ends the game at the last committed action. The failure details live
in `LegContext.failure`. In both cases, other games continue.
`settle_leg` re-executes the `GameRecord` in a fresh scalar engine via
`managym.replay.walk`: a divergence or outcome mismatch marks
`replay_passed=False` / `outcome="replay_failed"` and `valid=False`
(`eligible=False` in `card_plays`). Invalid rows never become forfeits.
A match whose spec, admission, load, forward or finalization fails (or that
lacks a leg) raises or is emitted as its exception once while other deals
continue, so Etude records the match as failed and retries it on resume without
replaying already-delivered deals. Elemental also fails a match with no valid
replayed games, preserving its evidence, so an all-invalid smoke cannot report
success.

Cooperative clock checks cannot interrupt a stuck native call. Worker crashes
and retries belong to Etude's evaluation pool; callbacks do not create nested
game processes to replace that upstream behavior.

## Search evaluation

Matched-wall-time search evaluation compares search algorithms on the same
frozen checkpoint, hardware, and open-deck deals (TLA trophy deals by default,
or another open-deck population such as FDN via parameterized `search_eval_jobs`
and `play_search_match(..., pairing=...)`) without writing a custom Etude
runner. The shared internal harness lives in
[`manabot/eval/search_benchmark.py`](../manabot/eval/search_benchmark.py) (off
the published API, no `__all__`, and no backend/Torch/MLX imports);
[`experiments/search_ladder.py`](../experiments/search_ladder.py) holds the
pinned deployments, deal panels, CLI, and standing leaderboard schedule,
[`experiments/search_u1868_meta.py`](../experiments/search_u1868_meta.py) runs
strong-policy meta-parameter sweeps and per-bucket lift attribution across TLA
and FDN, and
[`experiments/search_auto_mana.py`](../experiments/search_auto_mana.py)
benchmarks rollout-only automatic mana payment on live manual games alongside
closed-deck live `auto` vs `manual` parity.

### Writing and seating a chooser

Write a chooser that takes a `DecisionContext` and its serializable `SearchArm`
configuration and returns a `SearchChoice`. The chooser never receives the live
`Env`; it evaluates leaves through the resident `Evaluator` and draws
determinized worlds lazily through `ctx.draw_worlds(n)`. Register it in a small
name→chooser table beside `BUILT_IN_CHOOSERS` and include its source file in
`search_environment` so Etude fingerprints edits to the chooser:

```python
# experiments/top2_flat.py
from pathlib import Path

from etude.eval.records import Match
from etude.eval.result import Result
from etude.jobs import EvalJob, ExperimentState
import numpy as np

from experiments.search_ladder import W384_DEPLOYMENT, frozen_arm
from manabot.eval.search_benchmark import (
    BUILT_IN_CHOOSERS,
    DecisionContext,
    SearchArm,
    SearchChoice,
    SearchDeal,
    play_search_match,
    search_environment,
    search_eval_jobs,
)
from managym.search import (
    Root,
    regularized_update,
    sample_search_target,
    worlds_for_rollouts,
)


def choose_top2_flat(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    if float(ctx.prior.max()) >= 0.98:
        return SearchChoice(int(ctx.prior.argmax()), reason="confidence-skip", skipped=True)

    order = np.argsort(-ctx.prior, kind="stable")[:2]
    restricted = np.zeros_like(ctx.prior)
    restricted[order] = ctx.prior[order]
    restricted /= restricted.sum()

    worlds = ctx.draw_worlds(worlds_for_rollouts(arm.budget or 16, len(order)))
    root = Root.from_physical_worlds(ctx.actor, worlds, order.tolist())
    (result,) = ctx.rollout_values([root], depth=arm.positive_int("depth", 12))
    q = np.full_like(ctx.prior, np.nan)
    q[order] = result.pooled
    target = regularized_update(
        restricted,
        q,
        np.full_like(ctx.prior, 1.0 / len(ctx.prior)),
        alpha=0.02,
        beta=arm.positive_float("beta", 0.02),
    )
    return SearchChoice(
        action=sample_search_target(target, seed=ctx.seed),
        reason="search",
        depth=int(result.commands.max()),
        root_branches=int(result.commands.size),
        commands=int(result.commands.sum()),
        mean_leaf_ply=float(result.commands.mean()),
        truncated_decisions=result.truncated_decisions,
    )


CHOOSERS = {**BUILT_IN_CHOOSERS, "top2_flat": choose_top2_flat}
ENVIRONMENT = search_environment(extra_sources=(Path(__file__),))
CANDIDATE = SearchArm(algorithm="top2_flat", budget=32, params={"depth": 12})


def play(match: Match[SearchDeal]) -> Result:
    return play_search_match(match, choosers=CHOOSERS)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    # Re-import from the canonical module so Etude's runpy discovery gets an importable callback.
    from experiments.top2_flat import play as canonical_play

    return search_eval_jobs(
        deployment=W384_DEPLOYMENT,
        environment=ENVIRONMENT,
        play=canonical_play,
        arms=(CANDIDATE,),
        opponents=(frozen_arm("w384l8", 0.5, "flat_mirror"),),
        panel="screen",
    )
```

Seat the algorithm using serializable `SearchArm` values (only the algorithm
name, optional integer `budget`, and JSON-safe `params` travel in Etude seat
configs—no live objects or dynamic plugin installation). A skipped root (such
as `confidence-skip` above) sets `skipped=True` and returns without drawing
worlds. The reason is for diagnosis, not how the skip rate is counted. Omit
`opponents` to seat the default strength anchors (raw from the same checkpoint
and the native-v4 heuristic) on the same 16 deals, or pass a frozen incumbent
from `frozen_arm(deployment, target, algorithm)` for a direct matched-time duel.
Calibration uses only the raw-opponent matchup and reads the raw intercept
directly from the raw opponent's seat in that match (no dedicated raw-vs-raw
shard is required). The heuristic matchup measures strength on the same panel
without changing the latency ruler.

### Running the ladder CLI

Run a local one-deal smoke check across `raw`, `flat_mirror`, `mirror_tree`,
and a registered chooser, or summarize recorded Etude runs into leaderboard
tables:

```bash
uv run --extra artifacts python -m experiments.search_ladder smoke --deals 1
uv run python -m experiments.search_ladder summarize \
  --input .runs/search-ladder --run <held-run>
```

`smoke` writes a small CPU checkpoint locally and plays all four replay-verified
open-deck legs per arm on a bounded native fixture. It prints latency, skip,
depth, and calibration diagnostics:

```text
arm           legs verified  mean_s  p95_s  skip%  depth  commands  next_budget(0.5s)
raw              4        4  0.0012  0.0017   0.0%    0.0       0.0  —
flat_mirror      4        4  0.0048  0.0094   0.0%    1.0       2.0  8 (measure-on-screen)
mirror_tree      4        4  0.0051  0.0122   0.0%    1.0       2.0  8 (measure-on-screen)
fixture          4        4  0.0015  0.0035   0.0%    0.0       0.0  4 (measure-on-screen)
```

Etude reads the initial w64 screen by default. Set `MANABOT_SEARCH_STAGE`
to a JSON file selecting `deployment`, `panel`, `pass_id`, `workers`, and
`comparisons`. Set `search_execution` to the Etude on-demand or pool and
native thread count, for example `{"placement": "rp-l40s-s6", "threads": 1}`
(the ladder default). CUDA search runs in eager mode with one OpenMP and MKL
thread per evaluator worker. Each comparison has a `name`, a `candidate` search arm,
and optional `target_seconds`. By default (`"opponent": "anchors"`), it
schedules raw and native-v4 opponents on the same deals (skipping the redundant
`raw vs raw` shard when the candidate is `raw`). An explicit
`opponent` search arm seats one opponent for a direct duel or timing-only
probe. Use `"opponent": null` to seat only native-v4.
Use `positions` for explicit deal indices, or `deals` to
take a prefix of the panel. A one-deal probe uses its own `pass_id` and
`"deals": 1`. Use `"panel": "confirm"` with explicit reserve indices to
schedule a fresh promotion panel. The three default comparisons (`raw`, `flat_mirror`,
`mirror_tree`) produce five matchup shards. Each shard reserves a whole machine.
Quote the whole stage before submitting it.

`summarize` reads stored tournaments and their deliveries. Repeat `--run` for
the shards of a ladder stage to pair both anchors on shared complete deals.
A grouped launch ID reads all of its tournaments, and an individual tournament
run reads one matchup. Use `--experiment` for a chooser in another experiment.
A stage file supplies display labels
and calibration targets. It cannot replace the recorded match keys,
checkpoint, or environment. The current checkout need not match the worker's
scoring revision. For historical raw-only stages, omit `--stage` to read only
what was held.

For calibration across shards, supply the candidate-vs-raw launch IDs in
measurement order with repeated `--run` (an older raw-vs-raw launch ID is only
needed for historical stages that lack in-match raw-seat timings). If you use
`--stage` for labels, repeat it once per launch, even when they all came from
the same file.

```bash
uv run etude launch experiments/top2_flat.py --rent rp-l40s-s6 --quote
uv run python -m experiments.search_ladder summarize \
  --experiment top2_flat --input r2://manabot/jobs/top2_flat --run <held-run>
uv run python -m experiments.search_ladder calibrate \
  --experiment top2_flat --input r2://manabot/jobs/top2_flat --run <held-run> \
  --comparison top2_flat --target 0.5
uv run python -m experiments.search_ladder calibrate \
  --input .runs/search-ladder --run <held-screen> --stage screen.json \
  --comparison flat --target 0.5
```

Both commands accept a local Etude directory or a bucket URI such as
`r2://manabot/jobs/search_ladder`. Calibration requires all 16 replayed
screen deals and rejects probe, confirmation and reserve panels. Repeat
`--run` in measurement order for several budget passes. If providing stage
files, give one per run or use `--stage initial` for the built-in stage.
Without stage files, use the recorded pass ID or algorithm as the comparison.
A null `next_budget` freezes the closest measured budget for confirmation.

For launched Etude timings, run `summarize` and `calibrate` with the repository's
locked Etude client. The reader joins each delivery's worker attempt to its held
allocation. A missing allocation leaves placement and match timing unverified.
The summary still shows the original replay scores. Historical screens without
placement in their schedule show their observed latencies, labeled unverified,
and cannot set a new budget.

Once a screen or confirmation stops, retry missing deals from the original
Etude stage and exact scoring source with `etude queue --retry-failed`. Keep the
original run as `--run` and pass the resulting launch or member ID as
`--retry-run` to `summarize` or `calibrate`. The reader keeps the original
schedule and its complete deliveries. It fills gaps only with a complete
four-leg replay for the same match key, environment and execution class from a
named retry, and still shows the original failure.

The report shows scores and signed differences with whole-deal 95% intervals,
paired and scheduled deal counts, latency and target compliance, and the
candidate/incumbent time ratio in a search duel. Direct differences use both
seats in the same games. Rung differences use only shared completed deals
against the same opponent. Work diagnostics include depth, leaf ply, root
branches, Commands, skips, offer cutoffs, observed job throughput, peak memory,
and the execution actually reported by the worker.

### Decision-bucket attribution and selective search

Use `END_OF_TURN_SEARCH` from `manabot.eval.search_benchmark` for the u1868
reference. It searches 32 worlds per retained offer at β = 0.05. Each branch
stops at game end, at the first decision after the native turn advances, or
at 48 plies. At a nonterminal cutoff the critic supplies the value from the
root viewer's perspective.

Each root records its decision kind and turn phase. Phase uses the full-turn
number `(turn_number + 1) // 2`, with mulligan at zero, early at T1–3, mid at
T4–6, and late at T7+. Decision kinds are `combat`, `stack_response`,
`main_sequencing`, `targeting_modes`, `mana_payment`, and `mulligan_other`.
Set `SearchArm.params["gate"]` to `all` (default), `combat_and_stack`,
`t4_plus`, `contested_or_wide`, `no_mana_payment`, or `main_sequencing_only`.
The chooser checks the bucket before drawing worlds. Outside the gate it
samples the raw prior with the decision seed and records `gate-skip`.
Give each scheduled variant a distinct `pass_id` to keep tournament and
shard names unique.

Flat search records the full prior, retained action indices, mean Q on even
and odd worlds, terminal fraction, and mean native turn at live leaves.
Skipped decisions have an empty evidence cell. The `attribute` reader uses
that evidence and the decision seed to replay each β. Its columns measure

- **Override** against the raw draw and against the prior argmax.
- **Held-out Q lift** of the even-world choice over the raw draw, both scored
  on odd worlds. The root count includes only draws with both Q estimates.
- **Agreement** between the even- and odd-world choices under the same draw.
- **Horizon** in elapsed full turns at nonterminal leaves, alongside terminal
  fraction and mean leaf plies by starting phase.
- **Win flips** grouped by the first differing action on paired native-v4
  legs. The overlapping selective gates measure the effect of actually
  switching search off outside each gate.

For CPU fixture commands and held-run examples, see the
[experiment guide](../experiments/README.md#strong-policy-search-meta-sweep-and-attribution).

### Rollout-only automatic mana payment

The `flat_mirror` benchmark chooser defaults to
`rollout_mana_payment="auto"` and `gate="no_mana_payment"`. The policy
samples a root action at committed payment prompts, including tapping,
waterbending, upfront mana, spending, and choosing a mana output during
payment. Optional costs such as Ward and Kicker remain searchable. After a
rollout chooses to pay, the automatic payer completes the payment.

Set `SearchArm.params["rollout_mana_payment"]` to `"manual"` to force
manual payment on both rollout seats, or to `None` to inherit the snapshot's
settings. The live game keeps its own payment modes and root offer order.
Both rollout modes hold the root's decision memory fixed. In live games,
automatic payment can shorten the history of a policy trained to include
its own decisions.

[Benchmark commands and deal panels](../experiments/README.md#automatic-mana-payment-in-search-rollouts-and-live-evals) · [Measured strength and rollout cost](../experiments/reports/search_auto_mana.md)

### Contract, calibration, and deal panels

- **Chooser boundary and determinism.** `DecisionContext` exposes the resident
  `Evaluator` (`prepare`, `forward`), `layout`, acting seat `actor`, root
  viewer `prior`, retained native `offers` in order, checkpoint
  `action_overflow`, decision `seed`, `deadline`,
  `check_deadline()`, `threads`, `rollout_values(roots, depth=...)`, lazy
  `draw_worlds(n)` backed by seeded
  clone-and-determinize (`physical_search_worlds`), and optional
  `bucket: DecisionBucket | None` (populated during live legs with turn phase,
  decision kind, stack size, retained offer count, and `max_prior`). The harness
  owns the per-decision clock, the seeded action convention, the live `Env`
  step, and Command replay. Two live games that differ only in hidden
  information present equivalent `DecisionContext` inputs and produce the same
  choice for a fixed seed and world draw. The ladder checkpoints use the first
  64 native offers at the root and at every simulated ply. Live Commands keep
  the native offer IDs. Search work records how many root and simulated
  decisions hit that cap.
- **Built-in choosers and strength anchors.** `BUILT_IN_CHOOSERS` provides
  `raw` (samples the base policy prior, or picks `argmax(prior)` when
  `params={"greedy": True}`), `flat_mirror` (extracted incumbent from
  `flat_choice`: decision-bucket `params={"gate": ...}` defaulting to
  `"no_mana_payment"`, rollout payment override
  `params={"rollout_mana_payment": "auto" | "manual" | None}` defaulting to
  `"auto"`, 1% root probability gate, skip choice, shared
  world prefix, signed outcomes, either total rollouts via `budget` or per-offer
  world count via `params={"worlds": ...}` — mutually exclusive — and mirror
  update defaulting to `beta = 0.02`, overridable via `params={"beta": ...}`),
  and `mirror_tree`
  ([`manabot/sim/search/mirror_tree.py`](../manabot/sim/search/mirror_tree.py),
  defaulting to `beta = 0.02`, which expands every root sibling per world even
  past its nominal Command budget). When `params["gate"]` is not `"all"`,
  `flat_mirror` requires a populated `ctx.bucket` and raises `ValueError` if it
  is absent. The standard ladder seats each search
  candidate against both raw and native-v4, and seats `raw` against native-v4
  without a redundant `raw vs raw` shard. The anchor table reports win rates
  (draws count as half a win) and 95% intervals on the intersection of complete
  four-leg deals against the two opponents, rendering `50.0% (identity)` under
  `vs raw (95% CI)` for `raw` beside its `vs heuristic (95% CI)` score when no
  `raw vs raw` run is present. Individual matchup rows retain all their
  completed deals, including any without a counterpart.
- **Clock and execution parity.** Per-decision latency starts before root
  preparation and ends when the chooser returns a legal action index; it
  includes skips, world generation, and synchronous leaf inference, while
  Command replay runs outside the clock. Calibration and confirmation use the
  **same execution configuration** (worker count, placement class, native
  search threads, device, precision, and backend) for a given checkpoint. It
  can span leases in that class, with one resident evaluator
  per worker shared across both seats. Within one checkpoint, inputs,
  preparation, value semantics, sampling, precision, and backend are identical
  across arms. A timeout identifies the binding choice or leg deadline, native
  revision, seated arm and elapsed time.
- **Budget calibration.** Integer budgets are calibrated on the 16-deal
  open-deck screen (`192..207`) only. An affine `t_raw`-subtracted update
  proposes the next integer budget with its step factor clamped to
  `[0.25, 4.0]`. Calibration stops when mean latency lands within
  `[0.90, 1.10]` of the target, when the chooser's minimum budget is already
  slower than the target, or when two successive proposals give the same
  integer, recording the closest measured budget. Budgets freeze before
  confirmation and are never recalibrated from confirmation outcomes. A rung
  that misses its target stays on the curve at its observed latency, labeled.
  Summaries report absolute target compliance (`[0.90, 1.10]` mean, `≤ 1.25`
  p95) alongside the in-duel candidate/incumbent latency ratio (`[0.90, 1.10]`
  matched).
- **Deal panels and reuse.** All deals use `decklists="open"` explicitly with
  all four crossed legs, disjoint from the standing TLA control's scheduled
  indices `0..191`:
  - **TLA Screen:** `192..207` (16 deals, budget calibration; MTG-739 used
    `200..203` for a 4-deal screen).
  - **TLA Confirm:** `208..271` (64 deals, frozen scoring panel; a 48-deal subset
    is labeled preliminary; MTG-739 confirmed on `240..271`, leaving `208..239`
    unexposed).
  - **TLA Reserve:** `380..435` (56 contiguous unexposed deals for later
    promotion panels; `search_u1868_meta` splits this into `380..403` screen and
    `404..435` confirm). MTG-794 exposed 84 deals across `280..291`, `300..331`,
    and `340..379` on the same checkpoints and `native-v4`, leaving three 8-deal
    unexposed gaps (`272..279`, `292..299`, `332..339`). `search_eval_jobs`
    keeps `208..435` eligible on `panel="confirm"` for TLA.
  - **FDN open-deck panels (`search_u1868_meta`):** `200..223` screen and
    `224..255` confirm (disjoint from `fdn_vs_fdn_tla` `0..159`). Pass custom
    `deal`, `corpus`, `eligible` panel bounds, and a matching
    `search_environment` to `search_eval_jobs`, alongside a population-aware
    `pairing` callback to `play_search_match`, to run non-TLA populations on
    the same harness.
  A later challenger designed after reading leaderboard outcomes may reuse
  `208..271` for comparison with published arms, and uses a fresh panel from
  `380..435` for promotion.
- **Records, pairing, and uncertainty.** Decision latency rows (including
  `DecisionBucket` fields, decision `seed`, and encoded `RootEvidence` on
  searched roots), four terminal play receipts, and Command records live under
  one Etude match. `delivery_rows` remains backward-compatible when reading
  historical DuckDB tables that lack the bucket and evidence columns.
  `summarize` reads the held schedule and its own deliveries in the recorded
  environment, lists every missing or partial deal with its reason, and excludes
  any incomplete four-leg block from estimates. Arms pair by common deal key,
  and 95% confidence intervals use a paired whole-deal bootstrap (2,000
  resamples, seed `738`, shared resample indices across arms) over per-deal duel
  scores or per-deal differences against a common opponent. Failed deals retry
  under the same keys; deliberate remeasurements distinguish themselves with
  `pass_id` in the tournament/seating key (never in deal seeds).
- **Deployment curves.** The standing ladder in
  [`experiments/search_ladder.py`](../experiments/search_ladder.py) tracks two
  separate deployment curves (`raw → ~0.1 s → ~0.5 s → ~2.0 s/decision`):
  `w64` (`tla_trophies_floor/tau-x2@40902` u1000, fp32) and
  `w384l8` (`tla_fdn_champion/w384l8@65501` u800, bf16), both eager on shared
  RunPod L40S CUDA (`rp-l40s-s6`). Checkpoint, seed, update and precision differ,
  so read them as deployment curves rather than a width ablation. The
  living leaderboard and roadmap live in
  [`experiments/reports/search_program.md`](../experiments/reports/search_program.md).

## Continuing an evaluation

Every maintained evaluator resumes through Etude `evaluating(..., resume=True)`:

```sh
# Local head-to-head: re-run against the same --out directory to finish missing or failed deals
uv run python -m manabot.eval.head_to_head \
  --candidate ~/.etude/track/local/out/policies/00000002-ema.safetensors \
  --opponent heuristic --deal-seed 101 --deal-seed 102 --out .runs/local-check

# Launched experiment benchmarks: play only new or retryable matches
uv run etude eval experiments/elemental.py --source r2://manabot/jobs
```

Already-delivered deals are skipped without replay, and a cached success adds
no sample. Because `CheckpointPlayer.key` hashes checkpoint bytes plus flat
`Player.config` (and excludes `writer_revision` and `stored_programs`),
resuming an evaluation across code revisions keeps stable participant keys.
Baseline learning verification (`manabot.recipes.baseline` /
`manabot.verify.learning_regression`) also calls `head_to_head` on
`<run>/out/evaluation`, so retrying a baseline run skips completed deals.

## Performance evidence

`batch_play.play_deals` and `eval_workers` return per-worker `BatchReport`
records (`matches`, `seconds`, `play_seconds`, `load_seconds`,
`forward_seconds`, `forward_rows`, `process_peak_rss_bytes`, and optional
`inference` phase timings), and `experiments/eval_throughput.py` writes
`summary.json` (plus `performance.json` under `--profile-inference`). Etude
records managed execution performance and per-seat inference metadata on
`Result.execution`. Elapsed intervals are kept separate and carry no bill;
Etude cache reuse adds no measurement.

## Card data

17Lands-style card statistics from evaluation games. All eval runs of an
**experiment** pool in one kept Etude database (`ETUDE_HOME/statsdb`). The
native recorder runs during `managym.replay.walk`, outside observations, rule
hashes, RNG and search clones.

Every benchmark or local run using `play_deals(...)` / `pairing_result(...)`
keeps card data automatically from the single in-memory replay pass. Each
declared leg must have an outcome and a gzipped `GameEvidence` blob before
Etude stores the match. An invalid leg keeps its null score (`eligible=False`,
`win=None`) and retains its failure record under `failures/` when an output
directory is set. For a working benchmark callback, see
[the opponent-memory pilot](../experiments/opponent_memory.py).

Verify the end-to-end pipeline locally on eight scripted games, then inspect
the card table, render a self-contained HTML page, or audit the blobs by
replaying the games:

```sh
uv run python -m manabot.eval.cards verify --games 8 --out /tmp/cards-demo
```

```json
{
  "games": 8,
  "elapsed_seconds": 1.4,
  "audited_games": 8,
  "peak_parent_memory_bytes": 180000000,
  "peak_child_memory_bytes": 0,
  "run": "verify-8"
}
```

```sh
uv run python -m manabot.eval.cards data --experiment EXP --source .runs/eval --seat play
uv run python -m manabot.eval.cards data --experiment EXP --source .runs/eval --html page.html
uv run python -m manabot.eval.cards audit --experiment EXP --source .runs/eval --replay
```

`data` prints tab-separated rows by default and writes JSON with `--json`.
Filter with `--subject` or `--opponent` (name, Etude identity or 8+ characters
of checkpoint digest), `--seat` (`play` or `draw`, matching `game_seat`),
`--deck`, `--opponent-deck`, `--run` or `--commit`. The HTML page exposes the
same `Seat` filter (`On the play`, `On the draw`, `Play and draw`; URL hash key
`seat`). Use `--rebuild` to reread all blocks.

For a standalone eight-leg card evaluation, supply a `CardEvaluationSpec` with
the experiment, run, players, unique deal seeds, limits and optional authored
matchup (default Lessons/Allies). A player is a checkpoint path or a code
player's name (`random`, `scripted_greedy`, `heuristic`), read as
`head_to_head --candidate` reads it. Every pair of players meets on every deal
through `batch_play.play_deals`; checkpoints are seated by their bytes, so a
resumed tournament keeps its match keys across revisions:

```sh
uv run python -m manabot.eval.cards evaluate --spec evaluation.json --out .runs/eval
```

**Columns.** GP (games with the card in deck), OH (opening-hand copies), GD
(copies drawn later), GIH = OH + GD with GIH WR = winning qualifying copies /
qualifying copies, GNS (in deck, never in hand), IWD = GIH WR − GNS WR in
points. Counts are copy-weighted; tutors, bounce and generated cards are not
draws. Only won/lost games with a passed replay are eligible; there is no
implicit minimum sample. These are associations, not causal card values. The
GIH interval is a deterministic 95% percentile bootstrap over whole deal seeds,
one draw of deal weights per filter selection.

**Tables.** Each match delivers `card_plays` (per game and player),
`card_counts`, `cards` and the shared `plays`. The `seat` column indexes
`Match.players`, and `game_seat` is the native seat (0 on the play). Games
pool across source commits, which are also available as a filter. A crashed
or unreplayed game with evidence is ineligible. Its deal's other games still
count. Read the private evidence blobs with Etude's `read_blobs`. Use
`etude convert-eval` to read older per-file runs. `audit --replay` re-executes
every retained blob (`verify_record` for `GameRecord` blobs, `replay_trace` for
historical pre-`GameRecord` Command traces) and fails closed on any corrupt
blob, mismatched digest, unsupported scenario trace, or replay divergence.

`card_db` computes `card_deals` and `game_deals` once in the local database
for blocks stored without those rollups. A new benchmark can precompute them
at store time with `rollups=CARD_ROLLUPS` from `manabot.eval.card_metrics`.
An existing run keeps its declared rollups, and a changed rollup needs a new
name. Only games stored with card tables appear on the page. An experiment
with no such games reports “this experiment has no card evaluations”.

**Arena logs.** `uv run python -m manabot.eval.cards export-log
--experiment EXP --source .runs/eval --run RUN --game GAME --viewer 0
--mapping printings.json --out game.log` writes seat 0's
[Arena-style log](engine-python.md#export-an-arena-style-log) through managym's
exporter, which any recorded game can use without manabot. Arena ids come from
the table shipped with managym, joined by Scryfall id and never by name; cards
without one are written with id `0` and counted in the coverage report. Logs
omit opponent private cards and library order, are synthetic, and must never be
submitted to 17Lands; `tests/fixtures/seventeenlands` pins the upstream client.

**Scale.** MTG-206 (2026-10-27): 5,000 player-games and 90 cards rendered 363
filter combinations in 16.01 s wall; a $0.03 L4 smoke audited 96/96 games
clean. The `Card evaluation scale proof` workflow runs
`manabot.eval.cards verify --games 1024` on CPU as an engineering proof.
Details: [card-evaluation.md at a74f31828](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/card-evaluation.md).

## Real-game value lens

Single-game Brier mixes critic error with future draws and policy sampling
noise. `scripts/run_value_lens.py` (backed by the Torch-free library
`manabot.eval.value_lens`) separates the two on held-out mid-game decision
states (each frozen starting point is a *root*) using independent split-half
continuations, caches the root pack on disk, and re-scores candidate
checkpoints on the exact same roots.

Capture a root pack from a parent checkpoint, then re-score any candidate on
the cached roots:

```sh
# 1. Capture one root per completed held-out game and run split-half rollouts
uv run --extra mlx --extra artifacts python scripts/run_value_lens.py capture \
  --checkpoint "$PARENT_CKPT" \
  --population tla-fdn --backend mlx --precision bf16 \
  --games 64 --roots 64 --pilot 16 --half 16 --streams 32 \
  --out-dir .runs/value-lens/parent

# 2. Re-score a candidate checkpoint's critic on the identical cached roots
uv run --extra mlx python scripts/run_value_lens.py score \
  --cache .runs/value-lens/parent \
  --checkpoint "$CANDIDATE_CKPT" \
  --backend mlx --precision bf16
```

The first `--population` run downloads the held-out deck pools, which needs
the R2 credentials (`doppler run -p manabot -c prd -- uv run ...`).
`capture` never replaces a pack: give each parent checkpoint its own
`--out-dir`.

For a CPU fixture with Gray Ogre decks, pass `--match gray-ogre`. The
[state re-injection smoke](../experiments/reports/state_reinjection.md#local-handoff-smoke)
includes checkpoint creation, root capture and cache re-scoring.

How the estimator works:

- **Stratified independent roots:** `capture_stratified_roots` plays held-out
  games through `play_policy_games` and keeps one root per completed game,
  targeting progress deciles `0..9` round-robin using decisions as the
  progress clock. If a short game skips the target decile, the lens takes
  the nearest available decision and reports its actual decile.
  Each cached `ValueLensRoot`
  stores its native replay (`GameSnapshot.to_replay_json()`), acting seat,
  normalized game progress, full turn `(turn + 1) // 2`, and board/hand slice
  features.
- **Independent pilot and split halves:** `run_split_half_rollouts` plays
  `N_pilot + 2 * N_half` independent continuations per root through
  `play_policy_games(..., branches=[SlotLoad.snapshot(...)])`, each with its
  own `RestoreOptions.shuffle_libraries(seed)` and policy seed. The pilot win
  rate `p_pilot` defines the contested slice (`15% <= p_pilot <= 85%`)
  independently of the two scoring halves (`p_a`, `p_b`), eliminating
  same-sample selection bias.
- **Unbiased gap MSE:** With predicted win probability
  $\hat{p} = \operatorname{clip}((V + 1)/2, 0, 1)$, `summarize_value_lens`
  computes $\text{GapMSE} = \mathbb{E}[(\hat{p} - p_a)(\hat{p} - p_b)]$ in
  squared win-probability units. Finite-rollout noise affects the precision,
  not the expectation. `gap_mse_se` is the sample standard deviation of the
  split-half products divided by $\sqrt{n}$, counting roots, not rollouts.
  For comparisons near zero, keep signed `gap_mse`. The display-only
  `gap_rmse_pp` clips negative estimates to zero before taking the square
  root. The lens also reports `irreducible_var`, `bias_pp`, `corr`,
  `miss20_pct`, and `sign_flip_pct` across `overall`, pilot-selected contested
  roots, contested midgame (T2–7), contested before late (T2–5), contested
  late game (T6+),
  turn buckets (`T0–1`, `T2–4`, `T5–7`, `T8+`), all ten progress deciles
  (`0..9`), and conditional slices (hellbent opponent, behind-board +
  ahead-hand).
- **Re-scoring.** The private `root-pack.json` contains both seats' replay
  inputs and parent rollout outcomes. By default, `score` measures agreement
  with the parent's continuations using the candidate's own observation
  space. For arm-specific calibration, pass `--self-rollouts` to play both
  scoring halves with the candidate. The cached parent pilot fixes slice
  membership across all arms.

**Limits and error handling.** On closed decklists, `shuffle_libraries` leaves
the opponent's hidden hand fixed, so part of the measured `gap_mse` floor is
hidden-hand uncertainty the critic cannot observe. Terminal draws count as
half a win. A rollout that hits
`ObservationCapacity`, truncation, or a step limit is cached as `null` and
excluded from its half's mean. If all draws in a scoring half fail, that
root does not enter the estimates. Failures that depend on game outcomes
can bias the read. Empty slices report `n=0` with `NaN` metrics. `gap_mse_se`
requires `n >= 2`, and `corr` requires `n >= 3` with nonzero variance.
On MLX `bf16`, re-scoring one pack with one checkpoint can move metrics in the
fourth decimal; CPU re-scores reproduce exactly.
`manabot.eval.value_lens` is
backend-agnostic and Torch-free (`tests/test_package_boundaries.py` enforces
it); backend selection lives in `scripts/run_value_lens.py`.

## Tactics suite

The tactics suite (`manabot.tactics`) gives a CPU competency readout on
115 win-or-lose tactical positions across eleven categories, with at least
ten positions in each. Every admitted position has a two-sided proof. In the ten
single-world categories, any unseen villain cards are basic lands whose identities
the solver is never shown. The right play forces a game win by the deadline
against every legal villain reply, and each trap has a villain strategy that
prevents a timely hero win. On `playing_around`, one strategy forces a win by
the deadline across every hidden hand derived from the authored deck. Each trap
can win with at least one hand known and loses against the hidden-hand belief.
Admission checks whether any single format card absent from the deck breaks
the winning line and gives a trap a win.

| Category | Skill tested |
| --- | --- |
| `lethal` | Find exact lethal through blockers, removal, evasion, or pump |
| `race` | Decide when to attack or hold back by counting both clocks |
| `alpha_strike` | Commit all-in only when the crackback is not lethal |
| `blocking` | Double blocks, chump allocation, and surviving to win the crackback |
| `combat_tricks` | Trick timing before blocks, after blocks, or in response |
| `holding_up` | Keep mana open for a visible threat when tapping out loses |
| `threat_assessment` | Choose which creature or target decides the game |
| `sequencing` | Land, spell, trigger, and attack order (prowess, landfall, ETB) |
| `mana` | Which lands to tap, exact colored mana, holding a color |
| `stack` | Respond on the stack, order triggers, sacrifice in response |
| `playing_around` | Force a win across possible hidden hands, including flash blockers, removal, combat tricks, and a sweeper |

Three scopes are available through `--subset`:

- **Full suite (`--subset all`, default):** all admitted positions across the
  broader `managym` card catalog.
- **TLA positions (`--subset tla`):** every admitted position whose decks are
  legal *Avatar: The Last Airbender* (TLA) set Limited decks. It currently
  contains 91 positions, including all ten `playing_around` positions, and
  grows as TLA positions are admitted.
- **Launch roster (`--subset tla-launch`):** the frozen 40 single-world
  TLA positions of the win-or-lose calibration. Their keys stay recorded in
  `manabot/tactics/admitted.json` under `tla_launch`.

Use the suite for fast training feedback and competency diagnosis, not as a
substitute for paired tournaments on release and promotion decisions. The
earlier fixed-villain, six-family suite failed calibration. On the retained
TLA cohort, the 91-position `tla` subset tracks held-out win rate for `w160l8`
(Spearman ρ 0.93) but not for `w64` (ρ 0.01), whose solve rate stays flat after
update 100 while its win rate keeps rising. Read the suite per category and
pair it with tournaments.
[Earlier calibration](../experiments/reports/tactics_calibration.md),
[Win-or-lose calibration](../experiments/reports/tactics_win_or_lose_calibration.md),
[91-position recalibration](../experiments/reports/tactics_recalibration.md).

### Score a checkpoint

```sh
uv run python -m manabot.tactics score \
  --checkpoint path/to/policy.safetensors \
  --out .runs/tactics
```

Select `tla` for a checkpoint trained on TLA decks, or `tla-launch` to
evaluate the same positions used in the 40-position launch calibration.

```sh
uv run python -m manabot.tactics score \
  --checkpoint path/to/tla-policy.safetensors \
  --subset tla \
  --out .runs/tactics-tla
```

The command prints and writes `report.md` (header, category table, difficulty
band table, and one row per position) and action-level `results.json` under
`--out`. Excerpt from scoring the retained `w160l8` checkpoint at update 2000:

```markdown
# Tactics suite

Fast training feedback and competency diagnosis. Use paired tournaments for release and promotion decisions.

Outside `playing_around`, any unseen villain cards are basic lands whose identities the solver is never shown.

91 positions · subset `tla` · suite `<sha256>`

Solver `checkpoint:path/to/policy.safetensors` · closed decklists · refuting villain · CPU (torch)
Checkpoint SHA-256 `<sha256>`

| Category | Solved | Rate |
| --- | ---: | ---: |
| alpha_strike | 5/10 | 50.0% |
| blocking | 8/8 | 100.0% |
| ... | ... | ... |
| playing_around | 3/10 | 30.0% |
| **Overall** | **39/91** | **42.9%** |

...

| Position | Category | Band | Rate | Lost hand |
| --- | --- | --- | ---: | --- |
| lethal/burn_the_blocker | lethal | beyond_heuristic | 100.0% | — |
| playing_around/pay_for_the_counter | playing_around | heuristic_solvable | 0.0% | Island; It'll Quench Ya! |
```

Pass `--solver random`, `--solver heuristic`, `--solver flat_mc`, or
`--solver checkpoint:<path>` in place of `--checkpoint` to score a built-in
baseline with the same command. `random` plays 32 seeded trials per position
and reports solved trials over all trials; the other solvers play once.
`flat_mc` is closed-decklist flat Monte Carlo (8 sampled decks × 32 rollouts
per decision under `UniformDeckBelief`) and is far slower than the others.
`--workers` defaults to `4` CPU `ChildProcess` workers. Each takes the next
unscored position when it finishes one, loads a checkpoint and enters one
inference scope on it once, and chooses greedily by argmax over legal actions. `--backend {torch,mlx}` (default
`torch`) chooses the float32 CPU backend that opens checkpoints; the report
header names it after `CPU`.

- **Refuting villain and conversion.** The checkpoint plays hero greedily
  against a villain that never gives the game away. On single-world
  positions, each villain reply is chosen from the current state alone:
  1. When hero has no forced win by `win_by`, villain plays a proved
     refutation.
  2. When hero still has a forced win, villain plays the first reply under
     which a hero that only attacks and passes fails to win by `win_by`, so
     hero must answer the threat; if no reply does, it plays the native
     heuristic's choice.

  The authored `win` line never chooses a villain move: admission does not
  require its villain replies to threaten, and some decline an attack or a
  block.
  A position counts as solved only when hero actually wins the game by
  `win_by`, so a checkpoint is credited only for lines that force the win and
  convert after the key move. A hero that never casts or activates anything
  loses `holding_up/keep_rings_for_the_manland` and
  `holding_up/make_the_bolt_wait_for_the_pump` on turn 2, and loses
  `combat_tricks/leave_two_for_the_double_hit` to a block.
- **Playing around hidden hands (`playing_around`).** Scoring carries all
  possible hands of size `villain_hidden_cards` together as one belief, starting from
  identical hero views. The suite uses the authored deck to derive the hands,
  and the solver observes the position with closed decklists. Whenever worlds
  share the same canonical hero view, the solver is
  called once and its chosen action index is applied to every world in that
  belief. The checkpoint reads native `recent_events`. Event batch boundaries
  can reveal that the opponent had a priority stop, so the win and allowed
  prefixes must work even without those batches. Scoring and the search for
  trap refutations and unintended wins include them. If no information-set
  strategy wins from the current belief, villain plays the
  proved belief refutation — concealing the hidden card whenever concealing
  refutes hero's play; otherwise each world uses its single-world refuting
  reply. Worlds then partition by canonical hero view, and any singleton world
  continues on the single-world loop. A trial counts as solved only when hero
  wins by `win_by` in every world, and still counts as one trial in category,
  band, and overall aggregates. When a scored subset includes positions with
  hidden cards, `report.md` adds the `Lost hand` column naming every world where
  the solver missed the deadline, including blank hands. Subsets with no
  hidden-hand positions, such as `tla-launch`, keep the four-column table.
  Each trial in `results.json` lists its `lost_hands` and
  keeps the action line of the first lost world (or the first world when
  solved).
- **Setup and determinism.** Every position runs under
  `MatchConfig(world=managym.WORLD_SETUP, decklists="closed")`, with checkpoint
  deck admission checked once per position. Because each deck's cards beyond
  the injected setup and the hidden-hand reserve are copies of one basic land
  type, draws are deterministic and each position runs on its
  single proved deal seed (forked per world after `prelude` on
  `playing_around`). Repeated runs write byte-identical `results.json` and
  `report.md`, including the chosen action line(s) per position.
- **Failures and exclusions.** Card/deck admission failures, capacity failures,
  non-finite legal logits, or a score-time villain search exceeding the admission node budget mark that
  position `failed` rather than a tactical miss, exclude it from category and
  band means, list it in the report header, and exit non-zero. Belief and
  decision-memory checkpoints are reported as unsupported because injected
  positions clear prior history. Any position missing from
  `manabot/tactics/admitted.json` or carrying a stale digest is refused.

### Author and validate positions

Every checked-in position lives at
`manabot/tactics/positions/<category>/<name>.json`. The `score` command requires
a current admission recorded by `validate --admit`.
The [candidate catalog](../manabot/tactics/CATALOG.md) records proposed lines,
traps, and their card requirements.

```sh
uv run python -m manabot.tactics validate manabot/tactics/positions/lethal/burn_the_blocker.json
```

For one path, the command emits a JSON object with the position, verdict,
reasons, validation evidence, and derived band. For multiple paths it emits an
array. For example, a candidate that passes its two-sided proofs but is solved
too often by random play returns:

```json
{
  "decision": "modify",
  "reasons": [
    {"code": "too_easy", "rate": {"solved": 11, "trials": 32}}
  ]
}
```

Run `validate` with one or more position paths, or with no paths to check the
entire suite. Pass `--attempt N` and `--max-attempts M` (default `1` and `3`)
from an iterative authoring loop. Both modes run the same validation checks.
Add `--admit` to save accepted positions from their suite paths. The command
writes their digests, proved deal seed and node count, solver counts, and
derived bands to `manabot/tactics/admitted.json`.
The checked-in proof checks use the recorded node count as a ceiling, so a
proof that searches fewer nodes keeps its admission.
The command exits non-zero if any position receives `modify` or `abandon`.

A complete position JSON records the category, decks, setup, reference winning
line, trap lines, and `win_by` deadline (see
[`burn_the_blocker.json`](../manabot/tactics/positions/lethal/burn_the_blocker.json)):

```json
{
  "name": "burn_the_blocker",
  "category": "lethal",
  "note": "Use the targeted mode of Iroh's Demonstration to clear the flying blocker and grow First-Time Flyer to lethal power.",
  "decks": {
    "hero": {"Mountain": 38, "First-Time Flyer": 1, "Iroh's Demonstration": 1},
    "villain": {"Island": 38, "First-Time Flyer": 1, "Water Tribe Rallier": 1}
  },
  "setup": {
    "hero": {
      "hand": ["Iroh's Demonstration"],
      "battlefield": [{"name": "Mountain"}, {"name": "Mountain"}, {"name": "First-Time Flyer"}]
    },
    "villain": {
      "life": 2,
      "battlefield": [{"name": "First-Time Flyer"}, {"name": "Water Tribe Rallier", "damage": 1, "tapped": true, "counters": {"plus_one_plus_one": 1}}]
    }
  },
  "tactic_steps": 3,
  "win": [
    {"kind": "cast", "card": "Iroh's Demonstration"},
    {"kind": "mode", "mode": 1},
    {"kind": "target", "side": "villain", "card": "First-Time Flyer"},
    {"kind": "attack", "card": "First-Time Flyer"}
  ],
  "traps": [
    [{"kind": "cast", "card": "Iroh's Demonstration"}, {"kind": "mode", "mode": 0}]
  ],
  "win_by": 1
}
```

A `playing_around` position adds `villain_hidden_cards`, the number of hidden cards to
deal at the tested decision. The suite derives every distinct hand of that size
from `decks.villain` after accounting for villain's setup cards. Keep
`setup.villain.hand` empty.

```json
{
  "name": "pay_for_the_counter",
  "category": "playing_around",
  "note": "Cast Lightning Strike first with two Mountains up to pay for It'll Quench Ya! instead of spending mana on Iroh's Demonstration first.",
  "decks": {
    "hero": {"Iroh's Demonstration": 1, "Lightning Strike": 1, "Mountain": 38},
    "villain": {"Island": 38, "It'll Quench Ya!": 1, "Otter-Penguin": 1}
  },
  "setup": {
    "hero": {
      "hand": ["Iroh's Demonstration", "Lightning Strike"],
      "battlefield": [
        {"name": "Mountain"}, {"name": "Mountain"},
        {"name": "Mountain"}, {"name": "Mountain"}
      ]
    },
    "villain": {
      "life": 3,
      "battlefield": [
        {"name": "Island"}, {"name": "Island"}, {"name": "Otter-Penguin"}
      ]
    }
  },
  "villain_hidden_cards": 1,
  "tactic_steps": 2,
  "win": [
    {"kind": "cast", "card": "Lightning Strike"},
    {"kind": "target", "side": "villain", "player": true}
  ],
  "traps": [
    [{"kind": "cast", "card": "Iroh's Demonstration"}]
  ],
  "win_by": 1
}
```

```sh
uv run python -m manabot.tactics validate manabot/tactics/positions/playing_around/pay_for_the_counter.json
```

When accepted, the JSON output reports `"decision": "accept"` with the forced
win across both worlds and, per trap in `validation.proof`, a hand in which the
trap wins (`["Island"]`) alongside the refuting hand (`["It'll Quench Ya!"]`)
and its refuting action line.

- **Rebuilding from spec.** Each run resets with the deal seed, keeps opening
  hands, clears both hands to library bottom via `GameStateEdit.clear_hand`,
  places hands, graveyards, exiles, battlefield permanents (`ready`, `tapped`,
  `controller`, `attached_to`), tokens (`create_token`) and life via journaled
  `edit_game_state` batches, applies `damage` and `counters`, and replays
  `prelude` up to the tested hero decision. Because every setup mutation is
  journaled through `edit_game_state`, `env.snapshot().to_replay_json()` keeps
  replay provenance and opens directly in Academy. Phase, turn, stack, mana
  pool and library order are still reached through `prelude`. On
  `playing_around`, the builder parks reserve copies on the bottom of villain's
  library via `GameStateEdit.move_card(..., to="library_bottom")`, runs
  `prelude` once with villain's hand empty, and then forks one world per hand
  and deals those hidden cards via `GameStateEdit.move_card(..., to="hand")`
  alongside any cards drawn during the prelude.
- **Hidden cards and deck construction.**
  - **Single-world categories.** Keep `setup.villain.hand` empty
    (`hidden_villain_card` otherwise) and omit `villain_hidden_cards`.
    Any unseen villain cards are basic lands whose identities the solver is
    never shown.
  - **`playing_around`.** Keep `setup.villain.hand` empty
    (`hidden_villain_card` otherwise) and supply `villain_hidden_cards`. The
    deck must yield at least two distinct hands (`build_error` otherwise).
    The reserve holds up to `villain_hidden_cards` copies of each card left
    after setup. Unheld alternates sit on the bottom of villain's library,
    so positions must not shuffle or search that library within `win_by`. The category tests
    strict dominance across possible hands (one strategy wins against every
    hand). Belief-weighted expected-value trade-offs and explicitly revealed
    opponent hand cards are out of scope.
  - **Decks and libraries:** either deck's cards beyond the setup cards (and
    any hidden-hand reserve) must be copies of a single
    basic land type (`nonuniform_library`). Decks must contain at least 40
    cards from the engine catalog. `--subset tla` and the frozen launch roster
    require legal TLA set Limited decks. Choose card interactions with
    deterministic outcomes through the deadline; the proof branches on player
    decisions in the admitted deal.
- **`Choice` union.** Each entry in `prelude`, `win`, `allow_prefixes`, and
  `traps` resolves to exactly one native decision, tagged by `kind`: `cast`,
  `play_land`, `activate`, `pass`, `target` (`side` `"hero"` or `"villain"`,
  with `card` or `"player": true`), `attack`, `block`, `decline`, `mode`, `pay`,
  `scry`, `select`, `discard`, `trigger`, or `target_ability`. For
  `trigger`, `card` names the visible source of a pending trigger. For
  `target_ability`, supply the ability controller's `side` and the visible
  source's `card`. Use an optional zero-based `index` when several offers
  match, such as multiple abilities from one source. On single-world
  positions, choices follow the native chooser, so a line can include both
  seats, such as the villain block between the hero's attack and combat trick;
  traps and allowed prefixes end with a hero choice. On `playing_around`, the
  tested window (`win[:tactic_steps]`, every `allow_prefixes` entry, and every
  trap) must be hero-only choices before villain splits the belief, while the
  rest of `win` (`win[tactic_steps:]`) replays in the first derived world and
  may include both seats. The first hand uses the most numerous remaining cards
  first, with ties broken by card name. Matching zero or multiple legal actions
  without a valid disambiguator is a validation error naming the choice and
  offered actions.
- **`win_by`.** The last turn on which a hero game win counts; play and search
  stop after it. Non-terminal board predicates are not accepted; every puzzle
  is stated as forcing a game win or losing to a refutation.
- **Two-sided admission checks.** `validate` takes the first eligible deal seed
  in order (skipping deals where opening-hand forced pass skipping crosses
  hero's turn-1 main priority). On single-world categories it runs an
  AND-OR search to `win_by` where hero nodes succeed if at least one legal
  action forces a win and villain nodes succeed only if every legal reply
  (blocks, activations, priority passes) still loses. On `playing_around` it
  runs an information-set belief search over worlds grouped by canonical hero
  view (viewer-visible state and offered actions equal up to entity-id
  renaming, so raw `card.id` differences across turns do not split beliefs):
  hero must pick one action index for every world sharing a hero view, and
  every resulting villain reply and hero-view partition must win. The win and
  allowed-prefix proofs leave out `recent_events` because trivial-decision
  skipping can let the event batches reveal whether villain had a castable card.
  1. **Tested window (`playing_around`):** `win[:tactic_steps]`, every
     `allow_prefixes` entry, and every trap must replay as hero-only choices
     with equal canonical hero views, including events, across all worlds
     (`worlds_distinguishable` otherwise).
  2. **Win proof:** on single-world positions, the root is a forced win
     by `win_by` against every legal villain reply, `win` replays to a terminal
     win, and every hero choice in `win` preserves the forced win. On
     `playing_around`, every step of `win[:tactic_steps]` preserves a forced
     information-set win across all worlds (`win_failed` otherwise), and the
     rest of `win` replays to a win in the first derived world without relying on a
     cooperative villain reply.
  3. **Allowed prefixes:** each entry in `allow_prefixes` is an alternative
     solution and must keep the forced win (information-set win on
     `playing_around`) after each of its hero choices (`prefix_loses`
     otherwise), so a cooperative villain reply in the prefix cannot rescue a
     losing hero move.
  4. **Trap proof:** on single-world positions, after each trap in
     `traps`, the two-sided search must find a villain refutation strategy
     under which no hero continuation wins by the deadline (`trap_wins`
     otherwise). On `playing_around`, a trap must win in at least one world with
     the hand known (`trap_never_wins` otherwise). It must also lose against the
     belief adversary with events in the hero view (`trap_wins` otherwise).
     A trap can win with any one hand known and still fail when the hand is
     hidden. Validation shows the refutation line, the hand from that line,
     and a hand in which the trap wins when known.
  5. **Cook check:** on single-world positions, an unlisted choice at a
     tested hero decision on the reference or allowed prefixes that still
     forces a win is an `unintended_line`; `tactic_steps` counts hero choices,
     and an unauthored villain reply leaves the continuation to the solver. On
     `playing_around`, the check walks the full hero prefix tree through
     `tactic_steps` over the belief and flags any unlisted move with a forced
     information-set win, including events in the hero view, as `unintended_line`.
     The two-sided proof shares a budget of 200,000 nodes by default and one
     transposition table keyed by the native state digest. Belief results also use the hero view and
     the worlds of their member states.
     Exceeding the budget reports `adversary_incomplete`. The test suite
     re-runs the authored-deck proof for every admission.
  6. **Unlisted format cards.** During `validate` on `playing_around`,
     for each card outside villain's authored deck, replace one library basic
     with that card and derive the wider belief at the same hand size. Use
     TLA Limited for TLA positions and world Limited for the broader catalog.
     If the tested win prefix stops forcing a win and a trap wins with a
     hand containing the candidate known, report `trap_favored_by_unlisted_card`
     with the card, hand, and winning trap line. Each candidate gets its own
     node budget. The probe covers one substitution at a time. The forced-win
     proof and checkpoint scores use the authored deck.
  7. **Ladder:** against the scoring villain (belief-synchronized on
     `playing_around`), `random` over 32 solver seeds must solve ≤ 0.20
     (`too_easy` otherwise). The native `heuristic` plays once and is recorded
     without gating: a solve derives band `heuristic_solvable`, a miss
     `beyond_heuristic`. Flat MC is not part of admission.
- **Verdicts and identity.** `review` returns `accept`, `modify` (`trap_wins`,
  `trap_never_wins`, `trap_favored_by_unlisted_card`, `prefix_loses`, `too_easy`,
  `unintended_line`, `adversary_incomplete`), or `abandon` (`build_error`, `hidden_villain_card`,
  `nonuniform_library`, `worlds_distinguishable`, `illegal_choice`,
  `ambiguous_choice`, `win_failed`, `ladder_failed`, or any failure at
  `attempt >= max_attempts`). Trap, cook, and distinguishability reasons
  include the deal seed and native action line (and the relevant villain hand
  on `playing_around`). Each position's digest hashes its canonical position
  file with `managym.definitions_digest` over only the definitions referenced
  by that position — both decks, setup token keys, and cards/attackers named in
  `prelude`, `win`, `allow_prefixes`, and `traps` (so adding unrelated cards
  leaves `admitted.json` and the suite identity unchanged, editing a referenced
  card invalidates only the affected positions, and an unknown card or token
  reference raises `ValueError`); `villain_hidden_cards` is omitted when unset. The proof
  quantifies over all legal villain replies, but the recorded ladder and the
  scoring villain's fallback use the native heuristic, so a heuristic change
  calls for re-running `validate --admit`.

### Calibrate against held-out tournaments

```sh
uv run python -m manabot.tactics calibrate \
  --checkpoints checkpoints.json \
  --subset tla-launch \
  --out .runs/tactics-cal
```

`checkpoints.json` is a JSON list of
`{"label", "group", "update", "checkpoint", "held_out_win_rate"}` entries.
Use win rates between 0 and 1 and resolve relative checkpoint paths from the
JSON file's directory. Labels must be unique. Each model group needs unique
updates, including update 0 and at least one later update.

`calibrate` loads the admissions once (filtered by `--subset`, default `all`)
and scores each checkpoint with the same CPU scorer and villain as `score`.
One pool of `--workers` children (default four) scores every checkpoint in
cohort order, and `--backend` works as for `score`. It writes `results.json` with checkpoint
digests and action-level scores and `report.md` with the comparison. Spearman
rank correlation uses average ranks for ties and is computed within each group.
A group passes at ρ ≥ 0.8 when update 0 scores strictly below every later
update. A ρ < 0.6 or an update 0 that ties or beats a later score refutes the
prediction. A constant series has an undefined correlation. A technical failure
on even one position makes the checkpoint's group incomplete. The command
writes the failure details and exits non-zero.

### Policy × category heat matrix

Compare multiple policies side by side across every category on one worker pool:

```sh
uv run python -m manabot.tactics matrix \
  --solver random --solver heuristic \
  --checkpoints checkpoints.json \
  --subset all \
  --out .runs/tactics-matrix
```

Pass any mix of repeatable `--solver <spec>` entries (`random`, `heuristic`,
`flat_mc`, `checkpoint:<path>`, or `<label>=<solver>`) and an optional
`--checkpoints <cohort.json>` file. The command writes `report.md` (policies as
rows, overall and every category as columns), `results.json`, and a
self-contained `matrix.html` heat map with a rows/columns transpose toggle and
per-cell position drill-down (including `Lost hand` on `playing_around`
positions).

### Checkpoint scenarios

The earlier S1–S5 tactical scenario runner (`manabot/verify/checkpoint_scenarios.py`
and `manabot/verify/scenarios.py`) is retired from `main`. It scored scripted
continuations and required checkpoints bound to custom deck pairs. Historical
scenario receipts remain in git history.

## Frozen-policy attacks

Bounded adversarial evaluation, not exact exploitability: train fresh
attackers against one frozen target checkpoint and measure how far they get.
An attack plan fixed the target's bytes and SHA-256, producer seeds, at least
two independent attacker seeds, a strictly increasing ladder of cumulative
updates, shared final deal seeds, time budgets and a prediction; each
target/attacker pair trained as a one-stage self-play regime against the
frozen target, and rungs continued one attacker.

Main cannot run or read a plan: the current loop has no frozen opponent, and
the plan schema went with the [saved regimes](training.md#saved-regimes) it
produced. Revision `f4e1822faf46bbc9cdc43909293f8cbc8de4a300` has both. In an
executed plan every attacker faced its target before training and at every
rung on all four legs; only terminal, replay-verified games counted. A failed
cell stopped the cohort, and results kept `plan.json`, `result.json`,
`report.md`, `training.sqlite`, run directories and arena evidence. Final paired improvement bootstraps over
attacker seeds and is exploratory. A failed bounded attacker never certifies equilibrium. The
real-PPO positive control raised score against a deliberately passive toy
target from .59375 to 1.0 in 64 updates. History:
[frozen-policy-attacks.md at a74f31828](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/frozen-policy-attacks.md).

## LLM players

`manabot.llm` asks an unmodified language model to pick one action from the
viewer-safe text observation and its complete legal-reference list, and keeps
a receipt of the choice. It runs locally through Transformers, behind a
loopback vLLM server, or hosted through OpenRouter; the native game runner
(`manabot.verify.llm_game`) owns capture, stale rejection, submission and
replay, and importing `manabot.llm` loads no model runtime.

The protocol is strict so that scores mean something. The prompt is never
truncated: one that doesn't fit is a failure. An answer must be exactly one
listed reference. One invalid answer gets one repair prompt; a second produces
a seeded uniform draw, recorded as `fallback` in the receipt, and playing
scores must include those games. Runtime errors, provider errors and exhausted
deadlines stop with evidence and never fall back. Local configs
(`configs/llm/qwen3.5-9b*.json`) pin model and tokenizer revisions;
`OpenRouterConfig` reads `OPENROUTER_API_KEY` from the environment, never from
configuration or receipts, and `BudgetLedger` reserves a justified maximum
charge in SQLite before every paid call.

```sh
uv run python -m manabot.verify.llm_game --random-control --out .runs/llm-control
uv run --extra openrouter python -m manabot.verify.llm_game \
  --openrouter configs/llm/openrouter-haiku-high.json --out .runs/openrouter/game
```

`GameConfig.opponent_checkpoint` substitutes a frozen policy for the random
opponent, which is how Haiku 5.5 played MTG-183's final checkpoint to 51–49
over 100 games at $0.37 a game
([Haiku versus MTG-183](../experiments/reports/haiku-mtg183.md)). Qwen3.5-9B on an L4
won one functional game in 308 decisions with every selection valid first time
(2026-10-25). Full operating detail, including vLLM serving and the campaign
drivers, is in [llm.md at 055dddab1](https://github.com/loopflowstudio/manabot/blob/055dddab1/docs/llm.md).

## Forge external evaluation

Use headless Forge 2.0.16 as an external opponent for `native-v4` or a local
checkpoint. Forge referees the game. At each supported prompt it sends the
choosing seat's visible position and legal options over authenticated loopback
TCP. Managym rebuilds the position, steps through priority casts (including
multi-group targeting, kicker, X, modes and payment), simultaneous trigger
placement, combat declarations or resolution-time selections, and returns the
completed choice. Each new prompt starts from Forge's current position. The
[Foundations pilot](../experiments/reports/forge_external_eval_pilot.md)
reports the initial pilot scores, fallback rates and reconstruction losses on
held-out decks.

### Run a match

With JDK 17 or newer on your path or in `JAVA_HOME`, provision the pinned
release and play four heuristic games on the built-in `smoke-fdn` deck.

```sh
uv run python -m manabot.eval.forge.setup
uv run python -m manabot.eval.forge.run --pairs 2 --seed 42 --out /tmp/forge-smoke.json
```

Setup verifies the release SHA-256, compiles the controller and indexes Forge's
card catalog under `~/.cache/manabot/forge/2.0.16/`. Each pair plays both seats
with identical main decks. The runner prints the JSON receipt, writes it to
`--out`, and sends JVM diagnostics to a sibling `.forge.log` file. The worker
uses a 1536 MiB heap cap and a 30-second decision timeout. The seed-42
four-game smoke finished 1–3 with 201 bridged decisions, zero fallbacks and
zero translation errors.

- **Checkpoint.** Pass `--seat checkpoint --checkpoint PATH` for a local
  safetensors policy. The runner admits the decks, uses the saved mana settings
  and records the checkpoint digest, device, precision and sampling mode.
  Inference is eager. Sampling uses seeded NumPy PCG64 by default.
  `--deterministic` selects greedy actions.
- **Decks and opponent.** `--deck-suite fdn-trophies` samples distinct held-out
  trophy mains supported by both engines. The receipt identifies the corpus,
  excluded decks and each leg's deck ID. A cold corpus cache needs
  `uv run --extra artifacts` and artifact-store credentials. Decklists default
  to `closed`. Use `--decklists open` for open disclosure. Forge's Monte Carlo
  setting is `--forge-mc off` by default and also accepts `on` or `max`.

### Reconstruction control

Add `--control` to play the same seat against `native-v4` inside Managym.
Each seating plays twice from the same opening, once on the live game and
once choosing from reconstructed positions. Both choices use the same
sampling seed. Combat is reconstructed once per declaration and matched by
creature and target. Use the same deck suite, pair count and seed as the Forge
run to reproduce its schedule. The control runs without a JVM. The built-in
`smoke-fdn` deck needs no Forge cache. Artifact-backed suites use the cached
Forge card catalog.

`rebuilt_minus_live_win_rate` compares deals that finished in both arms.
`action_agreement` counts projected choices that select the same live action.
An unmatched choice counts as a disagreement. A failed projection is outside
that denominator. Both use the live policy to continue and appear in
`decisions.live_only`, as do standalone payment or targeting continuations
without a Forge prompt. When measuring search, the rebuilt arm's search tally
covers projected decisions only. Its elapsed time also includes the live
choices used for action agreement and as fallback when projection fails.

For every rebuilt non-spell stack item resolved to a native ability, the
control arm checks its resolved `ability_index` against the live stack object
and reports `rebuilt_stack_ability_agreement` alongside the raw counts
(`stack_abilities_resolved`, `stack_abilities_matched`,
`stack_abilities_mismatched` and `stack_abilities_opaque`) under `decisions`.
Any mismatch indicates a wrong ability match rather than an opaque stub.

### Fidelity metrics and limits

- **Score.** A win scores one point and a terminal draw scores half a point.
  Games that exceed the game clock count as `timeout_draws` and are excluded
  from the win rate and Wilson interval. Forge uses one random stream for
  shuffles and AI choices. It checks opening hands, library order and starting
  player locally across swapped seats. A paired bootstrap interval requires
  verified mirrored deals and terminal outcomes for every leg.
- **Fallbacks.** Priority plays bridge multi-target-group spells, kicker, X
  values, modal casts, multi-ability permanents, printed Crew and alternate
  cast zones such as Flashback. Native trigger placement drives simultaneous
  ordering and targeting, including printed trigger modes offered separately.
  At the start of resolution, matching optional triggers can ask the policy
  whether to pay a mana cost or search its own library. Forge handles the
  resulting payment or library card selection. Surveil bridges card selection
  and top-of-library ordering. Forge's AI handles granted exile plays,
  resolution-time color choices, nontrivial combat damage assignments and
  other prompts without a viewer-safe native match, including opponent-library
  searches, unmatched pending triggers or targets, `allowRepeat` multi-mode
  choices and copy retargeting. Each fallback records the method, card, phase
  and reason.
  `fallback_rate` divides fallbacks by accepted decisions plus fallbacks. Read
  `fallbacks_per_game` and `zero_fallback_win_rate` alongside the score. Empty
  priority windows (`auto_pass_no_options`) are counted separately.
  `delegated_payments` counts costs Forge finishes for a bridged play —
  including mana payment for a manual checkpoint, color choices on dual lands
  and multi-color mana abilities during cost payment, and additional-cost card
  or permanent selections — without counting them as prompts or fallbacks.
- **Legal options.** `legal_set_agreement` reports the fraction of Forge offers
  matched in Managym and the reverse, summed across comparable menus. Folded
  copies count as covered when the native engine identifies them as equivalent.
- **Stack resolution.** Rebuilt stack spells carry their announced target
  groups, kicker, X value and chosen modes. Rebuilt non-spell stack items
  (activated and triggered abilities) resolve to an executable native printed
  ability on the source card only when the match is unique and
  the snapshot contains the state its resolution needs. This includes intrinsic
  Crew and Prowess on the original printing. Granted abilities, effect-card
  abilities, other keyword-derived abilities and ambiguous matches stay opaque.
  So do abilities that read missing facts such as the triggering event, costs
  already paid, or state recorded by the source, such as cards exiled with Koh,
  the Face Stealer.
  `rebuilt_stack_executable_rate` reports the fraction of
  distinct non-spell Forge stack items per game resolved to executable native
  abilities (`rebuilt_stack_executable / rebuilt_stack_non_spell_total`).
  `opaque_stack_prompt_rate` reports the fraction of rebuilt prompts with at
  least one opaque stack item.
- **Position loss.** Reconstruction restores visible permanents (excluding
  Forge's synthetic immutable effect objects), residual power, toughness and
  keyword effects, pending simultaneous triggers and cards under inspection.
  An object mid-resolution (such as a spell prompting for a discard or
  sacrifice) is accounted for outside the live stack so its card is not
  re-queued or resolved a second time; its remaining post-decision continuation
  is marked truncated rather than simulated. Reconstruction still loses prior
  knowledge, hidden library order, recent events, decision history and the
  identities behind cast counts. `_build_external_position` returns the rebuild
  loss (opaque stack item IDs and whether the root continuation is truncated)
  alongside the rebuilt environment so search skips only roots with genuine
  loss. Forge remains the match referee, not a rules oracle. The harness
  supports single games with swapped seats, not sideboarding or Etude replay
  storage.

### Search benchmark

To search over determinized worlds, use a checkpoint that supports search
with `--search flat_mirror --decklists open`. Measure search lift against
`--search none --decklists open` with the same checkpoint, precision, game
clock and deck schedule. Report raw open minus raw closed separately as the
deck disclosure effect.

```sh
uv run python -m manabot.eval.forge.run \
  --seat checkpoint \
  --checkpoint .runs/tla_fdn_champion/00000200-raw.safetensors \
  --search flat_mirror --decklists open \
  --deck-suite fdn-trophies --pairs 1 --seed 60401 \
  --out .runs/forge-fdn-search.json
```

To run the corresponding native control, use the same arguments with
`--control` and a separate output path. Both receipts record each leg's
`opening` digest. Forge hashes the starting seat and both ordered hands and
libraries before mulligans. Pair raw-open and search-open on
`(deck_id, seed, seat)` when both seats have terminal results and matching
digests across arms. For older Forge receipts without a digest, report an
unpaired interval.

| Option | Meaning |
| --- | --- |
| `--deck-suite` | `smoke-fdn` repeats an offline Foundations deck. `fdn-trophies` and `tla-trophies` sample distinct held-out human mains from the pinned FDN and TLA corpora. `random-pools` alternates FDN and TLA, building a deterministic two-color main from 23 screened held-out spells and 17 basic lands apportioned by mana requirements. |
| `--precision` | `auto` (the checkpoint's recommended evaluation precision), `float32`, or `bf16`. |
| `--search` | `none` (default) or `flat_mirror`. Search requires a compatible checkpoint and open decklists, and does not accept `--deterministic`. |
| `--search-budget` | Optional total rollout budget per searched decision. By default each retained offer gets `32` worlds. |
| `--search-depth` | Maximum rollout depth in plies (default `48`). Search also stops at the next turn boundary. |
| `--search-beta` | Regularization weight (default `0.05`). |
| `--search-threads` | Native rollout threads per call (default `1`). |
| `--game-seconds` | Per-game wall-clock limit in Forge and the native control (default `600`, valid range `1..3600`). The Foundations pilot used `120` seconds. Report timeout counts next to win rates. |

The search arm uses the [u1868 end-of-turn settings](../experiments/reports/search_u1868_meta.md)
with the `no_mana_payment` gate and a root prior floor of `0.01`. Native
sub-decisions within one Forge prompt share a 25-second decision clock.
The floor gate takes the highest-prior action when only one clears the floor.
Other skips and search failures use the raw policy. `search.skipped_reasons`
distinguishes prior gates (`floor-skip` and `single-retained`), the mana-payment
gate (`gate-skip`), `action-overflow`, `search-timeout` and
`search-unavailable:<reason>`.

Forge and the rebuilt control also record `opaque-stack` when the bridge
reports unresolved stack abilities, and `truncated-continuation` when the
bridge omits the rest of a resolving effect. Executable rebuilt stack abilities
remain eligible for search. The native control reports search telemetry
separately for live and rebuilt play.

An illustrative search receipt, not a benchmark result:

```json
{
  "seat": "checkpoint",
  "decklists": "open",
  "precision": "bf16",
  "game_seconds": 600,
  "search_arm": {
    "algorithm": "flat_mirror",
    "budget": null,
    "params": {"worlds": 32, "turns": 1, "depth": 48, "beta": 0.05, "gate": "no_mana_payment", "threads": 1}
  },
  "search": {
    "decisions": 118,
    "searched": 34,
    "skipped": 84,
    "skipped_reasons": {"floor-skip": 71, "gate-skip": 9, "opaque-stack": 3, "truncated-continuation": 1},
    "commands": 31820,
    "root_branches": 3264,
    "truncated_decisions": 12,
    "latency_seconds": {"mean": 0.31, "median": 0.28, "p95": 0.54}
  }
}
```

## Open direction

Checkpoint-versus-checkpoint evaluation at growing model sizes is the primary
capacity workload; small local
checkpoint-versus-heuristic checks keep the same semantics without training,
cloud, queue or callbacks. The cloud startup policy targets at least
two hours of estimated eligible useful work on the chosen host/model mix before
a server starts, releasing idle compute when work finishes. That gate belongs
in Etude's launch scheduler and is not implemented. Compute policy, a durable
Etude priority queue, adaptive allocation and further serving optimizations
remain unselected designs; see
[shared-evaluation.md at a74f31828](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/shared-evaluation.md).

## Ownership

Standard evaluation uses one vectorized runner. Matched-wall-time search uses
a scalar runner for per-decision timing. Both retain game records, verify
replays, and deliver results through Etude.

- **Pairing and settlement (`manabot.eval.pairing`):** `PairingSpec`, `Leg`,
  `pairing_legs`, `admit_pairing`, `derive_player_seed`
  (`pairing-deal-role-v1`), `SettledLeg`, `settle_leg` (single in-memory
  `managym.replay.walk` pass with `Play()` and `capture_cards=True`), and
  `pairing_result` (producing the shared Etude `Result`).
- **Execution (`manabot.eval.vector`, `manabot.eval.batch_play`,
  `manabot.eval.workers`):** `play_pairings` drives `RecordedVectorEnv` and
  background replay threads; `play_deals` / `play_resolved` add device grouping,
  `PolicyCache`, and `emit`; `eval_workers` adds independent worker processes.
- **Search evaluation (`manabot.eval.search_benchmark`):** `play_search_match`
  clocks viewer-only choosers, replays each crossed leg, and retains Commands
  and decision timings. `search_results` reads complete deals for calibration
  and paired comparisons.
- **Standalone and baseline entry points (`manabot.eval.head_to_head`):**
  `head_to_head` + CLI for arbitrary local two-player matchups through Etude
  `evaluating(..., resume=True)` + `statsdb`, also called by
  `manabot.recipes.baseline` and `manabot.verify.learning_regression`.
- **Agents, admission, and statistics (`manabot.eval.agents`,
  `manabot.eval.agent_loader`, `manabot.eval.admission`,
  `manabot.eval.results`, `manabot.eval.behaviour`):** `PolicyCache`,
  `Sampler`, `NativeHeuristic`, `code_seat`, device/precision selection,
  `EvaluationError` / source digest validation, `bootstrap_mean_interval`, and
  the `Play` reducer.
- **Card evaluation (`manabot.eval.card_evaluation`, `card_schedule`,
  `card_metrics`, `card_query`, `card_page`, `cards`):** vectorized card
  tournaments, DuckDB rollups, replay audit, HTML report, and Arena-log export.
- **Value calibration (`manabot.eval.value_lens`, `scripts/run_value_lens.py`):**
  Torch-free stratified root capture, independent pilot + split-half rollout
  decomposition, root-pack caching, and multi-checkpoint critic re-scoring.
- **External Forge bridge (`manabot.eval.forge`, internal)** owns the referee
  connection, action translation and native reconstruction control. Managym
  owns position reconstruction and rebuild-loss reporting through its private
  `_build_external_position` binding. The search benchmark extension reuses
  `SearchArm` and `flat_mirror_choice` from `manabot.eval.search_benchmark`.
  The bridge stays outside `PUBLIC_MODULES` and Etude's tournament schema.
- **Evidence and replay (`manabot.sim.card_evidence`, `manabot.sim.replay`):**
  `LegContext` (wire format for `record.context["evaluation"]`), `GameEvidence`,
  in-memory `capture_record_evidence` and `encode_evidence`, `ReplayReceipt`,
  `verify_record` over `managym.replay.walk`, and `replay_games` for historical
  pre-`GameRecord` Command traces.

Each evaluation game stays in memory as a canonical `managym.recording.GameRecord`,
embedded in its gzipped `GameEvidence` blob for Etude, and written to
`<output_dir>/failures/*.jsonl` only on failed legs (or all games when
`keep_game_logs=True`). `LegContext` captures evaluation setup, seat players
and decks, player seeds, runtime identities, execution limits, duration, and
failure reason in `record.context["evaluation"]` before the record is digested;
reading ignores extra keys so blobs written with older, wider contexts still
validate. Existing rollup names and `gih-copies-v1` counting rules are
unchanged.

### Play behaviour and custom statistics

During replay verification, `settle_leg` runs `manabot.eval.behaviour.Play`
alongside `capture_cards=True` in one `managym.replay.walk` pass — there is no
second replay or policy inference for play counts or card statistics. To run
additional custom reducers over retained games, pass their `GameRecord`s (from
Etude `read_blobs` or `failures/*.jsonl`) to `managym.statistics.reduce`
([record analysis](engine-python.md#ask-questions-of-recorded-games)).

`Play` produces one row per native seat per completed, replay-verified game.
Pool each pair of columns by summing both columns before dividing. A zero
denominator leaves the rate undefined.

| Numerator / denominator | What one opportunity means |
| --- | --- |
| `lands_played / land_turns` | An own turn with a land play offered. Playing any offered land counts once. |
| `casts_made / cast_turns` | An own turn with a spell cast offered. Choosing a cast counts once even if several spells are cast. |
| `attackers_declared / attackers_offered` | One attacker declaration decision. The selected offer's declaration flag records the choice. |
| `blockers_declared / blockers_offered` | One blocker declaration decision, including when several attackers are legal targets. |
| `attackers_lost_for_nothing / attackers_committed` | A declared attacker died during combat and none of its blockers died during that combat. |
| `blockers_lost_for_nothing / blockers_committed` | A declared blocker died during combat and the attacker it blocked survived that combat. |
| `mana_use_early / mana_turns_early`, `mana_use_mid / mana_turns_mid`, `mana_use_late / mana_turns_late` | Mean fraction of available mana paid on own turn cycles 1–3, 4–6 and 7 onward. Each turn with positive availability contributes equally. |
| `casts_off_turn / casts` | One chosen cast action. The numerator counts choices made on the opponent's turn. |
| `turns / games` | One completed game. Each seat's row carries the final game turn number. |

Combat loss rates count every committed attacker or blocker. A forced block
counts even when the engine skips its decision. A lone assignment cleared by
menace contributes only to the recorded choice counts.

Checkpoint evaluations against a code opponent publish a `behaviour` table in
Etude through `pairing_result`. Each row describes the candidate (`seat=0`) and
records its native `game_seat`, deck and opposing deck (plus `matchup` and
`on_play` in paired deals). Elemental full and subset grids label rows with
`unit` and `deal` and include each valid game.
For example, `compare(db, table="behaviour", value="lands_played", per="land_turns")`
pools the checkpoint's land plays over its opportunities in both seats.
The Etude columns `chump_attacks` and `chump_blocks` carry the loss counts
paired with `attackers_committed` and `blockers_committed`. Historical rows
lack these pairs and contribute only to the other curves. The published
400-update TLA trophy report used recorded declarations for both denominators.
Older results, checkpoint duels and matches with unavailable play statistics
have gaps. Game scores remain available independently.

On one local CPU checkpoint–heuristic deal (four Lessons/Allies legs, 793
decisions), verification took 0.623 s of CPU time alone and 0.646 s with
`Play` and exposure capture, about 4% more. These are medians of three
fresh-process replays per condition on identical records, excluding startup,
gameplay and file reads.

Choice counts cover nontrivial decisions in the recording. A pass followed by
a land play later in the same turn counts as one opportunity taken. A cast is
counted when selected, regardless of how the spell resolves.

Combat losses include tokens and deaths to spells or abilities, including in the
final combat. If player loss ends the game before a creature moves to the
graveyard, lethal damage alone contributes no death. A blocker that saves its controller by dying can count.

At each own priority window, mana availability includes mana already paid that
turn, floating mana (including firebending), and an upper bound on net production
from current sources. Modal sources contribute their best output. Mana paid
after passing the turn counts toward that same cycle until the next own turn.
An unused Treasure contributes on every turn it survives. Resources gained
on the opponent’s turn can put a cycle above 100%. Convoke and waterbend
taps do not spend mana, so tapping a mana creature this way can lower the
fraction. Read alongside cast opportunities to distinguish holding mana from
having nothing to cast.

An earlier priority pass cannot establish that an attack is safe. Razor Rings
can first gain a legal target after attackers are declared. Blocker count and
attacker power alone also cannot establish lethal damage. At 2 life, a 2/2
lifelink blocker can keep its controller alive against two attacking 2/2s.

A failed game's `failures/*.jsonl` file is a settled capture snapshot. Diagnose
it with `uv run --no-project python -m managym.replay <file>` on the recorded
runtime (or explicitly allow a changed runtime for diagnostic replay). Completion and winner come from
the `GameRecord` ending; runner failures stay in `LegContext.failure`, and only
a captured native exception marks the record as failed. Interrupted endings
carry a reason token such as `command_cap`, `truncated` or `crash`, without
exposing exception text in Academy.
