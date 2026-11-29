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
- [Comparing measurements across revisions](#comparing-measurements-across-revisions)
- [Anchors and ratings](#anchors-and-ratings)
- [Beyond win rate](#beyond-win-rate)
- [What we know](#what-we-know)
- [Quick local evaluation](#quick-local-evaluation)
- [Etude agents](#etude-agents)
- [Continuing an evaluation](#continuing-an-evaluation)
- [Performance evidence and calibration](#performance-evidence-and-calibration)
- [Card data](#card-data)
- [Checkpoint scenarios](#checkpoint-scenarios)
- [Frozen-policy attacks](#frozen-policy-attacks)
- [Open direction](#open-direction)
- [Ownership](#ownership)

## One deal

A deal is one seeded shuffle. Two players meet on it four times, swapping decks
and seats, so the luck of the draw and the advantage of going first cancel in
the comparison. With mirrors, each player also pilots each deck against itself,
for eight legs.

![A seeded deal is played four times between two players, swapping decks and seats, and only finished, replay-verified games are scored, with uncertainty from resampling whole deals.](images/evaluation-deal.svg)

The seed of every game is derived from the arena, the pair, the deal and the
player, so the same deal can be replayed or continued exactly.

From `derive_seed` in [`manabot/eval/match.py`](../manabot/eval/match.py):

```python
identity = canonical_sha256(
    {
        "arena_key": seed_key,
        "pair": sorted(aliases.get(member, member) for member in pair),
        "deal_seed": deal_seed,
        "player_id": aliases.get(player_id, player_id),
    }
)
return int(identity[:16], 16)
```

- Legs of one deal are not independent samples. Uncertainty is a paired-deal
  bootstrap over whole deals, and a single deal has none.
- Repeating a deal seed is not a new sample.
- Monitoring plays reserved development deals that scientific cohorts exclude,
  and held-out deals never reach training. A run's selection
  rule is `last-complete-raw`, never the best evaluation, so no result is
  picked by looking at the test.

## What counts

Only terminal, replay-verified games score, and a terminal draw scores one
half. Crashes, timeouts and failed replays are retained by outcome and never
earn credit, and a cohort with an unscored game is rejected rather than quietly
trimmed.

From `fit_population` in [`manabot/eval/rating.py`](../manabot/eval/rating.py):

```python
retained = [dict(row) for row in rows]
if any(row.get("score_a") is None or row.get("truncated") for row in retained):
    raise ValueError("unscored failures reject the cohort; do not drop attempts")
```

Uncertainty resamples deals, not games. From `bootstrap_population` in the
same module:

```python
for _ in range(replicates):
    selected = rng.choice(blocks, size=len(blocks), replace=True)
    counts = {block: int(np.count_nonzero(selected == block)) for block in blocks}
    weights = np.asarray(
        [counts[int(block)] for block in row_blocks], dtype=np.float64
    )
```

- A replay that doesn't finish within the deadline is unavailable, not a
  mismatch. Replay verifies Commands, not that two devices compute the same
  policy.
- An infrastructure failure requests an Etude retry. It is never a player's
  forfeit; invalid native games keep null scores and their failure evidence.
- Game-level intervals describe one checkpoint's evaluation noise. A claim
  about a training method needs independent training seeds
  ([experiments](experiments.md#how-a-claim-gets-made)).

## Anchors and ratings

Working anchors are the rule-based `heuristic` player and frozen checkpoints.
Select `--opponent heuristic` for local evaluation or
`MonitorProtocol(opponent="heuristic")` for checkpoint monitoring. The scalar
adapter and batched opponent share the
[native heuristic rules](engine.md#built-in-heuristic).
New arena registrations use `version="native-v3"` and bind the native rule
sources, native policy driver (`player_policy.rs`), and adapter as their source
identity. Both scalar and vector evaluation runners keep one heuristic instance
per game so within-turn state matches training's native opponent. The `managym`
wheel includes engine sources at their original package paths, so installed
registration and validation hash the same paths and bytes as a checkout.
Results recorded against earlier heuristic versions (`native-v2` and the Python
heuristic) retain their original identity.
A changed anchor identity needs a new version, never a relabeling of old games.
Etude keys a `Code` player by name and config. Set `config={"version":
"native-v3", "max_actions": 64}` for a new built-in heuristic tournament with
a 64-action cap. The builder and paired-deal admission reject a missing or
different version. The throughput probe declares this version and size. Run
the current heuristic under new tournament and seating identities. Use the
revision that wrote an existing tournament to resume it.
The code anchors `scripted_greedy` and `random`
(`manabot.sim.anchors`, frozen v1 sources) remain admissible for compatibility
and diagnostics, not as working anchors; `fit_population` still places
`random-v1` at the origin by default. Head-to-head
[tournaments](../experiments/reports/head-to-head.md) play chosen checkpoints
against each other on shared deals.

Ratings are a seat-aware Bradley-Terry fit expressed on the Elo scale
(`eval.rating`). A rating belongs to one tuple of content suite,
information boundary, compute class and arena version, and never crosses those
boundaries; one anchor fixes the origin, so differences carry meaning and the
absolute number doesn't. The full contract, including why the payoff matrix
stays visible and why search players sit in their own compute class, is the
[skill rating contract](../manabot/RESEARCH.md#skill-rating-contract).

## Beyond win rate

A win rate can rise while a specific skill is missing, so two bounded probes
sit beside it:

- **[Checkpoint scenarios](#checkpoint-scenarios)** score retained tactical
  positions S1–S5, such as holding a counterspell for the bomb or waiting a
  turn to wipe more creatures. They are local behaviors against a scripted
  continuation, not strength, and must not be pooled with it.
- **[Frozen-policy attacks](#frozen-policy-attacks)** train an attacker against
  a frozen checkpoint under a declared budget and prediction. A failed attack
  never certifies equilibrium; the result is a lower bound on exploitability
  from the attacks we can afford.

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
heuristic on the selected Allies/Lessons setup. With the default Etude home:

```sh
uv run etude train manabot/recipes/local.py
uv run python -m manabot.eval.local \
  --checkpoint ~/.etude/track/local/out/policies/00000002-ema.safetensors --opponent heuristic \
  --deal-seed 101 --out .runs/local-check --seconds 300
```

The local recipe writes under `$ETUDE_HOME/track/local` when `ETUDE_HOME` is
set. If `local` already exists, use `--experiment NAME` to train another run
and replace `local` in the checkpoint path with that name.

- `--opponent` also accepts another local policy file, `scripted_greedy` or
  `random`. Policy files are `.safetensors`, or `.pt` from an earlier revision.
- Repeat `--deal-seed` for more blocks; `--include-mirrors` plays all eight legs;
  `--matchup` takes an `AuthoredMatchup` JSON for another admitted roster, or a
  `DeckMatchup` JSON of two deck lists. A checkpoint that recorded exact decks
  must already admit that setup; nothing is converted. A checkpoint that
  recorded none, such as a TLA frontier run, plays only a `DeckMatchup`.
- `--game-seconds` and `--max-commands` bound each game. `--seconds` bounds
  checkpoint preparation, scalar play and replay, including child startup.
- `--backend {torch,mlx}` (default `torch`) chooses which backend admits the
  checkpoint and runs the scalar CPU game children. Selecting `mlx` resolves
  explicit `precision="float32"` on CPU without importing PyTorch and does not
  change `EvaluationRequest`, `EvaluationKey` or registration digests. Each
  backend samples actions from its own random stream, so one request plays
  different games on Torch and MLX; compare their scores, not their traces. MLX
  reads portable policy containers. Use Torch to read a legacy PyTorch file.
- `--request request.json --out NEW` repeats a saved request in full. Repeated
  seeds are not new samples.

It needs no training records, credentials or the `evaluation` extra, uses CPU
(with one Torch thread per process when `--backend torch`), and never rents hardware, enters an Etude
queue or starts a callback endpoint. Exit 0 means a complete replayed cohort;
1 means an incomplete attempt. An admission timeout retains
`admission-failure.json`. Results are labelled `local-check-not-admission`:
a quick check, not promotion or held-out evidence.

Typed callers pass a `Backend` to
`manabot.eval.local.checkpoint_request(..., backend=backend)` and use
`manabot.eval.evaluation.evaluate_local(request, deadline=..., out_dir=..., backend_name="torch")`
(pass `backend_name="mlx"` to execute scalar CPU children on MLX without altering
the frozen request or key). An unknown training seed stays `None`, never inferred from deals.

`evaluate(request, out_dir=..., agents=...)` is the single execution entry
point shared by the local CLI, training monitoring and Etude benchmark/Duel
callbacks. Both public evaluators reject an existing output directory, empty or
not, before writing anything. `evaluation.json` retains the request, retained
execution when present, rows, status, elapsed time and paired-deal intervals; incomplete
cohorts emit no interval. Journals, Commands, replay and performance records
use arena formats under `<out>/panel`. Lower down, `eval.match.play_cell` plays
explicit leg subsets.

Etude entry points are `manabot.eval.benchmark` (one Etude match is one deal
with all eight legs; Etude owns match records, resume and uncertainty) and
`manabot.eval.duel`.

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
moved, and the heuristic registration records its source hash. When a relevant
change intervenes, measure both participants on the same revision.

Local evaluation requests and Etude match records carry the checkpoint
registration. `writer_revision` gives the writing revision when known.
`stored_programs` counts trained card definitions whose saved program the
policy reads, including programs identical to the current catalog. Earlier
registrations can omit both fields.

Score early learning on the raw learner. An averaged export can still be
close to initialization while the raw policy is improving.

### Querying the training corpus

Use the `evaluation` extra for DuckDB. Start from the policy checkpoint file
and the storage root holding its run: the file records the experiment, run and
update that wrote it, and the corpus is that run through that update.

```python
from pathlib import Path

from manabot.eval.training_corpus import training_corpus

# Etude keeps its records under ~/.etude/track (moved by ETUDE_HOME). A run of
# `etude train manabot/recipes/local.py` keeps its policies in local/out there.
track = Path.home() / ".etude/track"
policy = track / "local/out/policies/00000002-raw.safetensors"
# A DuckDB connection holding the corpus, runs, game_settings and deck_cards relations.
corpus = training_corpus(policy, source=track)
```

A file that records no run or update raises `UnknownCoverage`, naming what is
missing, as does a storage root that does not hold the file's run. Files written before checkpoints recorded their experiment take it as
`experiment="local"`. The file is a policy container (`.safetensors`); convert
a PyTorch `.pt` checkpoint with `manabot.backends.convert` first.

The query also accepts a published Etude checkpoint record as
`training_corpus(checkpoint, source=storage)`, using its recorded update, or
an opened run and an update. For frontier Small, which predates the file
records, open the run from a local copy of `r2://manabot/jobs` containing the
run declaration, writer record and sealed metrics block covering update 1:

```python
from etude.train.read import read

storage = Path("runs")
run = read(storage, "tla_frontier", "59718fe34945")
corpus = training_corpus(run, through=1)
print("Deck entries and distinct card keys:", corpus.sql(
    "select count(distinct entry), count(distinct card) from deck_cards").fetchall())

print("Completed games:", corpus.sql("select coalesce(sum(games), 0) from corpus").fetchall())
print("Observed decks:", corpus.sql("""
    select count(distinct deck) from (select unnest([play, draw]) as deck from corpus)
""").fetchall())

# Matchup membership and counts. Filter either seat by Deck.identity to
# inspect a particular matchup. Swapping play and draw gives the reverse leg.
print(corpus.sql("""
    select play, draw, sum(games) as played from corpus
    group by play, draw order by played desc, play, draw
""").fetchall())

# Which definition keys in a proposed deck are new to this corpus?
print(corpus.sql("""
    select unnest(['lea.island', 'lea.lightning_bolt'])
    except select unnest(play_cards || draw_cards) from corpus
""").fetchall())

# Games with Island in either list, counting a mirror once.
print(corpus.sql("""
    select coalesce(sum(games), 0) from corpus
    where list_contains(play_cards || draw_cards, 'lea.island')
""").fetchall())

# Deck mix at each update. A mirror contributes two seats.
print(corpus.sql("""
    select experiment, run, update_number, deck, sum(games) as seats from
        (select experiment, run, update_number, unnest([play, draw]) as deck, games from corpus)
    group by all order by experiment, run, update_number, seats desc, deck
""").fetchall())
```

One spelling says which seat a row is about: `seat`, the native seat, where 0
is on the play. `game_settings`, `card_statistics` and the stored outcome rows
all carry it. A `corpus` row is about a game, so it names both seats: `play`
and `play_cards` are the deck in seat 0, `draw` and `draw_cards` the deck in
seat 1. Runs that stored their outcomes under the labels `play` and `draw`
read into the same columns.

Each run keeps its own update numbers. If a learner started from a published
checkpoint, the corpus includes the parent through that checkpoint’s update.
The reader matches its recorded run, update and SHA-256 in the same storage.
An unresolved parent raises `UnknownCoverage`.

How a learner was trained is split by one rule: could the value differ between
two games of the same run? What cannot is a column of `runs`, one row per
contributing run. What can is counted in `game_settings`: for each update, the
values a setting took and the number of that update's games played under each.

```python
print(corpus.sql("""
    select experiment, run, max_actions, action_overflow, policy_input_version,
           behavior, opponent_mode, learning_seats, matchup_curriculum,
           parent_run, parent_update
    from runs order by experiment, run
""").fetchall())
print(corpus.sql("select run, entry, deck, board, card, copies from deck_cards order by all").fetchall())

# Which settings held one value in every game?
print(corpus.sql("""
    select setting, seat, min(value) from game_settings
    group by setting, seat having count(distinct value) = 1 order by all
""").fetchall())

# In what share of games did each value hold?
print(corpus.sql("""
    select setting, seat, value, sum(games) as games,
           sum(games) / sum(sum(games)) over (partition by setting, seat) as share
    from game_settings group by setting, seat, value order by all
""").fetchall())

# Over which updates of each run did each value hold? A value that stops at
# one update, or at the checkpoint a child run started from, changed there.
print(corpus.sql("""
    select experiment, run, setting, seat, value,
           min(update_number) as first_update, max(update_number) as last_update,
           sum(games) as games
    from game_settings group by all order by setting, seat, experiment, run, first_update
""").fetchall())
```

`game_settings` records `decklists` (`open` or `closed`) and `skip_trivial`
(`true` or `false`). `seat` is NULL for a setting of the whole game; a
per-seat setting carries the native seat, where 0 is on the play. Values are
text. A setting's counts always sum to the update's completed games; a run
whose counts do not raises `UnknownCoverage`. A setting with no rows was not
recorded, which is different from false. Runs that predate the table have
`decklists` rows only when they declared one disclosure for every game, and
no `skip_trivial` rows.

Self-play and the minimal loop write `runs` and `deck_cards` at update zero
and the setting counts with each update's outcomes. A run's
`deck_cards` can hold several entries with the same deck identity. Older runs use their declared observation
settings and values shared by every declared stage. They have NULL for
unrecorded or varying columns of `runs`.
Card membership includes main decks and sideboards.
For historical scalar outcomes, the `deck_cards` entries come from the declared deck source
and card keys come from the writer's catalog. An explicitly logged empty
outcome table records zero completed games. An update missing its outcomes
raises `UnknownCoverage`, as do missing deck entries. With Etude SDK 0.4.1 the
table reader loads all selected table artifacts in the supplied history, even
when the requested update is early.

For a run recorded with `statistics: true`, pass its local statistics directory
to query card draws and choices alongside list membership. Statistics count
terminal games by update, native seat and definition key. Games and wins count
main-deck inclusion. Choice counts also include generated cards. A missing
directory, empty capture or update with fewer terminal games than the corpus
raises `UnknownCoverage`. A resumed run keeps rows from superseded attempts,
so its statistics can exceed the selected corpus. A single capture directory
cannot establish card statistics for a corpus that follows a parent checkpoint.
That request raises `UnknownCoverage`. Aggregate each table before
joining because several matchups and seats can contribute to the same update.

```python
corpus = training_corpus(policy, source=track, statistics=policy.parents[1] / "statistics")
print(corpus.sql("""
    select (select sum(games) from corpus
            where list_contains(play_cards || draw_cards, 'lea.island')) as list_games,
           sum(drawn_copies) as draws, sum(selections) as choices
    from card_statistics where card = 'lea.island'
""").fetchall())
```

## Etude agents

Install the evaluation extra with `uv sync --locked --extra evaluation`.
The locked Etude SDK 0.5.0 supports async scalar and vector evaluation.

Managed evaluations declare an agent set from `manabot.eval.agents` on each
`EvalJob`. Etude owns game processes, checkpoint grouping, batching, model
residency, retries and performance records. A scalar job declares
`async def play(match, agents)` and gets one object per seat. Use
`play_scalar` to run the native game and Command replay in a worker thread
while the Etude event loop handles checkpoint forwards.

TLA trophy evaluation sets `play_many=play_many` on its `EvalJob`.
For bfloat16, set `agents=agents_for("bf16")` on the same job.

```python
from contextlib import aclosing

from etude.eval.game import MatchStream

from experiments.tla_trophies import Deal, pairing_spec
from manabot.eval.vector import play_pairings


async def play_many(matches: MatchStream[Deal]):
    async with aclosing(play_pairings(matches, pairing_spec)) as stream:
        async for outcome in stream:
            yield outcome
```

Each worker opens one vector with a configurable slot ceiling (default 64).
When Etude supplies `target_matches`, the worker sizes the vector for that
share using the first deal's leg count and leaves room for every leg already
admitted. It backfills finished slots as new matches arrive. When a seat is
the built-in `heuristic` (an Etude `Code` player with no custom `registration`),
the vector runner seats it natively with its declared `max_actions` cap (for example
`("agent", "heuristic:64")` or `("heuristic:64", "agent")`). Every active slot
against the heuristic therefore surfaces only checkpoint decisions and
contributes a row to each round's forward batch. Custom or registered `Code`
players remain Python seats (`("agent", "agent")`), and both runners keep one
code-player instance per game so per-game state persists across decisions.

The vector runner groups v11 observations by `(checkpoint_key, precision)` and
prepares one host batch per key per round, including seats that blank decision
memory. It awaits `Forward([prepared], rows=prepared.batch)`. The game worker
reuses verified checkpoint metadata across deals. Checkpoints in one deal
must agree on the vector observation layout, action overflow and decision-memory
capture. Compatible deals share the environment even when their seat-specific
mana settings differ. Finished deals verify on background replay threads
(with `managym.Env` releasing the GIL during `reset`, `step`, and `state_digest`)
while the main loop continues stepping active slots. The runner yields each
`(match, Result)` as its replay completes and pauses new leg seating while
settled games waiting in replay reach the vector's slot count. If all live legs
finish at that limit, the runner keeps the idle vector open until a replay
completes. When Etude withholds a grant while the worker holds matches, the
runner retries after yielding an outcome. A checkpoint forward failure settles
the affected matches as errors before the runner requests replacement legs.
Unrelated games continue.

For a local Etude run, pass the generator and agent set to `active.play_many`.
To evaluate throughput on the held-out trophy deals, fetch the corpus and the
trained checkpoint, then run the probe with a fresh output directory. See the
[artifact commands](../experiments/reports/eval_throughput.md#reproduce).

```bash
uv run python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run --no-sync python -m experiments.eval_throughput \
  --output-dir .runs/eval-throughput/w160 \
  --checkpoint .runs/eval-throughput/policy/00002000-raw.safetensors
```

On Apple Silicon with `--extra mlx`, this runs 128 held-out deals (512 games)
in `bf16` across two independent MLX worker processes (64 slots and two replay
threads each), verifies every game through Command replay, writes per-deal
diagnostics under `.runs/eval-throughput/w160/arena/`, and prints `summary.json`
with `device: "mlx"`, `precision: "bf16"`, `workers: 2`, `deals: 128`,
`games: 512`, `replay.passed: true`, end-to-end `games_per_hour`,
`play_games_per_hour`, per-worker `process_peak_rss_bytes`, and
`policy_load_seconds`. Pass `--workers 1` with a fresh `--output-dir` to
compare against one in-process worker on the same deals.

`--runner vector` (the default) runs `K` independent Manabot worker processes
through `manabot.eval.workers.eval_workers`: each worker loads its own policy
and steps its own 64-slot vector, with no inference crossing a process
boundary. `--workers 1` runs the same `play_batch` loop in the parent process
without spawning a child. `--runner scalar` uses one process. `--runner managed`
uses Etude's game processes and shares accelerator inference across them; Etude
0.5.0 sizes its worker pool from the host CPUs. Managed runs use the
`tla-trophies` arena and local runs (`vector` and `scalar`) use
`eval-throughput`. Use `--precision float32` for trace comparisons and keep the
runner and worker count fixed when changing hardware. Use
`--device cpu --runner scalar` for the scalar reference. An unsupported
explicit precision, `--workers` below 1, or
`--workers` with `scalar` or `managed` fails before the probe creates the
output directory.

| Option | Default and meaning |
| --- | --- |
| `--runner` | `vector` with independent worker processes, the native heuristic, compact records and background replay. |
| `--device` | Uses `MANABOT_EVAL_DEVICE` if set, then the first available device in the order CUDA, MLX, MPS, CPU. |
| `--workers` | Vector only. Maximum independent Manabot workers. The default comes from `recommended_workers` for the resolved device, CPUs, deals, slots, and CUDA free VRAM. |
| `--deals` | 128 for `vector` and `managed`, 32 for `scalar`. Each deal uses two distinct held-out pools. The corpus supports 436 deals from 873 playable pools. |
| `--checkpoint` | Use a local v11 policy. Omitting it generates the seeded `w384l8` checkpoint. `--random-width 160` selects `w160l8`. |
| `--precision` | `auto` uses the checkpoint shape and available hardware. Pass `float32` or `bf16` to select either explicitly. |
| `--max-batch` | Managed only. Etude merges requests up to 32 rows by default. A single prepared request can exceed the limit. |
| `--slots` | Vector and managed only. Up to 64 game slots per vector worker by default. |
| `--replay-workers` | Vector and managed only. Two replay threads per vector worker by default. |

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
It records game counts, end-to-end `games_per_hour`, device, resolved
precision, replay verification and host load averages at the start and end.
It reports mean rows per forward. When per-call batch sizes are available,
`row_weighted_mean_rows` gives the mean batch size experienced by a policy
row, and `p50_rows` and `p90_rows` describe the distribution across calls.
Vector runs also record `workers`, `play_games_per_hour` (games divided by the
slowest worker's `play_seconds`, which excludes process startup and policy-load
skew), per-worker `process_peak_rss_bytes` (process-lifetime high-water RSS in
bytes, normalized across macOS and Linux), and `policy_load_seconds` (the
slowest worker's time verifying cold checkpoint inputs and loading weights).
Single-worker vector runs (`--workers 1`)
and scalar runs report `stage_seconds` and `largest_stage` (for `--workers 1`,
`other_arena` includes any wait for replay). Multi-worker vector runs
(`--workers` > 1) report `worker_forward_seconds` (the sum of overlapping
worker forward durations, mirroring managed's `background_forward_seconds`) and
omit `stage_seconds` and `other_arena`.
Managed accelerator runs read Etude's `artifacts/agents/batches.json` and
per-worker `game-{pid}.json` for GPU `forward_seconds`, `queue_wait_seconds`,
their shares of wall time, and `largest_stage`. Queue wait is the time the
agent process spent selecting for requests before recorded forwards.
`outside_agent_loop` is the wall time left after subtracting the timed
agent stages. It includes startup, result sealing, and the run's tail. Managed
CPU workers record aggregate forward counts and times. In vector and managed
runs, `background_replay_seconds` sums replay durations across workers, which
can overlap each other and gameplay. Each live decision round divides its
elapsed time among the active slots. A game's budget and recorded execution
time use its share. The Etude run deadline covers admission, replay and result
delivery too.

On the M4 Max release panel, both two-worker MLX bf16 runs at each width
finished 512 replay-verified games faster than the one-worker reference.
The seeded `w384l8` traces matched across all MLX arms. The trained
`w160l8` passed replay in every arm and its recorded trajectories varied
between runs. See the measurements and Apple Silicon and RunPod commands in
[maximum-throughput evaluation recipes](../experiments/reports/eval_throughput.md#maximum-throughput-evaluation-recipes).

On the L4 under `--runner managed`, the reference settings of 64 slots, a
32-row merge limit, and two replay threads delivered about 28,000 games/hour
across 128 held-out deals. Recheck the reference and the fastest candidate
after checkpoint loading has warmed up.
[Managed batching panel](../experiments/reports/eval_throughput.md#managed-batching-mtg-514)

### In-process batched evaluation

`manabot.eval.batch_play` and `manabot.eval.workers` run vectorized evaluation
without an Etude agent server, keeping policy loading and inference inside each
game process.

Use `eval_workers` to evaluate one or more batches across independent
`ChildProcess` workers on a single machine:

```python
from pathlib import Path

from manabot.eval.agent_loader import select_device
from manabot.eval.workers import (
    cuda_memory_bytes,
    eval_workers,
    recommended_workers,
    usable_cpus,
)

device = select_device()
workers = recommended_workers(
    device,
    cpus=usable_cpus(),
    deals=len(matches),
    legs=4 * len(matches),
    slots=64,
    accelerator_bytes=cuda_memory_bytes() if device == "cuda" else None,
)

outcomes = []
with eval_workers(
    workers,
    device=device,
    slots=64,
    replay_workers=2,
    output_dir=Path(".runs/eval-batch"),
    cache=4,
) as play:
    reports = play(
        matches,
        lambda match, outcome: outcomes.append((match, outcome)),
        spec_for,
    )
```

`play(matches, emit, spec_for)` resolves `spec_for(match)` once per match in
the parent process (so workers never parse deck corpora), emits any failing
spec directly via `emit(match, exc)`, and ships pickled `(Match, PairingSpec)`
shards to the workers. Deals are grouped by checkpoint set and precision,
then sliced into contiguous shards whose deal counts differ by at most one.
Each deal writes its retained files under `<output_dir>/arena/<match.key>/`,
so workers safely share one `output_dir`. Duplicate match keys raise
`ValueError` before any deal from the batch is submitted.

Calling `play(...)` again inside the same `with` block reuses the live workers.
A checkpoint still in that worker's cache skips hashing and loading.
When `workers == 1`, `eval_workers` executes `play_batch` directly in the
parent process with one `PolicyCache` and spawns no child, so callers do not
branch on worker count. If a child exits mid-batch, its unfinished matches are
emitted as errors naming the exit code while the other workers finish, and dead
children are respawned before the next `play(...)` call. The pool starts all
needed workers before sending any shard. Exiting the `with` block closes
their connections and gives them time to exit before forcing shutdown.
`reports` contains one `BatchReport` per worker that reports completion, with
`matches`, `seconds`, `play_seconds` (excluding `load_seconds`),
`load_seconds` (cold host reads and weight loads), `forward_seconds`,
`forward_rows` for successful calls, and `process_peak_rss_bytes`.

For direct single-process use (without spawning children), call `play_batch`
with a `PolicyCache`:

```python
from pathlib import Path

from manabot.eval.agent_loader import load_with_precision
from manabot.eval.batch_play import PolicyCache, play_batch

policies = PolicyCache(
    lambda ref, precision: load_with_precision(ref, precision, device="cpu"),
    capacity=4,
)
report = play_batch(
    [(match, spec_for(match)) for match in matches],
    emit,
    policies=policies,
    slots=64,
    replay_workers=2,
    output_dir=Path(".runs/eval-batch"),
)
```

`manabot.eval.batch_play` is framework-free: callers supply the
`load(ref, precision) -> ModelForward` function and an optional `on_evict`
callback to release backend allocator caches (such as `mx.clear_cache()` or
`torch.cuda.empty_cache()`, which `eval_workers` wires up for its workers).
`PolicyCache` verifies checkpoint bytes (`artifact.sha256` and `size_bytes`)
before any weights load. It caches up to `max(capacity, 2 * slots)` verified
host inputs so warm batches skip disk hashing. It retains at most `capacity`
forwards keyed by `(sha256, precision)`. When the cache is full, it evicts the
least recently used policy with no unsettled deals.
`play_batch` admits deals whose policies fit alongside those already active
and prefers policies already resident. It binds each seat's forward once
after the host checks pass. A deal with an unverifiable checkpoint or more
distinct policies than the cache can hold emits a match-local error. Duplicate
match keys raise `ValueError` before play. Small shards open only as many
slots as their legs need. Both checkpoint-versus-heuristic and
checkpoint-versus-checkpoint matches share one vector, and rounds group active
rows by `(checkpoint_key, precision)` so mixed-precision batches route each
seat to its own forward.

Etude 0.5.0 managed evaluation (`play_many`, `agents_for`, `--runner managed`)
continues unchanged. When a future Etude worker contract calls a synchronous
`play_batch(matches, emit)` directly, wrap `play_batch` in a worker-scoped
factory called once at worker startup—never a module-level `functools.partial`
that would hold mutable device state or probe hardware at import time:

```python
from manabot.eval.agent_loader import clear_backend_cache

# Intended adapter shape for a future Etude worker contract (not yet wired).
def batch_player(spec_for, *, device=None, cache=4):
    target = select_device(device)
    policies = PolicyCache(
        lambda ref, precision: load_with_precision(ref, precision, device=target),
        capacity=cache,
        on_evict=lambda: clear_backend_cache(target),
    )

    def play(matches, emit):
        batch = []
        for match in matches:
            try:
                batch.append((match, spec_for(match)))
            except Exception as exc:
                emit(match, exc)
        if batch:
            play_batch(batch, emit, policies=policies)

    return play
```

Vector games record compact decision annotations carrying only runner-owned
facts: actor, revision, `player_id`, `player_seed`, `player_decision_ordinal`,
`policy_rng_seed`, and `latency_seconds`. They omit per-decision
`frame_sha256`, `chosen_offer`, and `action_space_kind` (the recorded state
digest binds the action space and the recorded action index binds the choice;
scalar records retain live viewer frames and their hash). For a native-heuristic
leg, the game record holds only surfaced checkpoint actions, digests, and
annotations: replay recomputes heuristic turns between surfaced checkpoint
decisions and binds them with the next surfaced digest and final digest.
`decisions`, per-player latency, and `max_commands` count surfaced checkpoint
decisions. Readers check `frame_sha256`, `chosen_offer`, and
`action_space_kind` when present and accept compact records without them.
Academy Replay shows the checkpoint's recorded decisions and the heuristic's
reconstructed choices, each from the seat that made it.

`manabot.eval.agent_loader.load(checkpoint)` reads `checkpoint.path` in float32
(`load_bf16` and `load_tf32` select bfloat16 and CUDA TF32). All three prefer
CUDA, followed by MLX, MPS, and CPU (`select_device()`; set
`MANABOT_EVAL_DEVICE` to require a specific runtime target). MLX uses Metal on
Apple Silicon and requires `uv sync --extra evaluation --extra mlx`. Calling
`prepare_inference()` on the MLX policy casts fixed weights once to the declared
dtype and caches the encoded catalog. Attention runs eagerly in both precisions.
Declare `AGENTS_BF16` for bfloat16 on CUDA, MLX, or MPS with hardware support, or
`AGENTS_TF32` for TF32 on CUDA, or call `agents_for(precision)`.
The shared defaults (`AGENTS`, `AGENTS_TF32`, `AGENTS_BF16`) keep
`play_scalar` thread concurrency bounded at 32 matches. For vector
`play_many`, Etude merges workers' requests up to 32 rows per forward by
default. Use the optional `max_batch=` override to sweep the vector merge
limit. Each loader returns a deterministic forward
`list[Prepared] -> list[masked logits]` on the host, preserving length and
order. Host preparation and admission happen once in the game process. The loader
merges admitted rows, rebasing their object, frame, fact and effect routes;
it never selects an action. `build(player, leaves)` creates the heuristic or
checkpoint sampler without importing Torch. Each decision's recorded seed
controls NumPy PCG64 sampling in the game process.

Use `manabot.eval.agent_loader.recommended_eval_precision(device, model)` when
authoring an experiment off-GPU. It chooses from the device family and model shape.

| Device | Recommended precision |
| --- | --- |
| CUDA | bf16 with attention enabled, hidden width ≥160 and head width divisible by 8. Otherwise float32. |
| MLX | bf16 at hidden width ≥160. Otherwise float32. |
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
observation. The loader joins these memory rows and rebuilds their packed
sequence schedule when Etude sends multiple inputs. A seat whose
player config holds `blank_decision_memory: True` plays the same bytes with
the log zeroed at every decision, registered as a distinct player
([reliance comparison](observation-and-model.md#whole-game-decision-memory));
`manabot.eval.pairing.play_pairing` plays a paired deal with either and
returns an Etude `Result` carrying outcome rows, heuristic behaviour counts
and [card data](#card-data).

Managed checkpoint registrations carry the declared precision's compute class
and `numpy-pcg64-v1`. Float32 keeps `etude-policy-f32-auto-v1` as the
trace-parity reference. Bfloat16 uses `etude-policy-bf16-auto-v1`. Compare
bfloat16 across devices by score and count matching traces separately. The
paired arena uses the same player seeds across precision settings.
Historical trophy declarations use
`tla-trophies-held-out-32` and their original heuristic. Resume those
tournaments from the revision that wrote their games. For a fresh tournament,
choose a precision and heuristic version while authoring the experiment.
Write both as literals and pass them to `held_out_jobs` and `report` so the
tournament keeps its name when the recommendation or current heuristic changes.

```python
from experiments.tla_trophies import held_out_jobs, report as trophy_report

PRECISION = "bf16"
HEURISTIC_VERSION = "native-v3"


def eval_jobs(state):
    return held_out_jobs(
        state.runs, precision=PRECISION, heuristic_version=HEURISTIC_VERSION
    )


def report():
    return trophy_report(precision=PRECISION, heuristic_version=HEURISTIC_VERSION)
```

The example suits CUDA models with 48-wide attention heads. It selects
`AGENTS_BF16`, tournament name `tla-trophies-held-out-32-native-v3-bf16`, and
per-deal `etude-policy-bf16-auto-v1` registrations. The environment and
heuristic seat both record `native-v3`. On CUDA, the recommendation for
`w160l8` (20-wide heads) and `w64` is `"float32"`, which would give this
declaration the name `tla-trophies-held-out-32-native-v3`. Any other precision
requires a heuristic version.
`manabot.sim.execution` reads the retained `shared-eval-v1` and
`shared-eval-v2` records. Standalone local
evaluation and training monitoring retain scalar checkpoint play through bounded
local children.

**Failure.** The game loop checks `game_seconds` between decisions and enforces
`max_commands`. Scalar play fsyncs the pending Command before native execution.
The vector runner holds live records in memory and retains settled diagnostics
when a deal completes. Native `AgentError` and PyO3 `PanicException` during
construction, opening settlement or stepping isolate to the failing leg and
poison only that slot. The invalid score-null row names the acting seat when
the native receipt supplies one (`game_error_seat`). If a registered code
player hits a native error while choosing an action, the runner records a crash
for that player and ends the game at the last committed action. The failure
details live in evaluation metadata. In both cases, other games continue.
Replay checks the recorded Commands against the reconstructed game. Invalid rows never become forfeits.
Other Python exceptions fail the match. Elemental also fails a match with no
valid replayed games, preserving its evidence, so an all-invalid smoke cannot
report success.

Cooperative clock checks cannot interrupt a stuck native call. At the pinned
Etude revision, a true hang or process exit retries the grouped evaluation job;
Etude Task 2d1933 owns per-match hard deadlines and isolated dead-process
failure. The callback does not create nested game processes to replace that
upstream behavior.

## Continuing an evaluation

```sh
uv run python -m manabot.eval.local --status .runs/local-check/panel
uv run python -m manabot.eval.local --continue .runs/local-check/panel --seconds 300
```

Continuation plays missing deals, rerunning any partial deal whole. Each
local attempt selects its deadline and execution backend. Pass `--backend mlx`
on the continuation command to run its games on MLX. Typed callers use
`evaluation_status(directory)` and `continue_evaluation(directory,
deadline=..., backend_name="mlx")`. A changed request needs a fresh evaluation.
Retained served attempts name the original revision to run them from. Relocated
checkpoints may be passed explicitly and are rechecked by digest and size.

The first `evaluation.json` freezes identity and request; later attempts write
under `attempts/<sequence>/` without replacing earlier traces, and completed
blocks are immutable. Filesystem claims admit one writer (not distributed
leases), so move an evaluation with its whole directory. Re-entering an Etude
benchmark or Duel continues a failed match; a cached success adds no sample.

## Performance evidence

Cells write `performance.json`, `rows.json`, journals and traces. Etude records
managed execution performance. Old allocation and serving receipts remain
readable by the report viewer; they are historical evidence, not live settings.
Elapsed intervals are kept separate and carry no bill; Etude cache reuse adds
no measurement.

Elemental keeps each match invocation in its own `arena/<match-key>/attempt-*`
directory under `ETUDE_OUTPUT_DIR`, or `.runs/elemental` for local evaluation
and smoke runs. Retrying a match preserves earlier failure journals and traces.

```sh
uv run python -m experiments.report_prototype.build \
  --eval-receipt .runs/eval/panel --out .runs/eval/report
```

The report viewer never sums overlapping clocks.
`./scripts/verify-eval-performance-report` is its headless proof (needs locked
`academy/ui` dependencies and Playwright Chromium).

## Card data

17Lands-style card statistics from evaluation games. All eval runs of an
**experiment** pool in one kept Etude database (`ETUDE_HOME/statsdb`). The
native recorder runs during Command replay, outside observations, rule hashes,
RNG and search clones.

A benchmark that returns `play_pairing(...)` keeps card data automatically.
Each declared leg must have an outcome and an evidence blob before Etude can
store the match. An invalid leg keeps its null score, and a failed match keeps
its arena diagnostics. For a working benchmark callback, see
[the opponent-memory pilot](../experiments/opponent_memory.py).

Read the card table, render a self-contained HTML page, or audit the blobs by
replaying the games.

```sh
uv run --extra evaluation python -m manabot.eval.cards data --experiment EXP --source .runs/eval
uv run --extra evaluation python -m manabot.eval.cards data --experiment EXP --source .runs/eval --html page.html
uv run --extra evaluation python -m manabot.eval.cards audit --experiment EXP --source .runs/eval --replay
```

`data` prints tab-separated rows by default and writes JSON with `--json`.
Filter with `--subject` or `--opponent` (name, Etude identity or 8+ characters
of checkpoint digest), `--position`, `--deck`, `--opponent-deck`, `--run` or
`--commit`. Use `--rebuild` to reread all blocks.

For a standalone eight-leg evaluation, supply a `CardEvaluationSpec` with the
experiment, run, registrations, checkpoint paths, unique deal seeds, limits
and optional authored matchup (default Lessons/Allies). Resuming requires the
same players and conditions.

```sh
uv run --extra evaluation python -m manabot.eval.cards evaluate --spec evaluation.json --out .runs/eval
```

Evaluations that call `play_cell` directly can pass `card_evidence_dir` and
merge the tables and blobs from `trace_card_tables` into their Etude `Result`.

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
`etude convert-eval` to read older per-file runs.

`card_db` computes `card_deals` and `game_deals` once in the local database
for blocks stored without those rollups. A new benchmark can precompute them
at store time with `rollups=CARD_ROLLUPS` from `manabot.eval.card_metrics`.
An existing run keeps its declared rollups, and a changed rollup needs a new
name. Only games stored with card tables appear on the page. An experiment
with no such games reports “this experiment has no card evaluations”.

**Arena logs.** `uv run --extra evaluation python -m manabot.eval.cards export-log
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

## Checkpoint scenarios

Score retained tactical positions S1–S5 with the ordinary checkpoint player,
without training:

```sh
uv run python -m manabot.verify.checkpoint_scenarios --checkpoints checkpoints.json --out .runs/tactics-001
uv run python -m manabot.verify.checkpoint_scenarios --out .runs/tactics-001 --report-only
```

`checkpoints.json` maps scenario names (`s1_counter_the_bomb`,
`s2_hold_the_wipe`, `s3_bolt_the_threat`, `s4_race_vs_block`,
`s5_hold_up_quench`) to checkpoint paths; omitted scenarios are unsupported.
Each checkpoint must bind that scenario's exact deck pair from
`manabot.verify.scenarios.SCENARIOS`, so an Allies/Lessons checkpoint cannot
score them; a mismatch is a failed admission, not a tactical loss. Belief
checkpoints are unsupported because injected roots lack prior history. The
runner uses CPU, one thread, deterministic actions, `--seed 2` and
`--max-steps 1000` by default, and updates no weights.

Each premise is revalidated first (failure: unsupported). A score requires the
reference behavior and its resolved effect; technical failures record no
score. These are local behaviors against a scripted continuation, not
strength, and must not be pooled. `results.json` and `traces.jsonl.gz` retain premises, attempts, digests
and Commands; `--report-only` regenerates the report by replay without
weights. Tests: `tests/verify/test_checkpoint_scenarios.py`.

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
(2026-10-25). `manabot/reports/inference.py` reads receipts offline without the
model runtime. Full operating detail, including vLLM serving and the campaign
drivers, is in [llm.md at 055dddab1](https://github.com/loopflowstudio/manabot/blob/055dddab1/docs/llm.md).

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

Simulation (`manabot.sim`) owns native games, Commands and bounded local replay.
Evaluation (`manabot.eval`) owns admission (`eval.admission`), requests and
results (`eval.evaluation`, `eval.results`), paired cells (`eval.match`),
ratings (`eval.rating`, seat-aware Bradley-Terry with paired-block bootstrap),
in-process batched evaluation (`eval.batch_play`, `eval.workers`),
and Etude player loading/building (`eval.agent_loader`, `eval.agents`). Training monitoring (`manabot.eval.monitor`) holds
the request and result of one measured checkpoint; local execution does not
import the managed player loader. `manabot.eval.models` holds only the identities
`EvaluationKey` (the arena a game was played in) and `MatchRow` (one played
leg); wire field names keep their recorded meanings because frozen evidence
carries them. Tests load the INT-6 fixture's key and anchors through
`tests/eval/arena_fixture.py`.

Ordinary evaluation games are retained as canonical managym records in
`games/<cell-id>.jsonl`, with finalized per-deal shards in `games/deals/`. Evaluation
setup, participant and runtime identities stay in private record context;
the worker fingerprints its engine and catalog once per process and binds
each game's matchup and observation ABI separately. Scalar journals freeze
that context at setup and refresh it when the game closes.

Player ordinals, policy seeds, latencies, inference ids and local-update
receipts stay in decision annotations (scalar records also retain viewer-frame
hashes, chosen offers and action-space kinds, while vector records write compact
annotations without per-decision viewer frames). Card eligibility and Etude
admission still require the separate successful replay audit. Its `trace_sha256`
identifies the canonical record, including that metadata. Existing rollup names
and `gih-copies-v1` counting rules are unchanged.

### Custom statistics for every evaluation game

Pass named managym reducers to `play_cell`:

```python
from managym.statistics import Behaviour, CardPerformance

rows, trace, replay = play_cell(
    # Supply the usual key, player_a, player_b, deal_seeds and out_dir.
    **cell_arguments,
    reducers={"cards": CardPerformance(), "behaviour": Behaviour()},
)
print(trace["statistics_path"])
```

The private `statistics.json` contains `tables` under those names, the number
of games, `complete_verified_games`, and replay status/errors. Custom reducers
use the same interface as [record analysis](engine-python.md#ask-questions-of-recorded-games).
They receive decisions and card facts from the existing verification replay;
there is no additional replay or policy inference for statistics. When
`card_evidence_dir` is also set, its audited card evidence comes from that
same traversal. Each reducer's `finish` runs once across all deal blocks, not
once per worker. The card table uses native seats; participant mapping,
eligibility and bootstrap intervals remain evaluation responsibilities.

For per-game play counts, pass `reducers={"play": Play()}` with `Play`
from `manabot.eval.behaviour`. The `play` table in `statistics.json` has one
row per native seat per completed game. Pool each pair of columns by summing
both columns before dividing. A zero denominator leaves the rate undefined.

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

Checkpoint evaluations against the heuristic publish a `behaviour` table in
Etude. Each row describes the checkpoint (`seat=0`) and records its native
`game_seat`, deck and opposing deck (plus `matchup` and `on_play` in benchmark
and paired deals). Benchmark and paired matches use the
accepted whole deal from its original or continued attempt. Elemental full and
subset grids label rows with `unit` and `deal` and include each valid game.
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

Only complete, successfully audited games contribute reducer rows. Rejected
games remain in the evaluation's original records and outcome diagnostics.
A catchable reducer exception stops custom analysis and publishes no custom
tables. Its separate `analysis_error` does not invalidate successfully completed
verification, audited card evidence or game scores. Callback, aggregation and
question/result transport failures are analysis failures. An experiment that
requires the table must check this status and can reject the evaluation without
relabeling verified games. It never retries or rewrites the played game.
A worker death or deadline still leaves unfinished verification unavailable;
a hung callback shares that supervised deadline. Tables are mode 0600 and are not attached to Academy viewer records.
Ordinary canonical game records support these hooks; legacy traces and
constructed scenario roots retain their existing verification reader.

Per-game callbacks run in the bounded replay child, so expensive Python analysis
counts toward its replay deadline. Final `finish` aggregation runs once in the
coordinator. Script-local reducer classes and dataclass rows
are supported. Imported reducer modules must be available to that child, just
as they are to the evaluation runner. Keeping all questions in this one call
shares the replay; calling `reduce()` later is a deliberate new analysis.

A failed game's `failures/*.jsonl` file is a settled capture snapshot. A pending
call is retained as unknown and is never attempted while viewing it. Diagnose
it with `uv run --no-project python -m managym.replay <file>` on the recorded
runtime (or explicitly allow a changed runtime for diagnostic replay). Old
Command traces and event journals remain readable; constructed scenario roots
continue to use Command traces.

An audit-view dictionary has the retained Command-trace shape and carries its
canonical `record`; it is a derived view for reports, not another stored
trajectory. Completion and winner come from the record ending. Runner failures
stay in private evaluation context; only a captured native exception marks the
record as failed. Interrupted endings carry a reason token such as `command_cap`,
`truncated` or `crash`, without exposing exception text in Academy.
