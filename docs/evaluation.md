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
- [Etude evaluation](#etude-evaluation)
- [Search evaluation](#search-evaluation)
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
New arena registrations use `version="native-v4"` (compute class
`heuristic-cpu-v4`) and bind the native rule sources under
`managym/src/agent/heuristic/`, native policy driver (`player_policy.rs`),
Python bindings (`heuristic_bindings.rs`), and adapter as their source
identity. Both scalar and vector evaluation runners keep one heuristic instance
per game so step-local declaration plans match training's native opponent. The
`managym` wheel includes engine sources at their original package paths, so
installed registration and validation hash the same paths and bytes as a
checkout.
Results recorded against earlier heuristic versions (`native-v3`, `native-v2`
and the Python heuristic) retain their original identity.
A changed anchor identity needs a new version, never a relabeling of old games.
Etude keys a `Code` player by name and config. Set `config={"version":
"native-v4", "max_actions": 64}` for a new built-in heuristic tournament with
a 64-action cap. The builder and paired-deal admission reject a missing or
different version (including `native-v3`) with an error directing you to use a
new tournament. The throughput probe declares this version and size. Run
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
- `--request request.json --out NEW` repeats a saved request in full. Repeated
  seeds are not new samples.

It needs no training records, credentials or the `evaluation` extra, runs on
Torch CPU (with one Torch thread per process), and never rents hardware, enters an Etude
queue or starts a callback endpoint. Exit 0 means a complete replayed cohort;
1 means an incomplete attempt. An admission timeout retains
`admission-failure.json`. Results are labelled `local-check-not-admission`:
a quick check, not promotion or held-out evidence.

Typed callers pass a `Backend` to
`manabot.eval.local.checkpoint_request(..., backend=backend)` and use
`manabot.eval.evaluation.evaluate_local(request, deadline=..., out_dir=...)`.
An unknown training seed stays `None`, never inferred from deals.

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
`policy_input` holds the name for Scene runs. Versioned inputs record
`policy_input_version`.

```python
print(corpus.sql("""
    select experiment, run, max_actions, action_overflow, policy_input,
           policy_input_version,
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

## Etude evaluation

Install the evaluation extra with `uv sync --locked --extra evaluation`.
Etude runs every evaluation as a plain, importable top-level synchronous
function inside its persistent worker pool: `play(match)` for one match at a
time (`EvalJob(play=...)`) or `play_batch(matches, emit)` for vectorized waves
(`EvalJob(play_batch=...)`). Etude owns the worker processes,
checkpoint-locality bucketing, retries and performance records; each worker
loads and caches its own checkpoints through `manabot.eval.agents`.

Torch workers can seat a private Scene checkpoint and a v11 checkpoint in the
same paired deal. Each checkpoint reads the native decision of its own seat.
The two policies must agree on action capacity, overflow and own-decision
capture. Automatic selection checks whether MLX can score every seated
checkpoint: Scene checkpoints and v11 checkpoints with a `ModelConfig` field
outside the MLX forward's supported set off its default use CUDA where
available, then MPS or CPU (Etude's Metal lane uses MPS or CPU for these
deals). Supported v11 deals prefer MLX on Apple Silicon. An explicit
`--device mlx` request on an unsupported checkpoint fails at admission naming
Scene or the unsupported field. Automatic batch results record the backend and
device used for each deal.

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
A scalar callback can use the same pairing spec as a vector callback.
`play_pairing` admits both seats and loads their policies at the precision
declared by the spec. Both seats share the worker's cache.

```python
from etude.eval.records import Match
from etude.eval.result import Result

from experiments.tla_trophies import Deal, pairing_spec
from manabot.eval.pairing import play_pairing


def play(match: Match[Deal]) -> Result:
    return play_pairing(match, pairing_spec(match))
```

Custom scalar arenas can seat their own players with `scalar_players(match)`.
Code-only matches build their players without initializing a device.

Each worker runs one vector at a time with a configurable slot ceiling
(default 64). It sizes each vector from the remaining legs and backfills
finished slots as deals complete. When a seat is the built-in
`heuristic` (an Etude `Code` player with no custom `registration`), the vector
runner seats it natively with its declared `max_actions` cap (for example
`("agent", "heuristic:64")` or `("heuristic:64", "agent")`). Every active slot
against the heuristic therefore surfaces only checkpoint decisions and
contributes a row to each round's forward batch. Custom or registered `Code`
players remain Python seats (`("agent", "agent")`), and both runners keep one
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
keeps its own mana settings. [Checkpoint compatibility](observation-and-model.md#observation-limits-and-compatibility)

Finished deals verify on background replay threads
(`concurrent.futures`, waited with `FIRST_COMPLETED`, while `managym.Env`
releases the GIL during `reset`, `step`, and `state_digest`) while the main
loop continues stepping active slots. The runner yields each `(match, Result)`
as its replay completes and pauses new leg seating while settled games waiting
in replay reach the vector's slot count. If all live legs finish at that limit,
the runner keeps the idle vector open until a replay completes. A checkpoint
forward failure drops only the matches using that `(checkpoint, precision)`
and backfills. The runner emits a `ForwardError` for ordinary failures and
preserves `RetryRequested` for Etude to reschedule those matches.

For a local Etude run, pass the callback to `active.play(play)` or
`active.play_batch(play_batch)`. To evaluate throughput on the held-out trophy
deals through Etude's worker pool, fetch the corpus and a trained checkpoint,
then run the probe with a fresh output directory. See the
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

All three runners use the `eval-throughput` arena and derive the same game
seeds for each deal. For a scalar reference, use `--device cpu --runner scalar`.
For trace comparisons, use `--precision float32` and keep the runner and worker
count fixed.

| Option | Default and meaning |
| --- | --- |
| `--runner` | `vector` (default, standalone Manabot workers), `managed` (Etude persistent worker pool via `active.play_batch`), or `scalar` (single-process scalar reference). |
| `--device` | With `--runner managed`, Etude picks the lane. The worker default ignores ambient `MANABOT_EVAL_DEVICE` and selects MLX on Metal when it can score the checkpoint, then MPS or CPU. Explicit choices must belong to Etude's lane (`mlx` or `mps` on Metal, `cuda` on CUDA, `cpu` on CPU). With the scalar or vector throughput runner, device selection reads `MANABOT_EVAL_DEVICE`, then `ETUDE_EVAL_DEVICE`, then picks the first available compatible device in the order CUDA, MLX, MPS, CPU. |
| `--workers` | Vector only. Maximum standalone Manabot workers. Defaults by device are below. On `--runner managed`, Etude sizes its pool from the host's hardware (overridable with `ETUDE_EVAL_WORKERS`). |
| `--deals` | 128 for `vector` and `managed`, 32 for `scalar`. Each deal uses two distinct held-out pools. The corpus supports 436 deals from 873 playable pools. |
| `--checkpoint` | Use a local v11 policy. Omitting it generates the seeded `w384l8` checkpoint. `--random-width 160` selects `w160l8`. |
| `--precision` | `auto` uses the checkpoint shape and available hardware. Pass `float32` or `bf16` to select either explicitly. |
| `--layout padded` | Vector only. Use full observation capacities for a reference comparison. Omit it to select the device layout automatically. |
| `--profile-inference` | Vector only. Write per-worker forward phases and counters to `performance.json`. CUDA diagnostics synchronize each forward. |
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
Single-worker runs and scalar runs report `stage_seconds` and `largest_stage`
(for one vector worker, `other_arena` includes any wait for replay).
Multi-worker runs report `worker_forward_seconds` (the sum of overlapping
worker forward durations) and omit `stage_seconds` and `other_arena`. In vector
and managed runs, `background_replay_seconds` sums replay durations across
workers, which can overlap each other and gameplay. Each live decision round
divides its elapsed time among the active slots. A game's budget and recorded
execution time use its share. The Etude run deadline covers admission, replay
and result delivery too.

Scalar and vector evaluation, pooled search, and Academy open fixed weights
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
layout, precision, device and backend for each checkpoint seat in
`Result.execution`. Scene uses its native graph rows through the Torch
evaluator.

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
spec goes directly to `emit`. Workers write their deals under
`<output_dir>/arena/<match.key>/`. If a worker exits, its unfinished deals
emit errors with the exit code, the other workers finish, and the next batch
can start a replacement. One worker runs directly in the caller's process.

Each completed shard or wave returns a `BatchReport` with its match count,
elapsed seconds, load and play durations, forward seconds and row counts for
successful calls, and process-lifetime peak RSS in bytes.

For direct single-process use, pass the resolved deals and a process-local
policy cache from `manabot.eval.agents`:

```python
from pathlib import Path

from manabot.eval.agents import policy_cache
from manabot.eval.batch_play import play_batch

policies = policy_cache("cpu", capacity=4)
report = play_batch(
    [(match, spec_for(match)) for match in matches],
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
world count up. The arena records the search
settings in the player registration and keeps the committed action and its
state digest in the game record.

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
order CUDA, MLX, MPS, CPU (skipping MLX when a checkpoint is Scene or sets an
unsupported `ModelConfig` field off its default). MLX uses Metal on Apple Silicon and requires
`uv sync --extra evaluation --extra mlx` ([MLX Metal evaluation](../manabot/backends/mlx.md)). Loading an
MLX policy casts fixed weights once to the declared dtype and caches the
encoded catalog. Attention runs eagerly in both precisions. The worker prepares
the inputs and calls the forward. The checkpoint sampler uses each decision's
recorded seed for NumPy PCG64 sampling.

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
observation. A seat whose player config holds `blank_decision_memory: True`
plays the same bytes with the log zeroed at every decision, registered as a
distinct player. [Reliance comparison](observation-and-model.md#whole-game-decision-memory).

`play_pairing(match, spec)` returns an Etude `Result` carrying outcome rows,
heuristic behaviour counts and [card data](#card-data).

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
`etude-policy-bf16-auto-v1` registrations. The environment and heuristic seat
both record `native-v4`. On CUDA, the recommendation for `w160l8` (20-wide
heads) and `w64` is `"float32"`, which would give this declaration the name
`tla-trophies-held-out-32-native-v4`. Any other precision requires a heuristic
version. `manabot.sim.execution` reads the retained `shared-eval-v1` and
`shared-eval-v2` records. Standalone local evaluation and training monitoring
retain scalar checkpoint play through bounded local children.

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
A match whose spec, admission, load, forward or finalization fails is emitted
as its exception once while other deals continue. Elemental also fails a match
with no valid replayed games, preserving its evidence, so an all-invalid smoke
cannot report success.

Cooperative clock checks cannot interrupt a stuck native call. Worker crashes
and retries belong to Etude's evaluation pool; callbacks do not create nested
game processes to replace that upstream behavior.

## Search evaluation

Matched-wall-time search evaluation compares search algorithms on the same
frozen checkpoint, hardware, and open-deck TLA trophy deals without writing a
custom Etude runner. The shared internal harness lives in
[`manabot/eval/search_benchmark.py`](../manabot/eval/search_benchmark.py) (off
the published API, no `__all__`, and no backend/Torch/MLX imports);
[`experiments/search_ladder.py`](../experiments/search_ladder.py) holds the
pinned checkpoints, deal panels, CLI, and standing leaderboard schedule.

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

from experiments.search_ladder import W64_DEPLOYMENT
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
    rollout_values,
    sample_search_target,
    worlds_for_rollouts,
)


def choose_top2_flat(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    if float(ctx.prior.max()) >= 0.98:
        return SearchChoice(int(ctx.prior.argmax()), reason="confidence-skip")

    order = np.argsort(-ctx.prior, kind="stable")[:2]
    restricted = np.zeros_like(ctx.prior)
    restricted[order] = ctx.prior[order]
    restricted /= restricted.sum()

    worlds = ctx.draw_worlds(worlds_for_rollouts(arm.budget or 16, len(order)))
    root = Root.from_physical_worlds(ctx.actor, worlds, order.tolist())
    (result,) = rollout_values(
        [root],
        lambda batch: ctx.evaluator.forward(ctx.evaluator.prepare(batch)),
        ctx.layout,
        depth=int(arm.params.get("depth", 12)),
        check=ctx.check_deadline,
    )
    q = np.full_like(ctx.prior, np.nan)
    q[order] = result.pooled
    target = regularized_update(
        restricted, q, np.full_like(ctx.prior, 1.0 / len(ctx.prior)), alpha=0.02, beta=1.0
    )
    return SearchChoice(
        action=sample_search_target(target, seed=ctx.seed),
        reason="search",
        depth=int(result.commands.max()),
        root_branches=int(result.commands.size),
        commands=int(result.commands.sum()),
        mean_leaf_ply=float(result.commands.mean()),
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
        deployment=W64_DEPLOYMENT,
        environment=ENVIRONMENT,
        play=canonical_play,
        arms=(CANDIDATE,),
        panel="screen",
    )
```

Seat the algorithm using serializable `SearchArm` values (only the algorithm
name, optional integer `budget`, and JSON-safe `params` travel in Etude seat
configs—no live objects or dynamic plugin installation). A skipped root (such
as `confidence-skip` above) returns without calling `ctx.draw_worlds`, drawing
zero worlds.

### Running the ladder CLI

Run a local one-deal smoke check across `raw`, `flat_mirror`, `mirror_tree`,
and a registered chooser, or summarize recorded Etude runs into leaderboard
tables:

```bash
uv run --extra artifacts python -m experiments.search_ladder smoke --deals 1
uv run --extra evaluation python -m experiments.search_ladder summarize --input .runs/search-ladder
```

`smoke` writes a small CPU checkpoint locally and plays all four replay-verified
open-deck legs per arm on a bounded native fixture. It prints latency, skip,
depth, and calibration diagnostics:

```text
arm          legs  verified  mean_s  p95_s  skip%  mean_depth  mean_cmds  next_budget(0.5s)
raw          4/4   4/4       0.004   0.007  0.0%   0.0         0.0        -
flat_mirror  4/4   4/4       0.142   0.310  31.2%  8.4         198.5      112
mirror_tree  4/4   4/4       0.488   0.574  0.0%   2.6         164.0      128 (in-band)
```

Etude reads the initial w64 screen by default. For a new measurement, set
`MANABOT_SEARCH_STAGE` to a JSON file selecting `deployment`, `panel`,
`pass_id`, `workers`, and `comparisons`. Each comparison has a `name`, a
`candidate` search arm, an `opponent` search arm (default raw, `null` for the
trophy heuristic), and optional `target_seconds`. Keep the stage file for
retries and pass it to `summarize --stage` to read the same schedule.

After a full screen has arrived, `calibrate` reads the same Etude store and
prints the closest measured integer and the next proposal for one comparison.
Omit `--stage` to read the built-in initial screen. For several passes,
repeat `--stage` in measurement order and use `--stage initial` for the
built-in screen. A null
`next_budget` freezes the closest measured budget for a confirmation stage.
Both `calibrate` and `summarize` accept a local Etude runs directory or a
bucket URI such as `r2://manabot/jobs/search_ladder` for delivered runs.

```bash
uv run --extra evaluation python -m experiments.search_ladder calibrate \
  --input .runs/search-ladder --comparison flat --target 0.5
```

`summarize` starts from the declared schedule, attaches the latest delivery per
environment and match, flags missing or incomplete deals with their reason, and
prints paired whole-deal bootstrap 95% confidence intervals, target-latency
compliance, and the in-duel candidate/incumbent latency ratio:

```text
Deployment: w64 (fp32, mini-r2) — confirm panel 208..271 (64 deals, 256 legs)
arm          target_s  budget  mean_s  p95_s  compliance  deals  vs_raw (95% CI)
raw          -         -       0.004   0.007  -           64/64  50.0%  -
flat_mirror  0.10      24      0.098   0.119  ok          64/64  58.2% [52.4%, 64.0%]
flat_mirror  0.50      128     0.491   0.588  ok          64/64  63.7% [58.1%, 69.2%]
flat_mirror  2.00      512     1.940   2.310  ok          64/64  66.4% [60.8%, 71.9%]
mirror_tree  0.50      128     0.562   0.690  missed      64/64  61.3% [55.6%, 67.0%]

Matched-time duel (0.50 s): mirror_tree vs flat_mirror
deals: 64/64 complete  score: 47.7% [42.0%, 53.4%]  latency_ratio: 1.14x (cand/inc)
```

### Contract, calibration, and deal panels

- **Chooser boundary and determinism.** `DecisionContext` exposes the resident
  `Evaluator` (`prepare`, `forward`), `layout`, acting seat `actor`, root
  viewer `prior`, legal `offers` in order, decision `seed`, `deadline`,
  `check_deadline()`, and lazy `draw_worlds(n)` backed by seeded
  clone-and-determinize (`physical_search_worlds`). The harness owns the
  per-decision clock, the seeded action convention, the live `Env` step, and
  Command replay. Two live games that differ only in hidden information present
  equivalent `DecisionContext` inputs and produce the same choice for a fixed
  seed and world draw.
- **Built-in choosers and strength anchor.** `BUILT_IN_CHOOSERS` provides
  `raw` (samples the base policy prior), `flat_mirror` (extracted incumbent
  from `flat_choice`: 1% root probability gate, skip choice, shared world
  prefix, signed outcomes, and mirror update), and `mirror_tree`
  ([`manabot/sim/search/mirror_tree.py`](../manabot/sim/search/mirror_tree.py),
  which expands every root sibling per world even past its nominal Command
  budget). Every deployment also scores `raw` against the versioned native
  `trophy_heuristic` on the same confirmation deals so search gains sit beside
  an external strength anchor.
- **Clock and execution parity.** Per-decision latency starts before root
  preparation and ends when the chooser returns a legal action index; it
  includes skips, world generation, and synchronous leaf inference, while
  Command replay runs outside the clock. Calibration and confirmation use the
  **same execution configuration** (worker count, host placement, device,
  precision, and backend) for a given checkpoint, with one resident evaluator
  per worker shared across both seats. Within one checkpoint, inputs,
  preparation, value semantics, sampling, precision, and backend are identical
  across arms.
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
  p95) alongside the in-duel candidate/incumbent latency ratio.
- **Deal panels and reuse.** All deals use `decklists="open"` explicitly with
  all four crossed legs, disjoint from the standing TLA control's scheduled
  indices `0..191`:
  - **Screen:** `192..207` (16 deals, budget calibration).
  - **Confirm:** `208..271` (64 deals, frozen scoring panel; a 48-deal subset
    is labeled preliminary).
  - **Reserve:** `272..435` (fresh deals for later promotion panels).
  A later challenger designed after reading leaderboard outcomes may reuse
  `208..271` for comparison with published arms, and uses a fresh panel from
  `272..435` for promotion.
- **Records, pairing, and uncertainty.** Decision latency rows, four terminal
  play receipts, and Command records live under one Etude match. `summarize`
  reads the declared schedule, attaches the latest delivery per environment and
  match, lists every missing or partial deal with its reason, and excludes any
  incomplete four-leg block from estimates. Arms pair by common deal key, and
  95% confidence intervals use a paired whole-deal bootstrap (2,000 resamples,
  seed `738`, shared resample indices across arms) over per-deal duel scores or
  per-deal differences against a common opponent. Failed deals retry under the
  same keys; deliberate remeasurements distinguish themselves with `pass_id` in
  the tournament/seating key (never in deal seeds).
- **Deployment curves.** The standing ladder in
  [`experiments/search_ladder.py`](../experiments/search_ladder.py) tracks two
  separate deployment curves (`raw → ~0.1 s → ~0.5 s → ~2.0 s/decision`):
  `w64` (`tla_trophies_floor/tau-x2@40902` u1000, fp32 on owned `mini-r2`) and
  `w384l8` (`tla_fdn_champion/w384l8@65501` u800, bf16 on a shared RunPod CUDA
  template). Because checkpoint, seed, update, precision, hardware, and backend
  all differ, read them as deployment curves rather than a width ablation. The
  living leaderboard and roadmap live in
  [`experiments/reports/search_program.md`](../experiments/reports/search_program.md).

## Continuing an evaluation

```sh
uv run python -m manabot.eval.local --status .runs/local-check/panel
uv run python -m manabot.eval.local --continue .runs/local-check/panel --seconds 300
```

Continuation plays missing deals, rerunning any partial deal whole. Each
local attempt selects its deadline on Torch CPU. Typed callers use
`evaluation_status(directory)` and `continue_evaluation(directory,
deadline=...)`. A changed request needs a fresh evaluation.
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
in-process batched evaluation (`eval.batch_play` for vector waves and
`play_deals`, `eval.workers` for the standalone pool), matched-wall-time search
benchmarking (`eval.search_benchmark`), and Etude worker
loading/caching (`eval.agent_loader`, `eval.agents`). Training monitoring (`manabot.eval.monitor`) holds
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
annotations without per-decision viewer frames). Scalar records with
`viewer_frame_version: native-decision-context-v2` bind the acting viewer's
native decision context, including the exact references of ordered copy
recipients, the spell, ability, or pending copy whose targets are changing,
the targets already selected, and the current slot's inherited target when
Keep is offered. Choosing a stack target binds the offer to that stack entry.
Keep binds to the inherited target and identifies it as unavailable if its
appearance has left. Stack references use the IDs in that frame's stack entries.
Replay uses the recorded projection.
Version `native-decision-context-v1` retains the earlier context, and an
omitted version selects the original projection. Card eligibility and Etude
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
