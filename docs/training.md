# Training manabot

[How a manabot learns](learning.md) explains the learning loop itself, and
[training loops](training-loop.md) lists the updates and pieces a loop is made
of. This guide is about running training: recipes, what a run leaves behind,
running on rented machines, monitoring, numerical health and what happens when
a run is interrupted. Comparisons are declared in
[experiments.md](experiments.md); metric definitions live in
[experiment-metrics.md](experiment-metrics.md); evaluation protocols live in
[evaluation.md](evaluation.md).

An update learns from one batch (`manabot/training/updates/`), a loop keeps
playing and updating until it is done (`manabot/training/loops/`), and a recipe
is our loops with our settings (`manabot/recipes/`). Write your own recipe or
use one of ours, and use [Etude](https://github.com/loopflowstudio/etude) to
launch, track and evaluate it, or bring your own.

- [Run training](#run-training)
- [Write a recipe](#write-a-recipe)
- [A recipe that starts from another run](#a-recipe-that-starts-from-another-run)
- [Self-play settings](#self-play-settings)
- [Experiments](#experiments)
- [Remote training](#remote-training)
- [Monitoring](#monitoring)
- [Numerical health](#numerical-health)
- [Recovery](#recovery)
- [Game failures](#game-failures)
- [Diagnosing stalled training](#diagnosing-stalled-training)
- [Ataraxos](#ataraxos)
- [Policy inputs](#policy-inputs)
- [Distributed training](#distributed-training)
- [History](#history)

## Run training

A recipe is a file with a `train(config)` function, and
[Etude](https://github.com/loopflowstudio/etude) runs it. Everything a run
records is ordinary files in a directory you own. Use the checkout environment
from [development](development.md#environment-and-commands).

```bash
uv run etude train manabot/recipes/local.py  # a two-update smoke on CPU
uv run etude train manabot/recipes/elemental.py
```

Each command starts a new run and prints its address (`local` or `elemental`).
A taken address is refused; use `--resume` to carry it on or
`--experiment NAME` for an independent run. The second trains the current
Elemental recipe (damped-policy self-play on the ten Elemental decks, both
seats learning) with seed 0 as the run `elemental`. For a file with only
`train(config)`, the experiment and run take the file's name. Local runs are
written under `~/.etude/track` (moved by `ETUDE_HOME`):

```text
~/.etude/track/elemental/
  run.json                the job, seed, config and clocks
  ...                     logged rows and tables
  out/
    runs/elemental/_training/   records for the elemental run
      config.json               settings and inputs from the first committed attempt
      attempts/                 settings, inputs, target and source revision per attempt
        0.json                  attempt starting at update 0
    inputs/               content-addressed companions for rosters, policies and inherited saves
    state/                what the next attempt loads
      current.json        names the save to load; written last
      save-00000012/      one save, complete in itself and never changed
        state.json        where each clock stood, the seed, the commit, cumulative counts and the file names
        continuation.json live game roots/prefixes, opponent RNG, minibatch and Python/NumPy RNGs
        learner.safetensors  canonical float32 raw and EMA weights, Adam state and per-parameter steps, and integrity manifest
        sampling.safetensors backend sampling RNG state, keyed by sampling domain
    policies/             raw policies, EMA policies when enabled, and learner milestones by default, named by update and never rewritten
    game-attempts/        append-only ledgers when game-error handling is configured
    failures/             private replay evidence, created when a game fails
```

The policy a run trained is its last checkpoint: `out/policies/00003200-ema.safetensors`
for a recipe that reached update 3200. The [run record](#run-record) holds the
full resolved settings and describes how to retrieve or supply each input.

Read `state/` with `json` and safetensors. `current.json` names the committed
save. Other save folders may be in progress or waiting to be removed.

| Option | Sets |
| --- | --- |
| `--config JSON` | Fields of the recipe's config; the rest keep their defaults. `--config '{"device": "cuda", "streams": 64}'` |
| `--experiment NAME` | The experiment label instead of the file stem. Use a new label for another configuration or independent run. |
| `--job NAME`, `--seed N` | Select declarations from a file with `training_jobs()`. A file with only `train(config)` has one job and seed 0; declare `training_jobs()` for other seeds. The seed is never a config field. |
| `--until updates=N` | Where this run stops, in place of the recipe's own update count. With `--resume`, a later target for that run. |
| `--seconds N` | A deadline. A run that reaches it saves its state and stops. |
| `--resume` | Another attempt of the same selection (`--experiment`, `--job`, `--seed`) instead of a new run ([recovery](#recovery)). Omitted config keeps the stored config. |

For repeated training seeds, save a declaration beside the recipe rather
than putting a seed in its config:

```python
# elemental_seeds.py
from etude.jobs import TrainingJob

from manabot.recipes.elemental import ElementalConfig, train


def training_jobs() -> list[TrainingJob]:
    return [
        TrainingJob(
            name="elemental", train=train, config=ElementalConfig(), seeds=(197, 198)
        )
    ]
```

```bash
uv run etude train elemental_seeds.py --seed 197
uv run etude train elemental_seeds.py --seed 197 --resume --until updates=6400
```

These select `elemental_seeds/elemental@197`, stored under
`~/.etude/track/elemental_seeds/elemental@197/`. Without `--seed`, local
training runs both declared seeds in order. A declared run's address is always
`EXPERIMENT/JOB@SEED`, and every job has a required `name`; selection does not
rename anything. Local training needs neither rental limits nor a Git revision;
launched jobs need both ([remote training](#remote-training)).

The command exits 0 when the run finished, 75 when it saved and stopped on
purpose (a deadline or a stop request), and with another status when it
failed. A run that ended without finishing, whether it stopped, failed or was
interrupted with Ctrl-C, is carried on with `--resume`:

```bash
uv run etude train manabot/recipes/elemental.py --resume
```

That is a new attempt of the same run on the current code, from its last saved
state, with the config, seed and target the run recorded. Keep the same
`--experiment`, `--job` and `--seed` selection as the first command. Work
since that save is repeated. `--resume` refuses a config or seed that differs from the run's,
naming the fields. A later target takes the same run further, whether or not
it had finished:

```bash
uv run etude train manabot/recipes/elemental.py --resume --until updates=6400
```

Its rows, checkpoints and id go on as one run. A finished run resumed with no
later target has nothing left to do and is refused. For a launched run,
`etude continue` creates a child from its saved state and leaves the parent
unchanged ([recovery](#recovery)).

`--until updates=N` sets only the stop target. It leaves the recipe's own
update count, which fixes the baseline rates and the checkpoint grid,
unchanged: `manabot/recipes/baseline.py --until updates=32` runs the first
quarter of its 128-update schedule
([schedules and clocks](#schedules-and-clocks)).

The recipes we maintain are the files in `manabot/recipes/` that define
`train`: `local.py` (a two-update smoke with no evaluation, for checking an
installation), `baseline.py`, `elemental.py`, `tla_trophy.py` (the standing TLA
trophy recipe with `small`/`medium`/`large` presets, frozen controls, and a
[promotion ledger](../manabot/recipes/tla_trophy.md); see
[The standing TLA recipe](experiments.md#the-standing-tla-recipe)), and
`belief_policy.py` with `belief_sampler.py`, which `experiments/belief.py`
declares as two jobs ([starting from another run](#a-recipe-that-starts-from-another-run)).
An experiment file that defines `train` runs the same way
(`uv run etude train experiments/batched_baseline.py`). A recipe's device is a
config field with the recipe's own default (`cpu` for local and Elemental,
`cuda` for baseline and `tla_trophy`); nothing selects a device automatically.

`manabot train` exits with migration guidance naming the `etude train` command above. Its
`--out` directories, which kept the learner in one `state.pt`, are not read
by this loop and there is no loading path for them; the last revision that
resumes one is `f577362135562e569033fe33e48c7ef0411a829d`. Their policy
checkpoints load as before.

CPU is the default and recommended device on Apple Silicon. On a quiet Apple
M2, MPS was slower than CPU for collection at every measured batch size, only
tied 8-thread CPU for learning, and its driver memory grew past 20 GB within a
few learner steps; `torch.compile` and fixed minibatch sizes did not change
that. MPS is admitted on explicit request (`--config '{"device": "mps"}'`) for
float32 self-play and requires Torch 2.15 or newer: on an Apple M2, Torch
2.10–2.13 compute wrong MPS linear-layer weight gradients, which gradient
clipping then applies (see `manabot/training/mps.py`). The repository lock
installs 2.15; with an older Torch, an MPS run stops before training with a
message naming both versions. An unavailable device fails explicitly. Float64
loss and diagnostic arithmetic runs on the host with gradients preserved; no
automatic operator fallback is enabled. Precision is declared per recipe
([reduced precision](#reduced-precision)); TF32 is CUDA-only. Belief inputs and frozen opponents are unsupported on MPS. Search uses Torch CPU. Local head-to-head and managed Etude evaluation select their [inference device](evaluation.md#etude-evaluation) (preferring
MLX on Apple Silicon Metal for supported v11 checkpoints; see
[MLX Metal evaluation](../manabot/backends/mlx.md)).

### Run record

After validating game roots and before its first checkpoint or update,
`self_play` writes records under `out/runs/<etude-address>/_training/`. Use the
stored Etude address verbatim. For example, `local` uses
`out/runs/local/_training/`. A continued run inherits the parent's
files under the parent's path and writes its own records under the child's
path. Standalone `fresh_iteration` writes its records directly under `out/`.

Every active field on `SelfPlay`, `ModelConfig`,
`ObservationConfig`, `DampedPolicyLearning`, `Learning`, and `Kickstart`
(including defaults such as `attention_qk_norm`, `logit_z_loss`, and
`max_stack_objects`) is serialized explicitly so a reader does not have to
reconstruct defaults from the source commit:

```bash
uv run etude train manabot/recipes/local.py
jq '{seed, backend, started_at_update,
     qk_norm: .settings.model.attention_qk_norm,
     z_loss: .settings.learning.logit_z_loss,
     stack: .settings.observation.max_stack_objects}' \
  ~/.etude/track/local/out/runs/local/_training/config.json
```

```json
{
  "seed": 0,
  "backend": "torch",
  "started_at_update": 0,
  "qk_norm": true,
  "z_loss": 0.0001,
  "stack": 32
}
```

After validating the game roots, the loop installs the input files and commits
the attempt with an atomic write. It then writes `config.json` from the first
committed attempt for this run address. A refused resume or root-replay failure
leaves previous records intact. A child whose first admission is refused has
no records under its address.
The first committed attempt fixes the model, observation settings, learning
objective, decks, warm-start and teacher policies, policy input contract, and
rollout behavior even before the first save. `inputs.collection` binds the
learning seats, batch closure, games per stream and matchup curriculum.
Live training weights use `CollectionScope` for collection. It shares the
backend's `forward_inference` and the `InferenceLayout.fastest` table with the
`PolicyEvaluator` that serves fixed weights. For v11, `collection_inference`
records the attempt's layout (the table's entry for the stream count and
device, which learners also prepare the rollout's rows under), precision,
backend and device alongside the recipe settings.
`inputs.decks` binds their deck source. The policy input contract records the
named readings and lookup-buffer digests. The attempt and portable save carry
the same setup. The transition quota, target and compatible execution settings
can change.

Remote fetch is eventually consistent. A fetched attempt's referenced inputs
may arrive in a later shipment. Verify each input against its recorded checksum
or digest before using it.

- **`config.json`** holds the initial admitted `settings` (`SelfPlay` with
  `run_settings` expanded), the collector's `reward` settings, `backend`,
  `seed`, `kind`, `recipe`, `etude_run`, `learner_digest`, the configured
  update `horizon`, and `inputs`. It also carries the initial attempt's
  target and source revision. `started_at_update` is `0` for a fresh run and
  the restored update for a run whose earliest attempt starts from a save.
  On retry, the loop can recover a missing config from the first committed
  attempt. `fresh_iteration` records `etude_run: null`, runs the configured
  belief trainers' update, and exports their checkpoints alongside the policy.
- **`attempts/<start_update>.json`** holds that attempt's full resolved
  settings and input references, its `target_updates` after applying `--until`,
  and the producing `source_commit` and `source_dirty` marker. An attempt
  that restores state records `restored_state_sha256`. A fresh run started from
  a learner file records the parent's learning settings in
  `learning_fork.parent_learning` and the sorted keys the arm changed in
  `learning_fork.changed`. The first attempt also supplies `config.json`. A retry at the same
  starting update keeps earlier attempts of that run in `prior_attempts`, oldest
  first. Same-run retries follow Etude's rolling save retention.
- **`out/inputs/`** holds content-addressed companions.
  - **Deck population.** `inputs.decks` holds the full authored match or a
    reference to a sampled `UniformDecks` roster. To recreate a fixed match,
    use `config["settings"] | {"match": config["inputs"]["decks"]}`. A sampled
    roster (17–31 MB for large pools) is stored by digest at
    `out/inputs/decks-<digest>.json` before `config.json` names its `path`,
    `digest`, `deck_count`, `decklists` and `sampling`. At admission the loop
    validates an existing companion and replaces it from the admitted roster
    if it is missing or invalid. Rehydrate and verify it with the recorded digest.

    ```python
    import json
    from pathlib import Path

    from manabot.training.decks import UniformDecks

    out = Path("~/.etude/track/experiment/job@0/out").expanduser()
    config = json.loads((out / "runs/experiment/job@0/_training/config.json").read_text())
    deck_ref = config["inputs"]["decks"]
    decks = UniformDecks.model_validate(
        json.loads((out / deck_ref["path"]).read_text())
    )
    assert decks.digest == deck_ref["digest"]
    settings = config["settings"] | {"deck_source": decks}
    ```

  - **Pretrained and teacher inputs.** When a recipe supplies a checkpoint,
    the saved settings omit its worker path. Read the reference from
    `inputs.pretrained` or `inputs.teacher`. It records the SHA-256 of the bytes the
    learner loads, their `path` relative to the consuming run's `out/`
    (`inputs/policy-<sha256>.safetensors`), and any known producer
    experiment, run and update. A verified local Etude source also records
    its exact raw, EMA or learner `Input` in `artifact`.

    To recreate the run, fetch each policy with `etude fetch RUN NAME` using
    its recorded `path` as `NAME`. Verify the SHA-256 and set `pretrained` or
    `teacher` to the fetched file. The checksum enters `learner_digest`, so
    changing the filename preserves learner identity. A retry verifies and loads
    the first attempt's retained copy even if the recipe path has disappeared.
    A missing or damaged copy fails admission with its expected SHA-256.
    A different policy at the recipe path requires a new run.
  - **Inherited state** is retained once by a continued child after game-root
    validation. The child's initial attempt and config record `continuation`
    with Etude's parent source key, clock and value, and the
    `save` directory under the child's `out/inputs/state-<sha256>/`.
    Use `etude fetch CHILD NAME` with
    `NAME` set to `<save>/manifest.json` and then each path in the manifest
    relative to `<save>`. The `restored_state_sha256` is the SHA-256 of
    the manifest encoded as compact JSON with sorted keys. Each manifest value
    is the SHA-256 of a saved file, including the learner and Adam tensors,
    sampling and replayed roots.
    A child retry that selects an inherited save checks its manifest against
    the first attempt's digest. A save written by the child can also resume
    it at the inherited update, including after a planned stop before its first
    update. If the selection is missing or the inherited bytes differ, self-play
    reports the path to the archived inherited save.
  - **Caller-supplied snapshot components** appear under `inputs.snapshot` by
    role. The receipt keeps producer names and, for a bank that supplies the
    initial state, its `state_sha256`. Supply the vector or factory, bank,
    scorer, and capture predicate again when recreating the attempt.

### Saved regimes

Before recipes were functions, a run was a saved `TrainingRegime` executed by
`execute_regime`, and its results were `run.json` and `RegimeRun` records read
by `manabot.training.records`, the declaration and receipt models in
`manabot.experiment` and the notebook dashboard in `manabot.reports`. None of that is on main: there is no regime
schema, no reader of those records and no loading path for them.

```python
from manabot.training.regime import TrainingRegime
```

```text
ModuleNotFoundError: No module named 'manabot.training.regime'
```

To read, rerun or rebuild a report from those records, check out revision
`f4e1822faf46bbc9cdc43909293f8cbc8de4a300`, which has the executor, the record
schema and every reader, and install from its lock:

```sh
git worktree add ../manabot-regimes f4e1822faf46bbc9cdc43909293f8cbc8de4a300
cd ../manabot-regimes && uv sync --extra dev --extra reports --extra notebook
```

What stays on main:

- The records themselves. Regime files under
  [`experiments/regimes/`](../experiments/regimes/), protocols, experiment
  ids, published results and the reports under
  [`experiments/reports/`](../experiments/reports/) are unchanged bytes.
  Reports that were built from regime records can no longer be regenerated
  from main: every report naming a regime, a `RegimeRun` or an
  `experiments/data/<name>/` SQLite store is rebuilt from the revision it
  records, or from the one above.
- Policy checkpoints. `load_checkpoint` reads the original serialized keys, including
  fields named for the regime that wrote them (`regime_digest`, the regime tag).
- Run history written through Etude. Update rows, row tables, checkpoints and
  evaluation runs are read with `etude.train.read`, `etude report` and
  [the readers that remain](experiment-metrics.md).

The experiment modules that launched regimes were removed after revision
`83b77e6c64`, and each of their reports names that revision. For an exact
reproduction, use the experiment's recorded revision and lock.

An experiment worth repeating is written as a recipe instead.
[`experiments/tla_frontier.py`](../experiments/tla_frontier.py) states the
settings of its regime record in its own `settings` function (reading only the
record's 134-deck `deck_source` as a `UniformDecks`) and trains them on the
current loop, and
[`experiments/seat_comparison.py`](../experiments/seat_comparison.py) compares
two arms of one config across seeds.

## Write a recipe

A recipe is a training function: `train(config)`, an ordinary typed function
whose body shows what runs. It opens its run with Etude's `track` and calls a
loop. Nothing wraps it; `etude train` and a launched job both simply call it.
The config holds only what varies between runs of the recipe, and never the
seed. Everything else is code in the function. This is the Elemental recipe
(abridged: its optional CUDA numerics gate, `validate_numerics`, is left out).
Subclassing `RunSettings` adds the instrumentation keys (`record_games`,
`statistics`, `diagnostics`, `stall_seconds`, `combat_probe_every`,
`combat_probe_rows`, `progress_probe_every`, `progress_probe_deals`):

```python
# manabot/recipes/elemental.py
from typing import Literal

from etude.train.tracking import track
from pydantic import Field

from manabot.infra.run_settings import RunSettings
from manabot.recipes.builders import elemental_self_play
from manabot.training.loops.self_play import CLOCKS, self_play


class ElementalConfig(RunSettings):
    updates: int = Field(default=3200, ge=1)
    device: Literal["cpu", "mps", "cuda"] = "cpu"
    streams: int = Field(default=256, ge=2)


def train(config: ElementalConfig) -> None:
    settings = elemental_self_play().model_copy(
        update={
            "device": config.device,
            "streams": config.streams,
            "run_settings": config.run_settings,
        }
    )
    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings, run, updates=config.updates)
```

What Etude asks of a recipe:

- The config is a Pydantic model. There is no Etude base class and no required
  field. It survives a trip through JSON, because that is how it reaches a
  rented machine; local training and launch both check before starting.
- `train` takes that one parameter, annotated with the config's type, and sits
  at the top level of an importable file.
- A job has no seed; a run is a job with a seed. The loop reads `run.seed`.

Etude supplies the run's identity, seed, source and paths when it calls the
recipe, through `etude train` or a launch. `track` records only that assigned
run: calling `train(config)` from your own script or a test fails with
`training_run_not_assigned` before any file is written.

Calling `train(config)` is one attempt at the whole job. It returns (the run
finished), raises `Stopped` (it saved and left on purpose; it is called
again), or raises anything else (the run failed).

`CLOCKS` are the three x-axes every self-play run declares:

```python
from etude.records import Clock
from etude.train.records import Time

CLOCKS = [
    "updates",
    Clock(name="learner_transitions", kind="step", meaning="collected learner transitions"),
    Time("training_seconds", "active collection and learning seconds"),
]
```

The `updates` clock counts collection/update iterations: one batch collected
and learned from. It is not a count of `optimizer.step()` calls, which a run
logs separately ([costs and counters](#costs-and-counters)).
`learner_transitions` counts the rows learned from across every update.

On retry, `self_play` restores the learner, optimizer and game roots before
recording the attempt. Each step collects one batch and updates the learner.
Etude saves completed updates, and the loop publishes policies at the
configured milestones. See the
[self-play implementation](../manabot/training/loops/self_play.py) and the
[run record](#run-record) for the inputs that bind a retry.

Report labels are optional: without them or Etude declaration labels, the
training-time report shows the run as `unclassified`; the local recipe supplies
`kind="smoke"` and `recipe="manabot.recipes.local"` so it is excluded by default.

The loop records and returns the EMA checkpoint by default when averaging is
enabled. Set `checkpoint_weights="raw"` to evaluate the raw learner while
keeping both exports. Without averaging, the loop always records the raw learner.
Etude owns the committed state directory and decides when to stop.

| From Etude | What the loop gets |
| --- | --- |
| `track(clocks=, config=)` | The run. Leaving the block finishes the attempt: as stopped when the block raised `Stopped`, as failed on any other exception. |
| `run.seed` | This run's seed. |
| `run.resume(export=, restore=, extra=)` | Registers the callbacks and `Counts`. Etude fills the supplied counts before calling restore with the selected save folder. A fresh run keeps the initial counts. |
| `run.steps("updates", to=)` | Counts from the resumed update to the target: the launch's (`--until`) or else `to`. When a stop is asked for or the deadline is near, the current pass finishes and the next raises `Stopped`, so the lines after the loop run only when the target was reached. |
| `run.save()` | Called every pass. Etude calls the registered exporter when a save is due and always on the last pass before a stop; each save is a new folder that `current.json` names only once it is complete, so the next attempt loads weights, Adam and EMA from one save. |
| `run.log`, `run.log_table` | Metric rows and row tables on the declared clocks. The stepped clock is filled in; the loop passes `learner_transitions` and `training_seconds` (`clocks(counts)`). |
| `run.checkpoint(path)` | Publishes an immutable policy with where every clock stood. Evaluations, reports and other runs read these. |
| `run.out` | The run's directory, the same on every attempt. Under a launch Etude carries it to storage as it is written and restores it before an attempt on another machine. |
| `run.input(name)` | A file this run was given at launch, checked by digest ([starting from another run](#a-recipe-that-starts-from-another-run)). |

The recipe need not name its experiment in `track`. Etude uses the file
stem unless `--experiment` overrides it, for both local training and launch.

The pieces that are manabot's:

| Piece | What it does |
| --- | --- |
| `SelfPlay` | The loop's settings: match and decks, model and observation configs, the update and its learning record, streams, transitions, learning seats, batch closure, game-error policy, workers, device, precision and `checkpoint_every`. A Pydantic model holding data only; everything the loop does with it is a function. A recipe builds one in its body (`elemental_self_play()`). |
| `create(settings, seed=)` | A `Learner` (model and Adam) with fresh weights from `seed`, and the EMA as a copy, or `None` when the learning record keeps none. `run.resume` then loads a saved run over them. |
| `Counts` | Cumulative work across every attempt: completed updates, `training_seconds`, games, decisions, learner transitions and optimizer calls. A Pydantic model, saved in each save's `state.json`. |
| `self_play_games(settings, run, counts)` | A context manager around the `Collector` (`open_collector` in `manabot.training.rollout.collection`), the game-error ledger and failure capture under `run.out`. On portable resume it reconstructs committed stream roots and action prefixes. Fresh streams use the run seed and starting update. |
| `step(settings, learner, ema, collector, counts, rng, out=)` | One update: collect a batch with the behavior policy, `learn` from it, and return the metric row. The learner, Adam, EMA and `counts` are updated in place. |
| `learn` | The update the learning record selects: `update_damped_iteration` for `DampedPolicyLearning`, `update_iteration` for `Learning` ([training loops](training-loop.md#the-updates-we-maintain)), then the EMA. Rates come from the completed update count alone and never from the target ([schedules and clocks](#schedules-and-clocks)). |
| `publish(settings, run, learner, ema, counts)` | Writes raw and EMA policies at this update into `run.out / "policies"` (`NNNNNNNN-raw.safetensors`, `-ema.safetensors`), each carrying `checkpoint_source`, and records the one the loop returns with `run.checkpoint(path)`. A file is written once; publishing an update again keeps its file and its one record. |

For a single fresh collect/update iteration, pass the same settings, a seed
and a new output directory to `fresh_iteration`. It returns the live policies,
the metric row, counts and the selected portable checkpoint. The tracked loop
also registers its state with Etude for continuation. For a smaller tracked
example, [`loops/minimal.py`](training-loop.md#a-complete-self-play-loop) is a
whole resumable loop in about ninety lines to copy from.

## A recipe that starts from another run

A recipe that reads another run's result is two jobs of one
experiment file. The second takes a completed checkpoint of the first as its
start. Split this way when the jobs want different machines or budgets, when
several runs start from one, or when the earlier result is evaluated on its
own. The belief recipe trains a policy, then collects hidden-hand histories
with it and fits a sampler. Each job's `train(config)` is in
`manabot/recipes/` (`belief_policy.py`, `belief_sampler.py`); the experiment
file declares the jobs:

```python
# experiments/belief.py
from decimal import Decimal

from etude.jobs import ExperimentState, TrainingJob

from manabot.recipes import belief_policy, belief_sampler

POLICY = "policy"
SAMPLER = "sampler"


def training_jobs(state: ExperimentState) -> list[TrainingJob]:
    jobs = [
        TrainingJob(
            name=POLICY,
            train=belief_policy.train,
            config=belief_policy.PolicyConfig(),
            max_hours=1,
            max_usd=Decimal(1),
        )
    ]
    policy = next(
        (run.final for run in state.runs if run.launch == POLICY and run.final), None
    )
    if policy is not None:
        jobs.append(
            TrainingJob(
                name=SAMPLER,
                train=belief_sampler.train,
                config=belief_sampler.BeliefConfig(),
                start=policy,
                max_hours=1,
                max_usd=Decimal(1),
            )
        )
    return jobs
```

`training_jobs` returns every job that should have been run by now. A
declaration that takes `state` reads what the experiment has stored, so the
sampler appears only once a policy run has finished; typing the same launch
command again then starts it. `start=` takes a recorded checkpoint: Etude
delivers its bytes, checked by digest, records the edge between the runs, and
the sampler reads it with `run.input("start")`.

`belief_policy.py` is an ordinary self-play recipe: PPO self-play on the Gray
Ogre match, whose rates follow the horizon the recipe states
(`gray_ogre_self_play(horizon=config.updates)`).

```bash
uv run etude launch experiments/belief.py --rent l40s   # the policy; again once it finishes, the sampler
uv run etude train experiments/belief.py              # the same jobs on this computer
```

On this computer the first `etude train experiments/belief.py` trains the
policy; the second reports it finished and trains the sampler from its final
checkpoint, delivered as the input `start`; a third trains nothing. `--job
sampler` selects that job alone, and refuses an address already taken unless
given `--resume`. A checkpoint is handed down by `start=`, not as one of the
policy run's stored files (`out.matching(...)`): the checkpoint record carries
its lineage.

The defaults are a pilot's: one policy update, three games and a small
sampler. Each job's files are in its own run:

```text
~/.etude/track/belief/policy@0/out/policies/00000001-raw.safetensors
~/.etude/track/belief/sampler@0/out/histories.json
~/.etude/track/belief/sampler@0/out/belief.safetensors
```

`belief.safetensors` is a portable safetensors container
(`manabot.belief.checkpoint`), validated by exact bytes, schema, dataset,
policy and world identities. Only the `belief.safetensors` container is
accepted; legacy `.pt` archives or other non-safetensors payloads are refused
with `ValueError("unknown sampler checkpoint format: expected a
belief.safetensors container; fit .pt samplers again with the sampler job, or
read them with manabot 0.2.5")`.

A policy run taken further publishes later checkpoints beside the one a
sampler read. Use a new sampler experiment label for a sampler trained from
the later checkpoint; its earlier evidence stays unchanged.

`collect_belief` (`manabot.belief.collect`) plays `games` complete games with a
frozen policy and writes each viewer's history with its private hand label;
`train_belief` (`manabot.belief.train`) fits the sampler on them through
the PyTorch fitter and admits the written container through the PyTorch sampler codec.
Neither changes the policy, and neither keeps state: an interrupted sampler run
collects and fits again when resumed. Loading the start policy checks that it
belongs to this world and these model and observation configs.

Phases that share one run and each keep state of their own pass `name=` to
`run.resume` and `run.save`. No current recipe needs it.

## Self-play settings

`SelfPlay` binds the `ModelConfig`, `ObservationConfig`, `MatchConfig`
(including sideboards) and the world once; a world that differs from the
installed native runtime fails validation. `elemental_self_play()`,
`sampled_self_play()` and the other builders in `manabot.recipes.builders`
return the settings our recipes use. A variant is a training function that
changes a copy's fields (`settings.model_copy(update={...})`) in its body and
adds a config field only for what its runs vary.

Call `manabot.infra.config.validate_training_model(model)` when declaring a
new training architecture. The current recipe builders check that each
attention head has a width divisible by 8. For width 160, five heads give
32 channels per head. Checkpoint readers and frozen recipes also admit older
head widths, such as 20 for the eight-head `w160l8`.

`workers` accepts 1 (default) or any positive count up to `streams` CPU
observation producers: persistent
threads own disjoint native stream ranges, a barrier completes all writes
before the single policy owner reads, and stream identities and seeds are
unchanged across partitions. Sampled rosters (a deck source or
`elemental-uniform`) draw each game's decks from that game's native seed, so
draws, exposure and batches agree for any worker count. `threads` controls
Torch threads independently. `sampled_self_play()` defaults to four producers,
a damping horizon fitted to the expected updates and `recover_capacity`. The
matched GPU comparison for a fixed matchup is in
[worker-scaling run019](../experiments/reports/worker-scaling.md#persistent-production-producers-run019).
A collector opened directly with `open_collector` must be closed with `close_collector`. Collection
and learning use [bucketed padding](observation-and-model.md#bucketed-padding)
on every device and
[live-token attention](observation-and-model.md#live-token-attention) on
CUDA; the loop derives both from `SelfPlay.device`. The recipes check the
device before opening an Etude run. The attempt records the resolved attention
and fact layouts alongside the shape bucketing.
Collection borrows the current behavior policy for each scope and uses the
same backend forward as checkpoint evaluation. It joins the chunk outputs on
the device and draws once for each original row group.

The policy reads only the acting viewer's tensors; private labels are never
model inputs. Learner and behavior weights are raw; EMA is a separately named
evaluation output with its own clock. The selection rule is
`last-complete-raw`, never the best seed or best evaluation.

### Schedules and clocks

`DampedPolicyLearning` defaults to `ema=0.99` (~69-update half-life,
100-update effective window) with `ema_warmup=True`, while the PPO `Learning`
control keeps `ema=None` and `ema_warmup=False`. With `ema_warmup=True` and
`n` completed EMA updates (`counts.ema_updates()`), `ema_decay(learning, n)`
returns `min(learning.ema, (1 + n) / (10 + n))`, ramping from 10% on the first
blend to `0.99` once 890 outer updates have completed (the window stays near 10% of
training age until then). Set `ema_warmup=False`
to use a flat decay from update 1, or `ema=None` to disable EMA.

```python
from manabot.training.learning import DampedPolicyLearning, ema_decay

learning = DampedPolicyLearning(gradient="damped_policy")
for completed in (0, 10, 50, 890):
    print(completed, ema_decay(learning, completed))
# 0 0.1
# 10 0.55
# 50 0.85
# 890 0.99
```

Resuming uses the saved `counts.updates` and optional `counts.ema_update_offset`.
A warm fork from a learner milestone with EMA weights inherits the parent's
`ema_updates` count as `ema_update_offset` (falling back to the milestone's
`update` on older milestones), so the fork does not reset decay to 10% and
overwrite restored EMA weights. A fresh run, cold start from a published
policy, or fork from a milestone without EMA keeps `ema_update_offset=None`
and ramps from 10%. If a fork changes `ema`, it still inherits the parent's
averaged weights and blends them out at the new rate — at `ema=0.99`, the
inherited parent average makes up 60.5% of the fork's EMA at update 50, 36.6% at
update 100, and 4.9% at update 300. Forks of `0.999` champions therefore
publish EMA checkpoints weaker than raw for their first ~300 updates.

The target (`updates`, or `--until updates=N` on a new, resumed or continued run) says where
training stops and nothing else. Rates are set by the learning record, so the
updates a run has already made are the same whatever target it is later given:

```python
# PPO: progress is update / 64.
Learning(horizon=64)
# Damped policy: the absolute iteration, here rescaled onto 3200 updates.
DampedPolicyLearning(gradient="damped_policy", iteration_schedule=IterationSchedule(steps=3200))
# Damped policy on learner decisions: the same curves over 8.8M collected rows.
DampedPolicyLearning(gradient="damped_policy", decision_schedule=LearnerDecisionSchedule(transitions=8_800_000))
# Linear LR warmup for a weight-only warm start (update 1 at LR 0, full rate at update 21).
DampedPolicyLearning(gradient="damped_policy", warmup_updates=20)
# Warmup-Stable-Decay (WSD): 20-update warmup, plateau through update 500, cosine decay over 100 updates.
DampedPolicyLearning(
    gradient="damped_policy",
    warmup_updates=20,
    wsd_schedule=WsdSchedule(
        peak_lr=1e-4,
        final_lr=1e-5,
        decay_start_update=501,
        decay_updates=100,
        decay_kind="cosine",
    ),
)
```

To advance the learning rate and τ by one reference iteration per batch of B learner decisions, set `transitions = B × (reference_steps − 1)`.

With `warmup_updates=N`, update `k` scales the scheduled learning rate (either
the clamped power-law rate or `wsd_schedule.at(k)`) by `(k − 1) / N` for the
first `N` updates. Update 1 fills Adam's moments at zero learning rate. Update
`N + 1` uses the full scheduled rate. The default of zero skips warmup. τ
follows its usual schedule, and a resumed run keeps its place.

`WsdSchedule` (`manabot.training.learning.WsdSchedule`) replaces only the
learning rate on `DampedPolicyLearning` with a constant `peak_lr` plateau and
an optional `"cosine"` (default) or `"linear"` decay to `final_lr`; τ still
reads the usual schedule (`iteration_schedule`, `decision_schedule`, or the
absolute update). Set `decay_start_update` and `decay_updates` together (with
`decay_start_update > warmup_updates`), or leave both `None` for an open-ended
plateau across curriculum expansion stages:

```python
from manabot.training.learning import DampedPolicyLearning, WsdSchedule

wsd = DampedPolicyLearning(
    gradient="damped_policy",
    warmup_updates=20,
    wsd_schedule=WsdSchedule(
        peak_lr=1e-4,
        final_lr=1e-5,
        decay_start_update=501,
        decay_updates=100,
        decay_kind="cosine",
    ),
)
for update in (1, 11, 21, 500, 550, 600, 650):
    lr, _ = wsd.rates(update)
    print(f"{update:>3} {lr:.2e}")
#   1 0.00e+00
#  11 5.00e-05
#  21 1.00e-04
# 500 1.00e-04
# 550 5.50e-05
# 600 1.00e-05
# 650 1.00e-05
```

When `wsd_schedule` is set, `learning_rate_scale`, `learning_rate_power`,
`learning_rate_min` and `learning_rate_max` do not affect the learning rate.
`WsdSchedule` always reads the one-based update clock, even if
`iteration_schedule` or `decision_schedule` is set for τ. Because resume
refuses changed learning settings, move an open-ended plateau into decay by
[forking from a learner milestone](#reuse-a-published-policy) with a new
`WsdSchedule` (for example, `warmup_updates=0` and `decay_start_update=1`).

| Learning record | What its rates read | Past the horizon |
| --- | --- | --- |
| `DampedPolicyLearning` | The absolute iteration, or that iteration mapped onto `iteration_schedule.steps` when a schedule is declared ([step sizes](learning.md#4-update)) | The mapped iteration stays at its last value |
| `DampedPolicyLearning` with `decision_schedule` | Learner decisions completed before the update, as a fraction of `transitions`, so arms whose games differ in length follow one curve per decision | The rates stay at their final values |
| `DampedPolicyLearning` with `wsd_schedule` | Learning rate reads the one-based update clock (`peak_lr` on the plateau, then linear or cosine decay from `decay_start_update` over `decay_updates` to `final_lr`), scaled by `warmup_updates`; τ keeps its usual schedule | Learning rate holds `final_lr` (or `peak_lr` when decay is omitted) |
| `Learning` (PPO) | `update / horizon`, the fraction of the declared horizon completed | The rates stay at their final values |

`Learning.horizon` is required for self-play: `SelfPlay` refuses a PPO record
without one, naming the field, because there is no target-independent default.
A recipe sets it from its own update count
(`gray_ogre_self_play(horizon=config.updates)`), so the horizon follows a
config field and resuming under another is refused like any other changed
config; to train under another horizon, start a new run. Extending a run past
its horizon is allowed and trains on at the final rates. `Learning.model_dump()`
always writes `horizon` explicitly (`null` when unset). Saved regimes took progress
from each stage's own length and run only from the revision
[saved regimes](#saved-regimes) names.

`SelfPlay.learner_transitions` stops a run after the update that reaches that
many learner decisions; it requires the decision schedule, and the launch's
`updates` becomes a safety ceiling that fails the run if reached first.

Evaluation is outside training and does not consume the training clock. Saved
regimes with `schedule_clock="run_elapsed_budget"` divided elapsed wall time by
a budget; they run only from the revision [saved regimes](#saved-regimes) names.

### Deck schedules

Pair a grouped `UniformDecks` source with `SelfPlay.deck_schedule` to change the
mix of fresh games during training. The schedule types are internal to manabot.
The learner, optimizer and iteration schedule continue across stage boundaries.

```python
from manabot.training.deck_schedule import (
    DeckSchedule,
    DeckStage,
    active_group_weights,
)
from manabot.training.decks import UniformDecks
from managym import Deck

fdn = (Deck({"Plains": 40}), Deck({"Mountain": 40}))
vow = (Deck({"Island": 40}), Deck({"Swamp": 40}))
source = UniformDecks(
    decks=fdn + vow,
    sampling="uniform-independent-v1",
    group_sizes=(len(fdn), len(vow)),
    decklists="closed",
)
schedule = DeckSchedule(
    groups=("fdn", "vow"),
    stages=(
        DeckStage(name="fdn", weights=(1.0, 0.0), updates=200),
        DeckStage(name="fdn-vow", weights=(0.25, 0.75), updates=None, blend_updates=10),
    ),
    same_group_prob=1.0,
)
for update in (200, 201, 205, 210):
    print(update, [round(w, 4) for w in active_group_weights(schedule, update)])
# 200 [1.0, 0.0]
# 201 [0.925, 0.075]
# 205 [0.625, 0.375]
# 210 [0.25, 0.75]
```

Pass `deck_source=source` and `deck_schedule=schedule` to `SelfPlay`. The source
owns the decks and uses `uniform-independent-v1` sampling. The schedule names
each source group in roster order. Its `same_group_prob` defaults to 1, which
pairs both seats within a group. Use 0 for independent seat draws.
[Weighted roster sampling](engine-python.md#weighted-and-matched-group-deck-rosters)

Each stage gives one nonnegative finite weight per group with a finite positive
sum. Only the last stage has `updates=None` and continues indefinitely.
The first stage uses its normalized target immediately. Each later stage
interpolates between normalized targets over its first `blend_updates` updates
(default 10, at most the stage length). Zero switches immediately.

The update row records the zero-based `deck_schedule/stage` and target
`deck_schedule/weight/<group>`. Realized exposure follows the decks actually in
play. A game's first attempted decision counts one ordered `deck_schedule/pairs/<seat0>/<seat1>`
and two seat starts under `deck_schedule/started/<group>`. Each nontrivial
attempt counts toward the acting seat's `deck_schedule/decisions/<group>`,
including recovered failures. Replay and snapshot branches are excluded.
Group labels are URL-escaped.

Active deck schedules also partition updates into `old` (groups seen with
positive target weight in any earlier stage) and `new` (active groups unseen
before the current stage) cohorts: each update logs
[cohort-stratified training telemetry](experiment-metrics.md#cohort-stratified-training-telemetry)
under `cohort/{old,new}/*`, and the optional
[progress probe](#progress-probe) measures each active cohort separately.

The saved update clock determines the next weights. Saving deals any settled
slots at the upcoming mix. Resume replays retained games with their original
decks before installing that mix for fresh deals. An opening saved before its
first decision counts as a start when played. Resume refuses an added,
removed or changed schedule.

#### Automated guild curricula

The internal `build_2x2_curriculum` builds a `DeckSchedule` and roster groups
from complete-deck profiles. Supply four sets in expansion order, each with
one row per deck from `summarize(deck_stats(cards), counts)`.

```python
from manabot.training.deck_schedule import active_group_weights
from manabot.training.guild_curriculum import build_2x2_curriculum

plan = build_2x2_curriculum("expand-piecewise", profiles_by_set, updates=600)
print(plan.guild_order)
# ('UW', 'BU', 'UR', 'GU', 'GR', 'BG', 'RW', 'GW', 'WB', 'BR')
weights = active_group_weights(plan.schedule, 110)
print([name for name, weight in zip(plan.schedule.groups, weights) if weight])
# ['FDN-k3', 'VOW-k3']
```

`guild_labels` takes each deck's two largest positive pip shares, breaking
ties in WUBRG order. A mono-color deck joins its set's largest natural guild
containing that color, breaking ties by guild name. A raw all-zero row joins
the largest local guild. A zero-pip deck processed by `summarize` has uniform
pip shares and therefore joins UW.

`order_guilds` starts with the highest equal-set mean share. It adds the guild
whose centroid is closest to any active guild's centroid, breaking distance
ties by higher share, then guild name. Centroids average each set's mean in
the 12 dimensions formed by `pips / 0.2` and `macro / MACRO_SCALES`.

`expand-set` adds sets, `expand-archetype` widens the guild prefix (1, 3, 6,
then all 10), and `expand-piecewise` does both. Each group holds the member
indices for one set and guild prefix. Both seats draw from the same group,
so different guilds can meet within a set. The ten-update blends start after
updates `i * max(updates, 400) // 6` for `i = 1, 2, 3`. The combined arm
multiplies the marginal weights at each update. All three converge to the
`flat-all` control's equal mix of the four full sets. Empty groups raise
`ValueError`.

### Learning from both seats

`SelfPlay.learning_seats` defaults to `"both"` for current-self and
EMA-self training; `"one"` is the ablation control. Random behavior requires an explicit one-seat setting. Frozen-opponent
regimes run from their recorded revision; the current loop has no frozen opponent. The default is a
choice, not a measured strength or cost gain.

Both-seat collection records each acting seat's behavior outputs; each seat
gets its own trajectory and terminal win/loss/draw reward (draws zero), and
GAE and lambda returns stop at each seat's game boundary. Under the default
`batch_closure="complete-games"`, `transitions` is a **minimum** decision count
per native stream counting both seats; the stream then finishes its current
game, so batches have variable row counts and complete seat trajectories are
packed into `[rows, 1]` with terminal separators and no padding. Under
`batch_closure="exact-quota"`, `streams × transitions` is the exact surviving
decision count across both seats, packing those rows into
`[rows, 1]` with explicit trajectory spans ([batch closure](#batch-closure)).
`games_per_stream` overrides the floor with complete games per stream
per update ([batch boundaries](learning.md#can-a-batch-contain-unfinished-games)); set it on both arms for an equal-game comparison and report
learner transitions, environment decisions, games, exposures and cost
separately. For two live models, open one collector with
`opponent_mode="learning"`, `learning_seats="both"` and `opponent_agent`;
`collect_pair(collector, agent, n)` returns each model's rows (complete games
only).

### Batch closure

`SelfPlay.batch_closure` says when a batch ends, independently of who learns:

```python
# Two-seat exact quota on a SelfPlay configuration:
settings = settings.model_copy(
    update={"batch_closure": "exact-quota", "transitions": 192}
)
# Each update collects streams * 192 rows across both seats, with 0 idle_stream_steps
# on error-free updates. Unfinished games resume in the next update under new weights.
```

- `"complete-games"` (the default) treats `transitions` as a per-stream floor
  and finishes the game in progress, so every return ends at a real result;
  finished streams idle until the slowest game ends, recorded as
  `idle_stream_steps`.
- `"exact-quota"` works with either one or both learning seats. Every batch
  has exactly `streams × transitions` surviving learner rows (counting both
  seats when `learning_seats="both"`). Streams start a new game at once
  whenever one ends and pause any game in progress at the boundary to continue
  in the next update under the new weights. Error-free updates have
  `idle_stream_steps = 0`. Serial collection uses full-width policy calls.
  - With `learning_seats="one"`, the batch keeps the rectangular
    `[transitions, streams]` shape and bootstraps the paused seat's tail from
    its next decision (`V(next_obs)`).
  - With `learning_seats="both"`, trajectories are packed into
    `[streams × transitions, 1]` with explicit trajectory spans; every span ends
    at either a real result or a frozen critic bootstrap. At a mid-game cut,
    each seat with a pending decision bootstraps from its current viewer-safe
    observation read under the collecting weights (the non-choosing seat uses
    a viewer read of that position, evaluated by the same critic that trains on
    own-decision observations). Mid-game stream roots, committed action
    prefixes and stream-keyed `learned_game_rows` are preserved across updates
    and resumes, so a cut game keeps its full replay prefix from its seed.

Exact quota rejects `games_per_stream`, `snapshot`, adaptive collection,
`opponent_mode="learning"` (`collect_pair`), and `game_errors` without
`recover_capacity=True`; with both learning seats it also rejects
`model.recent_events=True` (viewer reads at a cut carry no event history).
With `game_errors` and `recover_capacity=True`, a failed game discards
uncommitted rows from both seats and retains rows earlier updates learned from
(counted as `learned_samples`). One seat steps the failed stream on until it
reaches `transitions`; two seats make up the rows across the pool, stepping
every stream while at least `streams` rows remain and only the streams with
the fewest rows in the final round.

Throughput metrics (`rows_per_second`, `updates_per_hour`,
`priority_tap_rate`, and `games_per_hour` when games finish) log for every
self-play run; `decisions_per_game` and `skipped_share` log only for two-seat
`"complete-games"`, because exact-quota fresh rows include unfinished games.

Saved regimes' stages never declared their closure: one seat with neither
`games_per_stream` nor `game_errors` ran as exact quota, anything else as
complete games. `SelfPlay` always states its closure.

### Costs and counters

Each update logs collection and optimization time separately from
evaluation, with complete games, environment decisions, `learner_transitions`,
`optimizer_updates` (completed `optimizer.step()` calls) and
`optimizer_exposures` (sample uses across minibatches); `updates` is the
absolute completed update count. A fresh run forked from a learner file starts
`updates` and `learner_transitions` at `0`, while `optimizer_updates` starts at
the parent's saved Adam step. An empty-filter iteration is a completed
update with zero optimizer calls. Hours and dollars are Etude's: they span every
attempt of a run, including work repeated after an interruption. Reproducibility
relies on the config, seed, the revision that wrote each checkpoint (and its
Etude run under a launch), and Etude's attempt records; it does not promise
byte-identical stochastic training. A fresh run owns fresh costs; no pre-existing corpus is free.

### Compound decisions (removed)

The learned compound-decision policy (`compound_decisions` models and
`train_compound` stages) has been removed. Saved configurations, checkpoints
and regimes that select it fail validation rather than loading as flat
policies; reproduce them from source commit
`ba3cd58de25bcc5d0b32e0fa3c546ee3d27be52b`. Retained receipts and reports
that record compound fields remain readable.

### Selection diagnostics

`collect_selection(policy, out, population, match=...)` (`manabot.training.rollout.selection_data`)
freezes a checkpoint's raw or EMA policy and collects a declared population
with unique seeds and whole-game development/held-out splits; no weights
change. It returns at once when `out` binds the same policy, population, match,
reference and step cap; a different request refuses. Collection draws offers
from its game-local action seed. The journal records the drawn offer's
probability, policy entropy in nats and KL(policy || reference) over legal offers.
Scalar and categorical values are supported; belief-input policies are not.
The protocol is in
[ataraxos-omitted-controls](../experiments/reports/ataraxos-omitted-controls.md#frozen-complete-game-selection-diagnostic);
results are frozen-policy associations, not causal filter benefits.

### Reuse a published policy

A job that reads a policy takes a checkpoint path, so a published policy is
used by passing its file where a recipe would pass the one its run was started
from:

```python
histories = collect_belief(Path("inputs/producer-ema.safetensors"), run.out / "histories.json",
                           match=match, games=256, seed=run.seed,
                           backend=resolve("torch"))
```

`load_checkpoint` reads a checkpoint's own model and observation
configuration and binds its learned rows to the running card catalog. Policies
with a catalog binding can load after cards are added.
An EMA policy never loads as raw.

`SelfPlay.pretrained` starts a fresh run from either file below. Updates
and learner decisions start at zero, and the new seed sets the game streams.

| Starting file | What the arm inherits |
| --- | --- |
| Published raw or EMA policy | Weights (and saved v11 input readings). Adam starts fresh. The arm uses its own row budgets and initializes any EMA from the loaded weights. |
| Learner milestone | Raw weights, saved v11 input readings, EMA and its `ema_updates` age when present (older milestones fall back to `update`), and Adam's moments and per-parameter step counts (`param_steps`). `optimizer_updates` starts at the parent's Adam step. An arm that enables EMA initializes it from raw with EMA age 0 if the parent had none. |

A published policy must match the arm's model, except that a control with a
decision log can seed a decision-memory encoder. For a weight-only start, set
`warmup_updates` on the arm's damped-policy learning settings to let Adam
accumulate moments before weights move.
[Starting from a control trunk](observation-and-model.md#starting-from-a-control-trunk) ·
[Schedules and clocks](#schedules-and-clocks)

By default, both v11 and Scene self-play write
`out/policies/NNNNNNNN-learner.safetensors` at each milestone. You can fork from
that file after Etude rotates the rolling save. Alongside the inherited tensors,
the file holds the parent's policy record, including its world binding and
writer catalog. v11 milestones also carry column readings, fact kinds and
lookup buffers.
Evaluation, Academy and kickstart teachers use the sibling raw or EMA policy.

Set `checkpoint_learner=False` on `SelfPlay` to save disk. Budget about 260 MB
per positive milestone for v11 `w384l8` (including about 11.6 MB for lookup
buffers at the measured catalog size), and about 372 MB without EMA (about
496 MB with EMA) for a 31M-parameter Scene model — roughly 3–4 GB across a
`MEDIUM` run (`checkpoint_every=100`, 8 milestones) and 7–10 GB across a `LARGE`
run (`checkpoint_every=200`, 20 milestones). The setting affects only exports. A
run that started without learner milestones can resume with the default. It
fills in a missing learner file when resuming on the checkpoint grid and writes
learner files at later milestones. The `learner_digest` stays the same.

At update zero, the fork's raw policy gives the same outputs as its sibling
raw checkpoint. For v11, both read the parent's saved column prefixes and fact
kinds. A sized reading that grew (such as `actions.play_route` from `one_hot:10`
to `one_hot:11`) stays at the parent's width, with values above its saved size
setting the overflow flag.

For a catalog-bound v11 milestone, the fork keeps the parent's stored programs
for cards in its saved catalog. New cards use current programs. The fork binds
learned rows through the same catalog binding as `load_checkpoint`. Retained
rows keep their weights and Adam moments. New keys start at the mean of the
table's learned rows (`raw` and `ema`) with zero moments. Rows seeded from a
renamed name text copy weights with zero moments.

The same input rules apply to v11 milestones that record exact decks (`setups`
and `content_manifest`). The content manifest, naming vocabulary and other
binding fields outside the input schema must match. A catalog addition that
changes any of those fields prevents the fork.
[Checkpoint binding rules](observation-and-model.md#what-a-checkpoint-is-bound-to)

A v11 learner fork requires matching `ModelConfig` and `ObservationConfig`. It
refuses removed, renamed or reordered input columns, missing referenced card
definitions or learned naming rows, unexplained token removals, and catalog
drift under `record_vocabulary="hashed"`. Belief-input models
(`belief_count_buckets > 0`) start fresh.
For a learner milestone written before policy records, start from the sibling
`NNNNNNNN-raw.safetensors` with `warmup_updates`.

Scene accepts learner milestones and published raw or EMA policies from the
same family on `SelfPlay.pretrained`. Scene learner forks require matching
`SceneConfig`, `ObservationConfig`, node columns and architecture receipt.
Retained words keep their raw weights, EMA weights and Adam moments. New words
start at zero in all four tables. A parent trained with `deck_source` can fork
onto any admitted decks. A fixed-`match` parent binds the fork to its saved
setups. Kickstart teachers require v11.

For a local fork, pass the milestone path directly to `SelfPlay.pretrained`.
For a shipped Etude run, declare the same input on each arm's
training job and use `run.input("start")` inside its training function.

```python
# In the experiment declaration, with a shipped parent at update 400
start = parent.out.file("policies/00000400-learner.safetensors").input("start")
arm_job = TrainingJob(
    name="actor-only",
    train=train_arm,
    config=ArmConfig(filter_scope="actor"),
    inputs=(start,),
    seeds=(parent.seed,),
    max_hours=6,
    max_usd=Decimal(5),
)
```

**Schedule position.** Each arm reads its own update from 1 for the learning
rate, τ, kickstart fade and LR `warmup_updates`. Even an arm with identical
learning settings restarts those schedules. (EMA warmup is the exception when
the milestone carries EMA weights: the arm inherits the parent's EMA age via
`counts.ema_update_offset` so restored EMA weights are not overwritten on
update 1; see [schedules and clocks](#schedules-and-clocks).) To hold the
parent's rates at the fork point, compute the rates for its next update and
use them in every arm, including the control. For a decision schedule, also
pass the parent's completed `learner_transitions` to `rates`.

```python
# Inside train_arm, using the parent's damped-policy settings as the base
lr, tau = base.learning.rates(401)
learning = base.learning.model_copy(update={
    "learning_rate_min": lr,
    "learning_rate_max": lr,
    "warmup_updates": 0,
    "tau_scale": tau,
    "tau_power": 0.0,
    "filter_scope": config.filter_scope,
})
arm = base.model_copy(update={"pretrained": run.input("start"), "learning": learning})
self_play(arm, run, updates=800)
```

At update zero, the arm reproduces the parent's sibling raw policy, starts
`optimizer_updates` at the parent's Adam step, and carries the parent's EMA
update count when EMA weights were restored. Its `config.json` and
`attempts/0.json` record `learning_fork` with `parent_learning` and every
changed learning key in `changed`, including keys used to hold rates fixed. A
retry before the first save reloads the retained input even if the staged path
disappears. After that save, ordinary recovery restores the arm and checks its
learning settings.
[Run record](#run-record) · [Recovery](#recovery) ·
[Checkpoint compatibility](observation-and-model.md#observation-limits-and-compatibility)

## Experiments

Declaring, executing and calibrating a comparison is in
[experiments.md](experiments.md#declaring-a-comparison).

## Remote training

Manabot trains on rented machines through
[Etude](https://github.com/loopflowstudio/etude), which rents the machine,
enforces hours and dollars, ships metrics and checkpoints during the run,
retries a run that loses its machine and deletes the machine at its deadline.
An experiment file keeps its explicit functions: `train(config)` is what a run
does, `training_jobs()` declares every training job that should have been run
by now, `eval_jobs(state)` says which matches its checkpoints should play and
`report()` draws them
([experiment files](../experiments/README.md#etude-experiment-files)). A job is
a name, the training function and its config; each of its seeds is one run:

```python
# experiments/<name>.py
from decimal import Decimal

from etude.jobs import TrainingJob

from manabot.experiment.setup import machine_setup
from manabot.recipes.elemental import ElementalConfig, train


def training_jobs(revision: str) -> list[TrainingJob]:
    return [
        TrainingJob(
            name="elemental",
            train=train,
            config=ElementalConfig(updates=3200, device="cuda", validate_numerics=True),
            smoke=ElementalConfig(updates=1, device="cpu", streams=2),
            seeds=(197, 198),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            max_hours=12,
            max_usd=Decimal(9),
        )
    ]
```

One job with two seeds is two runs, addressed as `elemental/elemental@197` and
`elemental/elemental@198` when saved in `experiments/elemental.py`: an address
is always `EXPERIMENT/JOB@SEED`. Local training selects a declared seed with
`--seed` as in [the local example](#run-training). `etude launch` gets
machines only for declared runs that have not been run, so the same command
typed again launches what is new.

An experiment whose training differs from a maintained recipe defines its own
`train(config)` at the top of the file, with its own small config, and passes
that to `TrainingJob`.

```sh
uv run etude smoke experiments/elemental.py --step train --revision COMMIT --updates 3200 --hours 11.9 --usd-per-run 9
uv run etude launch experiments/elemental.py --revision COMMIT --updates 3200 --hours 11.9 --usd-per-run 9 --rent l40s
uv run etude status
uv run etude report experiments/elemental.py --source r2://manabot/jobs --open
```

Building a job is pure; nothing is submitted until `etude launch`. On the
machine Etude imports `train` from the committed source and calls it with the
config, validated back into its type. `track` inside it takes the experiment,
run, seed and attempt from the launch, and `run.out` is the run's directory,
which Etude carries to storage as the function writes it and gives back, whole,
to the next attempt. An attempt that raised `Stopped`, or lost its machine, is
called again while the run has hours, dollars and attempts left; any other
exception ends the run as failed. A run that ended unfinished is brought back
with `uv run etude launch experiments/elemental.py --resume --seed 197`, as another
attempt of the same run on the current code. Runs track under the experiment file's stem,
so that file's `eval_jobs(state)` and `report()` find them; every milestone
checkpoint is recorded with `run.checkpoint`, so Etude evaluation can follow
during training.

Setup installs Rust 1.98.1 with rustup and runs the locked `uv sync`, which
builds the native engine. An `ElementalConfig` with `validate_numerics=True` runs
the CUDA numerics gate (`manabot.experiment.numerics`) before its first update
and refuses to train if it fails. The committed dependency requirements and
`uv.lock` select the same Etude SDK revision for both the launcher and this
setup. Refresh it only through the
[explicit dependency update workflow](development.md#environment-and-commands)
before freezing a new run; never upgrade dependencies inside a training attempt.

Pick the machine at launch (`--pool`, `--rent`); read progress with
`etude status`, `etude logs` and `etude usage`. A provider can report stock
and still decline to make the machine. `etude launch` then fails with the
provider's reason, rents nothing and records no run; `etude queue` keeps the
run and asks again about once a minute, without spending the job's attempts,
until capacity is admitted, its hours or dollars run out, or it is cancelled.
A queue advances only while something schedules it, so leave
`uv run etude wait` running: it returns when the selected runs have finished
and their rented machines are deleted, which frees the on-demand's machine
limit for the next launch. `uv run etude fetch elemental/elemental@197 FILE
DIRECTORY` copies a file from the run's `out` to this computer, checked
against its recorded digest. To train an existing run
further, `uv run etude launch experiments/elemental.py --resume --seed 197 --until
updates=6400` gives the same run a later target, finished or not; `run.steps`
counts to it, so the config does not change. `etude continue --run RUN` makes
a child run instead ([recovery](#recovery)).
See Etude's
[launcher guide](https://github.com/loopflowstudio/etude/blob/main/docs/launcher.md).

## Monitoring

A run's Etude record keeps its config, seed, source revision, host, attempts,
costs, logged rows and recorded checkpoints; `state/` and the policies
under `run.out` are the learner. Checkpoint evaluation is a separate Etude
evaluation that reads those checkpoints. No account is needed to train.

The recipes declare `updates`, `learner_transitions` and `training_seconds`
clocks. Every update row, outcome table and checkpoint carries all three. `training_seconds` is the sum of each
completed update's `time/collection` and `time/learning`, and the saved `Counts`
keep it across attempts; startup, checkpoint writes, reporting and failed partial
updates are excluded. The belief sampler's run declares its own `steps` clock. The training report's default active-time clock
and its transitions per active second therefore work for loop runs.

### Update metrics

A run's rows are in its folder: under `~/.etude/track` for a local run and in
the launch's storage for a launched one. A resumed attempt continues the same
run, and later rows replace earlier ones from the resumed update. Draw it
with:

```bash
uv run etude report experiments/elemental.py --open                           # local runs
uv run etude report experiments/elemental.py --source r2://manabot/jobs --open
```

Rows use flat names: `loss`, `numerical/...`, `combat/...`, `cohort/...`,
`progress_probe/...`,
`coordinates/learner_transitions`, phase seconds under `time/`
(`time/collection`, `time/learning/minibatches/forward_and_loss`,
`time/combat_probe`, `time/progress_probe`), CUDA per-update tensor peak
(`memory/peak_allocated_cuda_bytes`), Torch MPS current tensor/driver
allocations (`memory/allocated_mps_bytes`,
`memory/driver_allocated_mps_bytes`), process RSS (`coordinates/rss_bytes`), per-update
peak device memory (`coordinates/vram_peak_bytes`), one-minute host load
(`coordinates/host_load_1m`), target weights and realized exposure for
[deck schedules](#deck-schedules), and
`selection_groups/<action type>/<terminal distance>/rows`. Completed self-play
outcomes are a row table, logged once per update with Etude's
`run.log_table("self_play_outcomes", rows, **clocks(counts))`. Each row has `deck`
and `opponent_deck` (deck identities), `seat` (the native seat of `deck`, 0 on
the play), `wins`, `losses` and `draws`, so deck pairs add rows rather than
metric columns. Tables written before the `seat` column label the seat
`position` (`play` or `draw`);
`manabot.reports.update_metrics.outcome_rows(history)` reads every stored form
into rows with `seat`. Etude
stores the table as an immutable JSON file under the metric run's `artifacts/` and carries it with the
metrics, including for launched jobs; keep `artifacts/` when copying a run for
offline analysis. Read the rows directly through Etude:

```python
from etude.train.read import read

# The runs directory holding the metric run, its experiment and the run's id.
history = read(runs_dir, experiment, run_id)
for table in history.read_table("self_play_outcomes", "updates"):
    print(table.x, table.rows)
```

```text
1.0 ({'deck': '7d663f0e…', 'opponent_deck': 'fc948195…', 'seat': 1, 'wins': 1, 'losses': 1, 'draws': 0}, ...)
```

`manabot.reports.update_metrics.updates_from_run(history)` reads the same
tables and projects their counts as
`self_play_outcomes/<deck>/<opponent>/<play|draw>/wins` (and `losses`/`draws`)
on each update's row, which is what
[the self-play panels](experiment-metrics.md#self-play) plot. Etude selects resumed and duplicate
updates before fetching tables; unreferenced tables supply no results, and a
missing or damaged selected table raises, naming the file to restore. Historical
scalar outcome metrics remain readable unchanged. Runs that recorded
`self_play_outcomes/table` references (written from `1659b0e29`) are refused;
read them from a revision that still reads that format, such as `bf4e280f7`.
Selection and belief summaries are written beside the step's output.

The Perf panel's "Update time" series shows where an update goes:
`environment_step_and_encoding`, which compares a run to retained ones, divides by
the engine's own clock into `native_stepping` and `observation_encoding`, beside
preparation, inference, `stream_bookkeeping`, assembly, learning and, on probed
updates, `time/combat_probe` and `time/progress_probe`. Both probe timings sit
outside `time/collection` and `time/learning`, so `training_seconds` and
transitions-per-second rates stay comparable with earlier runs.
Etude's attempt record names the machine each attempt got. With one producer
(`workers` 1) training occupies one CPU thread, so host single-thread
speed sets its pace, not vCPU count or GPU size; see
[training update time](../experiments/reports/training-update-time.md) before choosing a
machine. `scripts/bench_training_update.py` prints the same split for one machine.

Reading the curves: RL policy loss is the clipped objective, **not log loss**.
PPO value loss is half the squared lambda-target residual; categorical move
learning records its own. Loss, entropy and KL describe the last optimized
minibatch. RSS, device allocation and host load are resource observations, not
learning quality. Throughput is cumulative work over observed elapsed cost.

#### Peak VRAM

Self-play reports show **Peak VRAM** beside **Process memory** for runs that
record `coordinates/vram_peak_bytes`. Each row covers the interval since the
previous update's read and reset. The first interval includes startup and
restore. Work between updates, including checkpoint exports and failed
attempts retried in the same process, counts toward the next completed update.

- **Torch CUDA** records the allocator's peak reserved bytes. This excludes
  the CUDA context and can fall between updates when PyTorch releases cached
  blocks. `memory/peak_allocated_cuda_bytes` tracks the live tensor peak over
  the same interval. [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
- **CPU and Torch MPS** omit the coordinate. Torch MPS exposes current
  allocations only.

Etude charts average updates within buckets and seeds within a job. To check
the Colab L4 memory guard, take each run’s maximum through its last logged
update. An empty series yields `None`. [Trial guards](experiments.md#objective-and-guards)

```python
from etude.train.read import read

run = read(runs_dir, experiment, run_id)
peak_bytes = max(run.points("coordinates/vram_peak_bytes", "updates").y, default=None)
```

Older CUDA runs, including the `tla-v1` controls, have no **Peak VRAM** series.
Their `memory/peak_reserved_cuda_bytes` and `memory/peak_allocated_cuda_bytes`
both report lifetime peaks. New runs use `coordinates/vram_peak_bytes` for
reserved memory and keep the allocated key for per-update peaks.

#### Combat probe

`self_play` probes combat decisions every 5 updates (updates 5, 10, 15, …) by
default and logs the results in the update row; `etude report` draws them in the
`ML` and `PERF` panels with no extra games. Adjust the cadence or cap — or turn
it off with `0` — through `RunSettings`:

```bash
uv run etude train manabot/recipes/local.py --experiment probe-demo \
  --config '{"updates": 5, "combat_probe_every": 5, "combat_probe_rows": 256}'
uv run etude train manabot/recipes/local.py --experiment no-probe \
  --config '{"combat_probe_every": 0}'
```

The probe scores the updated policy on up to `combat_probe_rows` decisions
per kind from that update's batch. The gap measures the policy's preference
for declaring. Saturation counts the share of decisions with an absolute gap
above 9.2. The four shifts measure how that preference changes when either
player's creatures are edited. For the metric keys, sample counts, missing
values and measured cost, see [Combat probe](experiment-metrics.md#combat-probe).

#### Progress probe

`self_play` includes an observe-only periodic Common Random Numbers (CRN)
progress probe that is off by default (`progress_probe_every=0`). Turn it on
through `RunSettings` to track in-stage learning and retention without waiting
for separate evaluation jobs:

```bash
uv run etude train manabot/recipes/local.py --experiment progress-probe-demo \
  --config '{"updates": 10, "progress_probe_every": 5, "progress_probe_deals": 16}'
```

Every `progress_probe_every` updates, the loop evaluates the configured
checkpoint weights (`ema` when `checkpoint_weights="ema"` and EMA is active,
otherwise the raw learner) over `progress_probe_deals` (default 64) fixed
four-leg crossed paired deals per active cohort (`old` and `new` under a
`DeckSchedule`, or `all` when unscheduled) against two opponents:

- **`stage_start`** — the policy milestone from the start of the active stage,
  stored in `out/policies/` (`NNNNNNNN-{raw,ema}.safetensors`) without calling
  `run.checkpoint` (so Etude registers and evaluates no extra checkpoint).
- **`heuristic`** — native Rust `heuristic:{max_actions}` settled in
  `managym.VectorEnv`.

The probe plays `min(settings.streams, len(legs))` parallel slots with no
replay recording or disk writes, keeps the `stage_start` weights on the device
for the stage so their compiled forward is reused, and resets peak CUDA memory so
`coordinates/vram_peak_bytes` on the next update is unpolluted. It uses its own
`CollectionSession`, isolated host RNGs and `preserve_rng`, so toggling
`progress_probe_every` produces bit-identical learner weights, sampling state,
`continuation.json` and `training_seconds`. Hybrid ExIt search updates do not
pass through `step()` and run no probe. For the scalar keys, `progress_probe`
table schema, SE calculation and invalid-leg rules, see
[Progress probe](experiment-metrics.md#progress-probe).

### Checkpoint cadence

`SelfPlay.checkpoint_every` (`n`) makes the loop publish a policy at absolute
updates n, 2n, … with `run.checkpoint`. The loop always publishes the starting
policy at update 0 and the policy at its last update. A run's final checkpoint
is the last one of a finished run, including after extension.
Elemental uses a 50-update grid, chosen by the recipe rather than estimated
from wall time. The grid is absolute: a run taken further from 26,000 with
`checkpoint_every=1000` publishes 27,000 next. A failed milestone write
fails the update. `run.checkpoints()` lists the raw or EMA policies available
for evaluation, oldest first. Their sibling learner files are
[available for forks](#reuse-a-published-policy).

### Checkpoint evaluation

Checkpoints are evaluated by Etude, in their own jobs whose compute is
counted apart from training. An experiment file's `eval_jobs(state)` returns the
benchmarks it wants for the checkpoints its runs have recorded, played by a
batched `play_batch(matches, emit)` callback (`manabot.eval.batch_play.play_deals`).
Each pass plays only the matches that are new. The file's eval jobs that can
share a machine play together as one run, `EXPERIMENT/evals-DIGEST`
([experiments](experiments.md#what-an-experiment-is)):

```bash
uv run etude eval experiments/elemental.py --source r2://manabot/jobs
uv run etude report experiments/elemental.py --source r2://manabot/jobs --open
```

For quick local checkpoint comparisons (and the nightly baseline learning check
in `manabot/recipes/baseline.py`), `manabot.eval.head_to_head` runs the same
vectorized `eval/vector.py` runner and Etude `evaluating(..., resume=True)`
store locally ([quick local evaluation](evaluation.md#quick-local-evaluation)).
Any failed or missing leg makes aggregate rates unavailable; complete cohorts
report 95% bootstrap intervals over whole paired deals, which are conditional
on the checkpoint and say nothing about training-seed variation. Etude records
each evaluation job's wall time, CPU, RSS and cost.

### Stored bytes

Retained bytes live in `s3://etudefantasia/manabot/` and W&B metrics under
`loopflow-studio/etude` (bucket in `us-west-2`, public access blocked, AES256,
versioned). Use the standard AWS credential
chain; never put keys in recipes. Training exports are retained as Etude
checkpoints; experiment results are published with
`uv run --extra artifacts python -m manabot.data publish <path>`. A
`StoredArtifact` (`manabot.infra.artifacts`) names retained bytes by location
and digest; `load_checkpoint` accepts one directly, caching
under `MANABOT_ARTIFACT_CACHE` (default `.runs/artifact-cache`) and rehashing
on every hit. Storage never relaxes world, architecture or setup admission.
A policy file is a [safetensors container](../manabot/backends/README.md#policy-checkpoints)
of arrays and JSON; policies saved by earlier revisions are `.pt` pickles,
which still load, so load only trusted producers' `.pt` files.

## Numerical health

Self-play retains masked normalized policy logs through
collection and learning, identified as `policy_numerics=masked-log-softmax-v1`
in the run's identities. Per-update health is in the Etude metrics
(`numerical/...`); the run's `run.out` holds terminal incidents, and the
experiment report has a Numerical health section.

### Sampling contract

For each legal offer, `log_softmax` gives normalized log probabilities after
masking padding to negative infinity; legal logs must be finite. Collection
samples with `torch.multinomial` on their exponentials and stores the full
logs and the chosen-action log likelihood. The logs are the only stored
behavior distribution; the sampling weights are not kept. Learners validate
masks, nonempty support, negative-infinity padding, normalization of the logs,
legal sampled actions and the saved chosen log. There is no epsilon, floor,
mixture, renormalization repair or skipped corrupt batch; nonfinite values fail
with a named invariant.

A legal action may be arbitrarily unlikely. A row whose legal logs are

```text
max − {0, 6, 15, 93, 94.75}
```

is admitted: the last two probabilities are float32 subnormals (logs below
−87.34), and a log below about −103.97 has a float32 probability of zero. An
action whose weight rounds to zero on the collecting device cannot be sampled;
the underflow count exposes that limit. No check compares an exponential
computed on one device with one computed on another: two correct `exp`
implementations can return neighbouring floats, and one float spacing of a
subnormal is a relative difference no tolerance should absorb.

Reverse KL uses saved logs with padding removed, and ratios exponentiate in
float64. The PPO-style learner uses the same contract (no `1e-12` KL clamp).

### Metrics

| Metric | Population and meaning |
| --- | --- |
| `legal_logit_gap_max`, `legal_probability_min` | All collected learner rows before filtering. The minimum is the float32 exponential of the stored logs, computed on the host, and includes rounded zeros. |
| `legal_underflow_count` | Legal entries whose finite log rounds to probability zero in float32. A count, not proof of harmless exploration loss. |
| `nonfinite_count` | Zero in admitted batches; failures name their invariant. |
| `actor_rows`, `critic_rows` | Unique selected rows before epoch reuse. Actor-only filtering can leave zero actor rows. |
| `forced_rows`, `zero_advantage_rows`, `empty_actor_batch` | Forced decisions have zero policy gradient but critic/shared updates can still move parameters. |
| `behavior_log_ratio_abs_max`, `behavior_log_ratio_abs_p99`, `behavior_log_ratio_abs_mean` | Maximum, 99th-percentile and mean absolute log-ratio (nats) over legal actions on the first trained logical minibatch before the first optimizer step, when collection used `learner.agent` (`current-self` or `random`). Padding is excluded before subtracting. Absent for `ema-self` and updates with no trained rows. |
| `behavior_log_ratio_selected_abs_max` | Maximum absolute log-ratio (nats) over the sampled actions of that first trained logical minibatch, directly comparable with `clip`. Same eligibility as the three legal-action summaries. |
| `gradient_norm_before`, `gradient_norm_after` | Global L2 norm around clipping on the sampled step (`gradient_norm_before` stays global even when `separate_critic_clip=True`). |
| `gradient_norm_critic_readout` | Pre-clip L2 gradient norm over critic-readout parameters (`critic_readout_parameter`: `value_head.*` / `value_readout.*` on v11, `value.*` / `value_node.*` on Scene; excludes shared `value_token`). With `separate_critic_clip=True`, this exact group is clipped independently from the remaining parameters. |
| `module_parameter_norm/<module>` | Pre-step L2 parameter norm for each policy module on the sampled step. Squares sum to the pre-step total parameter norm squared. |
| `module_gradient_norm/<module>` | Pre-clip L2 gradient norm for each policy module on the sampled step. Squares sum to `gradient_norm_before²`. Seeded from all parameters so a module whose tensors have no gradient reports `0.0`. |
| `gradient_missing_tensors`, `gradient_zero_tensors`, `gradient_nonzero_tensors`, `frozen_parameter_tensors` | Trainable tensors with a missing, all-zero or nonzero gradient, and frozen tensors. Torch rejects all-missing gradients and detached objectives. |
| `parameter_delta_l2`, `parameter_relative_delta`, `module_parameter_relative_delta_max` | Actual global and worst-module parameter movement on the sampled step. Adam momentum can move parameters with zero gradient; `module_parameter_relative_delta_max` flags a single-module collapse or jump even when the global norm barely moves. |
| `optimizer_steps`, `skipped_steps` | Completed optimizer calls and skipped minibatches per update. |
| `rejected_steps`, `rejected_updates` | Terminal failures, separate from completed diagnostics. |
| `clip_fraction` | Ratios outside the clip interval in the last minibatch. |
| entropy, collection/reference KL, loss | Last optimized minibatch; padding excluded. |

Batch summaries run every update. Damped-policy and PPO log behavior drift
on the first trained minibatch when collection used the learner's weights.
The four readings are stored before Adam, appear in `incident.json` if the
first step fails, and are plotted on a log scale in the `ML` panel. Damped-policy
recipes can also set `max_log_ratio` to reject a step if any sampled action's
absolute log-ratio exceeds that limit.

Gradient counts, per-module norms and parameter movement sample the **first
optimized minibatch at iteration 1 and every 25th iteration**. Finiteness
checks run on every optimizer step. Forced choices and filtering can explain
zeros. Missing gradients or zero parameter movement need investigation.

Module names follow top-level policy modules such as `policy_head` and
`semantic_cards`. Object-attention layers are numbered from `attention_0` in
forward order, so a drop in one layer is visible even when the global norm
barely moves. To read a sampled update:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
row = updates[25]
for key in (
    "numerical/module_parameter_norm/policy_head",
    "numerical/module_parameter_norm/attention_0",
    "numerical/module_gradient_norm/attention_0",
):
    print(key, f"{row[key]:.4f}")
```

```text
numerical/module_parameter_norm/policy_head 3.8412
numerical/module_parameter_norm/attention_0 11.2045
numerical/module_gradient_norm/attention_0 0.0814
```

The `ML` report plots `module_parameter_relative_delta_max` right beside
`parameter_relative_delta` as a single early-warning chart, and places the
detailed per-module parameter and gradient charts (`MODULE_NORMS`) at the end of
the section on a log scale—split across heads and readouts, object and record
encoders, and attention layers `attention_0` through `attention_7`. Together
they cover every module in the default model and the eight-layer model with
stream normalization, policy and focus FiLM, and attention value readout.
Decision memory, recent events, belief encoders, the learned value token, and
any deeper attention layers are available directly in the run's
`numerical/module_*` metrics. A series whose samples are all zero appears empty
on Etude's log scale. Read the stored metrics to distinguish a recorded zero
from a missing sample.

Optimizer-only overhead probe (188,418 parameters, 100 steps):

```bash
uv run python scripts/benchmark_numerical_health.py --device cpu
```

Before per-module sampling, this probe measured 1.74× (about 0.27 ms per step)
on CPU on 2026-10-07 and 1.33× on an NVIDIA L4 on 2026-10-08. Both figures
measure optimizer steps in isolation.

### Reduced precision

`SelfPlay.precision` states the concrete precision a run trains under
(`"float32"`, `"tf32"`, or `"bf16"`, defaulting to `"float32"`). There is no
`"auto"` value on `SelfPlay`, so every run's serialized config and resume check
records the exact precision used. Recipes call
`recommended_training_precision(device, model)`
(`manabot.training.learning`) when building settings off-GPU:

```python
from manabot.infra.config import ModelConfig
from manabot.training.learning import recommended_training_precision

aligned = ModelConfig(hidden_dim=160, attention_layers=8, num_attention_heads=5)
unaligned = ModelConfig(hidden_dim=160, attention_layers=8, num_attention_heads=8)

recommended_training_precision("cuda", aligned)    # "bf16"
recommended_training_precision("cuda", unaligned)  # "float32" (20-wide heads)
recommended_training_precision("mps", aligned)     # "float32"
recommended_training_precision("cpu", aligned)     # "float32"

settings = settings.model_copy(
    update={
        "device": config.device,
        "precision": recommended_training_precision(config.device, settings.model),
    }
)
```

Training precision selection is separate from managed evaluation:

| Context | Rule |
| --- | --- |
| CUDA training (`device="cuda"`) | `"bf16"` when attention is on, `hidden_dim >= 160` (`BF16_MIN_HIDDEN_DIM`), and head width (`hidden_dim // num_attention_heads`) is divisible by 8; else `"float32"`. Never selects `"tf32"`. |
| MPS and CPU training | `"float32"`. |
| Managed evaluation | `recommended_eval_precision` ([Evaluation precision](evaluation.md#etude-evaluation)). |

| `precision` | What changes |
| --- | --- |
| `float32` (default) | Nothing; the process's own TF32 switches are left as they were. |
| `tf32` | For the loop, CUDA matmul and cuDNN may use TF32 tensor cores (`torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`). Every tensor stays float32. Always explicit. |
| `bf16` | Torch uses autocast (keeping packed GRUs at their parameters' float32 dtype on CPU, MPS and CUDA) for collection, bootstrap and learner forwards. Forward outputs, behavior log-probabilities, targets, losses, master weights and Adam state stay float32. |

Self-play TF32 requires CUDA. Self-play BF16 requires CUDA (with
`torch.cuda.is_bf16_supported()`, checked at learner startup) or MPS.
CUDA BF16 training disables cuDNN TF32 for the duration of the stage.
The precision field is serialized in every `SelfPlay`, so a run's recorded
config names the precision it trained under. Declare reduced-precision
variants as new recipes.
Precision changes no `ModelConfig` field, checkpoint or world
binding: a checkpoint trained in any precision loads and runs in any other.
Under reduced precision, watch `numerical/behavior_log_ratio_*`
([metrics](#metrics)) for collection-vs-learner forward drift before the first
optimizer step.

On an L4 with bucketed shapes and padded attention (no live tokens), BF16
training was slower than float32 at unaligned 8×20 `w160l8`, 1.66× faster per
learner step at `w256l8`, and 2–2.7× faster at `w384l8`
([measurement](../experiments/reports/cuda_precision.md)). On an M4 Max at
`w384l8` with 256 streams, a whole update took 261 s in bfloat16 against 277 s
in float32 on MPS, and 208 s against 263 s on MLX
([measurement](../experiments/reports/mps_retest.md)).

In the earlier [learning A/B](../experiments/reports/precision_ladder.md), BF16
seed 32401 stopped after 140 completed updates with
`behavior_log_probability_mismatch`. Playing strength was not scored, and the
failure does not establish a strength difference. Its cause was independent of
precision: a check then compared collection's device `exp` of a subnormal legal
probability with the host's, which the [sampling contract](#sampling-contract)
no longer stores or compares
([cause and proof](../experiments/reports/bf16_behavior_logs.md)). The A/B
used bucketed shapes without live-token attention; their combination with
BF16 has no learning admission from this run. TF32 remains explicit.

Before training a reduced precision on another GPU, run the
[CUDA numerics validation](#validation), which checks float32, and the bf16
dtype-join admission on that host:

```bash
MANABOT_REQUIRE_CUDA=1 uv run --extra dev pytest tests/model/test_semantic_card_precision.py -q -s
```

```text
{"precision": "float32", "gru_output_dtypes": ["torch.float32"], "table_dtype": "torch.float32", ...}
{"precision": "bf16", "gru_output_dtypes": ["torch.float32"], "table_dtype": "torch.float32", ...}
```

The admission exercises both `float32` and `bf16` across semantic-card programs
(full, selected and empty rows, cached inference, optimizer step and reload)
and GRU decision memory (cold and warm serving folds, learner fold with finite
GRU gradients, and stateless encoding). Because packed GRUs disable autocast
and run at the parameters' dtype on every device, each printed receipt reports
`torch.float32` for both `gru_output_dtypes` and `table_dtype`. Without CUDA,
`MANABOT_REQUIRE_CUDA=1` fails rather than skipping. This is an execution and
dtype-join admission, not a learning-equivalence claim for `bf16` with GRU
memory.

### Terminal incidents

A terminal numerical error ends the attempt with the invariant, attempted
update and update health in its error, and writes a private
`numerical-incident/<failure>/` directory under `run.out`: `incident.json` (identities, shapes,
extrema, counts), `tensors.pt` (up to 16 offending rows and 32 MiB, plus the
triggering minibatch for optimizer failures) and `state.pt` (learner, Adam,
EMA, gradients and RNGs, up to 512 MiB). On a sampled step, the learner records module norms
after the gradient finiteness check and before the optimizer runs. A
`nonfinite_parameters_after_step` incident therefore retains that sample.
A `nonfinite_gradients` incident skips the failing step's sample.
Incident files may contain invalid state. They
never become admitted policies or recovery snapshots and cannot replay the
whole iteration. The last valid checkpoint is unchanged. Collection and
learning timers settle in `finally`.

### Validation

```bash
uv run --extra dev pytest tests/training/test_numerical_health.py -q
MANABOT_NUMERICS_DEVICE=cuda uv run --extra dev pytest tests/training/test_numerical_health.py -q
uv run python scripts/benchmark_numerical_health.py --device cuda
```

An explicit CUDA request fails without CUDA; it never counts a CPU fallback.
New source or numerical changes need their own CUDA admission on the target
host (or `validate_numerics=True` on a remote job). The 2026-10-08 L4 receipt
is `experiments/data/etu126/cuda-admission-20261008.json` in the artifact store.

## Recovery

There is one recovery contract: a run carries on from the last state it saved,
and Etude does the saving, the carrying and the calling again. The loop
calls `run.save()` every update through Etude's `run.resume(export=, restore=, extra=)`
API. Tracked runs write four files into `out/state/save-NNNNNNNN/`:

- `state.json` — Etude's clocks, seed, commit, file inventory and cumulative `Counts`
  (updates, transitions, optimizer steps, saved model settings, learning
  settings, producing run, admitted-setup digest and snapshot-bank state);
- `continuation.json` — framework-free host state: global-slot stream roots and
  committed action prefixes, `learned_game_rows`, opponent RNG when
  `behavior="random"`, minibatch RNG and Python/NumPy RNGs;
- `learner.safetensors` — canonical float32 raw weights, optional EMA weights,
  Adam `step` and moments, and a single integrity manifest (`schema="canonical-v1"`,
  `precision`, `has_ema`, per-parameter `param_steps`, observation
  config, admitted setup with input readings and lookup-buffer digests, and SHA-256
  digests binding `Counts`, `continuation.json` and `sampling.safetensors`);
- `sampling.safetensors` — Torch sampling RNG arrays keyed by `sampling_domain`
  (`torch:cpu`, `torch:cuda`, `torch:mps`).

The target device must support the saved model and precision.
[Portable continuation](../manabot/backends/README.md#continuing-a-run)

| The run | What carries it on |
| --- | --- |
| lost its machine, reached its deadline or was asked to stop, under a launch | Nothing to do: the launcher calls `train` again as another attempt, with the same `run.out`, until the run finishes or uses up its hours, dollars or attempts. |
| ended unfinished: it failed and the bug is fixed, ran out of hours, was cancelled, or was interrupted locally | `uv run etude train RECIPE --resume` here, `uv run etude launch FILE --resume` on machines: another attempt of the same run on the current code. |
| should go further than its target, finished or not | The same commands with `--until updates=N`: another attempt of the same run to a later target. A finished run is unfinished again until it reaches it. |
| should branch, switch `device`, or train further while preserving the parent | `uv run etude continue --run RUN --until updates=N` creates a child. Use `--config JSON` to change compatible execution settings ([portable learner continuation](#portable-learner-continuation)). |

For a file declaring multiple runs, select one with `--job` and `--seed`
before a launched resume. `etude continue` operates on launched runs; for an
independent local variant, use a new `--experiment` label.

A new run and a resumed one are different commands; nothing is inferred from
a directory that happens to exist. The same config and seed is the same run.
`--resume` refuses a config or seed that differs from the run's, naming the
fields, and refuses a finished run given no later target. A refused or
interrupted attempt changes nothing already recorded: a finished run stays
finished.
Attempts, retries, deadlines, the stop reserve, the carriage of `run.out` and
the run record are Etude's. A retried attempt's first logged row sets where
its rows replace the earlier attempt's, so the record reads as one run.

| Kept across a resume | Started again |
| --- | --- |
| Raw weights, EMA, Adam moments and per-parameter step counts, the completed update count and the other cumulative counts, the schedules that follow the update count, every published checkpoint, committed stream roots and action prefixes, host/minibatch RNGs, and — within the same sampling domain (`torch:cpu`, `torch:cuda`, `torch:mps`) — collector and Torch sampling RNGs | Any uncommitted work after the last save; across sampling domains (Torch across CUDA/MPS/CPU), sampling RNG reseeds deterministically from `(run.seed, counts.updates)` and logs `run/sampling_reseeded=1` on the first resumed update |

Work after the last save repeats, and Etude charges its hours and dollars to
the run. Etude writes a save five minutes after the last one and always on the
last update before a planned stop, so a deadline stop repeats nothing; an
update is the unit, so nothing mid-collection is saved. Under a launch each
save is uploaded whole and then `current.json`; Etude removes the saves it
replaces, on the machine and in storage, so storage holds no history of them.

Once an attempt has started past update zero, retries require a selected save
at that starting update or later. If a save folder or a positive policy
milestone survives but `out/state/current.json` is missing, self-play stops
before writing a new attempt and reports the surviving output.

Etude rotates `out/state/save-NNNNNNNN/` and retains the milestones in
`out/policies/`. Raw and EMA policies carry `world_binding` and
`checkpoint_source` and support catalog rebinding for evaluation and warm
starts. Learner milestones carry the same policy record (and v11 lookup buffers)
for warm-Adam forks.
[Checkpoint binding rules](observation-and-model.md#what-a-checkpoint-is-bound-to)

Before installing the learner tensors from a rolling save, resume validates
model settings, learning settings (`Counts.learning`, read through the learning
schema so older saves receive defaults for omitted fields), admitted collection
settings (including `deck_schedule`, refusing an added, removed, or modified
schedule), saved column readings,
observation settings (compared semantically through
`ObservationConfig.from_checkpoint` so older saves that omitted default
observation fields still match), precision, EMA presence, lookup-buffer
digests, parameter and Adam shapes/dtypes/finiteness, step bounds,
`HostContinuation`, and the `Counts`, `continuation.json` and
`sampling.safetensors` digests. A save with `updates > 0` that predates
`Counts.learning` is refused so a resumed run cannot silently pick up changed
learning defaults (such as `logit_z_loss`). Resume it from the revision that
started the run. A save whose `Counts.learning` omits `warmup_updates` resumes
when the current run keeps `warmup_updates=0` and is refused when
`warmup_updates > 0`. Similarly, a save omitting `wsd_schedule` resumes when
the current run keeps `wsd_schedule=None` and is refused when a `WsdSchedule`
is configured. Older portable saves can carry readings in `Counts` and
lookup-buffer digests in the learner header. The collector then replays and
verifies the native game roots before the loop can commit the run record,
publish a milestone or advance the saved update.

The 0.3.x line is the last to resume portable saves that rely on implicit
config fields, readings in `Counts`, or lookup-buffer digests in the learner
header. Before upgrading to 0.4.0, resume a compatible run on 0.3.x and
write a fresh save with explicit settings and the complete admitted setup.

Etude compares the config and the seed between attempts and nothing else.
Keeping the code compatible is the recipe author's: an attempt may run a later
commit, which it records, but settings built in the recipe's body are not
compared by Etude. Changing model settings, learning settings, readings,
precision or lookup buffers fails when the saved state loads.

### What resume does not promise

- **Exact resume mid-collection.** Resume reconstructs games from their committed action prefixes at the last
  saved update. Work during the interrupted update repeats. The executor's current-game
  recovery (`RecoveryPolicy`) and exact CPU process recovery
  (`recovery_max_microsteps`, `--resume-from`) are not available; the frozen
  regimes that declare them (`elemental-long-183-v1`, `elemental-two-seat-181-v1`,
  `elemental-uniform-174-v1`, `elemental-ur-gw-186-v1`,
  `tla-frontier-c5fba4-w64`) reproduce with that behavior only from the
  revision [saved regimes](#saved-regimes) names.
- **Bit-identical trajectories across GPUs or sampling domains.** Stopping at a
  safe update boundary (`--until`, `--seconds`, or `ETUDE_STOP_FILE`) and
  resuming in the same sampling domain replays the same committed streams and
  RNGs. On CPU float32, bounded Torch runs reproduce the uninterrupted
  learner tensors, optimizer clocks, native decisions and RNG state exactly.
  Each attempt measures its own training time. On accelerators, the saved
  arrays and stream state restore exactly, and subsequent arithmetic follows
  the device's float32/bf16 repeatability. Resuming across sampling domains
  (Torch across CUDA/MPS/CPU) still verifies
  `sampling.safetensors`'s digest, reseeds sampling deterministically from
  `(run.seed, counts.updates)`, and logs `run/sampling_reseeded=1` on the first
  resumed update.
- **A check that a fix is compatible.** After a bug fix, `--resume` runs the
  current code as another attempt of the same run; `--source-repair-reason`
  is gone. Each attempt records its commit, existing checkpoints stay as
  written and new ones name the revision that wrote them. Only the config and
  seed are compared by Etude, so whether the fixed code still fits the saved
  state is the author's judgment.

### Portable learner continuation

A run continued with `etude continue --run RUN --until updates=N` is a new run
that starts from a copy of its parent's `run.out`, so from its saved state with
Adam, EMA, counts and live game streams: the same learner trained further, with
the parent and its directory unchanged. Because saves use the portable
four-file continuation layout, you can also switch `device` (for example,
moving Torch between CUDA, MPS and CPU) as long as the precision matches and
the target device supports the model. Etude queues the child in the parent's
pool, which must have a worker with the requested device.

```bash
uv run etude continue --run RUN --until updates=6400 --config '{"device":"mps"}'
```

The child runs the parent's job and seed, and keeps the saved model, learning
settings, policy input contract, rollout behavior and collection procedure.
Its inherited save binds the authored match or sampled deck population and identifies retained
pretrained and teacher policies to load. Saves written before these fields
were recorded use the recipe settings and verify the fields the save carries.
Use a fresh run started via `SelfPlay.pretrained` — from a milestone learner
file to keep warm Adam and EMA, or from a published policy with
`warmup_updates` — to change the learning objective
([reuse a published policy](#reuse-a-published-policy)). The child applies compatible `--config JSON`
overrides and `run.steps` counts to the new target. On its first update in
the new sampling domain, the child logs `run/sampling_reseeded=1`. Use
`etude continue` to branch or switch device. A
run that should simply go further with the same config is resumed with `--resume
--until updates=N` and stays one run. Rates do not move with the target
([schedules and clocks](#schedules-and-clocks)). A parent at 26,000 updates can
produce a child ending at 63,000 and then one ending at 100,000; damped-policy
rates keep their absolute formulas (update 26,001 uses LR
`6.957944302072213e-6`, tau `0.0023684978179155515` under the default
schedule).

Retired and pre-portable saves are refused before model/reading diffing or
tensor loading, leaving the save bytes and live weights untouched:

- A retired MLX continuation save (`sampling_domain == "mlx"`) raises a
  `ValueError` stating that MLX training was removed and to start a fresh run
  warm-started from the run's published policy checkpoint.
- A legacy Torch save holding `learner.pt` fails with:

```text
ValueError: state.json: this save holds learner.pt, written before portable saves; resume it with manabot 0.2.5, or start a new run warm-started from the run's published policy
```

- A pre-portable MLX save holding `training.safetensors` fails with
  `ValueError: training.safetensors: unsupported pre-portable MLX save`; resume
  it on the revision that wrote it.

## Game failures

### Tolerating game failures in training

`SelfPlay.game_errors` (`GameErrorPolicy`, `manabot.training.state.game_errors`)
opts a loop into tolerating game failures:

```python
settings = settings.model_copy(update={"game_errors": GameErrorPolicy(
    threshold=0.1, window=100, warmup=100, max_game_actions=40000)})
```

An engine rejection or native panic quarantines only that stream's current
game. Set `recover_capacity: true` in `game_errors` to also recover typed native
observation-capacity failures during active steps, recorded as `resource_limit`
separately from engine errors. This option defaults to false and is omitted
from serialization when false, preserving frozen configurations.

Scene training records an `unreadable` game when the native projection fails
or returns a word outside the input vocabulary. `unreadable_threshold` sets
an additional allowance as a fraction of the full window, enforced from the
first game. At `0.01` with `window=100`, one unreadable game can be replaced
and a second in that window stops the run with its word or projection site.
The default zero stops on the first unreadable game. Run state counts these
receipts by token key or native projection site.

Recovery discards only the affected game's uncommitted samples from both seats;
earlier completed games, committed updates and other streams survive. Other
active streams advance once. Replacement uses the native next seed and declared
matchup distribution, without blacklisting decks or inventing a terminal reward
or outcome. Under `batch_closure="complete-games"`, both one-seat and two-seat
collection finish replacement games before updating; under
`batch_closure="exact-quota"`, `game_errors` requires `recover_capacity=True`,
retains rows earlier updates learned from (`learned_samples`), and collects
replacement rows until the batch again holds `streams × transitions`
([batch closure](#batch-closure)).

The rolling window counts completed games, engine failures, resource limits,
unreadable decisions, truncations and action limits once per settled native
game. Run interruptions
are Etude attempts, outside that denominator. Each attempt appends to its own
ledger under `game-attempts/` and starts by counting every earlier one, so a
resumed run keeps counting from where it stopped, including games after the
last saved state. After
warmup, `rate > threshold` stops the run; the stop survives a resume. The example above tolerates 10 failures in the latest 100 settled
games and stops at 11, after a 100-game warmup. The prospective
[TLA v10 pilot](../experiments/protocols/tla-trophy-213-v10.md) selects capacity
recovery with threshold `0.25`, window `100` and warmup `100`: 25/100 continues,
26/100 stops. These are pilot settings, not changed global defaults.

Setup/reset, malformed buffers, invalid provenance, numerical and infrastructure
failures remain fatal. A v11 replacement root that exceeds its buffers stops the run. Process
aborts, OOM and hangs belong to the external supervisor. Evaluation retains
failed/incomplete games in their original scheduled slots, never replacing them
with successful games. Training replacement biases learning toward games that
fit the declared limits.

Each `game-attempts/NNNN.jsonl` is a private, append-only, fsynced ledger.
A failure receipt retains the setup, seed, stream, seat, action prefix through
the rejected action, native pre-command frame and error. Resource-limit
receipts also retain the observation configuration. An unreadable receipt
keeps the Scene decision settings, card-frame layout and pending frame after
all retained actions. Replay uses the recorded layout, or the default
20-column layout for older receipts that omit it. Each
non-completed line writes the engine build bound at ledger open in its
`identities` object.

Replay a receipt by its one-based line number. Selecting a completed game
exits with code 2.

```sh
uv run python -m manabot.training.state.game_errors RUN_DIR/out/game-attempts/0000.jsonl --attempt 1 --seconds 30
```

If the native extension or engine recording source differs, or an older line
has absent, `null` or empty identities, replay exits with code 2. Add
`--allow-changed-runtime` to replay those inputs. A malformed identities
value (such as a JSON array) exits with code 2 even with the flag.

After a fix, resume the run or start a new one
([recovery](#recovery)). A resumed run keeps its ledgers, so resuming does not
clear a game-error threshold stop.

### Automatic capture and replay

Capture is independent of `game_errors`. Strict native calls retain private
evidence (`manabot.env.failures`) before propagating the original exception,
under the run's `run.out / "failures"` or `.runs/game-failures/`
elsewhere. Failure evidence is immutable, mode 0600 and fsynced; a storage failure is
attached to the original exception. Coverage includes strict self-play,
`sim.rollout` and vector environments, search players (flat-MC and rollout
pool roots), selection journals, and evaluation, which keeps each invalid
leg's game record under `<out>/arena/<match key>/failures/` (pass
`keep_game_logs=True` to keep every leg).

```sh
uv run python -m manabot.training.state.game_errors RUN_DIR/out/failures/ID.jsonl --attempt 1 --seconds 30
uv run python -m managym.replay OUT/arena/MATCH/failures/DEAL.LEG.jsonl --seconds 30
```

Failure replay runs in a bounded subprocess. Game records require matching
engine source and native bytes unless `--allow-changed-runtime` is given.
Historical arena traces check the native bytes.

| Field | Meaning |
| --- | --- |
| `matches_binding` | The retained pre-command frame (and for arena, prefix, offer, Command and state) agrees; `null` if unavailable or not reached. |
| `at_retained_failure` | Replay reached execution at the retained boundary. |
| `matches_error` | Observed exception class and message agree, comparing `AgentError` / `NativePanic` with PyO3's `PyAgentError` / `PanicException` and ignoring `; native_failure=` suffixes (`matches_retained_error`). |
| `matches_runtime` | For `game_errors` ledger and game-record inputs, `true` if native bytes and recording source agree, `false` if either differs, or `null` if the receipt has no identities. |
| `native_sha256` | For the same inputs, the SHA-256 digest of the running native extension. |
| `original_outcome` | The retained outcome; interrupted journals stay `execution_outcome_unknown`. |

Only agreement on binding, boundary and error reproduces a known failure.
Replay never rewrites evidence, restores allowance or runs an optimizer.
Engine failures in evaluation get no loss, draw or strength credit.

## Recording training games

```sh
uv run etude train manabot/recipes/local.py --experiment demo --config '{"record_games": 0.25}'
uv run --no-project managym academy replay ~/.etude/track/demo/out/games --game 0
```

The second command opens one of the run's own games in Academy, decision by
decision, with the policy's probabilities, value and update number at each
([watch a game from your training loop](academy.md#watch-a-game-from-your-training-loop)).

`record_games` takes 0 (the default), 1 for every game, or a fraction. A
selected game is written to `out/games/PRODUCER.jsonl` when it ends, as a
[managym game record](engine-python.md#record-games): seed, decks, actions,
state digests and the collector's annotations. Selection hashes the game's
seed and stream, so it draws on no training randomness and the same run
records the same games. An unselected game adds no native read; a selected one
reads one state digest per decision. All shipped self-play recipe configs
accept `record_games`, `statistics`, `diagnostics`, `stall_seconds`,
`combat_probe_every`, `combat_probe_rows`, `progress_probe_every` and
`progress_probe_deals`; Python callers set
`SelfPlay.run_settings`, a `RunSettings` from `manabot.infra.run_settings`. `statistics: true` collects native counters for
every game, written privately to `out/statistics/`, independently of recording.
These are runtime options: outside the learner digest and checkpoint bindings.
Etude still compares recipe configs on resume, so choose them when declaring a
new run. Games in progress when the run ends are written as interrupted.

Records hold both decks and the seed; keep them as private as the run.
Statistics computed from them
([reducers](engine-python.md#ask-questions-of-recorded-games)) describe the
recorded fraction, not every training game. Their CUDA cost is not yet
measured ([recording cost](../experiments/recording_cost.md)).

Runs no longer write `training/exposure` receipts; retained ones still open in
Academy.

## Diagnosing stalled training

A run that stops making progress has already left what locates it:

```sh
cat ~/.etude/track/demo/out/game-journals/operation.json      # the phase that did not return
cat ~/.etude/track/demo/out/game-journals/escalations.jsonl   # when it escalated or stood down, and why
less ~/.etude/track/demo/out/game-journals/stacks.txt         # every thread's stack
```

No option is needed for these. Training runs
[managym's diagnostics](engine-python.md#locate-a-stall) at one of three levels:

| `diagnostics` | What the run does |
|---|---|
| `standard` (default) | Marks each collection and learning operation pending and returned in `operation.json`: one small write per operation, none per step. A watchdog thread watches for a stall or a slowdown. `kill -USR1 <pid>` dumps every thread's stack to `stacks.txt`. |
| `detailed` | Also writes a durable journal of every producer's games, `game-journals/PRODUCER.jsonl`, before and after each native call; marks each batched inference step; and turns on the engine's profiler scopes. |
| `off` | No marker, watchdog, journal or per-step read. |

A stall lasting `stall_seconds` (default 600), or collection below a quarter
of its trailing decisions per second, triggers detailed diagnostics. For
example, a slow collection saves the current games and stacks. The next
collection runs with per-call journaling. If it returns cleanly within
`stall_seconds`, training resumes at `standard`. A later non-step phase that
reports progress can also establish recovery. The watchdog includes the slow
sample in its trailing rate and skips the journaled window.

Look for the pair of events in `escalations.jsonl`.

```json
{"automatic": true, "event": "escalate", "operation": "collection", "reason": "collection rate 4.2 below 0.25 of trailing 24.0", "timestamp": 1764612000.0}
{"automatic": true, "event": "stand_down", "operation": "collection", "reason": "stood down after clean collection", "timestamp": 1764612035.0}
```

After recovery, per-step markers stop. Each producer stops its watchdog
journal and profiler on its next native call. The snapshot and journal
survive collector replacement and remain available if the run hangs or exits
during recovery. A later escalation refreshes the snapshot and starts a
fresh journal unless the previous one is still open. Older history rows
without an `event` field record escalations.

To keep detailed logging for the rest of a running job, create the request
file. This records an escalation with `"automatic": false`. The watchdog
continues capturing snapshots and stacks on stalls and slowdowns.

```sh
touch ~/.etude/track/demo/out/diagnostics.request     # the watchdog reads it within a second
```

To start a run with detailed logging, set `diagnostics` in its config.

```sh
uv run etude train manabot/recipes/local.py --experiment journal-demo --config '{"diagnostics": "detailed"}'
```

Remote declarations set it on the recipe's config:

```python
from etude.jobs import TrainingJob

from manabot.recipes.baseline import BaselineConfig, train


def training_jobs() -> list[TrainingJob]:
    return [
        TrainingJob(
            name="baseline", train=train, config=BaselineConfig(diagnostics="detailed")
        )
    ]
```

Use the imports and launch setup in [remote training](#remote-training). It
cannot recover an unfinished game's inputs from an earlier run that omitted
detailed logging.

What a stall can leave depends on where it hangs. Training collects through
the engine's buffered batch calls, which release Python's interpreter lock, so
the watchdog keeps running during a hung collection call and writes the games
and stacks itself. Evaluation steps a scalar `Env`, which holds the lock: a
hang there leaves the phase marker, and the stack comes from `kill -USR1`. A
journal cannot be written afterwards for the call that was already hung; the
games in the snapshot are known up to the last call that returned. The
producer files are the [same record](engine-python.md#keep-a-durable-journal)
finished games use, and are superseded as games finish; use `record_games` to
keep games. Sharded producers write separate files with global stream
identities.

Game facts, statistics, recording and diagnostics belong to managym and
can be used [without the training package](engine-python.md#record-games).
Training supplies producer paths, run coordinates, retention and the phase
names. Diagnostics do not enable aggregate statistics or audited evaluation
eligibility, and introduce no retry, game skipping or failure tolerance.

### Locate the interrupted operation

Read `operation.json` alongside the producer journals. It identifies the
active collection, learner or opponent inference, or learning operation,
with pending/returned state, timestamp, sequence and run/update coordinates.
Nested inference returns restore the enclosing operation. A pending learning
marker with returned/ready game
journals points to learning work; the last game action alone does not identify
where progress stopped.

Each producer journal retains the known seed and actual decks, committed
action prefix, selected pending actions, active streams and last-known
decision frames (actor and offers); replay below names their turn and phase.
Collector construction resets each producer's first games under the capture
scope before the first collection phase. Each native boundary distinguishes:

| Phase | Interpretation |
| --- | --- |
| `preparing` | Inputs are durable before native decision-frame reads; cached decision context is explicitly last-known. Execution has not started. |
| `executing` | Intent to call the named native mutation (step, reset or slot load) is durable, with no durable return acknowledgment. For an indexed step, the selected action and its fresh pre-action binding are durable. |
| `synchronizing` | The native call returned; current seeds, decks or game generations are still being read. |
| `ready` | Synchronization completed and the retained evidence describes the current known game prefixes. |

A returned batch does not establish success for every row. Unobserved row
outcomes stay unknown. During sampled reset or slot load, the new seed/setup
may be unknown until synchronization; the previous prefix and decks remain
last-known evidence, never the claimed new game. The operation marker and
producer files are written independently, so compare their coordinates and
sequences rather than treating them as one atomic snapshot. A process can stop
after publishing intent but before entering the native call, or after the call
returns but before its acknowledgment is durable. Both leave a pending, unknown
outcome; the journal cannot distinguish them from a call that never returned.
Neither that state nor a lack of progress proves an illegal
action, a failed game or the cause of a stall.

### Inspect and replay a journal

Copy the producer journal to a private location before replaying if the run
is still writing it. Substitute its filename for `PRODUCER`:

```sh
uv run python -m manabot.training.state.game_errors ~/.etude/track/journal-demo/out/game-journals/PRODUCER.jsonl --attempt 1 --seconds 30
```

Replay uses the [existing source/native and world checks](#automatic-capture-and-replay).
An indexed-step execution journal can attempt its pending action under the
retained fresh binding. A reset or slot-load journal (and historical
reassignment or replacement journals) reconstructs the last-known prefix and
reports its new setup unavailable; it never replays proposed seeds or decks as
observed native state. Preparation and
synchronization journals reconstruct the last-known prefix where possible and
report unavailable binding or setup; replay cannot
reconstruct an unobserved sampled root or settle the original unknown outcome.
Each reconstructed stream reports `reached`: the turn, phase, step and active
player of the last decision replay reached. Before attempting a bound pending
action, replay prints a `replay_attempt` line to stderr with that decision's
position, so a replay that also stops before its time limit still names the turn.
These journals are diagnostic inputs, not optimizer or process-recovery
checkpoints. Choose a [recovery contract](#recovery) separately to resume work.

### Storage, overhead and retention

Journals contain privileged replay inputs, including hidden decks and state.
Files use mode 0600 and directories 0700; keep them private and out of Academy
viewer exports. Each required boundary is appended and fsynced before the next
operation. Producer files contain a checkpoint plus sequenced changes; automatic
atomic compaction discards superseded history once appended bytes reach the
larger of the last checkpoint size and 64 KiB. Allow for one oversized record
and a temporary checkpoint during compaction. Directory entries are synced on
creation/replacement. Phase-only changes do not serialize action prefixes, but
fresh decision frames still need serialization and each boundary needs durable
I/O. A standard run pays this per-call cost during watchdog escalation.
CUDA rates are still unmeasured. See [recording cost](../experiments/recording_cost.md).

A deterministic fixture with a 10,000-action prefix and five publications wrote
32,743 bytes instead of the previous full-snapshot path's 153,601 bytes. Both
paths made five writes and five file syncs; directory syncs fell from ten to
one. With ten actions the same fixture wrote 2,773 versus 3,751 bytes. These
counts measure serialization and I/O work on synthetic inputs, not training
throughput.

Retained file count is bounded by the run's maximum simultaneous producers;
bytes depend on active prefixes and the compaction allowance. Successful games
supersede earlier inputs while a journal is active. Final cursors remain after
close. Immutable failure receipts stay separate. A torn final append reports an
incomplete tail and projects only complete records. Malformed complete records,
sequence gaps and an incomplete first checkpoint fail inspection.
A missing return acknowledgment remains pending with unknown outcome.

The run registers the journal directory before training starts and registers
terminal journals on success or failure. On Etude workers the directory is
`$ETUDE_OUTPUT_DIR/training/game-journals`, inside the ordinary output collection
boundary. A hung process leaves local bytes; remote retention still requires
the launcher or host to collect them before deleting the machine. Journaling
does not provide live cloud upload from a hung worker or guarantee survival of
host deletion. Recorded games (`record_games`), completed-game arena exports
and `game-attempts.jsonl` do not replace these pending-call journals.

If a requested pending boundary cannot be persisted, training stops with a
storage error before entering that native operation. A write failure after
execution reports the persistence error without claiming the call did not run;
capture errors do not replace an original native exception. Restore writable
storage and retain the existing evidence before starting a new attempt or using
an admitted recovery path. Journaling introduces no automatic retry, game
skipping or failure tolerance.

## Ataraxos

The objective and the fidelity table are in
[how a manabot learns](learning.md#fidelity-to-the-sources).

## Policy inputs

The continuation input, capacities and the optional recent-event input are in
[observations and the policy network](observation-and-model.md#policy-inputs).

## Distributed training

No distributed learner exists. ETU-108 research (2026-10-05/06) recommends one
optimizer and checkpoint owner with explicit actor, inference and frozen
evaluation boundaries, actor-local batched inference as the first candidate,
and zero-lag collection as the compatibility baseline. Policy lag is a
learning-rule decision: PPO clipping is not V-trace, and damped-policy learning
additionally needs full behavior distributions, central filtering and one
schedule step per learner iteration. Matched single-run CPU probes measured
45.32 s (laptop) versus 65.00 s (mini) for equal work, without controlled host
load. Proposed lease, envelope, admission and idempotent-retry contracts are in
the [original note](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/distributed-rl.md).

## History

Earlier documents, with progress narrative, evidence tables and superseded
designs, at their last revision:
[training-regimes](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/training-regimes.md),
[training-experiments](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/training-experiments.md),
[training-monitoring](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/training-monitoring.md),
[training-recovery](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/training-recovery.md),
[training-calibration](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/training-calibration.md),
[remote-training](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/remote-training.md),
[distributed-rl](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/distributed-rl.md),
[numerical-health](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/numerical-health.md),
[ataraxos](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/ataraxos.md),
[recent-events](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/recent-events.md),
[experiment-execution](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/experiment-execution.md),
[game-crash-recovery](https://github.com/loopflowstudio/manabot/blob/a74f31828/docs/game-crash-recovery.md).
