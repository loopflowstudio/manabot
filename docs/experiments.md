# Experiments

An experiment here is a module, the runs it launched and one report that stays
on the record whichever way it goes. Experiments serve two goals:

1. **Produce knowledge.** Record what will inform future experiments in the
   report and [experiment ledger](../experiments/ledger.tsv).
2. **Move the standing recipe forward.** Integrate verified wins into the
   applicable default as part of completing the experiment.

Most runs are exploratory. One that will be cited as a finding also commits its
question, method and cost cap to git before it runs, and decides what the result
means after reading it. The [research program](../manabot/RESEARCH.md) names
open questions. The [experiment directory](../experiments/README.md) lists
active modules and data.

- [What an experiment is](#what-an-experiment-is)
- [How a claim gets made](#how-a-claim-gets-made)
- [From a result to a decision](#from-a-result-to-a-decision)
- [Experiment ledger](#experiment-ledger)
- [A worked example](#a-worked-example)
- [Failures worth reading](#failures-worth-reading)
- [Declaring a comparison](#declaring-a-comparison)
- [The standing TLA recipe](#the-standing-tla-recipe)
- [Writing a report](#writing-a-report)
- [Reading a report](#reading-a-report)

## What an experiment is

One experiment is one module and its report:
`experiments/<name>.py` and `experiments/reports/<name>.md`. The module holds the
recipes, built from [`manabot.recipes.builders`](../manabot/recipes/builders.py),
and anything only this experiment needs to run and report; `manabot/` keeps the
reusable instruments. A file defining `training_jobs()`, `eval_jobs(state)` or `report()` is an
[Etude](https://github.com/loopflowstudio/etude) experiment, and its training
runs track under its stem:

```sh
uv run etude launch experiments/elemental.py --revision COMMIT --updates 3200 \
    --hours 11.9 --usd-per-run 9 --rent l40s
uv run etude eval experiments/elemental.py --source r2://manabot/jobs     # play what is new
uv run etude report experiments/elemental.py --source r2://manabot/jobs --open  # draw what it played
```

`training_jobs()` returns every training job that should have been run by now,
each a named `etude.jobs.TrainingJob`; `eval_jobs(state)` returns
`etude.jobs.EvalJob`s holding the seatings still wanted, so repeated passes
play only new ones; `report()` draws the figures. A training run's address is
always `EXPERIMENT/JOB@SEED`. A file's eval jobs that can run together play as
one run on one machine, `EXPERIMENT/evals-DIGEST`, and every tournament in it
prints that name:

```text
eval heuristic-grid: 48 new, 0 running, 0 failed, running elemental/evals-1a2b3c4d5e6f
eval checkpoint-pairs: 24 new, 0 running, 0 failed, running elemental/evals-1a2b3c4d5e6f
```

Each tournament keeps its own results below that run, keyed by tournament and
match as before, so reports and `statsdb` queries read them unchanged. The
run's hour and dollar limits are the sums of its jobs', and `--max-usd` admits
it as one run. Maintained benchmarks declare `play_batch(matches, emit)` calling
`manabot.eval.batch_play.play_deals` to play waves of deals through the
vectorized runner and emit each outcome as it finishes. Etude owns the
persistent worker pool, checkpoint-locality bucketing and retries, and passes
`ETUDE_EVAL_DEVICE` to each worker. Workers load and cache their own
checkpoints in `manabot.eval.agents.PolicyCache` (`resident_policies()`), and
each experiment declares precision on its deals (for example `Deal.precision`
in `experiments/tla_trophies.py`) rather than on an agent set. The
[loader](evaluation.md#etude-evaluation) maps `Prepared` rows to float32
masked logits, while each worker owns host preparation, capacity-bounded
residency and seeded sampling. New evaluation
seatings use one config per native game group and `games=1`, under fresh
`agents-v1` tournament names. Retained schedules and results keep their keys.
Cooperative game limits and Command caps remain in the native loop; a true
hang or process exit currently retries the grouped job pending Etude's
per-match hard-deadline support (Task 2d1933). A match the machine
failed rather than the game (the run's time limit, a lost machine, a failed
delivery) is played again by the next pass; an error raised by the game waits
for `--retry-failed`, and stops its own tournament while the others keep
playing. A seating is Etude's rule for who meets whom
(`etude.eval.records.Seating`): its players in seat order, the configs they
play under and the tags a report selects them by. A `Benchmark` holds
`seatings`, and a checkpoint says where it stood on each clock in
`CheckpointRecord.at`, as in `checkpoint.at["updates"]`. A file may declare only
`eval_jobs`: `experiments/llm_claude.py` and `llm_qwen.py` seat a language model
against a frozen checkpoint of another run, and are not runnable until Etude
EXP-70 lands. A seat names a checkpoint from any experiment, by its policy
(`PolicyKey(experiment=..., job=..., seed=..., role=...)`, or `experiment=` on
a relative seat such as `Final`) or by an outside address.

Use the repository's locked Etude revision (`etude-sdk>=0.7.0,<0.8`, locked to
`0.7.0`) for these commands
([development dependency](development.md#environment-and-commands)). Launches
and queue state run against the hosted Etude Server (`https://server.etude.gg`,
configured via `ETUDE_SERVER_URL`/`ETUDE_SERVER_KEY`):

```sh
uv run etude check experiments/tla_trial_template.py
uv run etude status
```

`etude report` and `etude launch --quote` rent nothing; a report reads the job
store directly. To isolate local fixture runs from `~/.etude`, give them their
own home: `ETUDE_HOME=$(mktemp -d) uv run etude ...`.

When a provider declines to make a machine, a launch fails with the provider's
words and records no run. A queued run keeps the reason in `etude status` and
asks again no sooner than a minute later; refusals spend none of its attempts.
`etude wait` returns once the selected runs have finished and the machines
rented for them are deleted, so `launch`, `wait`, `launch` needs nothing in
between. `uv run etude fetch RUN FILE DIRECTORY` copies one file a run kept,
checked against its recorded digest, and lists the names that exist when
`FILE` is not one of them.
Raw results live in the artifact store, not in git; `experiments/data.manifest.json`
records each file's digest ([data](../experiments/README.md#data)).

## How a claim gets made

The full rules are in [how we measure](../manabot/RESEARCH.md#how-we-measure)
and the [experiment discipline](../experiments/README.md#discipline). These
matter most on day one:

- **Three kinds of progress are easy to confuse.** Optimization progress
  (loss, KL, entropy), relative progress (wins against the latest opponent)
  and durable progress (strength across held-out opponents). The first two can
  improve while the third gets worse.
- **Exploratory is the default.** Calibration, throughput, capacity and pilot
  runs, and anything run to make later work possible, need no prediction. Their
  reports say what was learned, under the word "Exploratory", and their numbers
  are not cited as findings.
- **A finding asks first.** A result that will be cited as a claim about a
  method or about playing strength (in the README's "What we know", the
  research program or the paper) opens its report with one paragraph committed
  before any scored run: the question, what will be measured and against
  what, the strongest confound and a cost cap. An expectation of the outcome
  may be written there too, as an expectation. What that paragraph never
  holds is a verdict: no number chosen before the data decides whether the
  result is a win. A threshold set in advance is a guess dressed as a rule,
  and it has turned clear results into "rejected" and "unresolved". The
  decision is made after reading the result
  ([from a result to a decision](#from-a-result-to-a-decision)).
- **The freeze is the commit and the run ID.** A change that keeps the question
  is a dated line in the report, not a new protocol. Cost is the launcher's
  number for the run.
- **Seeds are the unit of evidence for a method.** Many games from one
  training run don't replace independent training runs. Three seeds are three
  data points.
- **Games are paired.** Candidates play the same deals, with both decks and
  both seats, which removes a large source of variance
  ([evaluation](evaluation.md#one-deal)).
- **Results line up only when the measurement matches.** See
  [comparing measurements across revisions](evaluation.md#comparing-measurements-across-revisions).
- **Refutations stay on the record,** dated and never silently edited.

## From a result to a decision

A report does not trigger a decision; a person makes one with the report in
hand. The report's job is to make that easy:

- **Lead with the plain answer:** the effect, its uncertainty and what it
  means for the question.
- **Make the best guess from full context, not against a bar.** Often the
  control is no more established than the trial. Weigh effect and uncertainty
  together with memory, speed, scaling ceiling, maintenance cost, and theory,
  and say where the advantage appears and disappears (batch size, width,
  device, phase). Examples: Transformer vs. packed GRU (`52.25%`
  `[50.00, 54.49]`, `2.1` vs. `13.5 GiB` VRAM, higher ceiling) → pick
  Transformer; actor-only filtering (`+3.33 pp` `[−4.33, +11.33]` at
  `1.45×` wall time) → keep opt-in; `card_frames` at `w160l8` (`46.7%` /
  `47.5%` plus prep cost) → leave off.
- **Separate what the numbers support from what they do not:** one host, a
  replayed update, a noise floor measured from a repeat run, how many seeds.
- **Bring a recommendation for final approval,** with the reasoning and what
  would change it — never default to the control only because a high bar was
  missed. Adopt, keep as a switch, drop, and measure more are all legitimate
  outcomes, and inconclusive is a result.

- **Adopt wins in the default.** Change the shared configuration when every
  recipe can inherit the improvement. For a gain specific to a workload or
  backend, update the default for that regime. To reproduce a historical
  recipe, check out the commit that ran it.

What stays fixed after the run is the evidence, not the reading of it. Source,
decks, seeds, bounds and retained data are never changed to fit a conclusion,
and refutations stay on the record, dated.

## Experiment ledger

Before proposing a trial, check the lever's current verdict and the regime it
was tested in. To find rejected and deferred levers in the
[experiment ledger](../experiments/ledger.tsv), run

```sh
rg '\t(rejected|deferred)\t' experiments/ledger.tsv | cut -f2,4,6
```

For example, `collection-tail-graphs` records the small-batch L4 CUDA Graphs
result, and `torch-compile-forward` records the adoption of Inductor after the
256-row minibatch comparison.

Each tab-separated row has seven columns: `date`, `id`, `area`, `verdict`,
`lever`, `effect`, and `report`.

- **One row per lever.** Could someone propose doing the opposite? Keep
  standalone measurements and milestones in their reports. Append new levers
  at the bottom. When later evidence changes a lever's current standing,
  keep its ID and update the row's date (`YYYY-MM-DD`), verdict, effect, and
  report. Git history keeps earlier verdicts. Give each distinct lever in a
  multi-arm report its own row.
- **`area`** is one of `perf`, `training`, `arch`, `eval`, `belief` or `engine`.
- **`verdict`:** `promoted` (integrated into the default), `kept` (retained as
  an opt-in switch), `rejected` (not adopted), `inconclusive` (evidence did not
  settle the question), or `deferred` (measured win not yet integrated into the
  default). Never record `exploratory` or `unrun` as verdicts: exploratory is a
  run class, and an unrun protocol taught nothing.
- **Name the regime on `rejected` and `inconclusive` rows.** State the model
  width, precision, hardware, or training stage in `effect` so a later change in
  regime makes it obvious whether a lever is worth retesting. Fold cost into
  `effect` where it matters. When a lever is promoted at a measured cost,
  open `effect` with what the adoption bought.
- **`report`** points to a repository path (`experiments/reports/...`) or to
  an open pull request (`PR #<n>`).

For the settings each TLA recipe adopted, its frozen controls and its guards,
see the [recipe promotion history](../manabot/recipes/tla_trophy.md).

## A worked example

[exp-04](../experiments/reports/exp-04-potential-shaping.md) is from an earlier world,
so read it for its shape rather than its numbers. The project believed that
shaped rewards (pay per land, creature and damage) sped up learning, and an
earlier run had shown those rewards training agents into cast-everything play.
The question was whether a policy-invariant form of shaping would learn without
that fingerprint. The expectation going in was written down:

> E2c reaches ≥90% of E2b's win-vs-random while holding instants
> significantly longer. […]

The prediction held, and an addendum overturned the premise anyway: a
terminal-only control matched the potential-shaped arm and beat pay-per-event
shaping by about 14 points, so the shaping the project had been paying for was
buying nothing. Reward in every recipe since has been win, loss or draw and
nothing else. The report records the question, the prediction, the method, the
results, what they supported and the caveats, in that order, which is
the shape reports here aim for.

## Failures worth reading

Refuted ideas teach faster than wins, and these stay on the record. Most come
from an earlier world, so read them for the reasoning, not the numbers.

| What we believed | What happened | Lesson |
| --- | --- | --- |
| Shaped rewards speed up learning | Terminal reward matched potential shaping and beat pay-per-event shaping by about 14 points ([exp-04](../experiments/reports/exp-04-potential-shaping.md)) | Test the obvious helper |
| Expert iteration compounds | Round 1 lost 74–26 to round 0 ([exp-07](../experiments/reports/exp-07-expert-iteration.md)) | Distillation doesn't improve a weak teacher |
| Win rate measures competence | A strong-looking search pilot couldn't play a control deck ([exp-09](../experiments/reports/exp-09-control-competency.md)) | Test specific skills, not just outcomes |
| Matchup tables measure the decks | A four-card swap moved a matchup by 55 points ([exp-08b](../experiments/reports/exp-08b-ancestral-dose.md)) | The pilot and the cards are confounded |
| An N-game evaluation played N deals | A seed bug made every game replay one deal ([F1](../paper/understanding.md)) | Check the instrument before the result. Seat-advantage claims built on it were retracted. |
| A borrowed technique helps by default | Actor-only filtering: +3.33 points, interval [−4.33, +11.33], at 1.45× wall time ([technique screen](../experiments/reports/ataraxos-technique-screen.md)) | Keep it as a switch; promote only on evidence |

## Declaring a comparison

An experiment file keeps its explicit `train(config)`, `training_jobs()`,
`eval_jobs(state)` and `report()` functions. Training is an ordinary function that calls a loop;
Etude supplies its run directory, seed, saved state, stopping, tracking and retry. `training_jobs()`
returns `etude.jobs.TrainingJob(name=..., train=train, config=..., smoke=...)` values.
Put each arm in that declaration under its own job name, with its hours and dollar cap, and its
training seeds in `seeds=`; a config has no seed. Evaluation and reports continue to read the recorded checkpoints.

For example, `experiments/elemental.py` launches the current Elemental recipe
and evaluates its checkpoints on the existing paired-deal grid. A local run
calls the same function:

```bash
uv run etude train manabot/recipes/elemental.py
uv run etude train manabot/recipes/elemental.py --resume
```

The first command starts the seed-0 run `elemental`; the second
is another attempt of that run from its last saved state. `--resume
--until updates=N` takes the same run to a later target, and `etude continue`
starts a child of a launched run from its state; neither changes the recipe's settings. See [training](training.md#recovery) for the guarantees and limits.

The nightly baseline runs `manabot/recipes/baseline.py` with `etude train` and
then calls `evaluate(config, directory)` on that run's `out`. Evaluation compares the initial and final raw
checkpoints on the same four deck/seat legs per deal, runs the existing native
choice inspection, and writes `learning.json` for aggregation across training
seeds. Training time and evaluation time remain separate.

Each self-play run records its resolved model, observation and learning settings,
including defaults. Fetch its initial config using the stored Etude address.
Each attempt also records its settings, target and input references. See the
[run record](training.md#run-record) for how to fetch and verify those inputs.

```sh
uv run etude fetch EXPERIMENT/JOB@SEED runs/EXPERIMENT/JOB@SEED/_training/config.json .
```

### Retained comparisons

Comparisons declared as `manabot.experiment.config.Experiment` snapshots
resolved into saved regimes; neither the declarations nor their receipts are
read on main. [Saved regimes](training.md#saved-regimes) names the revision
that reads and runs them. Use an experiment's recorded revision and lock to
reproduce it; do not translate its schedules or recovery contracts silently.

A new recipe fixes its learning horizon before launch and leaves the stopping
target to Etude. To size that horizon from an earlier run, read its updates
and training seconds from its Etude clocks. Equal updates do not imply equal
transitions, exposures or dollars.

## The standing TLA recipe

The standing TLA trophy recipe, `tla-v4`, trains a Scene `W384L12_P6` policy
(`width=384`, `heads=6`, `depth=12`, `program_depth=6`, `mlp_mult=4`,
`encoder="transformer"`, `card_frames=False`, `backbone="rmsnorm_swiglu"`,
validated by `validate_training_head_width`), exporting EMA weights
(`checkpoint_weights="ema"`, using `DampedPolicyLearning` defaults `ema=0.99`
and `ema_warmup=True`), with `combat_probe_every=0`, one epoch of 256-row
packed minibatches, `decisions=DecisionSettings(max_actions=64, action_overflow="first-legal")`,
and a 4,000-update learning schedule. `W256L12_P6` is the smaller standing
Scene preset (`width=256`, `heads=4`, `depth=12`, `program_depth=6`,
`backbone="rmsnorm_swiglu"`). Training uses `bf16` on CUDA, and `float32` on
CPU and MPS. [Recipe](../manabot/recipes/tla_trophy.py)

```python
from manabot.recipes import tla_trophy

config = tla_trophy.smoke_config()
standing = tla_trophy.settings(config)
print(
    standing.scene == tla_trophy.W384L12_P6,
    standing.model,
    standing.observation,
    standing.decisions.max_actions,
    standing.checkpoint_weights,
    tla_trophy.training_resources(standing.scene).vram_gb,
)
# True None None 64 ema 16

smaller = tla_trophy.settings(config, scene=tla_trophy.W256L12_P6)
print(tla_trophy.training_resources(smaller.scene).vram_gb)
# 10
```

Passing `scene=None` retains the deprecated `tla-v3` v11 path
(`stabilized_w384l8()`, `ObservationConfig`, `checkpoint_weights="raw"`,
untouched `combat_probe_every`) with a `DeprecationWarning` for reproducing
recorded `0.3.x` experiments.

The cohort module defines the presets, frozen controls and anchors. The
recipe promotion history links each recipe to its evidence and comparison
version. Look up that version for the pinned runs, source revisions, heuristic
versions and combat saturation ceilings.
[Cohorts](../manabot/recipes/tla_trophy_cohort.py) · [Recipe promotion history](../manabot/recipes/tla_trophy.md)

The trial chooses its comparison. The template selects `tla-v2`, which has
`MEDIUM` controls (`w160l8`, two epochs, QK-RMSNorm and logit z-loss disabled,
ending at `u400`) and the retained `tla-v1` `LARGE` baseline (`w160l8`, ending
at `u2000`). A candidate-only trial compares its full recipe with those
controls. They trained before `tla-v2` raised `max_facts` from 512 to 2,048.

The evaluation environment fingerprints the deal worker, vector arena,
scoring code, native rules sources, policy catalog binding and its learning
schema, loaded card catalog, and pool snapshot.
Report edits leave that identity stable. Extend scored trials from their
recorded revision.
[Deal worker](../manabot/eval/tla_trophy_deals.py) · [Pool and deck helpers](../manabot/recipes/tla_trophy_pools.py)

### Running a trial

Copy the template to `experiments/<name>.py` and set `NAME` and `PRESET`.
Keep `COMPARISON = "tla-v2"` as a literal to pin the opponents used by
`eval_jobs` and `control_report` across recipe promotions. Replace the
template's `epochs=2` field and its `settings()` override with the change you
want to test. To isolate one factor, add a baseline with the same workload
and other settings to `training_jobs()` and compare the jobs head to head.
[Trial template](../experiments/tla_trial_template.py)

Fresh runs use the standing recipe from the launch revision. To rerun an
earlier recipe, launch from its recorded revision or continue its Etude run.

Check the copied file offline. The template shows two candidate runs.

```sh
uv run etude check experiments/tla_trial_template.py
```

```text
experiments/tla_trial_template.py: ok, as a first launch sees it (no stored runs)
training  2 runs, up to 88 machine-hours, $12.00
  tla_trial_template/epochs-2@40901  max_hours 44  max_usd 6.00
  tla_trial_template/epochs-2@40902  max_hours 44  max_usd 6.00
next: etude run experiments/tla_trial_template.py
GPU quote: etude run experiments/tla_trial_template.py --gpu NAME --quote
```

Set the experiment's spending ceiling, quote and launch training, play the
evaluations locally, and open the report. Training rents `colab-l4-s2`, which
packs both `MEDIUM` seeds onto one 2-slot Colab L4 as the controls trained.
The equal-time objective requires this machine class and packing. To play the
evaluations on rented machines, run `etude launch` again on the same file.

```sh
uv run etude limit set <name> --max-usd 25
uv run etude launch experiments/<name>.py --revision COMMIT \
  --rent colab-l4-s2 --source r2://manabot/jobs --quote
uv run etude launch experiments/<name>.py --revision COMMIT \
  --rent colab-l4-s2 --source r2://manabot/jobs
uv run etude eval experiments/<name>.py --source r2://manabot/jobs
uv run etude report experiments/<name>.py --source r2://manabot/jobs --open
```

`uv run etude smoke experiments/<name>.py` trains one update on this computer,
plays the heuristic family against it and draws the report, spending nothing.
Its checkpoints sit on no control grid, so it never loads a control pin. Until
a candidate's endpoint deals are played, the report opens with one note per
unplayed per-deal seating (about 320 for a fresh trial); the curves follow
below them.

`tla_trophy.training_job` fills the preset's seeds, caps, thread environment
variables, corpus input, machine setup and extras. It checks that
`config.updates` and `config.checkpoint_every` match the preset. Override
`seeds` only for multi-seed release-candidate verification.

| Standing builder / helper | VRAM (GiB) | Host RAM (GiB) | vCPUs |
|---|---:|---:|---:|
| `tla_trophy.training_resources(W384L12_P6)` | 16 | 9 | 2 |
| `tla_trophy.training_resources(W256L12_P6)` / `DEFAULT_TRAINING_RESOURCES` (`scene=None`) | 10 | 9 | 2 |
| `control_evaluations` | 6 | 6 | 6 |

Pass `resources=tla_trophy.training_resources(scene)` so GPU reservations match
the chosen Scene width (under the default execution caps, `w384l12` peaks at
14.4 GiB allocated CUDA memory and `w256l12` at 8.5 GiB;
[execution budgets](training-loop.md#execution-budgets-and-micro-batching)).
At 16 GiB VRAM (`W384L12_P6`), a 96 GiB RTX PRO 6000 fits up to six runs and a
48 GiB L40S fits three; at 10 GiB (`W256L12_P6` or v11), a 16-vCPU RTX PRO
6000 fits six runs with 64 GiB of host RAM or eight with 128 GiB, and an L40S
fits four. The evaluation share allows up to two CUDA workers. Both builders
accept `resources=Resources(...)` to change placement independently of the run
config and resume identity. Use `resources=None` to reserve a whole machine for
an isolated timing probe.

### Presets

| Preset | Updates | Checkpoint every | Seeds | Cap / run | Max attempts | Use |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `SMALL` | 10 | 10 | `40902` | 1 h / $0.50 | 1 | Throughput and numerics only; no `eval_jobs`, no learning claim |
| `MEDIUM` | 800 | 100 | `40901`, `40902` | 44 h / $6.00 | 8 | Exploratory screens |
| `LARGE` | 4,000 | 200 | `40902` | 140 h / $18.00 | 16 | Long-horizon verification |

Every equal-time chart qualifies the comparison as valid only under matching
training conditions, including machine class and process packing. For example,
the default solo `LARGE` candidate and the retained two-slot control yield a
diagnostic reading.

All three presets share `IterationSchedule(steps=LARGE.updates, reference_steps=10_000)`
(`steps=4000`), so `SMALL` and `MEDIUM` follow the exact rate trajectory of
`LARGE`: LR stays at `1e-4` through `u800` (`tau=0.01023`) and reaches the
terminal rate (`lr=1.99e-5`, `tau=0.00631`) at `u4000`.

For a shorter screen that does not need to train from scratch, fork with warm
Adam state from a mature champion's `out/policies/NNNNNNNN-learner.safetensors`
milestone via `SelfPlay.pretrained`, paired with a matched control arm forked
from the same milestone. A fork restarts its update count — and therefore its
LR and `tau` schedule — at zero; hold the parent's rates from
`base.learning.rates(fork_update + 1)` on every arm when testing late-stage
behavior ([reuse a published policy](training.md#reuse-a-published-policy)).

A `SMALL` bench omits `eval_jobs` and uses `tla_trophy.report()`.
`control_evaluations` and `control_report` require a comparison version.
They raise `ValueError` at declaration time for `SMALL` or an unknown version.

### Evaluations against the frozen cohort

Pass the declared `TrainingJob` to `control_evaluations(state, training=training,
preset=preset, version=version)`. It schedules four tournament families (names prefixed
`{version}-{preset}-{name}-`), loading every control and anchor checkpoint from
its pinned `r2://` URI and SHA-256 digest in `tla_trophy_cohort.py`:

1. **Heuristic.** The initial checkpoint and each save on the preset grid play 32 held-out deals
   against the v4 heuristic (`cef3a3206`). The last save at the preset's final
   update adds deals 33–160.
2. **Equal active time (the objective).** Pair each candidate save with the
   nearest pin by `training_seconds` in each control run. Every pair must be
   within 15% of the longer time. Eligible saves every
   `2 * preset.checkpoint_every` updates play deals 1–32. The endpoint plays
   deals 1–160 even off that stride. Choose the eligible save nearest the
   shorter of the candidate's final active time and the controls' mean final
   active time. Ties go to the earlier save. During training this choice
   settles when a later save passes the control end and is no closer than the
   previous eligible save.
3. **Equal updates.** Candidate saves play 32 deals against each control with
   a pin at the same update on the progress stride. For each control, the last
   save at the highest update shared by its pins and the preset's checkpoint
   grid plays 160 deals, including when this update falls off the stride.
   Each deal crosses both decks and seats in four legs.
4. **Anchors.** The last save at the preset's final update plays deals
   161–192 against each anchor. This range keeps the tournament distinct when
   an anchor also serves as a control. Both frozen cohorts use the champion
   `tla_trophies_colab_500k_v2/w160l8@40902` at `u2000`.

The following endpoints apply to a completed `tla-v4` (or `tla-v3`) trial against `tla-v2`.
The equal-time examples use the measured candidate paces on the named hosts.

| Reading | Deals | `MEDIUM` (800 updates) | `LARGE` (4,000 updates) |
| --- | ---: | --- | --- |
| Equal active time | 160 | Nearest 8.85 h. At 116.7 s/update on a two-slot L4, candidate `u300` vs control `u400`. At 72.8 s/update on a four-slot L40S, `u400` vs `u350`. | Nearest 57.5 h. At control pace, `u2000` vs `u2000`. |
| Equal updates | 160 | `u400` vs `u400` | `u2000` vs `u2000` |
| Heuristic (with top-up) | 160 | `u800` vs `native-v4` | `u4000` vs `native-v4` |
| Anchors | 32 | `u800` vs `w160l8@u2000` | `u4000` vs `w160l8@u2000` |

Each declared seed plays every scheduled deal when it has one learner root
with the declared job name and recorded training config. The launch preset
sets the default seeds. Etude joins continuations to their original learner
root. If two compatible independent attempts share a seed, evaluation skips
that seed and keeps its existing match records. A smoke store can use the
declared smoke config. When both configs are present, evaluation uses the full
training config. The comparison supplies its control roster, and the evaluator
pairs checkpoints by updates or active training time. Control and anchor
checkpoints are unplaced opponents.
All four families seat candidates through a `CheckpointSlot()`. Equal time
groups candidates by control pin in one tournament for deals 1–32 and, where
an endpoint uses that pin, a second for deals 33–160. A tournament can hold
candidates at different updates.
Equal updates and equal time use `head_to_head` over fixed per-deal seating
names (`{version}-{preset}-{name}-equal-updates-deal-1` through `-deal-160`,
with `equal-time` for the other family), so each candidate checkpoint's score
is pooled across its paired controls. Etude's report
draws that pooled score without an interval when a checkpoint meets more than
one control. For a promotion finding, use the complete endpoint deals below
and keep all four legs together when estimating uncertainty. Each family
carries one fixed tag (`{version}-{preset}-{name}-equal-time` and so on). The
equal-time tournament name identifies the control pin. The checkpoint records
and cohort pins give the updates and training times. The evaluator declares
equal time first, and Etude stores matches shared by both families once under
equal time. Both panels read those shared results by match identity, even if
the archive has no equal-update tournament record. Gaps for scheduled
checkpoint pairs mean matches are still unplayed.

Each evaluation job gets its own cap with a startup allowance. Jobs that
offer more than 32 deals per checkpoint or more than 128 deals across all
their checkpoints get 1.0 h and USD 1.30. Other jobs get 0.5 h and USD 0.65.
Etude adds the caps of grouped jobs for a full pass. Against frozen `tla-v1`
controls, two-seed `MEDIUM` (`u100..u800`) fixtures declare 13 evaluation jobs
at control speed and 16 at 1.5× control speed. Evaluation caps are USD 12.35
and USD 14.30 respectively, or USD 24.35 and USD 26.30 with the two training
caps (USD 12.00). Seeds sharing a pin share its job. Different paces can use
more pins, and delivered matches reduce the work on subsequent passes. With
three `MEDIUM` seeds sharing the control-speed pins, the full pass totals
USD 30.35 (USD 12.35 evaluation plus USD 18.00 training). The one-seed `LARGE`
(`u200..u4000`) fixture at control speed declares 14 evaluation jobs
(USD 11.70) and totals USD 29.70 with training (USD 18.00).

`control_report(name, preset, version=version)` draws those curves and overlays
training panels (combat saturation, RSS, peak VRAM when logged, pace, loss)
from the control jobs with `Report.include`. The overlay selects whole Etude
jobs, not pinned runs: a seed later added to a control job appears in those
panels even though no comparison seats it. Read guards from the pinned control
runs (`ControlRun.experiment` / `ControlRun.run`). The heuristic panel adds
source-tournament context from the experiments and tournaments that scored a
control against the current heuristic. It draws all scored seeds in the selected
tournaments, including any seed outside the frozen cohort. The panel names
controls without compatible evaluation records. The trial reserves its own
heuristic and endpoint tournament names. Among included sources that share a
remaining name, the first declared source supplies the curve for that
tournament. The chart title lists each omitted experiment and tournament.
Register each archived tournament once with its evaluated job, heuristic
version, and inference precision. The report includes that job to place the
tournament's scores. Control runs reference the entry by experiment and tournament.
Standing trials score in `float32`. The `tla-v2` `MEDIUM` controls were scored
against `native-v4` in `bf16`, so the chart title names both precisions. The
shared `LARGE` control and the `tla-v1` `MEDIUM` controls were scored against
`native-v3` in `float32`.

Each trial file declares one preset, and `control_report` draws one preset.
To follow a `MEDIUM` screen through `u4000`, branch from the revision that
launched it, add a new experiment file there (for example
`experiments/<name>_large.py`) with `PRESET = LARGE`, commit it and launch that
commit with `--revision`, leaving the finished `MEDIUM` file untouched. The
launch revision supplies the whole source tree, so a file copied into today's
checkout would train today's recipe. Evaluate and report an existing scored
trial from its recorded checkout to use its original evaluator environment.
New standing trials verify the corpus against its pinned SHA-256 and resolve
each deal by position in the held-out split. If either selected pool contains
unsupported cards, the match reports the pool ID and card names. Other deals
keep their assigned pools. The environment records the scoring sources and
card catalog. Each completed match stores the loaded engine fingerprint and
the policy's inference backend and device.
Budget roughly USD 3.50–4.50 for retraining the first 800 updates. Evaluation
starts at the first checkpoint on the `LARGE` grid, and a failed run can still
have an equal-time overlap endpoint.

Use `etude continue` to carry an interrupted run to its preset's endpoint.
Checkpoints along that learner line remain eligible for evaluation. Each
evaluation call takes checkpoints from one Etude job and policy role.

### Objective and guards

- **Objective.** Held-out head-to-head score against the frozen `tla-vN`
  controls at **equal active L4 hours**, read at each seed's overlap endpoint
  and pooled over seeds and deals. Include the equal-update score beside it in
  the written report. Name the comparison and its opponents, and state what
  the matchup measures. Candidate and controls must train on the same machine
  class (2-slot Colab L4) with matching process packing. If those conditions
  differ, mark the equal-time result void in the experiment's written report.
  Etude still plots the scheduled comparisons.
- **Endpoint results.** Use `endpoint_results()` for the score, deal coverage
  and execution receipts. Pass the same declared training job used for
  scheduling. Its launch name, recorded config and seeds select learner lines.
  The preset supplies the checkpoint grid and horizon. Each family has
  one row per declared seed and frozen control run. A row with no endpoint
  has empty `candidate`, `control_pin` and `deals` fields and gives the reason
  in `missing`. The reasons cover a missing training line, a line with no
  saved checkpoint, a missing save at the last shared update or a control
  with no shared update
  (`no-final-update`), training still in progress before passing the control
  end (`training-in-progress` for equal time), and an ended line with no
  time-comparable checkpoint. An `ambiguous-training-line` row lists the
  compatible independent learner roots in `competing_lines`.
  Continuing a run can fill an existing row. Its control run stays the same.
  The readout uses Etude's supplying run for each match, including matches reused across tournament families. A
  delivered match contributes to the score only when all four crossed legs
  have valid scores. The curves in the Etude page show progress
  and can include scores from incomplete deals. Record `scheduled`,
  `delivered` and `complete` for each pair. For each scored deal, report the
  backend and device from `deal.execution` and the precision from
  `deal.match.config` (`float32` when omitted). A strength finding uses one
  known backend/device target or cites a parity check covering the targets and
  compared policies. Treat mixed targets without that check, or missing
  backend or device receipts, as diagnostic.
- **Guards.** Verification claims require every guard to hold.
  - `numerical/rejected_steps == 0` and `numerical/nonfinite_count == 0` over
    the full run.
  - Combat-probe saturation averaged over the candidate's final 50 updates
    (`u751–800` for `MEDIUM`, `u3951–4000` for `LARGE`) no higher than the
    cohort's ceiling, read separately for `combat/attack/saturated` and
    `combat/block/saturated` (`tla-v4` Scene runs set `combat_probe_every=0` by
    default, so this guard applies when combat probes are enabled). Until a
    newer control cohort sets full-horizon baselines, both presets keep the
    worst `MEDIUM` control seed's `u351–400` means as their ceiling (`tla-v1`:
    15.1% attack and 11.1% block; `tla-v2`: 9.3% attack and 4.6% block).
  - Memory fits two concurrent processes on one Colab L4: per-process
    `coordinates/rss_bytes` at most 24 GiB and allocator-reserved peak VRAM
    (`coordinates/vram_peak_bytes`, excluding the per-process CUDA context)
    at most 11 GiB. Use the maximum of each metric in the run's update rows.
    Do not substitute peak CUDA allocated memory for allocator-reserved peak
    VRAM across workloads.
    [Reading peak VRAM](training.md#peak-vram)
  - Pre-step `behavior_log_ratio_*` checked on update rows: keep
    `behavior_log_ratio_selected_abs_max` below the `0.2` clip bound and report
    all-action `behavior_log_ratio_abs_max` and `behavior_log_ratio_abs_mean`
    beside the promotion history's reference range.

#### Read and recover endpoint deals

From the trial's recorded scoring revision, read both endpoint families with
`uv run --extra artifacts --extra evaluation python`. Use a run store that
contains the trial's training and evaluation records. For an R2 source, run
the interpreter with the same credentials as Etude.

```python
from pathlib import Path

from etude.experiment import observe

from experiments.tla_trial_template import COMPARISON, PRESET, training_jobs
from manabot.eval.tla_control import endpoint_results

source = Path("path/to/runs")
state = observe(source, "tla_trial_template")
(training,) = training_jobs()
endpoints = {}
for family in ("equal-time", "equal-updates"):
    endpoints[family] = endpoint_results(
        state, training=training, preset=PRESET, version=COMPARISON,
        family=family, source=source,
    )
    for pair in endpoints[family]:
        print(
            family, pair.seed, f"{pair.control.experiment}/{pair.control.run}",
            pair.candidate.key if pair.candidate else pair.missing,
            pair.competing_lines,
            pair.control_pin.name if pair.control_pin else None,
            pair.complete, pair.delivered, pair.scheduled, pair.score,
        )
```

A deal with a supplying `run` and no `score` has incomplete evidence.
Inspect that run's `plays` rows for `deal.match.key` to see which leg failed.
Once the cause is resolved, replay the whole deal from the original scoring
revision using `deal.match`. Its checkpoint pins, corpus positions and seed
are already set. Verify that `pair.environment` matches the trial's stored
Etude declaration. Etude's ordinary eval pass skips delivered matches, so
use an explicit match in a fresh eval run. Set `ETUDE_OUTPUT_DIR` to an
existing directory to retain replay diagnostics.

```python
from etude.eval.tournament import evaluating

from manabot.eval.tla_trophy_deals import play_batch

pair, deal = next(
    (pair, deal)
    for pair in endpoints["equal-time"]
    for deal in pair.deals
    if deal.run is not None and deal.score is None
)
with evaluating(
    pair.environment, experiment=state.experiment, matches=[deal.match],
    directory=source, run="endpoint-recovery-01",
) as recovery:
    recovery.play_batch(play_batch)
```

For an R2 store, use a local `directory` and pass the writable archive as
`storages=(storage_from_uri(source),)` using `etude.storage.storage_from_uri`.
The original partial delivery remains available. Reread the endpoint to
confirm the new supplying run and that all four legs now score.

### Promotion, top-up, and pruning

- **Screen, then verify.** The exploratory/finding distinction above applies
  unchanged:
  - A `MEDIUM` trial is **exploratory**. If its pooled equal-time interval
    excludes 50% in its favour, it loses on no individual seed (seeds are the
    unit of evidence), and every guard holds, the change joins `tla-v(N+1)-rc`.
  - Verified promotion is a **finding** with its committed paragraph before
    scoring.
    Train `tla-v(N+1)-rc`—the stack of every joined change—fresh at `MEDIUM` on
    3 seeds (`training_job(..., seeds=...)`) and once at `LARGE`, in one
    experiment file per preset. When the rc clears the objective and every
    guard against the selected comparison, use the verification runs as the
    controls for a new comparison version. If fewer than three `MEDIUM` seeds
    finished, top up to 3–5 in the same PR.
- **Direct promotion with retained controls.** A promotion can also proceed
  from exploratory evidence, as `tla-v3` did after the `w384l8` scaling and
  stabilizer studies. The promotion PR bumps `RECIPE_VERSION` and names the
  retained comparison in the promotion history. Record the supporting evidence and the
  pending head-to-head and full-run guard measurements alongside the decision.
  Fill in those readings when dedicated runs finish. Cite each supporting
  observation with its metric and workload.
- **Comparison versions are immutable.** Register each `Cohort` once in
  `COHORTS` keyed by `Cohort.version`, and never replace a version's control
  pins in place once any report uses that version. `control_report()` selects
  equal-update and equal-time matches by per-deal seating names
  (`{version}-{preset}-{name}-equal-updates-deal-N`) across tournaments, so
  swapping pins under an existing version mixes old and new opponents into the
  same curve. When fresh controls complete for a directly promoted recipe, pin
  them under a new comparison version and add its row to the comparison table.
- **Reading control pins.** To transcribe a completed verification or top-up
  run's checkpoints (URIs, SHA-256 digests, byte sizes, and `training_seconds`)
  into `manabot/recipes/tla_trophy_cohort.py`, run:

  ```sh
  doppler run -p manabot -c prd -- \
    uv run --extra artifacts python -m manabot.recipes.tla_trophy_cohort \
    r2://manabot/jobs EXPERIMENT RUN
  ```

  Register each tournament that scored the run once in `HEURISTIC_ARCHIVE`
  with its evaluated job, heuristic version, and inference precision. Reference it by
  `(experiment, tournament)` in `ControlRun.heuristic_tournaments`.

- **A promotion PR** updates the settings and `RECIPE_VERSION` in
  `manabot/recipes/tla_trophy.py`. Add the recipe row, guard status and notes
  to the promotion history. When the PR pins new controls, add the new `Cohort` entry
  and comparison row. [Recipe promotion history](../manabot/recipes/tla_trophy.md)
- **Architecture.** `tla-v1` keeps the incumbent's eight 20-wide attention
  heads so its settings equal the pinned controls'. Any trial or promotion that
  chooses a new architecture validates head-width alignment — `validate_training_head_width`
  for Scene (`tla-v4`: `W384L12_P6` `6×64`, `W256L12_P6` `4×64`), and
  `validate_training_model` for v11 (`tla-v2` `5×32`, `tla-v3` `6×64`;
  [training](training.md)).
- **Freeze the trial.** Fix the comparison, preset, guards, tolerance, deal set,
  and `manabot/eval/tla_control.py` before a trial runs. Keep every seed and
  checkpoint after scoring. `SMALL` supports throughput and numerics checks.
  Change the standing recipe in a promotion PR. Fresh controls can get their
  own comparison version while the standing recipe stays the same.
- **Pruning.** Every 3–5 versions, run a `MEDIUM` leave-one-out pass removing
  each accumulated change in turn from the current recipe. Any change whose
  removal does not lose is dropped in its own promotion PR.

## Writing a report

Write every report for a peer researcher catching up on what we tried and what changed—not as a pre-registration compliance sheet. As a rough guide (not a rigid template), answer:

- What was this experiment trying to learn?
- What were the main results (effects, uncertainty, and cost)?
- Beyond the numbers, how did gameplay or model behavior change?
- Why did what worked work, and why did what failed fail?
- What do we recommend going forward, and what would make us revisit?

Avoid opening with procedural boilerplate ("Frozen u400 prediction", commit hashes, or run IDs); keep provenance in an appendix or collapsed `Snippet`. Put up to **one hero figure** (`Report.lead`) with a plain caption at the top before deeper prose, and splice supporting interactive charts into the Markdown via `markdown_file("reports/<name>.md", slots={...})`.

### Report tiers (experiments, digests, milestones)

Following Marin's hierarchy of individual research notes, experiment digests, and model retrospectives, every `Report` declares its `tier`:

| Tier | Role | Lineage |
| --- | --- | --- |
| `experiment` (default) | One ablation, screen, benchmark, or probe | Automatically linked back (`Part of`) to any digest or milestone that cites it |
| `digest` | Batch synthesis combining related experiments (for example, *Scene Architecture Digest* or *Imperfect-Information Search Digest*) | Declares `sources=("exp_a", "exp_b", ...)` plus `Include(...)` for combined live charts |
| `milestone` | Era retrospective summarizing multiple digests into the current state of play (for example, *From Elemental to Full-Set TLA*) | Declares `sources=("digest_a", "digest_b", ...)` |

Query published reports, tiers, and revisit triggers directly from Etude Server:

```sh
uv run etude reports --tier digest
uv run etude reports --revisit "value head" --verdict rejected --json
uv run etude publish notebook experiments/tla_scene_encoder_2x2.py --repo loopflowstudio/manabot-notebooks
```

An experiment's `report()` returns an Etude `Report`. Build it from
`manabot.training.report`, which knows how manabot jobs are named and which
comparisons a training study asks, beside `PERF` and `ML` from
`manabot.training.panels` (or `self_play_report()` for a recipe or training-only
file with no evaluations of its own), and add editorial metadata (`title`,
`summary`, `tier`, `verdict`, `tags`, `revisit`, `lead`, `body`) plus what is
specific to the experiment. The frontier study's report is four questions:

```python
from etude.report import Report, Score
from manabot.training.panels import ML, PERF
from manabot.training.report import (
    against_earlier_self,
    against_fixed,
    head_to_head,
    job_labels,
)


def report() -> Report:
    small, large = (job.name for job in training_jobs())
    return Report(
        score=Score(table="games", value="score", reference=0.5, unit="games"),
        clock="updates",
        labels=job_labels({small: ("Small", MODELS[SMALL]), large: ("Large", MODELS[LARGE])}),
        evals=(
            against_earlier_self(
                "Model vs itself at half training time",
                tags=tuple(f"half-training-{label}" for label in SIZES),
            ),
            against_fixed(
                "Model vs heuristic",
                tags=tuple(f"heuristic-{label}" for label in SIZES),
            ),
            head_to_head("Large vs Small at fixed training time", EQUAL_HOURS_SEATINGS),
            head_to_head("Large vs Small at fixed # updates", EQUAL_UPDATE_SEATINGS),
        ),
        perf=PERF,
        ml=ML,
    )
```

For an experiment whose evaluations were played from the same revision,
`uv run etude report <experiment file> --source r2://manabot/jobs --open`
draws it. A finished experiment's page is rebuilt from the revision that ran
it, or from a file with its `report()` and no `eval_jobs` over its own run prefixes:
`etude report` still calls `eval_jobs(state)`, and a seating derived from today's
source digest no longer agrees with the held runs. The page then draws the
tournament as its eval runs recorded it and says so in a note at the top
(`tournament_conflict`).

```sh
doppler run -p manabot -c prd -- \
  uv run etude report experiments/tla_frontier.py --source r2://manabot/jobs --out /tmp/tla-frontier
```

writes the frontier page from its 1,120 stored matches on any machine with
access to the bucket. Allow about half an hour: `r2://manabot/jobs` holds
several thousand runs, and a build reads each one's record. A report over a
local store takes seconds.

Over the frontier's retained evaluations, the page shows four charts under
Evals, scored from 0 to 1 with 0.5 drawn as even. The charts against the
model's earlier self and against the heuristic have a line for Small (width
64) and one for Large (width 160, 8 layers). The two Large vs Small charts, at
a fixed number of updates and at fixed training time, each show one line,
Large's score against Small at each of Large's checkpoints: above 0.5, Large is
stronger. Small has no line of its own there, since it would be the same games
read from the other seat. Fixed updates has ten points, from update 25 to 800,
and fixed training time eleven, ending at Large's final checkpoint. Hovering a
point reads like `0.66 · 95% interval 0.55–0.77 · 64 games · 16 matches`.
ML details open with each run's logged learning rate and policy damping.

| Helper | Draws |
| --- | --- |
| `job_labels(jobs)` | A display name per job: the size word you give, then the model's width, and its attention layers when they differ from the first job's. Small (width 64), Large (width 160, 8 layers). Etude appends each job's seed count. |
| `against_earlier_self(title, tags)` | Each checkpoint against an earlier checkpoint of its own job, a line per job. A point counts every such match its checkpoint sat in; a checkpoint that was also the earlier partner of a later one counts that role too, until Etude can score only the later side. |
| `against_fixed(title, tags)` | Each checkpoint against one fixed player, such as the heuristic, a line per job. The tags select the seatings that hold that player. |
| `head_to_head(title, seatings)` | Two jobs against each other, as one line: the first-seated job's score, drawn where its checkpoint stood. `seatings` are the names `eval_jobs(state)` gave the pairs, one per point, each played once. An empty sequence raises `ValueError`. |
| `behaviour_curves(*, matches=None)` | Eleven checkpoint play-rate curves against the heuristic (`behaviour` table, pooled by each measure's opportunities via per-curve `Score`), optionally filtered to `matches` (for example `Matches(tag="heuristic")`). |

Every helper returns an ordinary Etude panel, so a report mixes them with its
own `Curve`, `Matrix` or `Series` panels, and an experiment that needs a
different title or tag passes it rather than writing a new helper.
A schedule is drawn from what a run logged, not from its configuration: `ML`
holds `Series` charts of the `learning_rate` and `tau` each update recorded,
so a chart ends where its run did.
Equal training time is not yet an Etude clock: a fixed-time head-to-head is
drawn at the first-seated job's update, and the report's text gives each
pair's hours.

`head_to_head` selects by seating name because Etude draws a selection from
one seat only when every part of it is `Matches(seating=NAME)`. A tag is
always drawn per job, both seats, so a tagged head-to-head shows two lines
mirrored about 0.5. The names must be the recorded ones, character for
character, so the frontier formats them with the functions its `eval_jobs(state)`
schedule uses.

`report()` receives no state, so it cannot work out which pairs were played.
A finished experiment lists them in its file as a frozen record
(`EQUAL_UPDATE_SEATINGS` covers the ten updates both jobs reached); listing
every planned milestone instead would name pairs that were never played. A
name nothing holds does not fail the build. It is a note at the top of the page,

```text
A Curve panel names seating 'w160l8 u1200 vs w64 u1200', which nothing holds.
```

and the chart is missing that point: correct the name, or drop it if the pair
was never played. Renaming a seating in `eval_jobs(state)` changes its tournament
definition and the name reports select; the match keys still depend on the
players, groups, configs and game count. For a finished experiment, correct
the report selection and preserve the recorded seating names.

A seating can also follow a job without listing pairs: a `CheckpointSlot()`
first seat for each held checkpoint to fill and a relative second seat, such
as `Aligned(job=OTHER, clock="updates")` for the other job at the same update.
One name then covers every checkpoint. `Earlier` and `Fraction` seat a
checkpoint's own earlier self the same way. A bare slot or relative seat plays
its checkpoint as is. To compare different ways of playing one checkpoint
(sampling temperature, search), wrap the seat in a frozen record of the
experiment's own, such as `Sampled(over=CheckpointSlot(), temperature=0.5)`:
the record's type and fields are the player's identity, and results belong to
the whole player. `checkpoint_player(ref)` seats one fixed checkpoint.

`Crosstable(matches=Matches(tournament=NAME))` shows each checkpoint of one
line against each other checkpoint of it, a tab per line. Etude has no panel
for direct games between two jobs other than these.

How a game was run is provenance, like its seed: an evaluation pass may play a
requested game on any available setup, and each result records its device,
revision and seed. A chart is meant to pool every game of its comparison
whichever tournament or machine played it, the way a job pools its seeds.
Etude does not pool setups yet: a tag names the matches of one tournament, and
one comparison played in several environments shows the environment whose
latest match is newest, with a note at the top of the page. Because each
chart names its own matches, the page shows no Matches control.

A tag no seating carries is noted at the top of the page, and a chart drawing
nothing says so; check those notes before reading the charts.

## Reading a report

Reports select over Etude jobs and average across seeds, and their metric
definitions are in [experiment-metrics.md](experiment-metrics.md). When reading
a training curve, keep the three kinds of progress apart: `rl/loss`,
`rl/collection_kl` and `rl/entropy` in the report (`loss`, `collection_kl` and
`entropy` in the raw Etude rows) describe optimization; monitoring scores
against the latest opponent describe relative progress; only held-out
evaluation on paired deals describes durable progress
([reading a run](learning.md#reading-a-run)).
