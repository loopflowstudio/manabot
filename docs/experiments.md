# Experiments

An experiment here is a module, the runs it launched and one report that stays
on the record whichever way it goes. Most are exploratory. One that will be
cited as a finding also commits its question, method and cost cap to git
before it runs, and decides what the result means after reading it. This
guide covers how a question becomes a report, what makes a result count, how
a result becomes a decision, and the tools that declare and execute a
comparison. The
[research program](../manabot/RESEARCH.md) says which questions are open; the
[experiments index](../experiments/README.md) lists every report.

- [What an experiment is](#what-an-experiment-is)
- [How a claim gets made](#how-a-claim-gets-made)
- [From a result to a decision](#from-a-result-to-a-decision)
- [A worked example](#a-worked-example)
- [Failures worth reading](#failures-worth-reading)
- [Declaring a comparison](#declaring-a-comparison)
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
    --hours 11.9 --usd-per-run 9 --rent l4
uv run etude eval experiments/elemental.py --source r2://manabot/jobs     # play what is new
uv run etude report experiments/elemental.py --source r2://manabot/jobs --serve  # draw what it played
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
it as one run. Declare a plain synchronous `play(match)` for one match at a
time, or `play_batch(matches, emit)` to play a wave of deals through the
vectorized runner and emit each outcome as it finishes. Etude owns the
persistent worker pool, checkpoint-locality bucketing and retries, and passes
`ETUDE_EVAL_DEVICE` to each worker. Workers load and cache their own
checkpoints in `manabot.eval.agents.PolicyCache` (`resident_policies()` for
batched deals, `scalar_players(match)` for scalar deals), and each experiment
declares precision on its deals (for example `Deal.precision` in
`experiments/tla_trophies.py`) rather than on an agent set. The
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

Use the repository's locked Etude revision for these commands
([development dependency](development.md#environment-and-commands)). Launch,
status and eval commands keep their state in one launcher database,
`~/.etude/launcher.sqlite`. Nothing creates or migrates it implicitly: after
the locked revision moves, and before the first launch from a new home, say so:

```sh
uv run etude database status     # which migrations are applied and pending; changes nothing
uv run etude database upgrade    # backs the file up, then applies them
uv run etude status
```

Until then a command that needs the database refuses and names the upgrade.
Machines already running keep running through an upgrade. This machine's
historical launcher files have already been consolidated. Keep older clients
confined to isolated homes; their different files would split the live ledger.
Recovery snapshots remain evidence, not operational databases.
`etude report` and `etude launch --quote` rent nothing; a report reads the job
store and needs no launcher database. To leave `~/.etude` untouched, give a
fixture command its own home: `ETUDE_HOME=$(mktemp -d) uv run etude ...`.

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
- **Compare against the incumbent, not against a bar.** What we run today is
  the default. A new backend, layout or technique has to justify its cost
  (code to keep, complexity, dollars) with an advantage where the work spends
  its time. Say how large the advantage is and where it appears and
  disappears: batch size, width, device, phase.
- **Separate what the numbers support from what they do not:** one host, a
  replayed update, a noise floor measured from a repeat run, how many seeds.
- **Recommend, with the reasoning, as a recommendation,** and name what would
  change it. Adopt, keep as a switch, drop and measure more are all
  legitimate outcomes, and inconclusive is a result.

What stays fixed after the run is the evidence, not the reading of it. Source,
decks, seeds, bounds and retained data are never changed to fit a conclusion,
and refutations stay on the record, dated.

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

## Writing a report

An experiment's `report()` returns an Etude `Report`. Build it from
`manabot.training.report`, which knows how manabot jobs are named and which
comparisons a training study asks, beside `PERF` and `ML` from
`manabot.training.panels` (or `self_play_report()` for a recipe or training-only
file with no evaluations of its own), and add only what is specific to the
experiment. The frontier study's report is four questions:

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
`uv run etude report <experiment file> --source r2://manabot/jobs --serve`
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
