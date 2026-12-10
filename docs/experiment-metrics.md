# Reading the experiment report

An experiment's page is drawn by `etude report` from its Etude runs
([writing a report](experiments.md#writing-a-report)). This guide defines the
metrics those pages and the readers in `manabot.reports` show, and what each
does not measure. Everything here reads Etude runs; the notebook dashboard
over saved regime records, its study and snapshot readers, and their
training-time profile are at the revision
[saved regimes](training.md#saved-regimes) names.

## Select a training cohort

Generate a self-contained training-time report from Etude runs, local or stored:

```sh
uv run --extra reports manabot training-report \
  --source ~/.etude/track \
  --source s3://your-bucket/your-etude-prefix \
  --out training-time.html
```

```text
training-time.html: 12 logical runs; 12 source/coverage warnings
```

The page provides search, sorting, run checkboxes, a largest-five selection,
logged active training time, descriptive per-run statistics, each run's
throughput, and a training-only timeline. It does not break a run's time into
phases or report rental cost: read phases from the `PERF` panels of
`etude report` ([costs](#costs)) and cost from the launcher's record. The logs
name no hardware, so throughput is not pooled across runs. Selecting a
recovered run includes its available attempts. Work counters come from the
retained trajectory, while duration includes failed/replayed attempts.
Incomplete or branching ancestry leaves ambiguous work counts unavailable.

The initial selection uses observed active training seconds and excludes explicitly
labeled benchmarks, smokes, fixtures, tests and evaluations. Unclassified records
remain visible and eligible; inspect them before calling the result a production
training cohort. Use `--top 10`, `--include-benchmarks`, or repeated `--run` with
the exact logical IDs shown in the page to change the initial selection. Page
filters do not silently remove already selected runs.

The local recipe writes `run/kind=smoke` and
`run/recipe=manabot.recipes.local` beside its update metrics, so new local smokes
are excluded by default even under a different experiment or run name. Explicit
Etude declaration kind/job fields take precedence over these logged labels.
Other recipes log no label, so their runs, like older ones, stay unclassified;
names alone do not establish purpose.

Use **Save selection** and **Restore selection** for exact membership tied to the
report's evidence snapshot. Restoring against different source bytes is rejected;
retain the original HTML and its `*-training-time.json` alongside the selection.
The URL also preserves selected identities for that snapshot.

`training_seconds` must be a declared cumulative **time** clock measuring active
training; `--training-clock NAME` selects another explicitly equivalent clock.
`learner_transitions`, `updates` and `steps` are distinct declared step clocks.
Resumed attempts need the active-time resume coordinate to establish their added
duration. Metric names are not interpreted as timing phases, and no rental
ceilings are converted into spend. A directory of saved regime records
is not a source: it holds no Etude run, and the report says so in its
warnings.

An attempt that ends before logging any clock coordinates leaves prior work
and observed active time visible. The report retains the attempt and warns that
its unmeasured time is excluded; it does not treat that time as zero. A run with
no observed attempts still has unavailable duration and work counters.

The reader uses the optional Etude SDK and existing credentials. Local/S3 reads
happen only during report generation; the resulting page needs no server or
network. Source failures remain visible, archives are not automatically expanded,
and no checkpoints are downloaded. A snapshot covers its configured sources,
not an assumed complete training history.

The accepted cross-project scope is recorded in
Training time reports from selected Etude runs (the plan was retired; the
cohort report in [training time](../experiments/reports/training-time.md) is the record).

## Learning

Progress is shown separately for each variant and independent training seed.
Updates are collect/update iterations, including empty-filter skips; planned
updates come from the job's target. An active-time recipe labels its update safety ceiling separately from
the active-hour target. Learner transitions, native decisions and
optimizer exposures count different work. SPS explicitly means cumulative
learner transitions divided by recorded training seconds at the latest diagnostic.
It includes measured training overhead, not just model inference. Host contention
is uncorrected. There is no uncertainty interval for these process measurements.

RL loss is the latest retained optimized minibatch objective, with policy/value
and regularization semantics defined by the recipe. It is not predictive log
loss, is not necessarily comparable across recipes, and can be absent on an
empty-filter update. Do not infer strength from the loss. Latest rows without a loss remain unavailable rather
than carrying a stale optimized value forward without a label.

To read a run's scalars yourself, each update's row holds them by name:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
[(update, row.get("collection_kl")) for update, row in updates.items()][:2]
```

```text
[(1, 0.0), (2, 0.0031)]
```

## Evaluation

Win fraction counts wins over all valid games; draws are not wins. Evaluation
tables (`plays`) also retain score (win + half draw) and draw outcomes. Latest
evaluation is checkpoint status, not a ranking of variants. Incomplete or failed
evaluation attempts cannot supply rates.

The 95% percentile interval resamples complete four-leg deals, retaining
both deck and seat assignments. It conditions on one checkpoint and does not
measure training-seed uncertainty. One deal can yield a zero-width interval,
including in the tiny demo; this does not establish precision.

Etude stores `plays`, `behaviour`, and card tables alongside gzipped
`GameEvidence` blobs, and `uv run etude report ...` renders evaluation curves
([training](training.md#checkpoint-evaluation)). Report paired independent-seed
effects under the scientific protocol before making a method claim; never pool
games as independent fits.

## Comparisons

A comparison across runs is drawn only at coordinates every compared run
reached: Etude's report plots each job's checkpoints on the report's clock,
and `eval_jobs(state)` plays pairs at shared milestones. Protocol, opponent,
world and inference identity must agree. No interpolation, cherry-picked best
checkpoint or unequal-latest ranking is performed, and points stay per seed.

The time axis is original checkpoint cumulative recorded training seconds. The
work axis is cumulative native environment decisions, explicitly a work proxy,
not FLOPs or hardware-normalized compute. Equal updates need not mean equal
transitions, exposures, seconds or dollars. Curves show these differences; they
do not assert an equal-cost treatment effect. Sparse single-point fixtures do
not establish learning trends.

Equal-cost analysis needs overlapping observed support and a predeclared cutoff/selection
rule; do not extrapolate absent checkpoints. Keep recipe-specific configuration,
independent seeds and held-out scientific cohorts attached to any conclusion.

## Costs

Every self-play update logs host phase timers under `time/`, which Etude's
`PERF` panels (`manabot.training.panels`) draw. A key is the phase's path,
lowercased with underscores (`time/collection/observation_preparation`).
Collection holds observation preparation, policy inference and action
selection, rollout recording, opponent policy, environment step/encoding and
batch assembly. Learning holds batch transfer and behavior checks, targets,
selection and health diagnostics, and per minibatch forward and loss, backward
and gradient clipping, optimizer step and minibatch diagnostics, plus the EMA
update. A parent's seconds minus its children's are unattributed time, which
stays visible rather than being spread over the children. Seconds and call
counts are attempt-local. On probed updates, `time/combat_probe` logs the
[combat probe's](#combat-probe) wall seconds separately from `time/collection`
and `time/learning`, and appears in the Perf **Update time** chart without
changing `training_seconds` or transitions-per-second rates.

Damped-policy updates nest `Minibatches/Forward and loss/Preparation and transfer`
(`time/learning/minibatches/forward_and_loss/preparation_and_transfer`) inside
`Forward and loss` to measure each learner execution chunk's host observation
preparation and device upload without shifting
`time/learning/minibatches/forward_and_loss` against earlier runs. Because it is
nested, do not add it to `Forward and loss`, `Minibatches` or `Learning` totals.
Collection and learner preparation are both logged in seconds per update, so
divide each by the update's collected `rows` for a common per-collected-row rate:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
learn_prep = "time/learning/minibatches/forward_and_loss/preparation_and_transfer"
for update, row in sorted(updates.items()):
    if "rows" not in row:
        continue
    rows = row["rows"]
    collect_ms = 1000 * row["time/collection/observation_preparation"] / rows
    learn_rate = (
        f"{1000 * row[learn_prep] / rows:.3f} ms/row" if learn_prep in row else "n/a"
    )
    print(f"u{update}: collect_prep={collect_ms:.3f} ms/row, learn_prep={learn_rate}")
```

```text
u1: collect_prep=0.412 ms/row, learn_prep=0.285 ms/row
u2: collect_prep=0.389 ms/row, learn_prep=0.241 ms/row
u3: collect_prep=0.395 ms/row, learn_prep=n/a
```

PPO's `Minibatches/Preparation wait and transfer` measures the caller's wait
for the next host minibatch and its device upload. Host preparation overlaps the
preceding minibatch's training; its worker time is not added to the phase tree.
Earlier PPO timings included preparation inside `Forward and loss`, so compare
total learning time across that boundary. Uploads may complete during the forward.

Compute phases end at points where the code already waits for the device (a
`.cpu()` copy, a `float()` read, or a finite check), so a phase includes the
device work it queued and timing adds no CUDA synchronization. They are host
intervals, not GPU kernel timings or utilization, and PyTorch tracing stays off.
Learned state, diagnostics and collected batches are identical with timers on or
off (`tests/training/test_phase_timing.py`). A timer costs about 1 µs, and reading
cumulative stats about 0.3 ms per update: under 0.02% of a ten-second update.

Etude records each job's wall time and cost; a resumed run's attempts each
carry their own. Process seconds are occupied time, not CPU utilization or
hardware-normalized compute, and host dollars exist only where the launcher
recorded a price. Failures, interrupted attempts and pending work remain
visible; a missing cost record is not zero cost. Timing has no statistical
uncertainty estimate; repeat calibration for performance claims.

## Sampling

Diagnostics are plotted per job and metric, one line per training seed. A
smoothed line shows local variation; it is not a confidence interval or a
reconstruction of unrecorded minibatches.

For Ataraxos move updates, each learner timestep is an optimized minibatch across
selected environments. The loop overwrites `loss`, `policy_loss`, `value_loss`,
`entropy`, `collection_kl`, `reference_kl`, `reference_forward_kl` and
`logit_z_loss` each time.
The saved values come from the **last optimized timestep minibatch**, evaluated
before its optimizer step. Positions and legal offers vary by minibatch, so the
values describe that minibatch alone.
Empty actor/critic filters skip optimization and retain no loss or entropy.

`policy_loss` is the clipped surrogate (scaled by `advantage_scale` when set;
logged per update as `advantage_scale`, leaving `value_scale/advantage_std` and
filter thresholds in unscaled outcome units) **plus** weighted collection/reference
reverse KL, the weighted forward-KL floor when `reference_forward_kl_coefficient`
is nonzero, the weighted policy-logit z-loss when `logit_z_loss_coefficient` is
nonzero, and the weighted teacher forward KL when `teacher_policy_weight` is
nonzero. `logit_z_loss` records the mean squared legal log-partition using the
actor loss's row weights, before applying the coefficient. Kickstarted runs
also record `teacher_policy_weight`,
`teacher_value_weight`, unweighted `teacher_policy_kl` (nats, on updates where
`teacher_policy_weight > 0`), and `teacher_value_loss` (when
`teacher_value_weight > 0`). The report uses the recorded policy loss because the surrogate
was not saved separately. The KL panels show unweighted nats. Scalar value loss
is MSE against lambda targets. Categorical value loss is cross-entropy against
outcome-distribution lambda targets. Neither is an independent terminal-outcome
test.

`rows` and `retained` cover the collection batch, unlike the last-minibatch losses.
The report totals these only where both are present, names the record count, and
separately counts explicit skips and records without a loss. Missing retention is
unavailable, never zero. Optimizer exposures can differ from selected rows because
recipes can reuse rows or select actor and critic samples differently.
`source_selection/<source>/eligible`,
`source_selection/<source>/retained`, and `source_selection/<source>/critic_rows`
track each source's (`fresh` or `snapshot`) eligible rows, actor-retained rows,
and rows reaching critic loss (which diverge when `filter_scope="actor"` or
`snapshot_critic_scope="all"`).

`actor_advantage_abs_mean` records the mean absolute policy advantage on the
rows retained for the actor, multiplied by `advantage_scale`. Damped updates
record it at every scale, including `1.0`, and omit it when no actor rows are
retained. `advantage_abs_mean` still records the unscaled mean absolute
advantage over the collection batch. In the `ML` overview, compare the
**Actor advantage magnitude** curves near **Retained rows**. Similar values
across forks at matched updates show that their actor rows carry similar mean
advantage magnitude after scaling.

Entropy is `−sum(p log p)` over legal offers, in nats. A uniform binary distribution
has entropy ln(2), about 0.6931, but that value alone cannot establish two legal
actions: larger skewed distributions or averages of different supports can have
the same entropy. Normalizing by log(number of legal actions) requires the actual
sampled support sizes, which these historical diagnostics did not retain. Entropy
measures dispersion, not competence; a confident wrong policy can have low entropy.
The saved history investigation that measured these counts was retired with the
September world; `git log` keeps it.

## Opponent asymmetry

Read a model's results by the deck **it** played, separately from its
opponent's. Each row uses `seat_decks[player_a_seat]`, never leg parity or seat zero
alone. Model-playing-Lessons means the opponent plays Allies. Greedy's creature
and attack choices on Allies may be stronger than its targeting choices on
Lessons: this is a hypothesis about the fixed opponent, not a causal conclusion
from scores. Aggregate scores can conceal this asymmetry. Random and greedy stay
in distinct panels with their immutable registration identity.

Deck intervals resample the protocol's complete deals, retaining both seat legs
for that deck and using the saved bootstrap seed/replicate count. Wins exclude
draws; raw wins/games and draw counts remain in the checkpoint table. Incomplete
cohorts supply no rate. Missing seat metadata supplies no deck estimate. Bands
measure deal noise conditional on one checkpoint; they do not measure independent
training-seed variability. No significance claim follows from inspecting a peak.

## Numerical health

Numerical diagnostics are read apart from playing strength. Gradient norms,
rounded legal zeros, skipped steps and measured parameter movement describe
optimizer behavior, not competence. Missing cadence samples stay unavailable.
See [numerical health](training.md#numerical-health) for units, sampling and
failure investigation. A saturated all-win bootstrap may also produce a
zero-width interval; that is an empirical resampling limitation, not certainty
of winning future games.

### Behavior log-ratio

Every damped-policy and PPO update where collection used the learner's own
weights (`current-self` or `random`) compares the learner's first, pre-step
forward against the behavior log-probabilities stored during collection:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
for update, row in list(updates.items())[:2]:
    print(
        update,
        row.get("numerical/behavior_log_ratio_abs_max"),
        row.get("numerical/behavior_log_ratio_selected_abs_max"),
    )
```

```text
1 2.38e-07 1.19e-07
2 4.77e-07 2.38e-07
```

The `ML` panel (`manabot.training.panels`) plots all four keys on a log scale
under **Behavior log-ratio** (in nats):

- `numerical/behavior_log_ratio_abs_max`, `numerical/behavior_log_ratio_abs_p99`
  and `numerical/behavior_log_ratio_abs_mean` summarize
  `|log π_learner(a|s) − log π_behavior(a|s)|` over every legal action in the
  first trained logical minibatch (padding excluded before subtracting).
- `numerical/behavior_log_ratio_selected_abs_max` is the maximum over the
  sampled actions in that minibatch, directly comparable with `clip`.

Values stay near floating-point noise when collection and learning run the same
forward; a jump points to precision, kernel, compile or train/eval-mode drift
before the first optimizer step. The keys are written into `health` before
`learner.step` so a first-step `NumericalError` preserves them in
`incident.json`. They are logged only (no rejection threshold), and stay absent
— never zero — on `ema-self` runs and updates with no trained rows.

## Combat probe

Every `self_play` run logs attack and block combat probes every 5 updates by
default (`combat_probe_every` / `combat_probe_rows` on `RunSettings`;
[update metrics](training.md#combat-probe)). Read probed updates directly from
Etude rows:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
for update, row in updates.items():
    if "combat/attack/gap" in row:
        print(update, row["combat/attack/gap"], row.get("combat/attack/shift/my_creatures_9_9"))
```

The `ML` panels (`manabot.training.panels`) draw combat charts that
separate two independent failure modes:

- **Attack and block log-odds** (`combat/attack/gap`, `combat/block/gap`):
  **is the policy locking?** Each gap is the mean declare logit minus decline
  logit over two-offer `DECLARE_ATTACKER` or `DECLARE_BLOCKER` decisions.
  For an individual decision, a gap of 0 gives a 50% declare probability,
  2.4 gives about 92%, and 9 gives about 99.99%.
- **Saturated combat decisions** (`combat/attack/saturated`, `combat/block/saturated`)
  gives the fraction of those decisions with an absolute gap above 9.2. At that
  threshold the rarer offer has about a 1 in 10,000 chance under policy sampling.
  Opposite preferences can cancel in the signed mean while both count here.
- **Attack gap shift under board edits** and **Block gap shift under board
  edits**: **is the policy board-blind?** Each chart draws four shifts — the
  mean change in that gap when the same decisions are re-scored after one edit
  to the raw permanent buffers before `prepare`:
  - `combat/<attack|block>/shift/my_creatures_0_1` — my creatures set to 0/1
  - `combat/<attack|block>/shift/my_creatures_9_9` — my creatures set to 9/9
  - `combat/<attack|block>/shift/their_creatures_0_1_tapped` — their creatures
    set to 0/1 and tapped
  - `combat/<attack|block>/shift/their_creatures_9_9_untapped` — their
    creatures set to 9/9 and untapped

A policy can remain unlocked (`gap` well below 9) and still be board-blind
(every shift flat near `0`).

Each probed update scores `learner.agent` after the update on up to
`combat_probe_rows` (default 256) evenly spaced two-offer decisions per kind
from that update's collected batch, so update `u` reflects update `u`'s weights
with no extra games and no RNG draw. Shifts average only the sampled decisions
where the edited side has at least one creature (`is_creature`), avoiding
dilution from empty boards. Decision counts stay in the update rows without
their own chart: `combat/<attack|block>/decisions` for the gap sample and
`combat/<attack|block>/shift_decisions/<mine|theirs>` for each edited side
(shared by both edits on that side).

Edits to my side (`my_creatures_0_1` and `my_creatures_9_9`) change power and
toughness only and leave tap state untouched, so a creature offered as an
attacker or blocker is never shown tapped. The earlier attack-lock study's probe
script also toggled tap state on my side, so my-side shift magnitudes are close
to, not identical with, that study's numbers.

Missing values stay absent (never zero or `NaN`): unprobed updates log no
`combat/*` or `time/combat_probe` keys; a probed batch with no qualifying
decisions of a kind omits that kind's keys (leaving a gap on the chart); and a
sample with no creature on an edited side omits that side's shifts and
`shift_decisions` while keeping the gap.

One Elemental CPU probe took 4.4 seconds for 256 attack and 237 block
decisions. In the three-seed L4 run, 80 probes per seed took 0.28–0.31%
of active wall time. [TLA trophies report](../experiments/reports/tla_trophies.md#three-seed-training-run)

## Progress probe

When `progress_probe_every > 0` on `RunSettings`
([progress probe](training.md#progress-probe)), `self_play` logs deal-level
score and SE scalars on each probed update row and writes a `progress_probe`
Etude row table (one row per active `(cohort, opponent)` cell, with all three
run clocks). Read either surface directly through Etude:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

history = read(runs_dir, experiment, run_id)
updates = updates_from_run(history)
for update, row in updates.items():
    if "progress_probe/new/heuristic/score" in row:
        print(
            update,
            round(row["progress_probe/new/stage_start/score"], 3),
            round(row["progress_probe/new/heuristic/score"], 3),
        )
# 250 0.582 0.344
# 300 0.625 0.418

for table in history.read_table("progress_probe", "updates"):
    print(table.x, len(table.rows))
# 250.0 4
# 300.0 4
```

Each probed update writes these scalar keys:

- `progress_probe/<cohort>/<opponent>/score` — mean four-leg deal [score](#evaluation)
  across valid deals, where each leg scores `1.0` for a win, `0.5` for a draw
  and `0.0` for a loss.
- `progress_probe/<cohort>/<opponent>/se` — sample standard error across valid
  deal scores (`ddof=1` divided by `sqrt(valid_deals)`).
- `progress_probe/<cohort>/<opponent>/deals` — number of complete valid
  four-leg deals included in `score` and `se`.
- `progress_probe/<cohort>/<opponent>/games` — valid legs played in the cell.
- `progress_probe/<cohort>/<opponent>/invalid_games` — legs invalidated by
  errors or step limits.
- `progress_probe/stage` — zero-based active deck-schedule stage (`0` when
  unscheduled).
- `progress_probe/stage_start_update` — one-based update corresponding to the
  `stage_start` policy milestone actually loaded (`milestone_update + 1`).
- `time/progress_probe` — probe wall seconds (plotted in `PERF`'s **Update
  time** panel and excluded from `training_seconds`).

Cohorts are `old` and `new` when `DeckSchedule` is active (omitting whichever
cohort is empty in the current stage) and `all` when no `DeckSchedule` is set.
Opponents are `stage_start` (the earliest `out/policies/NNNNNNNN-{raw,ema}.safetensors`
milestone for the configured `checkpoint_weights` with
`stage_start_update - 1 <= update <= counts.updates`; written at stage start
without `run.checkpoint`, or at the current update if enabled mid-stage) and
`heuristic` (Rust `heuristic:{max_actions}`; each table row carries its `heuristic_version`).

Each `(stage, cohort)` draws `progress_probe_deals` (default 64) deterministic
paired deals stratified round-robin across the cohort's deck groups, drawing
intra-group deck pairs (a mirror pair when a group has one deck, or
`settings.match` when `deck_source` is unset). For schedules with
`same_group_prob < 1`, intra-group probe pairs are narrower than the cross-group
training mix. Each deal expands into four crossed legs (matching
`manabot.eval.pairing.pairing_legs`: candidate on the play in even legs, decks
swapped on legs 2 and 3), giving 256 games per `(cohort, opponent)` cell (512
games for one active cohort, 1,024 for both `old` and `new`). Sampling seeds are
keyed by `(stage, cohort, deal_index, leg // 2, physical_seat)`, so evaluating a
policy against itself (`current == stage_start`) yields exact `0.5` `score`
and `0.0` `se`, and results are bit-identical for any slot count.

Native `AgentError`, `ObservationCapacity`, truncation, a 4,000-step cap, or
`SceneReadFailure` invalidate only the affected leg and never fail training. A
deal enters `score` and `se` only when all four legs are valid. `score` is
omitted when no complete deal is valid (`deals == 0`), and `se` is omitted when
fewer than two complete deals are valid (`deals < 2`).

The `ML` panels (`manabot.training.panels`) plot the progress probe's score
and SE series alongside `PERF`'s `time/progress_probe`. This probe is
observe-only: it does not change RNG state, weights or stage transitions, and
its fixed-deal scores condition on one training seed and do not replace
held-out [evaluation](#evaluation).

## Cast-timing telemetry

Every v11 damped-policy update slices sampled priority passes
(`PRIORITY_PASS_PRIORITY`) on rows where at least one spell cast
(`PRIORITY_CAST_SPELL`) was also legal, and logs per-bucket diagnostics under
`cast_timing/<bucket>/*`. Read them directly from Etude update rows:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
for update, row in list(updates.items())[:2]:
    print(
        update,
        row.get("cast_timing/main1/rows"),
        row.get("cast_timing/main1/retention_rate"),
        row.get("cast_timing/main1/advantage_mean"),
    )
```

Rows are classified into three buckets by the same `cast_timing` rule
`manabot.eval.behaviour.Play` uses in evaluation: `main1` (active seat in
Precombat Main), `main2` (active seat in Postcombat Main), and `opponent_turn`
(non-active seat in any phase). Active-seat passes in Beginning, Combat, or
Ending are outside these three buckets.

Each bucket logs:

- `cast_timing/<bucket>/rows` — sampled pass rows in that bucket where a spell
  was castable.
- `cast_timing/<bucket>/retained` — how many of those rows survived the actor
  filter.
- `cast_timing/<bucket>/retention_rate` — `retained / rows`.
- `cast_timing/<bucket>/advantage_mean` — mean signed policy advantage over all
  qualifying pass rows in the bucket.
- `cast_timing/<bucket>/retained_advantage_mean` — mean signed policy advantage
  over the retained qualifying pass rows in the bucket.

An empty bucket records only the two counts. When the bucket contains passes
and the actor filter retains none, the retention rate is zero and the update
omits the retained advantage mean.

The `ML` overview panels (`manabot.training.panels`) plot **Main-1 pass with
castable spell** (`cast_timing/main1/advantage_mean` and
`cast_timing/main1/retention_rate`) immediately after **Retained rows** and
ahead of the per-module norm charts.

## Fresh critic Brier

Damped-policy updates log `fresh_critic_brier/overall` and each populated
`fresh_critic_brier/decile_0` through `decile_9` using collection-time
predictions. Each score is the mean squared error between the predicted win
probability `clip((V + 1) / 2, 0, 1)` and the observed outcome (loss 0, draw
0.5, win 1).

Each fresh same-seat trajectory with a terminal win, draw or loss contributes
one mean overall and one to each decile it visits. Progress runs from its
first collected decision to its terminal decision. A singleton falls in
decile 0. With exact quotas, a terminal segment may start partway through a
game. Snapshot rows and bootstrapped tails contribute nothing. Updates with
no qualifying trajectories omit these metrics.

Brier includes variance from future draws and policy sampling. The offline
[real-game value lens](evaluation.md#real-game-value-lens) estimates that
variance on fixed held-out roots.

## Cohort-stratified training telemetry

When `SelfPlay.deck_schedule` is active, each update stratifies training
diagnostics into `old` and `new` curriculum cohorts alongside the pooled
metrics so stage transitions stay visible without dilution. Read them from
Etude update rows:

```python
from etude.train.read import read
from manabot.reports.update_metrics import updates_from_run

updates = updates_from_run(read(runs_dir, experiment, run_id))
for update, row in updates.items():
    if "cohort/new/value_loss" in row:
        print(
            update,
            round(row.get("cohort/old/value_loss", float("nan")), 3),
            round(row["cohort/new/value_loss"], 3),
        )
# 201 0.412 0.638
# 220 0.419 0.495
```

Cohorts are derived automatically from the `DeckSchedule` with no extra
configuration:

- **`old`** — deck groups that had positive target weight in any earlier stage
  (`< stage`).
- **`new`** — active deck groups in the current stage that had zero target
  weight in every earlier stage.

Stage 0 (and single-stage schedules) have only `new` groups; a final
consolidation stage after every group has appeared has only `old` groups. In
replacement stages, previously seen groups remain in `old`, so any spillover
rows during stage blending are classified under `old`. Each collected decision
inherits the acting seat's deck group (matching `deck_schedule/decisions/<group>`).

For each populated cohort (`old` or `new`), the update logs:

- `cohort/<cohort>/value_loss` — weighted mean value loss over the cohort's
  trained rows in the final epoch.
- `cohort/<cohort>/entropy` — weighted mean policy entropy over the cohort's
  trained rows in the final epoch.
- `cohort/<cohort>/policy_loss` — weighted mean policy loss over the cohort's
  actor-selected rows in the final epoch.
- `cohort/<cohort>/collection_kl` — weighted mean reverse KL against the
  collection policy over the cohort's trained rows in the final epoch.
- `cohort/<cohort>/rows` — trained row count in the cohort.
- `cohort/<cohort>/actor_rows` — actor-selected row count in the cohort.

Rows from snapshot branches have no deck group and belong to neither cohort, so
`cohort/*/rows` can sum to less than the trained batch.

Per-row losses use the same arithmetic as the pooled update objective,
accumulated across every execution chunk and minibatch of the final epoch
(whereas pooled `value_loss`, `entropy` and `collection_kl` report the last
optimized minibatch). On single-minibatch damped-policy updates without row
weights, the row-weighted cohort means reconstruct the pooled values. PPO's
pooled `collection_kl` and `policy_loss` cover actor rows after advantage
standardization, so compare its cohort `collection_kl` with the other cohort,
not with the pooled series. When `deck_schedule` is unset, no
`cohort/*` keys are logged. A cohort with zero trained rows is omitted, and
`policy_loss` is omitted when `actor_rows == 0` (never `NaN` or `0.0`). The
`ML` panels (`manabot.training.panels`) plot the stratified series beside the
pooled learning curves.

## Checkpoint behaviour against the heuristic

Read the eleven curves beside **Score against the heuristic** in the Elemental,
seat-comparison and TLA trophies reports. The ten rate panels use a fixed
0–1 scale. Mana use can exceed 1 when resources gained on the opponent's turn
are spent in the same mana cycle. Those values extend above the displayed range.
**Turns per game** uses a fixed 0–30 scale. Mean game lengths above 30 extend
beyond the displayed range. At each checkpoint,
Etude pools opportunities across verified games for each training seed, then
averages the seeds within each job.
For example, seven declarations across ten attacker decisions give an
**Attackers declared** value of 0.70. A zero denominator or a checkpoint with
no recorded behaviour leaves a gap. These curves evaluate the registered checkpoint
(EMA by default, raw with `checkpoint_weights="raw"`). The combat probe reads
the raw learner, so it can move before the EMA curves.

Land and cast rates count own turns on which the play was offered. Mana spent
shows the average fraction of available mana paid in turn cycles 1–3, 4–6 and
7 onward. A spend on the opponent's turn belongs to the preceding own turn.
Read these alongside off-turn casting to see when a checkpoint holds mana.

Compare declaration rates with **Chump attacks** and **Chump blocks**. Those
curves count declared creatures that died in combat while their opposing
combatant survived (for attackers, all their blockers survived). The denominator
includes forced blocks and excludes blocks forbidden by menace. A block
that prevents lethal damage can count. **Turns per game** gives the game
length behind these rates. See the [measurement definitions](evaluation.md#play-behaviour-and-custom-statistics)
for mana availability, combat deaths and replay coverage.

## Self-play

Self-play deck and play/draw win rates describe the training distribution, not
playing strength. The panels plot completed outcomes in non-overlapping
training-update windows from the run's Etude metrics. Each game contributes one
observation on the play (seat 0, the engine's first player) and one on the draw
(seat 1). A drawn game counts in the denominator but not as a win. Rates weight
completed games, not updates or stream allocations.

Keep cross-deck and mirror matchups apart. A deck view pools both starting
seats; a play/draw view pools both decks within that matchup.
In a mirror match, pooled deck win rate is mechanically 50% without draws;
play/draw imbalance remains informative. Different training seeds never
share a curve. No uncertainty interval claims independent training seeds.

Keep the complete Etude metric run when copying evidence, including
`artifacts/`. Each update references an immutable Etude row table of
deck/opponent/seat counts; Etude resolves those references after selecting
resumed and duplicate updates. See [update metrics](training.md#update-metrics)
for storage and reader details. Copying only metric blocks leaves the counts
unavailable. A missing or damaged referenced table raises an error naming its
file: restore the original bytes from the run's retained source (or rerun
`uv run etude sync` after an interrupted delivery) and regenerate the report.
Do not edit the table or replace missing evidence with zero counts.

Runs without recorded outcomes yield no points. This instrumentation does not
change losses, actions or schedules.
