# Manabot work boundaries

Jack Heart accepted these four core responsibilities on 2026-11-04 in MTG-245,
with Academy separate. Tasks belong by their intended outcome, not by package.
Workflow installation grants no campaign, resource, spending or shipping authority.

| Responsibility | Owns | Default Graph | Completion evidence |
| --- | --- | --- | --- |
| Experiments | Scientific questions spanning model architecture, training regime and card pools; training and evaluation together | `experiment` | One report: each run's commit, run ID and cost, what it showed, and for a finding the verdict on its prediction |
| Coverage | Faithful cards/mechanics, shared observations/actions/tokens and rules defects | `coverage` | Working behavior, unified concept/composability review, new-card performance check and integrated batch handoff |
| Engine performance | Native engine algorithms, allocation, caches, throughput and latency | `engine-performance` | Behavior-preserving gains on representative workloads with same-machine comparison |
| Infrastructure | Shared training/evaluation systems, artifacts, interfaces, CI, developer tools and reliability | builtin `code`; `experiment-performance` for training/evaluation speed | Working maintained systems and their relevant workflow checks |
| Academy | Browser inspection, replay, human interaction and accessibility | `academy` | Correct viewer-safe product behavior through its real configured path |

A model comparison belongs to Experiments; checkpoint serialization reliability
belongs to Infrastructure. A new mechanic belongs to Coverage; a general state-copy
speedup belongs to Engine performance. Coverage optimizes its own implementation
without waiting for unrelated global optimization. Scientific results do not gate
native card support. Campaign failures retain their evidence while their fixes
belong to the appropriate implementation owner.

## Training and evaluation performance

For a slow training update, start the performance workflow from the repository
checkout with Loopflow installed:

```sh
lf graph experiment-performance
```

The workflow measures the update and plans each improvement as a slice. It
syncs and implements slice after slice (`experiment-implement` decides whether
more slices remain), then lets the performance review decide whether another
bottleneck is worth a pass. Once optimization finishes, a single `compress`
pass simplifies the settled diff before `pr-publish`, interactive `ship-review`
and `deliver`. Its result is a software change with supported timing evidence,
or a documented reason to stop when no useful improvement is supported.

Use `experiment-performance` when the question spans collection, policy inference,
learner work or evaluation matches, including how these costs change with model
size. Use `engine-performance` for a bottleneck within the native engine, such as
state copying or search. Coverage gates `engine-optimization` behind `card-perf`
so clean card batches skip optimization while regressions and superlinear
new-card stress shapes reuse the shared `engine-measure` → `engine-implement` →
`engine-performance-review` loop.
The performance workflow does not change Wave defaults or replace a Task's
captured graph.

The repository skills `experiment-measure` and `experiment-performance-review`
own the measurement plan and its review. Once the standing size-ladder benchmark
and retained baseline ship, measurement uses their documented command as its
reference; the current per-recipe benchmark below remains usable today.

Start with the **Update time** Perf series (and, for historical runs, their
retained receipts). Read collection's native stepping, encoding and policy
inference beside learner time; when a change affects batching, measure inference
calls and rows per call as well, since phase rows hold only seconds.
Distinguish one seed's progress from aggregate throughput or cost: packing can
improve the latter while slowing every seed. Compare overlapping post-warmup
packed samples to matched solo ordinals, keeping both latency and throughput.
Keep CPU, quota, GPU, source, world, input,
precision, model size and workload identities with each comparison. Read
evaluation's `performance.json` alongside training to show its share of the
workload's time. Evaluation clocks can overlap and exclude preparation and billing;
do not sum them or label elapsed time as rental cost.

For a bounded training reading on an available, authorized machine with the
[development environment](development.md#environment-and-commands) prepared:

```sh
mkdir -p .runs/update-baseline
uv run python scripts/bench_training_update.py --streams 256 --updates 3 \
  --json .runs/update-baseline/rows.json
```

This prints seconds, decisions and games per update and phase timings in
microseconds per decision. `--json` retains the per-update rows, validated
settings, seed and summary. Each reading trains a new local Etude run and
prints its id; the learner state and policies are in that run's folder, and
nothing else is written. Use separate `--json`
paths for baseline and candidate, matching input capacities and explicit
`--recipe`, `--seed` and `--device` settings. `--recipe` is a zero-argument
`module:function` returning `SelfPlay`; its default is
`manabot.recipes.builders:elemental_self_play`. Regime JSON is no longer
accepted, and frozen experiments must run from their named revision. The
benchmark validates the builder's world without rebinding it. Capacity failure
requires a compatible declared workload, not truncation or edits to evidence.
The default CPU reading plays three full updates; on a laptop expect minutes
per update and several GB of memory. Use a declared smaller workload for a
quick functional check.

Rows retain cumulative environment decisions, learner transitions, games and
idle stream steps. Idle steps are complete-game streams waiting for remaining
games; they do not establish a serving limit. Phase timers measure seconds,
not inference call counts or rows per call. Measure those separately when
batch utilization is the question. For resumed recipe runs, read per-update
rows rather than dividing cumulative counts by the last attempt's wall time.
Keep failed attempts and missing measurements visible. The
training-throughput study's driver and receipt reader were removed after
revision `83b77e6c64`; they do not read this output.

Use `--cuda-counts PATH` in a separate diagnostic run for kernel launches and
synchronizations. It requires real CUDA and changes timing; its whole-run counts
are not phase-specific counts. `scripts/diagnose_training_transfers.py` provides
bounded retained-input probes for recording and transfers, not whole-update speed
evidence. For evaluation, use the predeclared plan and receipt guidance in
[performance evidence and calibration](evaluation.md#performance-evidence-and-calibration).

Compare baseline and candidate on the same machine with matched workloads and
behavior digests. A GPU label alone does not identify a comparable host; the
[training update investigation](../experiments/reports/training-update-time.md) records
substantial host variation. Never induce artificial load. If required hardware is
unavailable, record the exact command and missing hardware as a deferred check;
do not rent automatically, substitute CPU timing for CUDA evidence or claim a gain.

If behavior digests diverge unexpectedly or the workloads do not match, the
comparison cannot support a speed claim. Revise the comparison plan, repair any
behavior regression and repeat the affected measurements within existing authority.

Fewer seconds per update does not establish faster learning. Changes to precision,
policy lag or batch composition need separate learning evidence. This software
workflow produces no such evidence and grants no campaign, resource or spending
authority. Scientific comparisons remain in `experiment`; frozen worlds,
observation versions and recipes remain unchanged.

## Coverage

Card cohorts exist to surface and resolve engine vocabulary gaps alongside
faithful rules: engine clarity, simplicity, elegance and performance are
top-level goals of coverage work, not cleanup deferred out of PRs.

`coverage` is a narrow fork of the builtin code lifecycle with two passes before
a single `compress` → `pr-publish` → `ship-review` → `deliver` handoff:

1. **Build and review:** `card-batch` cuts the cohort into ~30–50 minute slices
   (shared primitives with the cards they unlock, unification slices for split
   vocabularies or cramped owners, or 10–30 cards that already compose),
   records prior-art adopt/diverge notes in `scratch/plan.md`, and names the
   large-board stress shapes the new cards could make expensive. An inner
   `sync` → `card-implement` loop builds slice after slice, collapsing finished
   slices in `scratch/plan.md`, adding a unification slice or prior-art note
   when one surfaces mid-build, and running the
   [card-batch handoff checks](development.md#card-batch-handoff-checks) on the
   final slice with results recorded against its commit. Once the slices are
   built, read-only `card-review` (`extends: concept-review`) checks outward
   concepts/wire contracts, inward Rust composability, prior-art citations,
   dead-code/duplication simplifications and any missing or stale handoff
   checks on `scratch/concept-review.html`. It decides each finding's
   disposition once:
   - Clarity, simplicity and duplication findings on a type, owner or list the
     diff adds to or edits are `Fix here`, whatever the PR size (for example,
     adding another turn-history reader to a split family, or leaving a
     single-purpose `CostComponent` beside a general one). Routine token
     renames in `managym/src/cards/token_renames.rs` do not block fixing here.
   - `File Task` or `Drop` requires one written reason on the finding: another
     open Task is changing the same type (named on the finding), the diff
     neither adds to nor edits the mechanism, or the fix needs a declared break
     (`pinned_pilot.py record`, `public_api.py record --allow-break`,
     `engine_budget.py record`), which a person decides. "No player-visible
     gain" and "keeps the PR small" are not reasons.
   - Performance is treated as design in `card-batch` and `card-review` (cache
     ownership, board scaling and stress shapes); measured routing belongs to
     `card-perf`.

   `realign` transcribes those dispositions—turning every `Fix here` finding
   into a planned pass in `scratch/plan.md` and placing only `File Task` or
   `Drop` findings with their reasons under `## Deferred findings`—and decides
   whether to return to `card-implement` or advance.
2. **Targeted new-card performance gate (`card-perf`):** after `card-review`
   advances, the `card-perf` `xor` router measures the new cards' `bench_states`
   stress shapes for superlinear scaling and checks uninstrumented release
   `bench_steps`/`bench_search` retired instructions against base. Clean runs
   exit directly to `compress` with no extra steps; regressions or superlinear
   new-card paths enter `engine-optimization` (`engine-measure` → `sync` →
   `engine-implement` → `engine-performance-review`) scoped to this branch's diff.
   Pre-existing global engine hotspots belong in `engine-performance` Tasks
   rather than parallel card branches.

After `card-perf`, a single `compress` pass simplifies the settled diff before
`pr-publish` and interactive `ship-review`, followed by `deliver`.

A slice is a cohort, not a card: a shared primitive with every card in the
batch it unlocks, a unification slice that closes a split vocabulary or cramped
owner, or 10–30 cards that already compose. Defer branch-wide Academy fixture
refreshes and `scratch/tour.yaml` updates until the end of the build pass or
review fix pass rather than running them on every intermediate slice.

A semantic counterexample invalidates dependent evidence and requires repairing
the working contract. Artificial load and narrowed choices/observations are
forbidden.

Card authors supply interactions, synergies, directed behavior evidence and a
committed integrated snapshot. A separately owned validation outcome reads those
artifacts and authors the functional decks. The graph does not automatically
create that Task, start its campaign or complete it on the card author's behalf.

## Experiments

`experiment` is design → run → report. The design sets the tier. An
exploratory experiment ends at its report. A finding adds one interactive
review, which returns to the run for a specific missing portion of the same
question.

Most runs are **exploratory**: calibration, throughput, capacity, pilots and
anything run to make later work possible. They need a module and a line saying
what the run is for, and no prediction. A **finding** is a result that will be
cited as a claim about a method or about playing strength. It opens its report
with one paragraph, committed before any scored run: the question, a numeric
prediction, the result that would refute it and a cost cap
([experiments](experiments.md#how-a-claim-gets-made)).

Three rules replace protocol files:

- The freeze is the commit and the Etude run ID.
- A change that keeps the question (a capacity limit, a crash fix, a device, a
  retry) is a dated line in the report. A change to a finding's question,
  prediction or decision rule is a new dated prediction, and earlier runs
  become exploratory.
- Cost is the launcher's number for the run, recorded once.

An experiment whose whole cost is at or under USD25 launches under the
launcher's own cap (`--max-usd`). Above that, a person approves the amount
before anything is rented. Software the experiment needs beyond its module is
delivered as an ordinary PR from the same checkout before the run; a finding's
Task stays open until the review accepts the report. Existing checkpoints go straight
to evaluation without placeholder training.

An experiment is its Python module at a commit. It has no protocol document,
serialized regime, digest check or test suite of its own; machinery a second
experiment would reuse lives in `manabot/` or Etude and is tested once there.

The [Standard milestone](../.lf/wave/coverage/research/standard-2026-11/milestone.md) keeps the deeper
strength/generalization track separate, first after full FDN. Tiny runs may
prove execution while leaving learning inconclusive.

## Installation and migration

Repository graphs live in `.lf/graphs/` and domain skills in `.lf/skills/`.
Builtin `code`, `pursue`, `refresh` and `deliver` are composed, never shadowed.
QA notes on reaching each surface live in `.lf/qa/<surface>.md`, read by the
builtin `qa` skill. Earlier Task-specific `.lf/flows/` definitions and their
skills are in git history; Loopflow never read them as Graphs.

Shared defaults use `graph:` in each Wave's `config.yaml`. Personal `lf set`
values override them. Tasks already holding captured graphs retain those graphs;
changing a default does not replay or replace their live work. Check actual
selection with `lf wave graph show <wave>` and `lf wave status <wave> --json`.

Migration uses supported `lf wave rename`, `lf wave add` and, once a membership
mapping is settled, `lf task move --wave`. These operations preserve identities;
never edit Loopflow's database or create replacement Tasks/PRs. Lifecycle commands
write/commit Wave files on the main checkout, so inspect their receipts and carry
those exact moves into the delivery branch without altering other work.

The [dated migration receipt](workflows/2026-11-04-migration.json) retains both
migration phases. Jack Heart selected Training as Experiments' surviving identity
on 2026-11-04. Supported operations renamed it, moved Eval's two open Tasks, then
retired Eval. Task/PR identities and captured Graph process identities are
unchanged. Eval's chapter and completed Task remain readable with
`lf wave show 6b12128f-ecde-4982-ab80-04210e4108f1 --json`; its memory is retained at
`9f42e4e58a88efab347814e6f0c7d83d9bf98a0b:.lf/wave/eval/MEMORY.md`.

At migration, Experiments' memory bytes were unchanged and PR #421 still edited
the old Training path. The receipt binds its then-published head and untouched
local memory bytes. Subsequent upstream commit `fe83a6b06`, integrated here through
`e5c3dd947`, updated Experiments' memory with an exact Eval archive reference and
TLA recovery lessons while retaining the shared-effect evidence and reservations.
This does not certify integration of later contributions from PR #421's checkout.
Provider project/creation sync was pending in the migration receipt; local
membership is verified. MTG-210/211/230/231 retain their
existing memberships pending a separate outcome-based mapping. Academy remains
separate, and no moved Task was executed by this migration.

A concurrent Task created a new, empty Training Wave while this migration ran.
After inspecting its provenance and Jack Heart's reconciliation steer, fc6ffb
(the closure/lambda comparison) moved to Experiments with its live Graph,
comments and separate $25 authority intact. The empty replacement Wave was then
retired through `lf`; its chapter remains historical. The final shared read has
Experiments, Coverage, Engine performance, Infrastructure and Academy active;
the older abandoned Study Wave remains historical.

Validate discovery, all skill references, distinct backward edges, single delivery
and the optional software/experiment boundaries without launching agents or games:

```sh
uv run python scripts/check_loopflow_workflows.py
```

This check uses the installed `lf` compiler and catalog. It reports a missing CLI
or reference as a failure rather than treating missing tooling as an empty catalog.
`lf graph show coverage --json`, `lf graph show experiment-performance --json`
and `lf graph show experiment --json` expose the compiled nodes for review. Gate
owns the affected acceptance suites; setup checks never launch a scientific campaign.
