# MTG-347 — higher-level player control of mana spending

## Outcome and direction

The deliverable is a measurement report and recommendation for review, not a
production chooser. Jack Heart, 2026-11-13: "then start a task where we run
experiments and explore a higher level approach to letting users decide how to
spend mana"; "choosing which lands to leave untapped also is a difference".
The Task requires measured frequencies and "at least one small learning
comparison". The finished pool-spending pilot supplies that comparison; it does
not evaluate source control. Implementation of the chosen interaction belongs
to a separate Task.

PR #523 only: no training, rentals, job changes, baseline restart, merge or
Auto-Ship. #524/#540 and MTG-350 remain independent.

## Review decision and this slice

The immediately preceding review is `scratch/concept-review.html`. Its product
block remains: nobody has selected surplus access, source equivalence, when to
request control, or whole-payment offers versus per-source taps. The report's
whole-payment recommendation is a proposal. Study launches and payer repairs
do not answer these questions. Stop production design at that boundary.

**This slice: clarify the report's evidence boundary.** Preserve its four open
questions and recommendation. Replace historical "today" with the measured
baseline and its source; add an opening distinction between frozen trajectory
counts, the completed pool pilot, and later incomplete source-control studies.
Add reproduction guidance: aggregate retained rows without games; reproduce
trajectories only at recorded source/native identity/switch; label changed-runtime
evidence separately. No table, artifact, manifest or native change is needed.

After that bounded correction, resolve #523's reported main conflict while
preserving both main's changes and the measurement API, validate and publish
only the existing PR. Stop after publication. GitHub: OPEN/CONFLICTING, 2026-11-15.

Unrelated dirty Rust automatic-payer work, `experiments/mana_spending.py`'s
`stakes` probe, `managym/README.md`, `pyproject.toml` and `uv.lock` must survive
byte-for-byte and stay outside the report commit. Preserve them before sync;
never bulk-stage this checkout. A conflict requiring a new payment design is
blocked, not authority to implement one.

## Architecture and risk findings

Native capture/drain API (`managym/src/agent/env.rs`) is reset-scoped, capped
at 2–65536, errors without setup and never enters observations.
`PaymentModel::is_surplus` owns redundant-tap tests.

`experiments/mana_spending.py::summarize_shapes` reads `ShapeGame`/`ShapeCounts`
and writes a derived summary. Layout mismatch names the producing revision,
not a fabricated migration. `--all-payments` writes a separate local file;
original `summary.json` and retained rows stay frozen. `_payment_overlap`
bounds possible overlap from source abilities, which do not prove an activation
was offered. Neither that arithmetic nor the menu counts measure altered play.
The dirty `stakes` additions are a separate probe, not report evidence.

## Evidence and alternatives

Frozen sources and artifact references remain in `experiments/mana_spending.md`:

- Frequency source `58e5923c53`, shape baseline `0d2233a567`, paired capture
  `d18004357a`: frozen tables remain in the report. Caps are lower bounds.
- Pool pilot `00ee188998cb`: two seeds/arm, 32 updates, 800 valid replay-checked
  games. A/B scores 26/27% and 28.5/32.5%; neither improvement nor equivalence
  established. Missing-focus warnings and 915 discarded samples remain visible.
- Later study notes retain no matched six-run result. Filtered calibration
  `30036323e3eb` ended at 169/500 despite launcher success; baseline
  `4218e16c4678` completed 500 alone. These are dated observations, not fresh
  live-job status. The separate 75-update source-tap pilot keeps its own report.

Whole-payment offers avoid repeated taps but exact identity makes menus
combinatorial. Per-source taps avoid enumeration (fixed-source portion bounded
at 16 ordinary/25 Heartbeat) but add committed decisions; those counts do not
bound the entire menu. Equal-output collapse is diagnostic only: it can merge a
blocking creature with a land. Neither route has a measured override rate.


## Demo, acceptance and remaining work

Demo: `sed -n '1,155p' experiments/mana_spending.md`. Done when its opening
distinguishes measurements, unknowns and reproduction without new games.

Unattended checks for the report correction and sync (not run in kickoff):

- `git diff --check`: clean; compare table rows and artifact manifest against
  pre-sync report source, accounting separately for main's changes.
- `uv run --extra dev --extra artifacts --extra evaluation pytest tests/eval/test_experiment_files.py tests/infra/test_experiment_data_untracked.py -q`:
  discovery and untracked evidence checks pass, no training.
- `uv run python -m experiments.mana_spending summary --source experiments/data/mana_spending/current/non-redundant-shapes --all-payments`:
  on a copy of retained rows, reproduce the prior derived summary and leave
  original row/metadata/summary hashes unchanged. Missing artifacts are a fetch
  requirement, not zero observations. Old-layout inputs must name their revision.

Delete repeated chronology, not published rows, summary keys or reproduction
switches. Forbid second solvers, schema fallbacks and evidence rebinding. Prior
design/check history: git `ddc337f764:scratch/mana-spending.md`; latest review:
`scratch/concept-review.html`. Study notes retain quotes and receipts.

## Docs handoff (2026-11-15)

Updated `experiments/mana_spending.md` in place: a payment example leads into
the three evidence boundaries; baseline language replaces historical present
tense, and Run it starts with artifact aggregation before source-bound replay.
All table rows and the artifact manifest match HEAD; report diff whitespace
check passes. No games or training were run. The four product questions remain
open, with no new choice implied by these edits.

The subsequent implementation/publication step still owns safe conflict
resolution, focused validation and publishing existing PR #523. This docs step
does not sync, commit unrelated work or publish.
