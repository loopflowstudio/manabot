# Plan: expand the coverage roadmap

One planning PR for MTG-596. No engine, card or test edits, training or
rented machines. File missing Tasks without starting them. At most two
card Tasks run on the laptop. Keep the November research as a dated record.

## Completed

- `7d4a9dc98` wrote the December roadmap, counted Standard, cube overlap and Arena at main `bde0e6578`, updated wave goal/memory and linked from the November roadmap. FDN Special Guests landed, FRA's two 180-card closure batches remain open, and 11,226 paper Arena cards remain after projected Standard and cube closure. Verified counts and local links.

## Remaining

### Cube scoping

Write `.lf/wave/coverage/research/coverage-2026-12/cubes/{elemental,crucible,gaelaria}.{md,jsonl}`
and link them from the December roadmap. Follow the November per-set ledger
format for identity, faces, primary batch, dependencies and an actionable
obligation. Give each missing card one tier: composes existing types,
needs shared machinery, or needs a mechanic of its own. List single-mechanic
cards for the list owner to build or substitute. Show which Stage 1 or
earlier cube additions cover the card, and propose mechanics-first PRs of
about 50 remaining cards. Use the full card/face text for triage, with
uncertain assignments called out. Do not file separate cube scoping Tasks.

Use `scratch/coverage-data/cube-data.json` for the joined names, Oracle IDs,
face texts, copies, Stage 1 eligibility, Arena availability and current
definition keys. Counts from pass 1 are in `roadmap.md`; inputs, source
hashes and joins are in `inventory.md`. The November per-set ledgers and
`managym/state/src` show current or previously reviewed mechanics. Elemental
includes 40 missing Adventure cards, 7 Sagas and 5 Classes. Crucible has six
missing companion cards. Gaelaria needs a check on its planeswalkers,
companion and storm. Draft and Limited integration are Game dependencies
already named in the roadmap.

### Task filings and reconciliation

Check open and closed Tasks for overlapping scope before filing. File each
missing outcome in the appropriate wave without `--run`. Add the resulting
identifiers to `roadmap.md` and verify the filed Tasks remain unstarted.
Use the following scope and existing IDs:

- Infrastructure: repeatable per-set inventory audit, reduce parallel PR
  churn from name-ordered definition IDs and shared rules edits, measure
  catalog-size costs independently of game size. MTG-585–587 own build
  iteration, MTG-230 owns Oracle drafting, and MTG-492 owns the current
  consolidation pass.
- Coverage: legal decline and no-legal-choice witnesses, selected-target
  provenance and silent fallback audit (MTG-486 is the model defect),
  copied/controller-changed/source-gone/target-illegal/countered harness,
  structured Scryfall field check (extend `check_scryfall.py`), Oracle clause
  round-trip, ability-coverage fuzzing, slow references for payment,
  targeting and combat damage, a model judging viewer-safe traces, and
  win-rate/usage outliers against 17Lands and trained policies. MTG-588–592,
  MTG-229 and MTG-485 already cover the CR ledger, release notes, other
  engines' scenarios, and Arena log feasibility. Other engines provide
  scenarios. Wizards' rules and rulings supply expected outcomes.
- Dropped December 1: template clustering of Oracle text and a per-card
  verification level. Leave both off the roadmap and file neither Task.

Verify each cube export maps to one ledger row per Oracle identity, with
multiplicities and primary batch counts accounted for. Verify stage and
overlap totals, local links, absence of both dropped ideas, Task state, and
the final reading order. Keep CR, release notes and Arena logs out of the
repository. Use curl with pacing for Scryfall.
