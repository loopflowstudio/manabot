# Plan: expand the coverage roadmap

One planning PR for MTG-596 covering Standard, the three cubes and paper
Arena cards, plus authoring scale and rules verification. Research root:
`.lf/wave/coverage/research/coverage-2026-12/` (below, `R/`).

## Completed

- `7d4a9dc98` wrote the December roadmap and measured the snapshot at main
  `bde0e6578`. The released post-rotation Standard gap is 2,840 and the
  paper Arena gap after projected Standard and cube closure is 11,226.
- `532bb26c0` scoped Elemental, Crucible and Gaelaria and linked
  MTG-597–608. Verified 1,162 ledger rows against the three exports,
  including faces and multiplicities, and assigned 703 net cube additions.
  All twelve follow-up Tasks are unstarted.
- `831c16ee0` reviewed the stages, closure gates and verification order
  and identified the records that needed to change (`scratch/concept-review.page.html`).
- `2abd8dfb8` reconciled the roadmap with three records in MTG-597, put
  VOW first and MTG-597 before HOB, distinguished admission from verification,
  and clarified the Stage 2 release condition. The December snapshot stays
  reproducible via `R/tools/`. MTG-597's updated brief is synced and unstarted.
  The verifier matched all 1,162 cube rows and the Arena data rows.
- `3a6979430` simplified cohort assignments and checked the published
  tables directly against the inventory. All 1,162 ledger rows and the
  complete 195-set Arena TSV, including its header, reproduced byte for byte.

## Choices for ship review

- Lead with admitted counts and add verified counts when measured.
- Define the target order, membership and review records here. MTG-597
  converts the ledgers and implements the report.
- Start cubes once the released Standard survivor gap first reaches zero.
  Standard upkeep holds one card-Task slot and cubes take the other.
- Put VOW at the head of the target order. The December totals predate the
  subtraction of VOW deliveries from cube and Arena gaps.

## Deferred findings

- Generated Standard and Arena per-identity lists (only counts exist today):
  MTG-597's report.
- Verified-count measurement per set: MTG-597 report over directed tests and
  linked defects.
