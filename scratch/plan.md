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
- `831c16ee0` concept review (`scratch/concept-review.page.html`): stages,
  closure gates and verification order hold; the records below do not.

## Pass 2 — reconcile the records with how the plan is used (next)

Documentation and evidence only; no engine code. Keep the dated December
snapshot (`R/inventory.md`, measured tables, cube JSONL) intact as evidence;
reword how it is described, do not regenerate it.

1. **Commit the generators.** `scratch/coverage-data/{audit,cube_ledgers,enums,verify_roadmap}.py`
   (573 lines, git-ignored) produced every number. Move them to
   `R/tools/` as dated snapshot evidence, typed and with a short header
   naming inputs (Scryfall bulk files, cube exports, catalog dump) and how to
   rerun; point `R/inventory.md` at them. Do not commit the bulk inputs.
2. **Name the three records in the roadmap's infrastructure row 2
   (MTG-597).** Order of work (`targets.tsv`, one line per list), list
   contents (`targets/<list>.tsv`: oracle id, copies, name), and judgment
   (`review.jsonl`: oracle id, cohort, tier, dependencies, obligation).
   Owner, stage columns, per-cube additions and gap counts become a report
   MTG-597 computes. State that today's `coverage_owner` / `standard-*`
   batch prefixes are computed snapshot values. Update MTG-597's brief with
   `lf steer` or its description to match.
3. **Two words for coverage.** "Admitted" = what the tables count;
   "verified" = admitted + directed test in `managym/cards/tests/cards/<set>.rs`
   + no open linked defect. Fix FDN "512 / 512" and every "covered" count to
   say admitted, and say verified is not measured in this snapshot.
4. **VOW in the order.** Make VOW the first list ahead of the Standard pairs
   in the sequence and stage text; its identities leave cube and Arena gaps
   by the same rule. Note the December counts predate that subtraction.
5. **Move MTG-597 to "Now"** beside the build-loop Tasks, ahead of HOB, so
   twelve set closures do not each reconcile identities by hand.
6. **Cube release condition.** Replace "Full cube closure follows Standard"
   with: the released Standard survivor gap reaches zero once; then upkeep
   holds one of the two card-Task slots and cubes take the other.
7. Filler obligation on 241 rows ("Confirm the admitted definition…"): leave
   in the snapshot; note in item 2 that `review.jsonl` carries obligations
   only where a card has one.

Check: `verify_roadmap.py` from its committed home still reproduces the
roadmap's numbers; links in `R/roadmap.md` resolve; tour.yaml paths exist.

### Choices made headless (marked for ship-review)

- Q1 lead with admitted, verified beside when measured — over "verified
  only", which would show zeros everywhere until a report exists.
- Q2 conversion happens in MTG-597; this PR names the records — over
  converting the ledgers here, which widens a planning PR into tooling.
- Q3 cube closure starts when the released Standard gap reaches zero once —
  over a date/set count (arbitrary) or interleaving now (splits the two slots
  before Standard ever closes).
- Q4 VOW is a list at the head of the order — over keeping it outside the
  stages, which leaves its cards double-counted in cube/Arena gaps.

## Deferred findings

- Generated Standard and Arena per-identity lists (only counts exist today):
  MTG-597's report.
- Verified-count measurement per set: MTG-597 report over directed tests and
  linked defects.
