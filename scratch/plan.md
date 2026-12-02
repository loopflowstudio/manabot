# MTG-619 Plan: Engine clarity, simplicity, elegance, and performance in card coverage skills

Non-card Task running on the `coverage` Graph. Scope is limited to five
repository Loopflow skills (`.lf/skills/card-batch.md`,
`.lf/skills/card-implement.md`, `.lf/skills/card-review.md`,
`.lf/skills/concept-review.md`, `.lf/skills/realign.md`), including the merged
MTG-485 comparative prior-art scope.

## Current state against `main`

- Most of this scope already landed on `main` via MTG-623 (`59f878a5a`, PR #688),
  followed by per-set card test roots in MTG-586 (`cbcfcdc92`).
- Remaining wording gaps across all five skills were tightened in `1e0829d42`:
  - `.lf/skills/card-batch.md`: frames cohorts as how engine vocabulary gaps
    surface and plans unification slices rather than leaving two spellings.
  - `.lf/skills/card-implement.md`: adds leaving each touched owner cleaner,
    simpler, and faster as part of every slice (alongside the existing
    unification rule and `docs/development.md#card-batch-handoff-checks`).
  - `.lf/skills/card-review.md`: rejects `"not checked"` placeholders with a
    required checked, source-cited note and includes `catalog-keyed identities`
    among Manabot's prior-art filter constraints.
  - `.lf/skills/concept-review.md`: requires citing prior art (`phase-rs/phase`,
    XMage, or Forge) for shared rules mechanisms; unchecked placeholders are
    not a review.
  - `.lf/skills/realign.md`: defers only `File Task`/`Drop` items with a stated
    reason ("defer nothing else, PR size included").

## Slices

- **Slice 1 — Tighten the five coverage and review skills** — **done** (`1e0829d42`).
  - Verification: `uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`
    passed on `1e0829d42` (all 6 graphs compiled; all skills resolve).
  - Obsolete symbols deleted: none.

- **Slice 2 — Resolve concept-review findings** — **done** (see commit after
  `d6d0d4df3`). One prior-art rule across card-batch, card-implement,
  card-review and concept-review: one source-cited design note per changed
  shared mechanism (source, adopt/diverge, directed Rust test); reviewers verify
  it and consult another engine only for an open rules/scaling question.
  card-implement's performance goal now names the workload and claims speedups
  only when measured. Review choice (headless, reversible): recommended answers
  to both review questions; passed over a mandatory three-engine survey.
  Verified: `check_loopflow_workflows.py` passes; `lf help card-review` reads
  one consistent rule.

- **Slice 3 — Mechanism notes outlive slice compaction; one citation owner** —
  **done** (commit after `d4c95e450`). Notes and workloads live under
  `## Shared mechanisms` (card-batch), kept through review and `card-perf`
  (card-implement, realign); concept-review owns citation verification and
  recovers a missing note from the slice commit; card-review item 3 keeps only
  card-specific work. Verified: `check_loopflow_workflows.py` passes;
  `lf help card-review` states the citation check once (concept-review section).

- **Slice 4 — Card-only stress shapes survive until measured** — **done**
  (commit after `c572716f9`). card-batch step 4 writes one line per shape under
  `## Stress shapes`; card-implement and realign keep it whole until review and
  `card-perf` use it; card-perf step 1 reads it and recovers a missing line from
  the slice commit. Review choice (headless, reversible): a one-line shape
  record, not a mechanism note per stress case. Verified:
  `check_loopflow_workflows.py` passes; `lf help card-perf` names the section.

- **Slice 5 — One home for a card-only workload** — **done** (commit after
  `112babdef`). card-implement records a large-board workload under
  `## Stress shapes`; a changed shared mechanism's note points at that line;
  speedups only when measured. card-batch, concept-review and card-perf already
  agreed (design-note recovery only for changed shared mechanisms). Verified:
  `check_loopflow_workflows.py` passes; `lf help card-implement` reads it.

## Status

Concept review at `2641f88fe` (base `8857f06e5`) found the slice 5 finding
resolved and no further mismatch across the six coverage skills. No
implementation work remains; next is release/ship review. Deferred findings:
none.

## Card / engine / performance surfaces

- **Touched surfaces:** `.lf/skills/*.md` (now including `card-perf.md` in slice 4) and `scratch/plan.md` only.
- **Native / Python / v11 / LLM-text / Academy / card ledgers:** unchanged.
- **Card test roots & handoff checks:** not applicable (no `managym/` or
  `manabot/` edits).
- The branch adds no cards or large-board shapes, so there was no `bench_states` workload.

## Card performance check

Base `8857f06e5` and candidate `3710e21c2` share the same `managym` Git tree
(`1194104c36f5`). Both measurements used the same uninstrumented, locked
Cargo release build. Each default workload ran once per revision on the same
arm64 Mac, with retired instructions counted by `/usr/bin/time -l`.

| Workload | Base instructions | Candidate instructions | Change | Matching behavior digest |
| --- | ---: | ---: | ---: | --- |
| `bench_steps`, 512 games, 119,453 steps | 36,914,946,904 | 36,903,692,242 | −0.030% | `9897414478134187774` |
| `bench_search`, 40 decisions per seed | 632,447,698,135 | 632,387,169,026 | −0.010% | Seeds 1–3 in order: `16432375288198849020`, `12945150739141146268`, `200128212830785895` |

Route `clean`. Both instruction deltas fall within the 2% budget and every
behavior digest matched, including the full BLAKE3 search digest for each seed.
