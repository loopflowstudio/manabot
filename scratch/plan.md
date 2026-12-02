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

- **Slice 5 — One home for a card-only workload** — **next**. Concept review
  at `2ddc163a5` (finding 1): `.lf/skills/card-implement.md` lines 10–13 ask for
  the workload "in the mechanism's note" whenever the slice changes what
  executes, while the next paragraph sends a card-only large board to
  `## Stress shapes`. A new Food life-gain listener built from existing
  triggers would get a needless design note (and a prior-art citation and
  directed test for a shared rule that did not change). Fix: record a
  large-board workload under `## Stress shapes`; a changed shared mechanism's
  note references the applicable shape; keep "claim a speedup only when
  measured". Check that card-batch, concept-review and card-perf wording agree
  (recover a missing design citation only for a changed shared rule). Review
  choice (headless, reversible): the stress-shape line suffices for card-only
  workloads, per the review's recommendation; passed over a design note per
  workload because it duplicates the board description and extends prior-art
  review to ordinary card authoring. Verify with
  `check_loopflow_workflows.py` and `lf help card-implement`.

## Card / engine / performance surfaces

- **Touched surfaces:** `.lf/skills/*.md` (now including `card-perf.md` in slice 4) and `scratch/plan.md` only.
- **Native / Python / v11 / LLM-text / Academy / card ledgers:** unchanged.
- **Card test roots & handoff checks:** not applicable (no `managym/` or
  `manabot/` edits).
- **`card-perf` stress shapes:** none (no Rust/engine/card diff; route `clean`).
