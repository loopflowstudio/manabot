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
  **next**. From the concept review at `d30d30aed` (both findings "Fix here";
  headless, took the recommended answer to its question: keep each mechanism's
  note and workload in the plan through review and `card-perf`).
  1. Preserve evidence across compaction: in `card-batch.md` step 2, place
     design notes and workloads in a `## Shared mechanisms` section of
     `scratch/plan.md`, outside slice summaries; in `card-implement.md`
     ("When deciding a loop"/iterate handoff) and `realign.md` ("Keep the plan
     short") collapse finished slices but keep that section until review and
     `card-perf` have read it. Review recovers an already-compacted note from
     the slice commit before re-researching. Passed over: keeping whole
     finished slices (every later session rereads history).
  2. One citation owner: verification, source selection and missing-note
     recovery live in `concept-review.md`; trim the duplicates in
     `card-review.md` (the "Cite prior art" passage and the paragraph before
     item 1) so item 3 keeps only card-specific work (directed interaction,
     filter against managym constraints, concrete missed case for realign).
  Verify: `uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`;
  `lf help card-review` states the citation check once.

## Card / engine / performance surfaces

- **Touched surfaces:** `.lf/skills/*.md` and `scratch/plan.md` only.
- **Native / Python / v11 / LLM-text / Academy / card ledgers:** unchanged.
- **Card test roots & handoff checks:** not applicable (no `managym/` or
  `manabot/` edits).
- **`card-perf` stress shapes:** none (no Rust/engine/card diff; route `clean`).
