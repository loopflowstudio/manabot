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

- **Slice 4 — Card-only stress shapes survive until measured** — **next**.
  Concept review at `08aedd5d5` (finding 1): a stress shape for existing
  primitives (e.g. one Food resolving under many distinct life-gain listeners,
  measured at trigger ordering; cf. `mixed-life-gain` in
  `managym/examples/bench_states.rs`) lives only in its slice, so compacting a
  card-only slice drops it before `card-perf` reads it. Only
  `## Shared mechanisms` has a lifetime through measurement.
  Fix (recommended answer to the review's question, headless and reversible;
  passed over requiring a full mechanism note per stress case, which would make
  authors research rules they reuse unchanged):
  - `card-batch.md` step 4: record each large-board shape as one line under
    `## Stress shapes` in `scratch/plan.md` (cards, decision reached, dimension
    varied); a mechanism note's workload points at its line.
  - `card-implement.md` ("Keep mechanism notes through review", performance
    goal) and `realign.md` ("Keep the plan short"): keep `## Shared mechanisms`
    and `## Stress shapes` whole until review and `card-perf` have used them;
    a shape noticed during implementation gets its line before the slice ends.
  - `card-perf.md` step 1: read shapes from `## Stress shapes` (recover a
    missing one from the slice commit).
  - Verify: `uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`;
    `lf help card-perf` names the section.

## Card / engine / performance surfaces

- **Touched surfaces:** `.lf/skills/*.md` (now including `card-perf.md` in slice 4) and `scratch/plan.md` only.
- **Native / Python / v11 / LLM-text / Academy / card ledgers:** unchanged.
- **Card test roots & handoff checks:** not applicable (no `managym/` or
  `manabot/` edits).
- **`card-perf` stress shapes:** none (no Rust/engine/card diff; route `clean`).
