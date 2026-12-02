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

- **Slice 2 — Resolve concept-review findings** — **next** (review `bebb23375`,
  `scratch/concept-review.page.html`).
  1. *One prior-art evidence rule.* `card-batch.md` step 2 (lines ~24-28),
     `card-implement.md` (~18-29) and `card-review.md` item 3 (~29-34) say
     "check Phase, Forge and XMage", while `concept-review.md` (~41) accepts one
     relevant precedent. Align all four on: each changed shared mechanism gets
     one source-cited design note in the plan (engine source or regression,
     adopt/diverge reason, matching directed Rust test); review verifies that
     citation against actual behavior; consult another engine only when the
     first leaves a rules or scaling question open; missing evidence uses the
     existing recovery path (reviewer supplies it). Keep the three engines as
     named sources and Manabot's filter constraints.
  2. *Performance goal is measured, not per-owner.* `card-implement.md` line 9
     "cleaner, simpler and faster" makes a pure rename fail. Rewrite: every
     slice keeps performance a goal; when execution changes, name the affected
     workload and judge it with the existing base comparison and `card-perf`
     stress states; claim a speedup only when measured.
  - Review choice (headless, reversible): answered the review's two questions
    as "another engine only for an open rules/scaling question" and
    "identical-execution rename satisfies the goal". Alternative passed over:
    keep the mandatory three-engine survey — repeats work each handoff.
  - Verify: `uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`
    and `lf help card-review` shows one consistent instruction.

## Card / engine / performance surfaces

- **Touched surfaces:** `.lf/skills/*.md` and `scratch/plan.md` only.
- **Native / Python / v11 / LLM-text / Academy / card ledgers:** unchanged.
- **Card test roots & handoff checks:** not applicable (no `managym/` or
  `manabot/` edits).
- **`card-perf` stress shapes:** none (no Rust/engine/card diff; route `clean`).
