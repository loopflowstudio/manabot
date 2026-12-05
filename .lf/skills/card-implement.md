---
extends: implement
---
## Card coverage

Read `managym/AGENTS.md` and `managym/cards/AGENTS.md` first.

- **Build one 30–50 minute slice per turn** (next cohort slice or batched review fixes), then return `iterate` if slices remain. Leave each touched rules owner clearer and simpler; claim speedups only after measuring.
- **Compose orthogonal, CR-faithful primitives.** Reshape cramped types before adding multi-axis variants. If a reused effect helper's verb no longer fits every caller, rename it across callers in this slice. Unify split vocabularies you touch (or plan a unification slice).
- **Keep core invariants intact:** complete offers under `skip_trivial`, replay/fork identity, viewer privacy, append-only v11 observation columns, untouched frozen v9/v10 inputs, and removed enum/record tokens retired in `managym/src/cards/token_renames.rs` so `tests/model/test_pinned_pilot.py` stays at zero drift.
- **Tests check the rules, not our reading of them.** For each shared mechanism and card, reproduce the scenarios the other engines' tests check (cited under `## Shared mechanisms`) alongside our own, in the affected card test roots.
- **Update notes and ledgers cleanly.** Update the set ledger (`fdn.jsonl`, `fra.jsonl`, etc.); mark blocked cards pending rather than hacking around missing authority. Add newly discovered mechanisms under `## Shared mechanisms` and expensive boards under `## Stress shapes` in `.lf/scratch/plan.md` (following [card-batch](card-batch.md)), collapse the finished slice to one line with its commit, and keep both sections intact through review and `card-perf`.
- **Defer branch-wide refreshes to the final slice.** Run `scripts/refresh_academy_fixtures.py` and the [handoff checks](../../docs/development.md#card-batch-handoff-checks) only on the final build slice or review-fix pass (resume at fixture refresh if the release extension already matches current Rust sources), recording results and tested commit in `.lf/scratch/plan.md`.
