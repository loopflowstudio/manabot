# MTG-623 Coverage skill clarity

## Outcome

Card batches close engine vocabulary splits they extend. Concept review gives
each finding a disposition and realign puts it into the plan. Card performance
review uses measured new-card stress states and branch regressions.

## Completed passes

- `f44ae5bbc` documented the coverage rules and handoff commands.
- `810776320` applied the rules to the skills and kept results valid across notes-only commits.
- `1994c7a9b` centralized dispositions, preserved review skips and refreshed stale checks before publishing.
- `c61dbe724` distinguished review findings from the handoff results recorded by implementation and compress.
- `aa82877cc` shortened the coverage guide and skills and linked the native rebuild procedure.

## Acceptance

Cold read of `lf help card-review` and the final planning, implementation,
realign and performance skills against MTG-542 (PR #673):

| Finding | Disposition | Trigger in the skill |
| --- | --- | --- |
| F3 turn-history readers | `Fix here` | The diff extends the family with `CardsDiscardedThisTurn`. A compatible token rename keeps the pinned pilot binding. |
| F8 `CostComponent::Discard` beside `DiscardMatching` | `Fix here`, subject to checking for a declared break | The diff edits the shared cost owner. Immediate player-visible gain plays no part in the decision. |
| F15 `PaymentCost` migration | `File Task` naming MTG-543 | MTG-543 owns an overlapping migration of the same type. |
| Engine-wide `StaticSourceIndex` | Routed by `card-perf` to Engine performance as a pre-existing hotspot | Card review traces costs and checks the planned stress shapes. The performance step uses measurements to route the work. |

After compress, all eight graphs passed
`uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`.
Resolved skill help preserves cross-consumer checks on a skipped review and
handoff checks on a coverage compress with no edits. Three-way merges in both
orders against MTG-542 commits `79b64df55` and `9affcead8` reproduced the
skills from that pass with one Phase, Forge and XMage pointer each. The
publication pass incorporated MTG-542's later prior-art and directed-test
guidance (`13062926c`) and checked that all three shared skills merge in both
orders with identical output. It also clarified that review findings are
written to `scratch/concept-review.page.html`.

QA checked the native and Python handoff selectors against their test files.
The handoff suite and performance measurements run on card batches. This
skill-and-docs branch does not change the engine.

## Decisions for ship review

See `scratch/questions.md` for the headless decisions. The concept review's
alternatives and reasoning are in `scratch/concept-review.page.html`.

## Deferred findings

None.
