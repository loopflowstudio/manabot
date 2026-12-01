# MTG-623 Coverage skill clarity

## Outcome

Card batches close engine vocabulary splits they extend. Concept review gives
each finding a disposition and realign puts it into the plan. Card performance
review uses measured new-card stress states and branch regressions.

## Completed passes

- Docs at `f44ae5bbc` document the coverage rules and handoff commands.
- Pass 1 at `810776320` updates the five skills and makes the handoff record reusable across notes-only commits.

- Pass 2 at `1994c7a9b` gives the rule one home, preserves the review skip, and refreshes stale handoff checks before publishing.
- Post-Pass-2 concept review F4: `docs/development.md` named `card-review` as a
  writer of the handoff record, but the review step writes only its page.
  Realign corrected the doc: `card-review` runs missing and stale checks and
  reports failures; `card-implement` on a fix pass and the last code-editing
  step before `pr-publish` record. No skill change was needed.

## Acceptance

Cold read of `lf help card-review` and the final planning, implementation,
realign and performance skills against MTG-542 (PR #673):

| Finding | Disposition | Trigger in the skill |
| --- | --- | --- |
| F3 turn-history readers | `Fix here` | The diff extends the family with `CardsDiscardedThisTurn`. A compatible token rename keeps the pinned pilot binding. |
| F8 `CostComponent::Discard` beside `DiscardMatching` | `Fix here`, subject to checking for a declared break | The diff edits the shared cost owner. Immediate player-visible gain plays no part in the decision. |
| F15 `PaymentCost` migration | `File Task` naming MTG-543 | MTG-543 owns an overlapping migration of the same type. |
| Engine-wide `StaticSourceIndex` | Routed by `card-perf` to Engine performance as a pre-existing hotspot | Card review traces costs and checks the planned stress shapes. The performance step uses measurements to route the work. |

`uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`
passed for all eight graphs after Pass 2. The resolved `lf help card-review`
keeps item 5 active on a skipped review and gates page rewrites on failure in
that case. Its F8 path runs from item 4 through the inherited `Fix here` rule
to a planned pass in `realign` when a compatible rename suffices. A declared
break still needs a human decision. `lf help compress` shows the coverage
handoff check even on a pass with no edits.

In Pass 1, `lf list skill --json` matched the original inheritance.
Three-way file merges in both orders against MTG-542 commits `79b64df55` and
`9affcead8` preserved exactly one Phase, Forge and XMage pointer in each skill.
This prose-only Task exercised the workflow checker and disposition examples.
The documented native/Python guards and performance measurements run on card batches.

## Decisions for ship review

See `scratch/questions.md` for the headless decisions. The concept review's
alternatives and reasoning are in `scratch/concept-review.page.html`.

## Deferred findings

None.
