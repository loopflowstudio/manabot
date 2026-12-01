# MTG-623 Coverage skill clarity

## Outcome

Card batches close engine vocabulary splits they extend. Concept review gives
each finding a disposition and realign puts it into the plan. Card performance
review uses measured new-card stress states and branch regressions.

## Completed passes

- Docs at `f44ae5bbc` document the coverage rules and handoff commands.
- Pass 1 at `810776320` updates the five skills and makes the handoff record reusable across notes-only commits.

## Pass 2: one rule text and complete handoff coverage (next)

The post-build concept review (`scratch/concept-review.page.html`) found
three `Fix here` items, all in text this branch wrote. Do them in one pass:

- **F1 one rule, one text.** `.lf/skills/concept-review.md` gains on its
  declared-break reason: "A compatible rename entry (`token_renames.rs`) is
  not a break." `docs/workflows.md` Coverage (lines ~148–168) keeps the goal
  and replaces the restated rule with a summary sentence linking the skill
  (review page has the draft). `card-review.md` item 4 drops its own
  token-rename sentence. Passed over (for ship review): keep both texts and
  add the sentence to the skill; it leaves the next divergence to happen.
- **F2 skip rule.** `card-review.md` line 6 becomes: "When the inherited pass
  skips, still do item 5. Rewrite the page only if a check fails." Matches
  headless decision 7's intent.
- **F3 stale record after card-review.** `engine-optimization` and `compress`
  edit code after `card-review`. `docs/development.md#card-batch-handoff-checks`
  states the staleness rule without naming one reader (card-review and the
  last code-editing step before `pr-publish` rerun stale checks and update the
  record); `.lf/skills/compress.md` gains "On a coverage branch, finish by
  rerunning stale card-batch handoff checks." Passed over (for ship review): a
  graph step before `pr-publish` (release build on every card branch) and
  leaving it to CI (the original failure).

Check: `uv run --no-project --with pydantic python scripts/check_loopflow_workflows.py`
and `lf help card-review` / `lf help compress` show the new lines. Re-walk the
F8 example from the skill text alone.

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
passed for all eight graphs. `lf list skill --json` matched the original
inheritance, and `lf help card-review` showed the inherited disposition rule.
Three-way file merges in both orders against MTG-542 commits `79b64df55` and
`9affcead8` preserved exactly one Phase, Forge and XMage pointer in each skill.
This prose-only Task exercised the workflow checker and disposition examples.
The documented native/Python guards and performance measurements run on card batches.

## Decisions for ship review

See `scratch/questions.md` for the headless decisions. The concept review's
alternatives and reasoning are in `scratch/concept-review.page.html`.

## Deferred findings

None.
