# Headless decisions (MTG-623)

1. Use the existing slice sizes for large `Fix here` unifications. The alternative
   was a separate stacked Task after two slices.
2. Accept compatible `token_renames.rs` entries and reserve a human decision for
   a declared break. The alternative sent every token rename for review.
3. Keep pre-existing engine hotspots with Engine performance. Widening the
   card branch's performance scope would change that ownership.
4. Keep the goal in `docs/workflows.md#coverage` and guard commands in
   `docs/development.md#card-batch-handoff-checks` so both have a durable home.
5. Preserve MTG-542's prior-art pointers verbatim (`79b64df55`, `9affcead8`).
   Both merge orders were checked for duplicated pointers.
6. Accept recorded checks across scratch-only commits. Exact HEAD comparisons
   would rerun checks after the commit that records the test result.
7. Complete card-specific checks even when the inherited concept pass skips,
   so the handoff can recover missing or stale results on a card-only slice.
8. F1: rule text lives only in `concept-review.md`; the doc links it. The
   alternative kept both copies.
9. F3: `compress` reruns stale handoff checks in the `coverage` graph, including
   after earlier edits when compress itself makes none. The alternatives were a
   new graph step or CI as backstop.
10. F4: a passing rerun at `card-review` is recorded by nobody; `compress` reruns
   and records it. The alternatives were `realign` carrying it from the page or
   `card-review` editing the plan.
11. Link the handoff guide to the native rebuild command in `AGENTS.md`.
    Both documents previously carried the same command.
12. Keep MTG-542's later prior-art and regression-test guidance verbatim
    (`13062926c`). Place this Task's slice and review instructions where the
    three shared skill files merge cleanly in either order.
