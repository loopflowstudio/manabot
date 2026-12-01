# MTG-564 questions (headless defaults taken 2026-12-01)

1. Second watchdog escalation in one run: what happens to the first one's
   snapshot and journal? Keep the latest snapshot and one journal per
   producer. A re-arm between native boundaries continues the open journal.
   `escalations.jsonl` keeps the full history.
2. Should an operator be able to stand a live run back down from detailed?
   Took **no, pinned until the run ends**; would be a separate Task.
3. Sustained slowdown after the first escalation: took **adapt** (fold the
   triggering sample into the trailing rate; escalations stop after a few
   updates). Alternatives: keep alternating standard/detailed, or stay detailed.
4. Pinned (detailed) run that slows down: took **write row, snapshot and
   stacks as on base** (concept review 2026-12-01). Alternative: journal only.
5. Stand-down row event name: took **`stand_down`** over `disarm` before it
   reaches retained `escalations.jsonl` files.
6. During compression, kept journal ownership on the journal itself. The
   existing recording decision also governs when to clear the native mask.

## Ship-review assumptions (headless)

- Page 1a keeps the latest per-producer files. The event history is enough to
  locate repeated escalations, and QA saw the frozen journal replay after
  recovery. Numbered evidence would need its own retention rule.
- Page 2a keeps explicit detail pinned. Automatic recovery covers the L4
  incident that prompted the work. QA found no separate operator-pinned
  incident requiring a release control, so there is no follow-up Task for it.
