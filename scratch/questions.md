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
