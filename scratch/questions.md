# MTG-564 questions (headless defaults taken 2026-12-01)

1. Second watchdog escalation in one run: what happens to the first one's
   snapshot/journal? Took **latest wins** (escalations.jsonl keeps history).
   Alternative: numbered files per escalation.
2. Should an operator be able to stand a live run back down from detailed?
   Took **no, pinned until the run ends**; would be a separate Task.
3. Sustained slowdown after the first escalation: took **adapt** (fold the
   triggering sample into the trailing rate; escalations stop after a few
   updates). Alternatives: keep alternating standard/detailed, or stay detailed.
