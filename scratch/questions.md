# Open questions (MTG-583)

1. Irreversible once runs write it: receipt build recorded as top-level
   `entry["identities"]` bound on `GameErrorLedger` (chosen, headless default from
   concept review) vs. `context["identities"]`. Surface at ship-review.
2. Should failed receipts also carry the source commit (like
   `checkpoint_source`)? Deferred; separate Task if wanted.
3. File concept-review finding 4 (one tri-state build check across
   `managym.replay`, `manabot.sim.replay`, `RecordWalker.build_differs`) as its
   own Task? Recommended yes.

## Headless ship review

1. Keep top-level `identities` on non-completed lines. A single exported line
   retains its build, and the ledger owns the evidence independently of caller
   context.
2. Leave the source revision in Etude. The existing run lookup provides it, and
   the review found no blocked diagnosis that would justify another Task.
3. Filed MTG-610 in Infrastructure for consistent build agreement across the
   replay commands and walker. It starts from the existing receipt schema.

These dispositions were made during headless review. There was no participant
reply.
