# MTG-588 assumptions and questions

Recorded during headless kickoff (2026-12-01). All reversible; defaults taken in `scratch/plan.md`:

1. **Ledger status for Task 2 & Task 3 sections (Parts 2, 3, 609–616, 700–703/705+):**
   Marked `unreviewed` (renamed from `pending` per concept review) (with clear multiplayer/casual/procedure rows marked `out-of-scope`) rather than `needs`, so MTG-588 does not conflate deferred sections with verified missing engine mechanics. Guard test forbids `unreviewed` inside its reviewed-section list.
2. **Stickers (`123.6b #1`, `123.6c #1–#3`) and `Blatant Thievery` (`608.2f #1`):**
   Marked `out-of-scope` (Unfinity/casual stickers outside modeled competitive formats; Blatant Thievery requires 2+ opponents to exercise simultaneous multi-target control gain). `101.4 #1` (APNAP simultaneous sacrifice) applies in 2-player and is tested rather than excluded.
3. **Full-card fidelity gate on missing cards:**
   Cards that have any ability needing a whole new keyword mechanic (e.g. `Heart-Piercer Manticore` for Embalm, `Spitting Image` for Retrace, `Plague Spores` for Regeneration, `Stormscape Battlemage` for multi-kicker + Regeneration) stay `needs` rows instead of being authored with omitted abilities.
4. **CR 111.4 unnamed token naming (`Dwarven Reinforcements`):**
   Settled headless per concept review: ignored test + filed bug Task here; the rename (~50 tokens, naming vocabulary) is its own outcome.
5. **No content-hash or refresh script (Vision D):**
   Deferred out of MTG-588 per `scratch/design.md`.
6. **Concept review questions 1–3 (2026-12-01)** were unanswered; recommended answers (a) taken for all three — see plan "Concept review" section. Reversible until cards and tokens ship.

7. **CR 112.4 #1.** This example needs a stack continuous-effect model.
   The spell path reads colors from the spell's characteristics and the
   battlefield path applies color modifications to live permanents. No
   existing effect changes a spell's color and carries it into its successor
   appearance. The row records `stack-continuous-effects` as a missing
   subsystem, leaving the other Pass 1 examples independent of it.

8. **Pass 2 printing selection.** Use the regular printing when a card has
   showcase or etched variants in its debut set. Use the earliest paper
   token with the same characteristics, including the 2001 Magic Player
   Rewards Saproling.

9. **Worms of the Earth.** Keep CR 101.2 #1 and CR 608.3e #1 classified as
   needing land prohibitions and ordered optional payment. The land clauses
   in the plan cover the examples but leave the upkeep ability incomplete.
   The engine needs a choice in upkeep order that can accept two selected
   land sacrifices, accept damage or pass to the next player. Dryad Arbor
   has a complete definition and a separate land-play and mana test.
10. **Color exclusion.** Store a compact mask and serialize the excluded color
    names. A vector widened the inline `Game` past its existing size limit.
11. **Pass 4 receipt names.** The current checks had moved to the Foundations
    Special Guests recordings when this branch synced. Use `cr-examples` for
    the new semantic-kernel, authority and parity receipts and preserve the
    existing recordings.
12. **MTG-543 coordination (2026-12-01).** The coordination comment sent on
    behalf of Jack Heart says, “`cycling: bool` stays separate as an
    ability-kind/trigger marker (CR 702.29), NOT a cost part.” If MTG-543
    lands first, the sync should move `discard_source` to the replacement
    `PaymentCost` and preserve `cycling: true` and
    `FrameCompletion::Activated { cycling }`. MTG-543 has the reciprocal
    instruction if MTG-588 lands first. [PR #670](https://github.com/loopflowstudio/manabot/pull/670)
13. **As-built concept review questions (2026-12-01, at `71893a402`)** were
    unanswered; recommended answers taken: Q1 a (add `per` to block triggers
    here), Q2 a (delete `KeywordAction::Cycle`), Q3 all four small fixes.
    See plan Pass 5. Reversible until the new trigger fields ship.
14. **Block declaration event.** Pass both trigger forms the completed
    declaration. Batch occurrences bind the creature named by the trigger
    subject. Per-object occurrences bind its counterpart in the assignment,
    and their conditions retain their serialized shape. The regression
    exercises the same distinction as CR 700.1. Its ledger section is deferred.
15. **Post-Pass-5 concept review questions (2026-12-01, at `f3455cf2f`)**
    were unanswered; recommended answers taken: Q1 a (replace `per` on block
    triggers with an optional predicate for the other creature, reversing
    question 13's Q1), Q2 all three small fixes. See plan Pass 6.
    Reversible until the trigger fields ship.
16. **Third concept review questions (2026-12-01, at `cb31dcb94`)** were
    unanswered; recommended answers taken: Q1 a (document
    `Restriction::CantBlock` as the one spelling for who can't block; move the
    existing empty-predicate cards in a separate Task — three definitions,
    including a token, not two), Q2 a (add the nine doc comments here). See
    plan Pass 7.
17. **Sync with split card targets.** Register `m3c` in the existing `m`
    set crate and mount the `m11` and `m3c` tests in its matching test root.
    The ledger keeps its set-based test names and checks all card test roots.
    Put Tarmogoyf's printed characteristics in the shared crate so its card
    and named token use the same definition across the two crates.
18. **Casting restrictions.** Store each prohibition with the player it
    affects when evaluating the board. Void Winnower’s test checks the same
    spell from both sides. The printed ability still names its actor.
19. **Ship review search budget.** The headless pass chose to repeat the
    build loop for measured engine cost. The published head `11bab0bfc` does
    the same 20,608 search simulations and keeps the score and replay
    digests, but takes 122.572 s against a 120.041 s total budget and 3.329 s
    against a 3.191 s worst-reply budget. Both candidate samples are slower
    on all three seeds. The historical reference predates the PR base.
    Compare the release benchmark against `ea3c1fffa`, first attributing the
    no-reveal library move, ordinary blocker restriction scans, and priority
    cast-offer paths. Repair confirmed overhead and measure again with the
    existing digests. The compiled ship-review page records the evidence and
    [MTG-649](https://linear.app/loopflow/issue/MTG-649/use-one-static-rule-for-creatures-that-cant-block)
    tracks the independent checkpoint-sensitive blocking spelling migration.
    No new answer from Jack Heart was recorded. The order of future coverage
    work remains open.
20. **Local budget attribution.** Compare the release binaries on the same
    Apple M4 Max, using CPU time to assess the PR-base pair because the shared
    host heavily descheduled both runs. Stop the remaining samples of that
    pair after collecting a full run from each revision. The published Linux
    gate remains the timing authority.
21. **Fourth concept review questions (2026-12-01, at `ae6893e5a`)** were
    unanswered; recommended answers taken: reveal lifetime owned by a
    rules-state transition shared by zone moves and operation completion
    (not publication-only); CantCast carries its static source in the
    per-seat index and matches with `Asker` on every cast path. See plan
    Pass 9. Reversible until the new vocabulary ships.
22. **Sync onto the composed predicates.** Use main's recorded Academy
    command sequences as input to the fixture refresh. The combined catalog
    has its own `cr-examples-card-predicate` evidence and receipts. Each
    parent revision retains its original recordings.
23. **Library-top appearance storage.** Keep exposure history for each
    exact appearance still in the library. Re-exposure advances its
    generation in the same slot and allocates a viewer ID. Retained
    printing facts and the physical card stay attached to their existing
    position. Announcement choices defer access to each changed top.
24. **Fifth concept review questions (2026-12-01, at `25de8be31`)** were
    unanswered; recommended answers taken: cast exposure boundary on the
    in-flight rules operation; Academy shows the scoped block prohibition
    with its source, folding MTG-649 only if the pinned pilot holds; share
    only the hand-size read. See plan Pass 10.
25. **Pass 10 announcement state.** Record the original tops inline at the
    start of the outer rules operation, including when no permission grants
    access yet. This covers a grant that comes into force during payment
    without allocating on ordinary boards. Persist the changed seats in the
    canonical hash. Sampling can replace an unchanged unknown witness
    without performing a rules move.
26. **Pass 10 retained navigation frames.** Refresh the state digests reached
    by the original commands. The writer generated fresh match IDs and
    frame hashes. The remaining frame fields matched, so retain the original
    frames.
27. **Sixth concept review questions (2026-12-01, at `9f24b1236`)** were
    unanswered; recommended answers taken: the new top shows at the first
    resolution prompt after the last enclosing announcement is paid (mana
    activation concealment ends at paid costs); a loyalty ability stores one
    combined signed loyalty cost once locked. See plan Pass 11.
28. **Pass 11 rules readers.** Both samplers already read the same live
    library exposure as observations. The activation closes its announcement
    at paid costs and lets that shared read pick up the new top. The loyalty
    cost folds the same-source add/remove terms that MTG-543 exposes through
    its activation cost accessors, and locks the sum in `CostComponent::Loyalty`.
29. **Seventh concept review questions (2026-12-01, at `143d6edb6`)** were
    unanswered; recommended answers taken: a revealed object expires at the
    completed real shuffle/reorder; offers and exact replay bind the fresh
    appearance, hypothetical placements keep the known one. See plan Pass 12.
30. **Pass 12 library ordering.** Commit the whole placement after the final
    `OrderLibrary` selection, matching Scry and Academy's grouped confirmation.
    Partial choices keep the inspected cards in their original places. A
    retained top keeps its appearance when it stays in place through a
    chosen reorder. A shuffle retires it even at an unchanged rank.
31. **Eighth concept review questions (2026-12-01, at `dfab37e20`)** were
    unanswered. Recommended answers (retire the prior exact object even when
    the resolving instruction revealed it; the compound search-and-place
    instruction owns the CR 701.24b exclusion and exposure boundary) are
    recorded for the follow-on library Task, not built here. Reversible:
    a thirteenth pass could take finding 1 if review wants it in this PR.
32. **Compression scope.** Use `bbf0d6740` as the previous pass. Follow
    MTG-588 edits and their callers across the intervening main merges.
    The eighth review's library findings stay with the follow-on Task.
33. **Second ship review.** Advance to delivery. The completed paired Linux
    run at `5cbf69c3c` meets the existing budget with matching digests and
    20,608 simulations. Check the exact published head in delivery. Group
    instruction reveals and shuffle exclusion in
    [MTG-651](https://linear.app/loopflow/issue/MTG-651/preserve-reveal-and-shuffle-boundaries-within-library-instructions).
    File effect-produced block occurrences independently in
    [MTG-652](https://linear.app/loopflow/issue/MTG-652/emit-block-triggers-when-effects-add-blockers).
    Keep the missing-mechanic groups as proposals. The review records the
    remaining questions on coverage and library-work priority.
