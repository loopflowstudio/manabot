# Card coverage operator queue

Slots: two card batches plus one correctness slot. Unify-refactor Tasks (like MTG-685) run when a batch exposes sprawl.

## Card slots, in order
1. MTG-582 VOW commons (#740), MTG-581 VOW 5 (#741, landing) — VOW closes with both
2. 4548d9 FRA Special Guests (running)
3. MTG-703 HOB 1 (running, includes Tarmogoyf)
4. MTG-706 HOB 2 (running, + Tarmogoyf), MTG-705 HOB 3, MTG-707 HOB 4 (after 533fb3 lands)
5. FIN (MTG-708): MTG-711, 712, 709, 714, 710, 715 (after 533fb3), 713 (Through the Ages)
6. MSH, then SOS → SPM, TMT → ECL, TRK (audit early), EOE → DFT, TDM
   Each set: include its Special Guests and bonus sheet.

## Correctness slot, in order
1. MTG-671 engine hang at declare blockers (running)
2. MTG-597 repeatable set audit (reports Limited bonus sheets / SPG separately)
3. MTG-683 resolving abilities stay on the stack until their final step
4. MTG-660 skip blocker/damage priority with no attackers
5. MTG-652 block triggers when effects add blockers
6. MTG-649, 651, 296, 227, 228, 240, 625, 631 (+387, 354, 359), 601, 416, 519, 603
7. File TRK early audit (move shared prerequisites into owning batches)
8. Audits: MTG-591 (XMage/Forge/Phase scenarios), 229 (CR index), 605 (fuzzing), 485, 592
   MTG-590 is Jack's, already started.
9. Refactor: MTG-492 duplicate grant / divided-damage representations

## Refactors (auto off; operator reviews at ship-review)
- 533fb3 one play-from-another-zone permission + one max-hand-size form + one exiled-with-source card-type query (running)

## Sprawl check each hourly sweep
For each merged coverage PR: state-crate variants added/removed; look for duplicate concepts across PRs.
