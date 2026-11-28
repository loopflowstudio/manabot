# MTG-515: Constructed and set-level Limited legality in managym.format

## Outcome

A builder can ask how many copies of each card it may still add and whether
the main deck can stop. All three formats share native checks over the
CardDefId axis. Limited reads a known pool. SetLimited reads a legal card
list and treats every legal card as unlimited. Constructed reads a legal card
list, copy limit, copy-limit exemptions, and optional sideboard cap.
The named-deck API validates the main deck and sideboard together.

[The deck-building guide](../docs/deck-building.md#constructed-and-set-level-limited)
has the runnable examples and the array mask. The review order is in
[scratch/tour.yaml](tour.yaml).

## Passes

1. Built the shared rule, both fixed-list classes, bindings and stub, full-deck Limited issues, and rule tests in 0de8517d07.
2. Added the public API guard and recorded the additive format snapshot in 98c8e0133.

## Checks

- The documented Python examples reproduced their output on the rebuilt CPython 3.13 extension. The documented mask matched native offers.
- 33 focused Python tests passed across format legality, existing Limited foundations, and the public API. The API guard rejected removal of Limited.available.
- 17 focused Rust tests passed across format, deck admission, and decklist handling.
- The catalog has 1,127 eligible cards. SetLimited accepted all of them, and the TLA fixture was rejected as a known CardPool at 60 copies per card.
- In a local smoke timing, SetLimited construction over 1,127 names took under 1 ms and an offer batch of 512 Constructed rows took about 10 ms.
- Formatting and Ruff checks passed for touched source files. Clippy and the full suites are deferred to CI.

## Scope

Fixed-list offers clip to slots left. Pool-based Limited keeps its published
offers and dictionary diagnostics. Both new formats add basics by default,
with a Constructed option to disable automatic basics. The sideboard cap can
be zero or None, with the setup resource limit applying in both cases.
Arrays represent the main deck. No deck-belief consumer changes in this Task.

A set legality factory needs a per-set printing table. The current
`set_cards` lookup matches first-printing keys and omits earlier-key reprints.
