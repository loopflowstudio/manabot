# MTG-515: Constructed and set-level Limited legality in managym.format

## Outcome

A builder can ask how many copies of each card it may still add and whether
the main deck can stop. Both formats (`Limited` and `Constructed`) share native
checks over the CardDefId axis. `Limited(cards=None)` handles both known-pool
Limited (`pools=` / `pool=`) and set-level Limited (`Limited(cards)` without a
pool, treating every legal card as unlimited). `Constructed` reads a legal card
list, copy limit, copy-limit exemptions, and optional sideboard cap.
The named-deck API validates the main deck and sideboard together.

[The deck-building guide](../docs/deck-building.md#constructed-and-set-level-limited)
has the runnable examples and the array mask. The review order is in
[scratch/tour.yaml](tour.yaml).

## Passes

1. Built the shared rule, both fixed-list classes, bindings and stub, full-deck Limited issues, and rule tests in 0de8517d07.
2. Added the public API guard and recorded the additive format snapshot in 98c8e0133.
3. Unified named-deck diagnostics and fixed caps, count bounds, basic-land exemptions, section attribution, and Python bindings in 5f4edb562d.
4. Simplified native copy limits and kept named-deck counts sparse. All formats now use one Python input conversion for diagnostics.

## Checks

- The documented Python examples reproduced their output on the rebuilt CPython 3.13 extension. The documented mask matched native offers.
- 33 focused Python tests passed across format legality, existing Limited foundations, and the public API. The API guard rejected removal of Limited.available.
- 17 focused Rust tests passed across format, deck admission, and decklist handling.
- The catalog has 1,127 eligible cards. SetLimited accepted all of them, and the TLA fixture was rejected as a known CardPool at 60 copies per card.
- In a local smoke timing, SetLimited construction over 1,127 names took under 1 ms and an offer batch of 512 Constructed rows took about 10 ms.
- Pass 3 passed five focused debug Rust tests and 29 focused Python tests on the rebuilt CPython 3.13 extension. All three guide examples ran as written. The public API check matched the existing snapshot.
- Formatting and Ruff checks passed for touched source files. Clippy and the full suites are deferred to CI.
- Compression passed all five native format tests and 30 Python format tests on the CPython 3.13 debug extension. The fixed-list guide reproduced its printed output and both masks matched native offers.
- After syncing to main at 0954092a62, 17 focused Rust and 54 focused Python tests passed, including the public API check. The three fixed-list guide examples ran against the rebuilt CPython 3.13 release extension. Ruff, Rust formatting on the changed files and `git diff --check` passed. Workspace-wide Rust formatting flagged two assertions in `decision_memory.rs` already present on main.

## Scope

Fixed-list offers clip to slots left. Pool-based Limited keeps its published
unclipped offers. Dictionaries and Deck records share one validator per
format. Both new formats add basics by default, with a Constructed option
to disable automatic basics. The sideboard cap can
be zero or None, with the setup resource limit applying in both cases.
Arrays represent the main deck. No deck-belief consumer changes in this Task.

A set legality factory needs a per-set printing table. The current
`set_cards` lookup matches first-printing keys and omits earlier-key reprints.

## Review choices (headless, for ship-review)

The concept review at afe8a706ad found no remaining in-scope findings; the
three choices below are its open questions.

- Explicit basics under `include_basics=False` stay unlimited (review Q1a).
  The earlier build capped Forest at 4 for a Standard caller excluding snow
  basics.
- Keep clipped fixed-list offers and the two classes (Q2a). Passed over:
  unclipped offers to match Limited, or one `DeckFormat` with factories.
- Keep `fmt.basics` on fixed-list formats, documented as world basics (Q3a).
  Passed over: dropping it so the name has one meaning; it is in the
  requested surface.

## Deferred findings

- Per-set printings table in `managym-cards` before any `of_sets`
  constructor: `set_cards` is first-printing only.
- Wiring `SetLimited`/`Constructed` into `manabot.belief` closed-decklist
  consumers.
