# Ship review response (2026-11-29)

## Exact words from Jack Heart

> fix f1, file f2, fix f3 -- why do we need that wrapper

## Reading and actions

- **f1 (Fix here):** Add a per-set printings table in `managym-cards` so `managym.set_cards` includes reprints (such as *Lightning Strike* in `tla`) rather than matching first-printing keys only, and expose safe set-based format construction (`of_sets` or equivalent) on `managym.format`.
- **f2 (File Task):** Filed separate Task `MTG-518` (`6f1512`) for wiring `managym.format.Limited` and `Constructed` into `manabot.belief` closed-decklist consumers.
- **f3 (Fix here):** Reject a bare `str` passed to `cards` or `unlimited` in `Constructed` / `Limited` with a clear `TypeError` naming the parameter instead of PyO3's `Can't extract str to Vec`.
- **Remove `FixedList` wrapper:** `Constructed(FixedList)` was leftover scaffolding from when `SetLimited` existed. Delete `FixedList`, store Constructed's fields directly on `Constructed`, and store `set: Option<Vec<bool>>` on `Limited`.
- **Questions 1–3:** Unchanged (`1a`, `2a`, `3a` as built).
- **Outcome:** Return MTG-515 to `build` (`lf task run MTG-515 --from build`).
