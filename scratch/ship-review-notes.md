# Ship review response (2026-11-29)

## Exact words from Jack Heart

> fix f1, file f2, fix f3 -- why do we need that wrapper

## Reading and actions

- **f1 (Fix here):** Add a per-set printings table in `managym-cards` so `managym.set_cards` includes reprints (such as *Lightning Strike* in `tla`) rather than matching first-printing keys only, and expose safe set-based format construction (`of_sets` or equivalent) on `managym.format`.
- **f2 (File Task):** Filed separate Task `MTG-518` (`6f1512`) for wiring `managym.format.Limited` and `Constructed` into `manabot.belief` closed-decklist consumers.
- **f3 (Fix here):** Reject a bare `str` passed to `cards` or `unlimited` in `Constructed` / `Limited` with a clear `TypeError` naming the parameter instead of PyO3's `Can't extract str to Vec`.
- **Remove `FixedList` wrapper:** `Constructed(FixedList)` was leftover scaffolding from when `SetLimited` existed. Delete `FixedList`, store Constructed's fields directly on `Constructed`, and store `set: Option<Vec<bool>>` on `Limited`.
- **Questions 1–3:** Unchanged (`1a`, `2a`, `3a` as built).
## Follow-up words from Jack Heart

> 1. Explicit basics with include_basics=False: 1a stay unlimited when listed in cards (CR 100.2a, as built) · 1b cap at max_copies unless also in unlimited=.
> error?
>
> 2. Keep clipped offers (min(limit - deck, slots)) on Constructed while pool-based Limited(..., pools=pools) keeps unclipped pool - deck?
> this suggests an otnology error. maybe this defines the difference between a cosntructed format and a constructed deck rule
>
> but like Limited in a format, and i think we should support play where its open decklist, open pool but closed decklist, and and totally closed. btw counts count sideboard + maindeck right?
>
> yes update and restart the run

## Updated decisions

- **Explicit basics with `include_basics=False`:** Raise `ValueError` when a basic land is passed in `cards` with `include_basics=False` (making `include_basics=False` unambiguous: no basic lands in the format).
- **Clipped offers everywhere:** Clip pool-based `Limited.available(..., pools=pools)` non-basic offers to `slots_left` too (`min(limit - count, slots_left)` across both `Limited` and `Constructed`, removing the `Pool` vs. `Fixed` ceiling split and `int32` offer overflow path).
## Follow-up on TLA booster pool / TLE bonus sheet (2026-11-29)

> Astra finished scratch/slice2-astra.md (and caught a real corpus bug right away: Limited.of_sets(["tla"]) misses 61 TLE bonus-sheet cards in tla_trophies — adding tle-bonus-sheet.jsonl gives 347 eligible cards and 0 issues across all 8,732 decks, whose mains span 40–60 and sideboards 0–20).
>
> we should fix that here too
> giev me some optiosn for how to model that
>
> 1a works

## Updated decision (Option 1)

- Keep `managym.set_cards(sets)` and `Constructed.of_sets(sets)` as pure Scryfall set-code membership (`tla` = 286 cards).
- Add a booster-pool table in `managym-cards` (derived from Scryfall `booster: true` + bonus-sheet pairings such as `tla` ← the 61 TLE Source Material bonus-sheet cards) and expose `Limited.of_boosters(sets)`.
- Drop `Limited.of_sets` so Constructed uses `of_sets` and Limited uses `of_boosters` (preventing set-code vs. Play-Booster confusion by construction).
- Action: Paused `99b79ea0-b115-4dab-ac60-6b964b26b563`, updated `scratch/plan.md`, and restarted `build` (`lf task unpause MTG-515` + `lf task run MTG-515 --from build`).

## Final ship-review response (2026-11-29)

> lg2m ship it

## Reading and action

- Keep PR #646 as built at `1ac1cc4b3` (`1a`, `2a`, `3a`, `4a`), drop `f2` (`f1` already filed as `MTG-518`), and proceed to `deliver` (`lf task run MTG-515`).

