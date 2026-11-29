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

## Next pass (from ship-review)

1. **Per-set printings table in `managym-cards` and set-based format construction (f1):**
   - Add a per-set printings/reprints table in `managym-cards` so `managym.set_cards(sets)` returns every card printed in those sets (including reprints whose first-printing key belongs to an earlier set, e.g. *Lightning Strike* in `tla`), not only first-printing key prefixes.
   - Add safe set-based construction on `managym.format` (e.g. `of_sets` or set helper) backed by the printings table, with tests proving TLA includes *Lightning Strike* and other reprints, and update `docs/deck-building.md` and `tests/public_api.json`.
   - Note: check `tests/model/test_pinned_pilot.py` and content-pack digests; printings metadata must not alter card token identities or break pinned pilots.
2. **Delete the `FixedList` wrapper:**
   - Remove `FixedList` in `managym/src/format/mod.rs` (leftover from when `SetLimited` existed).
   - Store Constructed's fields (`limits`, `min_cards`, `max_copies`, `max_sideboard`) directly on `Constructed` and keep `Limited` holding only `set: Option<Vec<bool>>` (or equivalent legal-card mask) feeding `DeckRules`.
3. **Clear error for bare string passed as card list (f3):**
   - Reject a bare Python `str` passed to `cards` (on `Constructed` and `Limited`) or `unlimited` (on `Constructed`) with a clear `TypeError` (e.g. `"cards must be a sequence of card names, not str"`) instead of PyO3's `Can't extract str to Vec`.
4. **Error on explicit basic land with `include_basics=False`:**
   - In `Constructed(cards, ..., include_basics=False)`, raise `ValueError` if `cards` contains any basic land (making `include_basics=False` unambiguous: the format forbids basic lands). Update tests and `docs/deck-building.md` accordingly.
5. **Clip all `available(..., max_cards)` offers to `slots_left`:**
   - Clip pool-based `Limited.available(..., pools=pools)` non-basic offers to `min(pool - deck, slots_left)` just like `Constructed` and pool-less `Limited(cards)` (and `LimitedBuild.available`).
   - Delete the `Pool` vs. `Fixed` offer-ceiling branch in `DeckRules::available` and remove the now-unreachable `int32` offer overflow error path (`slots_left <= MAX_SETUP_CARDS` always fits `i32`). Update `docs/deck-building.md`, Rust tests, and Python tests (including `test_limited_offers_unclipped_pool_remainder` -> verify clipped offer instead, and `test_limited_offers_fit_signed_int32`).

Keep `fmt.basics` as world basics alongside `fmt.unlimited` (`3a`). Note that an interrupted `implement` pass already started work in this worktree (including `reprints.rs` / `reprints.tsv` / `refresh_printings.py`) — inspect what's already modified, complete all 5 items above, and verify everything cleanly.

## Deferred findings

- **Filed as separate Task `MTG-518` / `6f1512` (f2):** Wire `managym.format.Limited` and `Constructed` into `manabot.belief` closed-decklist consumers.
