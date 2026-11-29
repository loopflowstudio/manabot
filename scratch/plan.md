# MTG-515: Constructed and set-level Limited legality in managym.format

## Outcome

A builder can ask how many copies of each card it may still add and whether
the main deck can stop. Both formats (`Limited` and `Constructed`) share native
checks over the CardDefId axis. `Limited(cards=None)` handles both known-pool
Limited (`pools=` / `pool=`) and set-level Limited (`Limited(cards)` without a
pool, treating every legal card as unlimited). `Constructed` reads a legal card
list, copy limit, copy-limit exemptions, and optional sideboard cap. Both
formats expose `of_sets` for supported cards printed in those sets, including
reprints. The named-deck API validates the main deck and sideboard together.

[The deck-building guide](../docs/deck-building.md#constructed-and-set-level-limited)
has the runnable examples and the array mask. The review order is in
[scratch/tour.yaml](tour.yaml).

## Passes

1. Built the shared rule, both fixed-list classes, bindings and stub, full-deck Limited issues, and rule tests in 0de8517d07.
2. Added the public API guard and recorded the additive format snapshot in 98c8e0133.
3. Unified named-deck diagnostics and fixed caps, count bounds, basic-land exemptions, section attribution, and Python bindings in 5f4edb562d.
4. Simplified native copy limits and kept named-deck counts sparse. All formats now use one Python input conversion for diagnostics.
5. Added reprints and both set factories, removed `FixedList`, improved sequence errors, enforced `include_basics=False`, and bounded all offers by open slots in b7d4c307d.
6. **Next: close the seams the concept review at 46c4ea18a found** (`scratch/concept-review.page.html`). All in this work:
   - `Limited::deck_issues` (`managym/src/format/limited.rs`) skips `self.check_pool` when `pool=` is given, so `Limited.of_sets(["tla"]).issues(40 Forest, pool=CardPool({"Giant Growth": 1}))` returns `[]` while `legal`/`available`/`build` raise `ValueError: Giant Growth: not legal in this format`. Call `check_pool` there. In `tests/training/test_format_legality.py`, assert `scoped.issues(..., pool=bad_pool)` raises, and test `format_card` for an off-set deck card against an in-set pool.
   - The minimum-size wording differs on one object: `DeckRules::issues` (`managym/src/format/mod.rs`, about line 292) maps only `Pool` to "Limited". Map `SetLimited` there too, so pool-less `Limited(cards)` reports "Limited requires at least 40 main-deck cards".
   - `managym.set_cards("tla")` raises PyO3's `Can't extract str to Vec`. Route it through `deck_bindings::string_sequence` like `of_sets`, and widen `managym/__init__.pyi` to `sets: Sequence[str]`.
   - Add an offline test in `managym/cards/tests/cards/scryfall.rs`: each `reprints.tsv` row names a unique, sorted `catalog()` key, and its reprint sets are lowercase, non-empty, and exclude the card's authored set.
   - Document in `docs/deck-building.md` and `managym/format.pyi` that pool-based GPU masks use `fmt.basics`, never `fmt.unlimited`, and that unscoped `Limited()` requires `pools=` (review Q1a below).
   This pass should show that all four Limited methods agree on one pool contract. After it, the release check can advance.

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
- Pass 5 passed seven focused Rust tests and all 63 available focused Python tests on CPython 3.13, including v9 and v11 pinned-pilot replays. The optional u1952 checkpoint was unavailable. The world content digest matched the pre-pass extension and the Scryfall refresh reproduced all 682 reprint rows byte for byte.
- Five guide examples ran as written and both array masks matched native offers. Constructing a TLA and TLE format took 0.3 ms locally, and 512 offer rows took 3.3 ms. The public API check, Ruff, Rust formatting on changed files, and `git diff --check` passed. Full suites and Clippy remain for CI.

## Scope

All offers clip to slots left in the main deck. Dictionaries and `Deck`
records share one validator per format. Both formats add basics by default,
and Constructed can forbid them. `fmt.basics` describes the world's basics.
The sideboard cap can be zero or None, with the setup resource limit
applying in both cases.

## Choices for ship-review (headless, reversible)

- **Review Q1 — unscoped `Limited().cards` / `.unlimited`:** kept as built (1a). Both return all 1,127 world-eligible cards, with a doc note added. Alternative 1b would return `None` for pool-only `Limited()`. That alternative was not taken because it makes the array typing optional. Changing the return type later would break callers on 0.2.x, so ship-review must confirm.
- **Review Q2 — set-code case:** kept strictly lowercase (2a). Normalizing case can be added later without a break. `set_cards(["TLA"])` returns `[]` silently, while `of_sets` raises on an unknown set.

## Deferred findings

- **Filed as separate Task `MTG-518` / `6f1512` (f2):** Wire `managym.format.Limited` and `Constructed` into `manabot.belief` closed-decklist consumers.
