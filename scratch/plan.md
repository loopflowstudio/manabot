# MTG-515: Constructed and set-level Limited legality in managym.format

## Outcome

A builder can ask how many copies of each card it may still add and whether
the main deck can stop. Both formats (`Limited` and `Constructed`) share native
checks over the CardDefId axis. `Limited(cards=None)` handles both known-pool
Limited (`pools=` / `pool=`) and set-level Limited (`Limited(cards)` without a
pool, treating every legal card as unlimited). `Constructed` reads a legal card
list, copy limit, copy-limit exemptions, and optional sideboard cap, and exposes
`Constructed.of_sets(sets)` for supported cards printed in those Scryfall sets
(including reprints). `Limited` exposes `Limited.of_boosters(sets)` for
booster-openable cards in those Limited environments (including bonus sheets
such as the 61 TLE Source Material cards in TLA Play Boosters, and excluding
non-booster printings). The named-deck API validates the main deck and sideboard
together.

[The deck-building guide](../docs/deck-building.md#constructed-and-set-level-limited)
has the runnable examples and the array mask. The review order is in
[scratch/tour.yaml](tour.yaml).

## Passes

1. Built the shared rule, both fixed-list classes, bindings and stub, full-deck Limited issues, and rule tests in 0de8517d07.
2. Added the public API guard and recorded the additive format snapshot in 98c8e0133.
3. Unified named-deck diagnostics and fixed caps, count bounds, basic-land exemptions, section attribution, and Python bindings in 5f4edb562d.
4. Simplified native copy limits and kept named-deck counts sparse. All formats now use one Python input conversion for diagnostics.
5. Added reprints and both set factories, removed `FixedList`, improved sequence errors, enforced `include_basics=False`, and bounded all offers by open slots in b7d4c307d.
6. Unified Limited pool admission and minimum-size diagnostics, aligned set-code input errors, and added offline reprint checks and pool-mask guidance in 6ab430470.
7. Added a Scryfall booster index with the TLA Source Material pairing, replaced Limited's set factory with `Limited.of_boosters`, and recorded the API in 624f19768.
8. **Next: make the booster index mean "booster pool of a Limited environment".** Concept review at bed3ba057 (f1, live-verified) found `scripts/cards/refresh_printings.py` uses Scryfall's raw `card["booster"]` flag as the whole definition:
   - `plst` (The List, 210 cards) ships as a standalone booster set; only `tle` is excluded by hand.
   - Every post-`ecl` 2026 Premier set has `booster: false` in Scryfall, so `Limited.of_boosters` raises "unknown booster set" for `fra` (105 printed), `sos` (38), `hob` (21), `msh` (11) and `tmt` (8), the same as for a typo.
   - Other bonus sheets are unmapped: `stx`←`sta`, `bro`←`brr`, `woe`←`wot`, `mom`←`mul`, `fin`←`fca` (all 0 in host), yet the docs say "cataloged bonus sheets".
   - The generator reads production input from `managym/cards/tests/fixtures/tle-bonus-sheet.jsonl`.

   Pass 8 delivers (review Q1 option 1a, the recommended one, chosen headless):
   - Restrict booster sets to standalone Limited products: a Scryfall `set_type` allowlist (core, expansion, draft_innovation, masters), excluding `plst`, `tle` and memorabilia/promo/bonus-sheet sets.
   - Add a non-test bonus-sheet manifest beside the tables (e.g. `managym/cards/src/bonus_sheets.tsv`): whole-set pairings (`sta`→`stx`, `brr`→`bro`, `wot`→`woe`, `mul`→`mom`, `fca`→`fin`), plus TLE's 61 Source Material printing IDs →`tla`. The generator and the offline test both read it. The test fixture stops being build input.
   - For a standalone set with no `booster: true` printing, use an explicit, documented rule over Scryfall bulk fields (non-promo main-set printings, no `promo_types`, excluding Starter/Beginner-only printings). Verify it reproduces the flagged pool for a populated set such as `fdn` (276) or `tla` (286). If no rule matches populated sets exactly, fall back to 1b for those sets: leave them out, document the scope, and make the error name the missing index ("no booster index for fra; use Limited(cards)") instead of "unknown".
   - Offline `scryfall.rs` guards: `tle` and `plst` absent, every manifest pairing present in its host, and `fra`/`sos` present (or the documented 1b exclusion).
   - Correct `docs/deck-building.md:213-224`, AGENTS.md:703-705 and `managym/README.md:194` to the covered sets and bonus sheets.
   - Regenerate `boosters.tsv` from a fresh Scryfall Default Cards bulk download (none is cached locally). Re-check `reprints.tsv` and the world digest bytes, the 8,732 TLA trophy decks, and the guide examples. Patch-safe: the table only grows and loses `plst`.

   This pass should teach whether Scryfall fields can define booster pools for unflagged sets, or whether those pools need curated rows.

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
- Pass 6 passed 10 focused Rust tests and 41 focused Python tests on the rebuilt CPython 3.13 release extension. The five guide examples matched their documented output. The pool mask matched native offers, and the public API, Ruff, changed-file Rust formatting and `git diff --check` passed. Clippy and full suites remain for CI.
- Pass 7 passed six offline Rust catalog tests and 63 focused Python tests, including the API snapshot check and v9/v11 pinned replays on CPython 3.13. The optional u1952 checkpoint was unavailable. The old factory rejected 743 of 8,732 retained TLA trophy decks. The new factory accepted all 8,732 with or without their actual pools. All five guide examples and both offer masks matched. The reprints table and world digest matched their previous bytes, with a median 3.4 ms for 512 offer rows on the debug extension. Ruff, changed-file Rust formatting and `git diff --check` passed. Clippy and full suites remain for CI.

## Scope

All offers clip to slots left in the main deck. Dictionaries and `Deck`
records share one validator per format. Both formats add basics by default,
and Constructed can forbid them. `fmt.basics` describes the world's basics.
The sideboard cap can be zero or None, with the setup resource limit
applying in both cases.

## Choices for ship-review (headless, reversible)

- **Review Q2 (concept review at bed3ba057; earlier Q1) — unscoped `Limited().cards` / `.unlimited`:** kept as built (1a). Both return all 1,127 world-eligible cards, with a doc note added. Alternative 1b would return `None` for pool-only `Limited()`. That alternative was not taken because it makes the array typing optional. Changing the return type later would break callers on 0.2.x, so ship-review must confirm.
- **Review Q3 (earlier Q2) — set-code case:** kept strictly lowercase (2a). Normalizing case can be added later without a break. `set_cards(["TLA"])` returns `[]` silently, while `of_sets` raises on an unknown set.

- **Booster index for unflagged sets (Pass 8):** taking 1a. The alternative, 1b, scopes the index to Scryfall-flagged sets and documents the gap. It was passed over because `fra` has 105 supported cards and would otherwise be unusable through `of_boosters`. Adding sets later is patch-safe either way.

## Deferred findings

- **Filed as separate Task `MTG-518` / `6f1512` (f2):** Wire `managym.format.Limited` and `Constructed` into `manabot.belief` closed-decklist consumers.
