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
3. Next: finish the shared rule at Limited's boundary and fix the surface
   mismatches the as-built concept review (`scratch/concept-review.html`,
   reviewed at 78745de8c3) found. One pass:
   - `Limited::issues(pool, &BTreeMap)` delegates to `deck_issues` with an
     empty sideboard; delete the duplicate validator. Fixes the dict path
     double-reporting a rules fixture (`{"Crossroads of Destiny": 40}`) as
     `unsupported` + `pool_count` and dropping the 40-card minimum, and
     makes `fmt.issues(d) == fmt.issues(Deck(d))` for all three formats
     (dict diagnostics now carry `section="main"`; codes and wording stay).
     Update the Scope note that says Limited keeps dictionary diagnostics.
   - `Limited.py_available`/`py_build` take `max_cards: i64` and raise
     `ValueError` for out-of-range caps like the fixed-list formats; remove
     the `OverflowError` caveat from `docs/deck-building.md` (added in
     d332ace26b).
   - `count_rows` bounds counts to `0..=i32::MAX`, so unclipped
     `Limited.available` can't wrap a `2**31` pool entry to `-2147483648`.
   - Explicitly listed basics stay unlimited under `include_basics=False`
     (CR 100.2a); `include_basics` controls only automatic inclusion
     (`managym/src/format/mod.rs:332-352`). Fix `docs/deck-building.md:220`
     ("Every name in `unlimited` must be in `cards`") to what the code checks.
   - `DeckRules::issues` copy-limit section: `Main`/`Sideboard` when only that
     section holds the card, `None` when both do (`mod.rs:251-255`).
   - `__repr__` on `Constructed`/`SetLimited`; stub `Constructed.max_copies
     -> int`, `SetLimited.max_copies/max_sideboard -> None`; `issues(dict)`
     extracts a `PyDict` directly (reject non-string keys, bools, floats,
     negatives; keep 0 so `code="count"` still fires) instead of `json.dumps`.
   - Docs: say `fmt.basics` is world basics, `fmt.unlimited` the format's mask.
   - Tests: each of the above with the probe inputs from the review; rerun
     `scripts/public_api.py check` (record only if the stub narrowing changes
     the snapshot, additive/narrowing only).

## Checks

- The documented Python examples reproduced their output on the rebuilt CPython 3.13 extension. The documented mask matched native offers.
- 33 focused Python tests passed across format legality, existing Limited foundations, and the public API. The API guard rejected removal of Limited.available.
- 17 focused Rust tests passed across format, deck admission, and decklist handling.
- The catalog has 1,127 eligible cards. SetLimited accepted all of them, and the TLA fixture was rejected as a known CardPool at 60 copies per card.
- In a local smoke timing, SetLimited construction over 1,127 names took under 1 ms and an offer batch of 512 Constructed rows took about 10 ms.
- Formatting and Ruff checks passed for touched source files. Clippy and the full suites are deferred to CI.

## Scope

Fixed-list offers clip to slots left. Pool-based Limited keeps its published
unclipped offers; its dict and Deck diagnostics become one path (pass 3). Both new formats add basics by default,
with a Constructed option to disable automatic basics. The sideboard cap can
be zero or None, with the setup resource limit applying in both cases.
Arrays represent the main deck. No deck-belief consumer changes in this Task.

A set legality factory needs a per-set printing table. The current
`set_cards` lookup matches first-printing keys and omits earlier-key reprints.

## Review choices (headless, for ship-review)

- Explicit basics under `include_basics=False` stay unlimited (review Q1a).
  Passed over: HEAD's behavior where they follow `max_copies` unless also in
  `unlimited`; it silently caps Forest at 4 for a Standard caller excluding
  snow basics.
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
