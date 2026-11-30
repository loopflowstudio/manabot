# MTG-541 Plan: Derive card-printed deck copy-limit exceptions (Hare Apparent) in `managym.format`

## Outcome

`Constructed` derives Hare Apparent's printed "A deck can have any number of
cards named Hare Apparent." from the card definition, with no name allowlist.
Legality gates the exception (CR 113.6n: it cannot make an illegal card legal);
pool-based Limited still bounds it by pool count (CR 100.2b); explicit
`unlimited=[...]` stays as a separate format-level override and composes
idempotently. Hare Apparent is the only defined card with such an exception;
Tempest Hawk, Cid, Slime Against Humanity belong to their set Tasks and pick
the primitive up automatically.

## Done

- Pass 1 (`97730b5d3`): side-field design — `DeckCopyLimit {Unlimited, Max(NonZeroU32)}`
  on `CardDefinition` and `ObjectDefinition`, `Axis.deck_copy_limits`,
  `card_copy_limit` in `constructed.rs`, Limited pool test, Python tests in
  `tests/training/test_format_legality.py`, `format.pyi` and
  `docs/deck-building.md` text. Concept review at `a8c2c94be`
  (`scratch/concept-review.page.html`) ran `cargo test -p managym --lib format::`
  in debug: 9 passed. No other recorded test results for pass 1.
- Pass 2 (`955c9471a`) moved Hare Apparent's exception into `StaticAbility::AnyNumberInDeck`, gated it by format legality, and removed the side fields and unused fixed-count option.

## Concept review findings

- Pass-1 review (F1 side field → `StaticAbility`, F2 drop `Max(n)`, F3 cite
  CR 113.6n) all taken in `955c9471a`. **For ship-review:** F1 alternative was
  keeping the field plus a CLAUDE.md exception — passed over because it writes a
  second card model into the rules.
- Pass-2 review at `87055b551` (`scratch/concept-review.page.html`): concepts
  aligned, nothing structural. N1 (doc comment on `Axis.any_number`) applied in
  realign; N2 (`unlimited=[…]` input vs `fmt.unlimited` mask share a word) kept —
  both published and documented, a rename costs a deprecation cycle.
  Review reran debug `format::` 9, `deck_construction_ability` 1,
  `hare_apparent static_` 6 — all passed.

## Pass 2 verification

- 14 focused debug Rust tests passed across formats, game zones, Hare Apparent
  and static ability observability.
- 83 format, belief, pinned-pilot and public API tests passed against the
  rebuilt CPython 3.13 dev extension. The public API snapshot check passed.
  The rendered decision text includes the printed copy-limit sentence.
- The catalog digest moved. The Academy fixture refresh replayed the recorded
  offer labels, and 12 checked-demo and choice-navigation cases passed.
  The active Rust conformance evidence recorded 14 replay cases over 3,161
  commands. Its counts, outcomes and Phase report matched the prior evidence.
- Workspace `cargo fmt --all --check` reported 19 hunks already present at
  the start of the pass. Focused Clippy passed with `reversed_empty_ranges`
  allowed on the command line for the existing `1..=0` sentinel in
  `managym/src/flow/play.rs:1803`.

## Edge cases the tests already pin (keep passing)

`of_sets(["fdn"])` accepts 36+15 Hare Apparent; Llanowar Elves still capped at
4; `max_copies=1, include_basics=False` keeps Hare Apparent unlimited; non-FDN
formats keep it illegal and `unlimited=["Hare Apparent"]` raises; Limited pool
of 2 caps at 2.

## Deferred findings

- Engine Budget remains for CI.
- `card-perf`: many Hare Apparents yield n(n-1)/2 Rabbit tokens; existing
  stress states `duplicate-creatures`, `duplicate-tokens`, `triggers` cover the
  shape. No gameplay hot path changes.
