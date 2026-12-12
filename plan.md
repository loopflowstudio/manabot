# Plan: Project graveyard-this-turn card flags into Experience v1 and Academy Inspect

## Outcome & demo

Graveyard cards put into the graveyard this turn carry `put_into_graveyard_this_turn`, `from_battlefield_this_turn`, and `discarded_this_turn` through Experience v1 (`LegacyCardView`) and Academy `CardState`, `Inspect`, `BoardCard` accessible names (including off-board tray cards such as Mayhem Spider-Islanders), and the rows of the graveyard popover, so two same-named graveyard cards are told apart without hovering. Cards from prior turns omit all three fields, keeping historical captures and existing payloads unchanged.

**Headless acceptance checks:**
1. Rust schema & round-trip:
   `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 --test experience_protocol_tests`
2. Python projection & live Spider-Islanders / Thrill of Possibility / battlefield-death / turn-change check:
   `uv run python -m pytest tests/academy/test_experience_protocol.py`
3. Frontend type-check, schema conformance, `inspect.ts`, `Inspect.svelte`, and `BoardCard.svelte` tests:
   `npm --prefix academy/ui run check && npm --prefix academy/ui test -- src/lib/protocol-conformance.test.ts src/lib/board/inspect.test.ts src/lib/board/Inspect.svelte.test.ts`

## Source of truth & affected surfaces

**Canonical source of truth (already implemented):**
- Rules/engine state: `TurnState::graveyard_arrivals` (`managym/src/flow/turn.rs`) records every graveyard entry this turn with `GraveyardArrival::{Battlefield, Discarded, Other}`, keyed by current `ObjectId` (CR 400.7) and cleared on turn change.
- Observation / Python binding: `CardData` (`managym/src/agent/observation.rs:2405-2407`) sets:
  - `put_into_graveyard_this_turn = card.arrival.is_some()`
  - `from_battlefield_this_turn = card.arrival == Some(GraveyardArrival::Battlefield)`
  - `discarded_this_turn = card.arrival == Some(GraveyardArrival::Discarded)`
  Already exposed on `managym.Card` (`managym/src/python/bindings.rs:1721-1743`), `managym/__init__.pyi`, `tests/public_api.json`, `Observation JSON`, `Scene`, and `manabot/semantic/text_observation.py`. No PyO3 binding or public API snapshot changes are needed.

**Wire authority & consumers to update:**
- **Rust protocol schema authority** (`managym/src/experience.rs`, `LegacyCardView`): add three optional `bool` fields (`from_battlefield_this_turn`, `put_into_graveyard_this_turn`, `discarded_this_turn`) with `#[serde(default, skip_serializing_if = "std::ops::Not::not")]`. Regenerate `protocol/experience-v1.schema.json` via `CARGO_BUILD_JOBS=2 cargo run --manifest-path managym/Cargo.toml -p managym --example export_experience_protocol -- "$PWD/protocol/experience-v1.schema.json"`.
- **Python protocol model** (`managym/experience.py`, `LegacyCardView`): mirror all three optional `bool` fields with `Field(default=False, exclude_if=lambda value: not value)`.
- **Experience projection** (`managym/experience_projection.py`, `_serialize_object`): emit each flag as `True` when set on `managym.Card`, omitting when false (alongside `face_down` and `drawn_this_turn`).
- **Academy TypeScript types** (`academy/ui/src/lib/types.ts`, `CardState`): add optional `from_battlefield_this_turn?: boolean`, `put_into_graveyard_this_turn?: boolean`, `discarded_this_turn?: boolean` (checked by `academy/ui/src/lib/protocol-conformance.test.ts`).
- **Academy shared card-turn phrasing** (`academy/ui/src/lib/board/inspect.ts`): add `cardTurnTerms(card)` returning sentence-case turn-history phrases in one place. A graveyard card has at most one arrival (`Option<GraveyardArrival>` in the engine), so the three flags fold through one ordered chain, never three independent conditions:
  - `drawn_this_turn` -> `'Drawn this turn'`
  - then exactly one of: `discarded_this_turn` -> `'Discarded this turn'`; else `from_battlefield_this_turn` -> `'Put into the graveyard from the battlefield this turn'`; else `put_into_graveyard_this_turn` -> `'Put into the graveyard this turn'`
- **Academy Inspect** (`academy/ui/src/lib/board/Inspect.svelte`): replace the single `drawn_this_turn` line with `{#if !permanent}{#each cardTurnTerms(card) as term (term)}<p class="state">{term}</p>{/each}{/if}`. This covers graveyard popover inspection (`Board.svelte:2223`), tray inspection (`Board.svelte:1994`), and history-line inspection (`subjectInspection`) automatically because all three pass the full `CardState` via `Inspect`.
- **Academy BoardCard accessible name** (`academy/ui/src/lib/board/BoardCard.svelte`): replace the inline `drawn_this_turn` entry in `facts` with lowercased `cardTurnTerms(cardState)` where `cardState = !permanent ? (card ?? (offered && 'zone' in offered ? offered : null)) : null`. Using `offered` when it is a `CardState` lets off-board tray cards (`Board.svelte:1992`, e.g., Spider-Islanders castable via Mayhem) expose `discarded this turn` in their `aria-label` without changing tray `data-object-id`, `data-travel-id`, or P/T plate layout.
- **Academy graveyard popover rows** (`academy/ui/src/lib/board/Board.svelte`, the `zoneShown.cards` list near line 2222): graveyard cards are listed here as bare names, not as `BoardCard`s, so this is the surface where the fact must show. Inside each row's `<button>`, after `{card.name}`, append lowercased `cardTurnTerms(card)` as a muted caption (`<small class="type-caption text-ink-3"> · {term}</small>`), which also puts it in the row's accessible name (the float preview is `aria-hidden`). Rows with no term render exactly as today; the same list serves exile, where the helper returns nothing.
- **Unchanged consumers (absent = false):** `managym/academy/arena_watch.py` omits all three flags (defaults to `False`, never invents unrecorded Arena arrival history); historical Experience v1 recordings and `protocol/fixtures/bolt-target.json` omit all three keys and round-trip byte-identically.
- **Docs (written):**
  - `docs/engine.md` (updated the Spider-Islanders / Thrill of Possibility graveyard arrival table to cover all three flags, removed the note that `LegacyCardView` omits them, and documented Experience v1 projection, public visibility, false omission, and Arena/legacy compatibility).
  - `docs/academy.md` (documented graveyard popover row captions beside the graveyard/exile count description, and graveyard-this-turn lines in Inspect and off-board tray card accessible names beside `Drawn this turn`).

## Boundaries & security

- **Visibility / information leaks:** Graveyards are public zones (CR 404.2); unlike `drawn_this_turn`, graveyard arrival flags are public to both seats and always recorded regardless of open/closed decklist. No redaction rule is needed in `redact_observation`.
- **Schema compatibility:** `LegacyCardView` uses `deny_unknown_fields` / `extra="forbid"`. Omitting false flags guarantees existing captures without these keys still parse and unchanged cards emit identical JSON. Strict readers pinned to an older `experience-v1` schema will reject payloads where a flag is true — matching the existing Experience v1 additive-field convention (`drawn_this_turn`, `Permanent.colors`).
- **Payload & runtime cost:** At most two short boolean keys per card that entered a graveyard this turn; zero per-frame allocations when false.
- **Security review:** Not needed (no auth, secrets, outbound data, or untrusted input boundaries change).

## What goes

- Inline one-off `drawn_this_turn` checks in `academy/ui/src/lib/board/Inspect.svelte` and `academy/ui/src/lib/board/BoardCard.svelte` are replaced by the shared `cardTurnTerms` helper in `academy/ui/src/lib/board/inspect.ts`.
- The obsolete sentence `"Academy's LegacyCardView omits all three graveyard arrival flags."` in `docs/engine.md`.
- **Exclusions:** No changes to Rust rules/engine (`managym/src/flow/`, `observation.rs`, `observation_json.rs`, `bindings.rs`, `scene/`), `manabot/semantic/text_observation.py`, `managym/__init__.pyi`, `tests/public_api.json`, `managym/academy/arena_watch.py`. `Board.svelte` changes only the popover row caption above.

## Passes

Pass 1 complete in `0e249e19e` with docs in `9e33739f0`. The browser test opens the graveyard list and focuses the discarded copy. Rust, Python, and TypeScript conformance passed. Python and browser checks reused a prebuilt Managym binding. Full suites and the production build remain for CI.

## Review targets

None open. Built review (decision pass 1) found all three plan-stage targets met in `0e249e19e`:

1. Popover row caption: met. `academy/ui/e2e/laptop-comfort.spec.ts` "the graveyard list identifies the copy discarded this turn" renders `Board.svelte` in Playwright, finds the bare `Spider-Islanders` row and the `Spider-Islanders · discarded this turn` row by exact accessible name, and passed locally.
2. One arrival phrase for all eight flag combinations: met. `inspect.test.ts` "reads at most one graveyard arrival for every flag combination" passed.
3. Wire shape is three optional bools on `LegacyCardView` in Rust, Python, schema and `CardState`; no arrival enum. A person should still confirm the shape before merge (`questions.md`, "Wire shape").

## Deferred findings

- Observation / `managym.Card` spell `Option<GraveyardArrival>` as three bools (eight representable states, four legal). Closing that split is a declared public-API break (`scripts/public_api.py record --allow-break`, Scene words, frozen v10/v11 columns) and a separate outcome; a new arrival origin should not add a fourth bool by default.
- The popover row caption is gated on `card.zone === 'GRAVEYARD'`, so a `drawn_this_turn` card would never caption a row there. No zone list shows hand cards today; note only.
- Rust `experience_protocol_tests` and the Python projection test were not re-run in the built review (no native rebuild in this pass); CI covers them.
