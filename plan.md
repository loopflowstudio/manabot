# Plan: typed AST traversal for history reads

## Outcome & demo
`history_reads.rs` computes `HistoryReads` by walking the typed `managym-state` AST, not
`serde_json::to_value`. A `#[derive(Walk)]` macro generates exhaustive child traversal, so a new
field or variant is visited without edits to the reader. The reader is ~25 leaf handlers.
`content_pack::spent_mana_read` uses the same walk (no `json.contains`). The `serde_json::Value`
scanner is deleted after a one-time parity check.

Demo (headless):
1. `cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter -E 'test(history_reads) | test(catalog_history_readers)' -j2`
2. Parity: during pass 2 only, a temporary test keeps the old scanner as `oracle_*` and asserts for
   every `default_content_pack().definitions()` row (and every token/emblem) that
   `walk_reads == oracle_reads`, dependency lists included, and `spent_mana_read` is identical.
   Pass count and card count go in the PR body. The oracle is deleted in pass 3.
3. `uv run python scripts/public_api.py --check`, `uv run python -m pytest tests/infra/test_release.py`,
   and the frozen-v11/digest tests stay green with no golden changes.

## Source of truth & affected surfaces
- Canonical AST: `managym/state/src/*.rs` (`ObjectDefinition`, `PrintedCharacteristics`, abilities,
  predicates, effects). Roots passed to `HistoryReads::program`: definitions, `trigger.ability`,
  activated abilities (`flow/zones.rs:768`, `flow/statics.rs`, `catalog_reads`).
- Consumers of `HistoryReads` (game, layers, zones, mana, scene, snapshot) see only the unchanged
  `HistoryReads` bitset API. Digests hash serde output and are untouched: Serialize is not changed.
- Absent/error: the old `Err => ALL` fallback (serde failure) disappears; walking is infallible.

## Mechanism (one choice)
New proc-macro crate `managym/state/derive` (`managym-state-derive`, syn 2/quote, both already
in Cargo.lock), re-exported from `managym-state` as `managym_state::walk::{Walk, Visitor}`.

```rust
pub trait Visitor { fn node(&mut self, node: &dyn Any) {}      // every Walk type, pre-order
                    fn field(&mut self, owner: &'static str, field: &'static str, value: &dyn Any) {}
                    fn variant(&mut self, ty: &'static str, name: &'static str) {} }
pub trait Walk { fn walk(&self, v: &mut dyn Visitor); }
```
- `#[derive(Walk)]` on structs/enums: for each field call `field(...)`, then `Walk::walk` on it; for
  enums call `variant(ty, name)` then walk payload. Generated `match` has no wildcard, so adding a
  field/variant compiles into the traversal. Attribute `#[walk(skip)]` for non-AST fields (only
  where serde also skips them); parity test catches divergence.
- Hand `Walk` impls: `Vec/Option/Box/Arc/SmallVec/tuples/maps`, leaf scalars/`&'static str`/`String`
  (no-op), plus the ~24 types with custom `Serialize` (`Keywords`, `TapCost`, `AdditionalTriggers`,
  `TriggerProgram`, ...) mirroring what they serialize. Leaves use a `walk_leaf!` macro.
- Handlers downcast `node: &dyn Any` to the ~25 reader types/fields (`Condition`, `TurnCount`,
  `CardPredicate` flags, `Keyword::Daybound`, ...) and match them; names mirror the old table
  entry-for-entry. `field(owner,"token_name"|"emblem_key"|"back_face"|"result")` feeds `dependency`.
- Rejected: `Serialize`-driven custom `Serializer` visitor (zero derives, but keeps the field-name
  string matching that makes the old scanner brittle); hand-written visitor (the 2,700-line
  attempt that triggered this Task); build.rs codegen.

## Boundaries & packaging
- The derive crate must stay out of wheels: add `{ path = "**/state/derive/**", format = "wheel" }`
  to `managym/pyproject.toml` exclude (next to `**/state/src/**`), add to workspace `members`
  (not `default-members`); sdist keeps it. Update `tests/infra/test_release.py` expectations and run
  `scripts/release/prepare.py` dry-run to see the staged sdist builds.
- Proc-macro is build-time only; no new runtime deps in `managym-state` (`serde_json` stays
  dev-dependency). Walk cost: `LazyLock` catalog scan only, same as today (check
  `bench_footprint`/Engine Budget unaffected, expect faster than JSON allocation).
- No security review needed: no auth, secrets, or untrusted input.

## What goes
- `serde_json::Value` walk/scan/`count_reads(&Value)`/`performed_reads(&Value)` in `history_reads.rs`;
  `Serialize` bound on `HistoryReads::program`; the `json.contains` scan in `spent_mana_read`.
- `serde_json` dep from `managym/src/Cargo.toml` only if nothing else uses it (python feature does).
- Temporary oracle + parity test (not committed).

## Passes
1. **Prove the risky part** (could sink the plan): derive crate + `Walk` for `Condition`,
   `CardPredicate`, `TurnCount` and their transitive closure, compile only the closure used by one
   definition type; run the walk on `ObjectDefinition` of 3 witness cards and match the oracle. If
   the custom-`Serialize` types need more than a mirrored `walk` each, reconsider.
2. **Full coverage + parity**: derive on all `state/src` AST types, hand impls for custom
   Serialize types, full leaf handlers; temporary oracle parity over every catalog definition,
   token and emblem; `spent_mana_read` ported.
3. **Delete and package**: remove oracle and JSON scanner, exclude derive from wheels, update
   release tests/docs (`managym/AGENTS.md` one line: new AST types derive `Walk`), run `public_api.py`,
   digest/v11 tests, `catalog_history_readers`, a full `cargo nextest` pass, then a wheel/sdist build.
