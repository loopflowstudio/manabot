# MTG-240: Apply keyword grants and removals in layer timestamp order

## Outcome & demo

Probing `managym` on `main` (`53d535a912`) shows that the original PR #419 (`fb5ad2c137`) code in `managym/src/flow/statics.rs` (`keywords_with` / `recorded_keywords_with`) was superseded by `managym/src/flow/layers.rs` in commit `423dd2fcde` (MTG-244), which applies resolved `EffectRecords`, static abilities, and keyword counters in Layer 6 dependency and timestamp order. However, four concrete gaps remain before MTG-240 is done:

1. **CR 613.7a slot-dependent timestamp tie-break on granted statics (`managym/src/flow/layers.rs:1318-1331, 3773-3795`)**: When `Modification::GrantStatic` grants a static ability to a permanent (e.g. `Rune of Flight` granting `"Equipped creature has flying"` to `Colossus Hammer`), `StaticEntry.timestamp` is clamped to `ctx.timestamp.max(host.timestamp)` and ties break on `NodeKey`, whose leading element is the grantor's `PermanentId` slot (`ctx.key.extended(id.0, ordinal)`). When the host re-attaches (`host.timestamp` advances past `ctx.timestamp`) and the grantor occupies a lower reused slot (`grantor_slot < host_slot`), the granted static sorts *before* the host's printed `LoseKeywords(Flying)` (or an older granted static flips after a newer one), violating CR 613.7a (*"the relative order of those timestamps remains the same"*) and making Layer 6 outcomes depend on internal `PermanentId` slot allocation.
2. **CR 613.7c entry keyword-counter timestamp drift on re-attachment (`managym/src/flow/layers.rs:1780-1783`)**: `evaluate_board` falls back to `p.timestamp` when `p.keyword_counter_timestamps` has no entry (a permanent that entered with a keyword counter). If an Aura/Equipment enters with a keyword counter and later re-attaches (`p.timestamp` advances, CR 613.7e), the entry counter jumps past intervening `LoseKeywords`/`LoseAllAbilities` records instead of keeping its entry timestamp (`p.id`, CR 613.7c/d). **No catalog card reaches this**: the only keyword counters are `DoubleStrike` and `Trample`, all three cards that place them use `Effect::put_counters` (which records the timestamp), and none is an attachment. The fix stays because it is one token; it gets one constructed test and no further machinery.
3. **CR 613.7a/e copied statics ignore re-attachment (`managym/src/flow/layers.rs:1729`)**: a copied permanent's printed statics take `copy_timestamp.unwrap_or(p.timestamp)`, so the copy record's timestamp replaces the permanent's and a later re-attach never renews it. Reachable with `Copy Artifact` copying `Colossus Hammer`: a creature that gained flying from a resolved effect and is then equipped with the copy should lose flying (the Hammer's static now has the attach timestamp), but the static still applies at the copy record's timestamp, before the grant. Probe this first with the directed test below; if it is green on the base commit, leave line 1729 alone and drop the `max` change.
4. **Missing directed regression and cross-observation parity coverage**: `managym/tests/rules/cr_613_continuous_effects.rs` only tests intervening-grant expiry with `LoseAllAbilities` (not `LoseKeywords`), never verifies the exact MTG-240 counterexample (`Indefinite LoseKeywords(Flying)` → `Indefinite AddKeywords(Flying)` → `EndOfTurn LoseKeywords(Flying)`) before and after cleanup, and has no cross-path parity test proving `Characteristics`, `Observation`, `ObservationJson`, v11 `InputRows`, `Scene`, `PermanentDetails`, `text_observation`, and `experience_projection` agree.

**User-visible outcome:** Layer 6 keyword grants and removals obey CR 613.7/613.8 across resolved effects, static sources, granted statics after re-attachment, keyword counters, and ability loss before and after cleanup, independent of internal permanent slot order, with every observation path agreeing and all continuous-effect records preserved uncoalesced.

**Headless acceptance check (demo):**

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter -p managym --test rules_tests cr_613_continuous_effects --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter -p managym-engine --lib scene::tests --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter -p managym-cards --test h_l khm:: --test-threads 2
uv run --no-sync python -m pytest tests/verify/test_shared_effect_transport.py
```

## Source of truth & affected surfaces

- **Canonical rules state:** `GameState::effects` (`EffectRecords`, untouched and never coalesced), `Permanent::{id, timestamp, counters, keyword_counter_timestamps}`, and `managym/src/flow/layers.rs::evaluate_board` → `Game::characteristics` / `characteristics_many` (`Arc<Characteristics>`).
- **Engine fix sites:**
  - `managym/src/flow/layers.rs`:
    - Add `acquired: PublicId` to `StaticEntry`, `SeedNode`, `DynamicNode`, `SourceSeed`, and `NodeContext`: the timestamp at which the object got the ability, before any CR 613.7a renewal. It is the same fact `GrantKey.timestamp` already names for granted triggers (`layers.rs:3421`), so it takes that word; do not introduce `relative_timestamp`.
    - Order `EvalNode::timestamp_key` by `(!cda, timestamp, acquired, key.as_slice())`. `timestamp` stays the effective CR 613.7a timestamp; `acquired` only orders effects whose effective timestamps tie, which happens exactly when one host's renewal lifted several of its statics to the host's timestamp. `NodeKey` remains the last, never-deciding tie-break for statics of one source in definition order.
    - For printed statics in `evaluate_board` / `build_seed`: `timestamp = copy_timestamp.map_or(p.timestamp, |t| t.max(p.timestamp))`, `acquired = copy_timestamp.unwrap_or(p.id)`, and include `seed.acquired == acquired` in the seed reuse check.
    - For `Modification::GrantStatic` (`layers.rs:3773-3795`): clamp `timestamp = ctx.timestamp.max(self.seeds[id.0].as_ref().unwrap().timestamp)` and set `acquired = ctx.timestamp` so printed vs granted and multiple granted statics preserve their pre-reattachment order regardless of `PermanentId` slot indices. A grant older than its host (grantor at T0, host enters at T1) ties at the host's timestamp from the start; `acquired` puts the grant first, and the order survives the host's later renewals. The CR leaves that tie open; older-acquired-first is the choice, asserted once.
    - For resolved records, keyword counters, and command-zone emblems: `acquired = timestamp`.
    - For entry keyword counters (`layers.rs:1780-1783`): fall back to `p.id` instead of `p.timestamp`, and say so on `Permanent::keyword_counter_timestamps` (`managym/state/src/permanent.rs:387`): an absent kind came in with the permanent and has timestamp `id`, the same convention `PermanentData.timestamp` uses for absence.
  - `managym/src/agent/observation_json.rs:987`: tighten the stale doc comment on `PermanentData.keywords` from *"printed keywords unioned with until-EOT grants"* to reflect layered effective keywords.
- **Consumers verified for agreement (no schema changes):**
  - Rules readers: `combat_actions.rs`, `sba.rs`, `resolution.rs`, `block_requirements.rs`, `damage.rs`, `statics.rs` (`Game::characteristics`).
  - Native observation & JSON: `managym/src/agent/observation.rs` (`PermanentData.characteristics.keywords`, `PermanentData.effects`, `Observation.shared_effects`) and `observation_json.rs`.
  - v11 policy input: `managym/src/agent/observation_encoder.rs` and `shared_effects.rs` (permanent keyword flags, open-keyword facts, `effects`/`effect_details`/`effect_members`).
  - Scene: `managym/src/scene/mod.rs` (`ObjectNode` card-frame keywords, `EffectiveCharacteristics` program, `EffectNode`).
  - Academy / Experience: `managym/src/permanent_details.rs` (`keyword_grants`) and `managym/experience_projection.py` (`keywords`, `effects`).
  - LLM text: `manabot/semantic/text_observation.py` (`effective keywords`, shared `Effect` lines).
- **Absent / error states:** Unchanged. No new optional wire fields, no new capacity failure modes, and no change to `EffectRecords` provenance.

## Boundaries, compatibility & security

- **World & evidence compatibility:**
  - Zero changes to card definitions, catalog tokens, content digests, `managym/__init__.pyi`, `tests/public_api.json`, `protocol/*.schema.json`, v11 layout, Scene columns/words, frozen `experiments/`, or pinned pilot fixtures.
  - `acquired: PublicId` (4 bytes) lives solely on private `layers.rs` evaluation/seed structs—0 bytes added to `GameState`, `Permanent`, or `Object`, keeping `bench_footprint` inline ceilings and `content_pack_clone_allocations` intact.
  - Conformance corpora, `elemental_world_tests`, and `managym/perf/baseline.json` (`bench_search` / `bench_layers`) must pass without digest drift or baseline rewrites.
- **Security:** No auth, secrets, outbound data, or untrusted input surfaces change; `lf security-review` is not required.

## What goes

- No files, symbols, tests, or fixtures are deleted; only the stale `observation_json.rs:987` doc comment is corrected.
- **Exclusions:** Do not coalesce `EffectRecords`; do not add compatibility shims or rename published fields; do not modify frozen experiments or card definitions; do not alter `spell_keywords` (stack spells have no `LoseKeywords` continuous effects).

## Passes

### Pass 1 — Layer 6 timestamp repair + directed debug rules & Scene coverage

1. Update `managym/src/flow/layers.rs`:
   - Thread `acquired: PublicId` through `StaticEntry`, `SeedNode`, `DynamicNode`, `SourceSeed`, `NodeContext`, and `EvalNode::timestamp_key` (keeping `NodeKey` layout unchanged so `coverage_static_source` stays intact).
   - Clamp `GrantStatic` against the host's effective timestamp (`self.seeds[id.0].as_ref().unwrap().timestamp`) with `acquired = ctx.timestamp`; use `copy_timestamp.map_or(p.timestamp, |t| t.max(p.timestamp))` and `copy_timestamp.unwrap_or(p.id)` for printed statics.
   - Change entry keyword counter fallback at `layers.rs:1783` from `.unwrap_or(p.timestamp)` to `.unwrap_or(p.id)`.
2. Update the stale doc comment at `managym/src/agent/observation_json.rs:987`.
3. Add directed debug tests. Write each defect's test before its fix and see it fail on the base commit; a test that is green before the fix does not cover the defect (defect 1 only shows when the grantor's slot is below the host's).
   - `managym/tests/rules/cr_613_continuous_effects.rs`:
     - Exact MTG-240 counterexample (`Indefinite LoseKeywords(Flying)` → `Indefinite AddKeywords(Flying)` → `EndOfTurn LoseKeywords(Flying)`) on both `Gray Ogre` and `Serra Angel`, verifying `Game::characteristics`, `Observation::for_player` (both viewers), `ObservationJson` round-trip, v11 `InputRows` (flying column + 3→2 `effects` rows with distinct timestamps), `Game::permanent_details` (`keyword_grants`), and uncoalesced `EffectRecords` before and after cleanup.
     - Static sources, `LoseAllAbilities` / `LoseNonManaAbilities`, keyword counters (including an entry keyword counter on a re-attaching Equipment), `HexproofFrom` under `LoseKeywords(Hexproof)` + intervening grant + expiry, and CR 613.8 dependency with a keyword-reading static.
     - CR 613.7a slot-order independence: `Colossus Hammer` + `Rune of Flight` (and two conflicting granted statics) when the grantor reuses a lower `PermanentId` slot (`grantor_slot < host_slot`) and `Hammer` re-attaches.
   - `managym/cards/tests/cards/khm.rs`: add a slot-inversion regression beside `cr_613_7a_rune_keeps_its_flying_grant_after_the_hammer_reattaches`.
   - Copied statics (defect 3), in the card test root that owns `Copy Artifact`: `Copy Artifact` enters as `Colossus Hammer`; a creature gains flying from a resolved effect; the copy then equips it. The creature has no flying and +10/+10, and the copy's v11 copy fact and `PermanentData.timestamp` name the timestamp its statics now apply at.
   - Older-grant tie: a grantor older than its host; the granted static applies before the host's printed one, before and after the host re-attaches.
   - `managym/src/scene/tests.rs`: verify Scene projection (`ObjectNode` card-frame `flying` flag, `EffectiveCharacteristics` program, and 3→2 `EffectNode`s) on the MTG-240 counterexample before and after cleanup.
4. Run debug Rust checks: `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, `rules_tests`, `managym-engine --lib`, and `managym-cards --test h_l khm::`.

### Pass 2 — Python observation parity & full debug/native/world gates

1. Rebuild the local `managym` extension atomically per `managym/AGENTS.md` (`uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels` from `managym/`, atomic replace of `_managym.cpython-313-darwin.so`).
2. Add a focused Python cross-path parity test in `tests/verify/test_shared_effect_transport.py` using real catalog cards (`Colossus Hammer`, `Rune of Flight`, `Emerald Charm`):
   - Equip `Colossus Hammer` (static `LoseKeywords(Flying)`), enchant `Hammer` with `Rune of Flight` (intervening flying grant), resolve `Emerald Charm` mode 3 (`EndOfTurn LoseKeywords(Flying)`), verify `Observation`, v11 `observation_arrays`, `capture_text_decision`, and `managym.experience_projection` agree before cleanup (no flying, active `LoseKeywords` shared effect) and after cleanup (flying restored, EOT record expired).
3. Run required validation gates in foreground:
   - `cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings` (with `PYO3_PYTHON`)
   - Debug Rust rules, card, conformance, world, and footprint/allocation checks (`rules_tests`, `conformance_tests`, `semantic_conformance_tests`, `elemental_world_tests`, `content_pack_clone_allocations`, `managym-cards` affected targets + `observability`, `bench_footprint`, `bench_layers`, `bench_search`)
   - `uv run --no-sync python scripts/public_api.py check`
   - `uv run --no-sync python -m pytest tests/verify/test_shared_effect_transport.py tests/verify/test_observation_parity.py tests/semantic/test_text_observation.py tests/test_public_api_contract.py`

## Shared mechanisms

**Static-effect order key `(timestamp, acquired)` in `flow/layers.rs`.** CR 613.7a gives a static ability's effect the later of its object's timestamp and the timestamp of the effect that created the ability, and says that when the object is renewed, all of its statics move together "but the relative order of those timestamps remains the same" (the rule's own example is `Rune of Flight` on `Colossus Hammer`). `timestamp` is the first half of that sentence, `acquired` the second. Cited scenario: the khm slot-inversion test. Reference engines have no precedent to copy: Phase clamps the same way (`host_timestamp.max(recipient_timestamp)`) and breaks ties on `(controller, source_id)`, the same storage-order dependence being removed here; Forge reads the host card's layer timestamp for every static on it. XMage was not checked.

## Deferred findings

- After a re-attach, an entry keyword counter applies at `p.id`, which v11 no longer ranks (`timestamp_ranks` reads the renewed timestamp and only mapped counter timestamps). No catalog card puts a keyword counter on an entering attachment, so nothing observable changes today. The first such card should record the counter in `keyword_counter_timestamps` when `attach` renews the timestamp, in that card's Task.
- `Game::attach` is the only writer of `Permanent.timestamp`; CR 613.7f/g renewals (turning face up or down, transforming) are not modelled. This diff does not touch that mechanism.

## Docs

- `docs/engine.md` (`### Layer 6 keyword timestamps`)
- `managym/README.md` (`### Types and abilities during entry`)
