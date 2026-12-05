# MTG-605: Measure which card abilities resolve in bounded rules fuzzing

Direction: Extend MTG-50's `semantic_conformance` harness with a repeatable,
bounded rules-fuzzing mode (`ability-fuzz`) that enumerates every authored
ability across the card catalog, generates deterministic playable positions for
any set selection or the full catalog, measures per-card and per-family ability
resolution outcomes (resolved, legally declined, countered, fizzled,
intervening-if failed, and known unreachable/non-resolving), and catches,
minimizes, and retains every engine panic, hang, invariant break, or
reference/optimized divergence as a replayable failure receipt. File non-trivial
bugs surfaced by the full-catalog sweep as Tasks; fix cheap localized ones here.

## User-visible outcome

An engine developer or CI job runs one repeatable Rust command in debug mode
(with all `debug_assert!` guards active):

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  ability-fuzz \
  --sets all \
  --seed 24301 \
  --cases-per-card 2 \
  --max-commands 128 \
  --report target/semantic-conformance/ability-coverage.json \
  --failure-dir target/semantic-conformance/ability-failures
```

It prints a concise stdout summary and writes `ability-coverage.json` reporting:
- **Per-card ability coverage** for every non-fixture card in scope (all ~1,831
  cards for `--sets all`, or the requested `--sets` / `--cohort` / `--cards`),
  listing every authored ability slot (`front`, `back`, `meld`, `adventure`,
  `omen`, `prepared`, `cleave`) and whether it resolved, was legally declined,
  countered, fizzled, failed intervening-if, never resolved, or is classified as
  non-resolving/known-unreachable.
- **Per-family generator gap report** ranking ability families (e.g.
  `trigger:etb`, `trigger:chapter`, `activated:graveyard`, `spell:counter`,
  `replacement:draw`, `back_face:nightbound`) by resolution rate with sample
  unresolved cards.
- **Every distinct engine failure** (panic, hang, invariant break, `AgentError`,
  or reference/optimized divergence), each deduplicated by signature, minimized
  to a shorter failing action prefix, and saved as a self-contained JSON receipt
  under `--failure-dir` that replays deterministically with:

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  replay target/semantic-conformance/ability-failures/<receipt>.json
```

## Acceptance check

1. **Bounded cohort & report determinism** (headless, debug build):
   ```sh
   cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
     ability-fuzz --cohort smoke --seed 24301 --cases-per-card 2 --max-commands 128 \
     --report target/semantic-conformance/smoke-1.json \
     --failure-dir target/semantic-conformance/smoke-failures
   ```
   Exits `0` in under 15 seconds with peak RSS under 150 MiB, resolves >=75% of
   authored ability slots across the ~64-card `smoke` cohort, exercises
   `resolved`, `legally_declined`, `countered`, `fizzled`, and
   `no_resolvable_abilities` paths, and produces a report identical to a second
   run (excluding `elapsed_ms`).
2. **Positive control (panic, invariant break, hang, minimization & replay)**:
   ```sh
   CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
     --profile ci --ignore-default-filter --test-threads 2 \
     -E 'binary(semantic_conformance_tests)'
   ```
   All existing MTG-50 frozen/property/metamorphic tests stay green AND the new
   positive-control tests prove that an injected panic, invariant violation, and
   hang each produce a minimized `AbilityFailureReceipt` (`minimized_steps <
   original_steps`) that `replay_receipt` reproduces deterministically.
3. **Full-catalog sweep**:
   Running `ability-fuzz --sets all --seed 24301 --cases-per-card 2
   --max-commands 128` covers all ~1,831 real cards in `default_content_pack()`,
   completes within 90 seconds in debug mode (<200 MiB RSS), accounts for 100%
   of catalog cards in the JSON report, and every surfaced real bug is either
   fixed with a directed regression test or filed as a Task with its minimized
   receipt command.
4. **Zero engine regression**:
   `size_of::<Game>() <= 5248`, `tests/env/test_skip_forced_decisions.py`,
   `tests/test_public_api_contract.py`, and release `bench_steps`/`bench_search`
   digests remain unchanged.

## Source of truth

- **Card & ability inventory**: derived directly from `default_content_pack()`
  (`managym/src/cards/content_pack.rs`) and `world::set_cards`
  (`managym/src/world.rs`). Never a hand-maintained card list. Every
  `CatalogRow` with `!row.fixture` and `kind` in `{Card, BackFace, MeldResult}`
  is inspected across its `PrintedCharacteristics` (`spell_effects`, `inset`,
  `abilities`, `activated_abilities`, `mana_abilities`,
  `triggered_mana_abilities`, `replacement_effects`, `statics`, `keywords`).
- **Resolution events**: opt-in `AbilityCoverageSink` on `Game`
  (`Option<Box<AbilityCoverageSink>>`), populated directly at the rules engine's
  authoritative execution boundaries:
  - `managym/src/flow/resolution.rs`: `resolve_top_of_stack` (entry + fizzle on
    `resolution_targets == None`), `resolve_triggered_ability` (CR 603.4
    intervening-if failure), `counter_ability` (CR 701.6b).
  - `managym/src/flow/decision.rs`: `run_frame` (`FrameCompletion::Spell`,
    `FrameCompletion::Ability`), `execute_decision_action` (`Action::Decline`
    and `May`/`EachPlayerMay` decline while a frame is active),
    `GameEvent::SpellCountered { by: Some(_), .. }` (CR 701.6a).
  - `managym/src/flow/mana.rs`: `produce_tap` (fixed mana abilities and
    choice-output mana taps), `begin_mana_activation`/`complete_mana_upfront`
    (activated mana abilities), `resolve_mana_bonuses` (triggered mana
    abilities).
  - `managym/src/flow/proposed_event.rs`: `apply_replacement` (printed
    replacement/prevention effects via `ReplacementCandidate.identity`).

  **Finding & design choice (made for review)**: Active stack-resolution
  tracking lives inside `AbilityCoverageSink` (mirroring
  `PresentationSink::resolution` in `managym/src/flow/presentation.rs:351`),
  **never** in `EffectFrame` or `GameState`. `EffectFrame` derives `Serialize`
  and feeds `GameState::deterministic_hash()`, so adding fields there would
  invalidate `MATCH_STATE_HASH` and all 14 frozen cases in
  `conformance/semantic-kernel-w17-v6/`. Keeping the sink outside `GameState`
  and omitted by `Game::clone()` guarantees zero hash drift, zero search-clone
  overhead, and a single null-check branch when disabled. Passed over: inferring
  resolution solely from `GameEvent` (misses fizzled abilities, intervening-if
  failures, mana abilities, replacements, and legal declines).

## Affected surfaces and consumers

- `managym/src/flow/ability_coverage.rs` (new): `AbilityCoverageSink`,
  `AbilityKey`, `AbilitySlot`, `AbilityOutcome`, `AbilityCounts`.
- `managym/src/flow/game.rs`, `setup.rs`, `tick.rs`, `resolution.rs`,
  `decision.rs`, `mana.rs`, `proposed_event.rs`, `agent/env/snapshot.rs`:
  wire optional `ability_coverage: Option<Box<AbilityCoverageSink>>` (8 bytes,
  `None` default, `None` on clone) and deterministic `Game::tick()` loop bound
  (`MAX_TICKS_WITHOUT_DECISION = 50_000`).
- `managym/src/conformance/` (refactored from `managym/src/conformance.rs`,
  preserving every existing public item and MTG-50 contract):
  - `mod.rs`: existing MTG-50 `check_root`, `record_root`, `fuzz`,
    `replay_receipt` (extended to also dispatch `AbilityFailureReceipt`),
    `verify_properties`, `verify_metamorphic`.
  - `ability_catalog.rs`: catalog slot & family extraction from
    `default_content_pack()`, set/cohort/card selection, `no_resolvable_abilities`
    and `unreachable_known` classification.
  - `invariants.rs`: release-and-debug structural invariant checker
    (zone/object/permanent bijection, stack/zone bijection, attachment validity,
    action-space validity, `Observation::for_player` panic guard, optional
    reference/optimized lockstep).
  - `position_gen.rs`: two-tier playable position generator — Tier 1 focused
    playable midgame positions (legal 40-card decks + universal sparring kit
    with Changeling, Artifact, Enchantment, Planeswalker, Instant, Counterspell,
    Graveyard cards, and Lesson sideboard, initialized deterministically via
    `Game::scenario_*`) and Tier 2 pure Turn-1 legal set-pool games (zero
    injection) — plus `FuzzPolicy` (`SeekResolution` and
    `SeekDeclineAndCounter` modes).
  - `minimizer.rs`: failure classification (`Panic`, `Hang`, `InvariantBreak`,
    `AgentError`, `ReferenceDivergence`), signature normalization &
    deduplication, bounded pass-substitution / delta prefix minimization,
    `AbilityFailureReceipt` serialization & replay.
  - `ability_fuzz.rs`: sweep orchestrator with per-case watchdog thread
    (records chosen actions before `step()` so even infinite loops inside
    `mana.rs`/`layers.rs` yield exact replayable receipts), full report
    aggregation, and deterministic JSON/stdout output.
- `managym/src/bin/semantic_conformance.rs`: add `ability-fuzz` subcommand and
  extend `replay` transparently via `replay_receipt`. Existing `check`,
  `record`, `fuzz`, and `replay` invocations remain 100% compatible.
- `managym/tests/semantic_conformance_tests.rs`: add positive-control tests
  (panic, invariant break, hang, minimization, receipt replay) and bounded
  `smoke` cohort coverage assertion.
- `.github/workflows/ci.yml`: add a bounded `ability-fuzz --cohort smoke` step
  to the `semantic_conformance` job beside the existing MTG-50 `fuzz` step.
- **Unchanged consumers**: `manabot` Python API (`tests/public_api.json`),
  `managym/__init__.pyi`, `conformance/semantic-kernel-w17-v6/` frozen
  evidence, Academy protocol schemas, `bench_search`/`bench_steps` baselines.

### Design choices made for review

1. **Extend `semantic_conformance` binary** with `ability-fuzz` rather than
   creating a separate binary or Python script, so MTG-50 and MTG-605 share one
   CLI, one `replay` command, and run directly in debug Rust with full
   `debug_assert!` checks.
2. **Two-tier position generation (focused playable midgame + pure Turn-1
   set-pool games)** rather than Turn-1-only games (which miss high-mana,
   graveyard, nightbound, and counterspell abilities within bounded step caps)
   or arbitrary non-deck injection (which could create illegal card states).
   Every Tier 1 position uses a legal `PlayerConfig` deck and records its exact
   `PositionSpec` in failure receipts so replay needs no snapshot file.
3. **Continue-on-failure sweep with deduplicated minimized receipts** rather
   than MTG-50's fail-fast stop on the first bug, so one broken card never
   obscures the rest of the catalog's coverage or other distinct bugs.
4. **Dual hang detection**: deterministic `Game::tick()` iteration cap
   (`50_000`) plus a per-case worker-thread watchdog (`--case-timeout-ms`,
   default `5000`) backed by pre-step action logging. Passed over timeout-only
   (less deterministic) or counter-only (misses hangs inside `mana.rs` payment
   search like commit `469207c165`).
5. **Ability attribution for granted/inherited abilities**: print-indexed
   abilities attribute to `(source_definition_id, printed_index)` when
   `granted_by.is_none() && inherited_from.is_none() && acquired.is_none()`;
   granted abilities attribute to the grantor's definition (e.g. Aura/Equipment)
   via `granted_by` rather than misindexing the grantee's printed list.

## Absent and error states

- **Unknown set code or empty filter** (`--sets zzz` or `--cards nonexistent`):
  fail immediately before running any game with a clear CLI error naming the
  unknown set/card.
- **Card with no resolvable abilities** (vanilla, keyword-only, static-only):
  explicitly included in `cards` with `classification` (`vanilla` /
  `keyword_only` / `static_only`) and empty `abilities`, counted separately from
  `never_resolved_slots` so coverage percentages are honest.
- **Known unreachable abilities** (e.g. meld result when its partner card is
  excluded by `--sets`): marked `unreachable_known` with explicit
  `unreachable_reason` rather than silently omitted.
- **Missing `--failure-dir` or `--report` parent directory**: created
  automatically via atomic write (`.tmp` + rename).
- **Content digest drift on `replay`**: `AbilityFailureReceipt` binds
  `content_digest`; if the catalog changed, `replay` reports digest drift
  clearly (matching MTG-50's `FailureReceipt`).
- **Fixed bug on `replay`**: if a saved failure receipt no longer reproduces,
  `replay` exits non-zero reporting `"<path> no longer reproduces: <error>"`
  (matching MTG-50).
- **Non-zero exit on bugs**: `ability-fuzz` always writes the full report and
  all minimized failure receipts first, then exits non-zero if any failure was
  recorded (unless `--allow-failures` is explicitly passed for exploratory
  audits).

## Operational boundary

- **Measured baseline (M4 Max, debug dev profile `opt-level=1`)**: existing
  MTG-50 `semantic_conformance fuzz --cases 8 --max-commands 256` executed
  1,886 dual-executor commands (with full JSON+BLAKE3 checkpointing per step)
  in `3.02s` user time and `50.2 MiB` peak RSS.
- **Target budgets**:
  - `--cohort smoke` (~64 cards, 2 cases/card, 128 commands/case): `<15s` in
    debug, `<150 MiB` peak RSS.
  - `--sets all` (~1,831 cards, batched 2–4 target cards per position, 2 cases
    per batch + 16 Turn-1 games, 128 commands/case): `<90s` in debug,
    `<200 MiB` peak RSS (well under the laptop memory rule; single process).
  - Per-case watchdog default: `5000 ms`; per-step `Game::tick()` cap:
    `50_000` iterations; minimization budget: at most `64` replay trials per
    unique failure signature (skipping re-running slow hangs during delta
    minimization beyond prefix truncation).
- **Zero forced-decision regression**: `ability-fuzz` uses `skip_trivial = true`
  by default (only invoking `ConformancePair`'s existing `Game::new(..., false)`
  path when `--check-reference` is enabled, keeping
  `tests/env/test_skip_forced_decisions.py` green).

## Security and privacy

No auth, credentials, network calls, telemetry, untrusted external inputs, or
deployment surfaces are touched. Everything runs offline on local catalog data.
`lf security-review` is not required.

## Exclusions

- No second Comprehensive Rules engine or external oracle comparison (same
  boundary as MTG-50).
- No Python or Academy UI surface changes (`manabot`, `managym/__init__.pyi`,
  `academy/` stay untouched).
- No changes to `conformance/semantic-kernel-w17-v6/` frozen digests or
  `MATCH_STATE_HASH_VERSION`.
- No large-scale or long-running (multi-hour) fuzzing daemon; runs stay
  strictly bounded and deterministic.

## What goes

- `managym/src/conformance.rs` is replaced by `managym/src/conformance/mod.rs`
  (plus sibling submodules under `managym/src/conformance/`), keeping every
  existing public type, function, and test behavior intact.
- No existing tests, fixtures, or conformance corpora are deleted or weakened.

## Passes

### Pass 1: Ability coverage sink, catalog inventory, bounded cohort & positive control
Prove the entire architecture end-to-end on a small cohort before scaling:
- Implement `AbilityCoverageSink` (`managym/src/flow/ability_coverage.rs`),
  wire all engine resolution/decline/counter/fizzle/intervening-if/mana/replacement
  hooks and the `Game::tick()` loop guard, and verify `size_of::<Game>() <= 5248`.
- Split `managym/src/conformance.rs` into `managym/src/conformance/` and build
  `ability_catalog.rs`, `invariants.rs`, `position_gen.rs`, `minimizer.rs`,
  `ability_fuzz.rs`, plus `semantic_conformance ability-fuzz` and `replay`
  support for `AbilityFailureReceipt`.
- Add the deterministic `smoke` cohort (~64 real cards covering every major
  ability family) and positive-control tests in
  `managym/tests/semantic_conformance_tests.rs` proving panic, invariant-break,
  and hang capture, prefix minimization, receipt persistence, and deterministic
  replay.
- **Proves or falsifies the plan**: verifies that hooks do not disturb any
  MTG-50 digest or engine size ceiling, that debug speed and memory meet
  targets, and that `smoke` cohort coverage exceeds 75% across all outcome kinds.

### Pass 2: Full-catalog position generation, set filtering & generator gap closure
Scale to `--sets <csv|all>` (~1,831 cards) plus Tier 2 pure Turn-1 set-pool
games:
- Run the full-catalog debug sweep (`--sets all --seed 24301 --allow-failures`)
  and analyze the `families` gap table.
- Improve `position_gen.rs` and `FuzzPolicy` to close the highest-leverage
  generator blind spots (graveyard-loaded positions for flashback/disturb/delve/
  escape/reanimate, night-mode positions for nightbound DFCs, saga/planeswalker/
  aura/equipment/token/counter/life-gain/discard/sideboard coverage, stack
  response choreography for counterspells/fizzles, and explicit
  `unreachable_known` tagging where genuinely unreachable in a subset).
- Record before/after full-catalog resolution rates and per-family coverage in
  `.lf/scratch/`.

### Pass 3: Real-bug triage, cheap fixes & Task filing
Audit every distinct failure receipt surfaced by the full-catalog debug sweep:
- Reproduce each minimized receipt with `semantic_conformance replay`.
- Check open Tasks in `engine` to avoid duplicate filing.
- Fix small, localized bugs directly on this branch with directed regression
  tests in `managym/cards/tests/cards/<set>.rs` or `managym/tests/rules/`.
- File larger or architectural engine/observation bugs as Tasks (`lf task
  create`) in the `engine` wave with their exact minimized seed/receipt
  reproduction command.

### Pass 4: CI integration & final verification
- Add bounded `ability-fuzz --cohort smoke` to `.github/workflows/ci.yml`'s
  `semantic_conformance` job (keeping existing `fuzz` and artifact upload
  intact).
- Run `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, targeted
  `cargo nextest` suites (in debug), `tests/env/test_skip_forced_decisions.py`,
  `tests/test_public_api_contract.py`, release `bench_steps`/`bench_search`
  digest check, and report determinism verification.

## Done when

- Running `semantic_conformance ability-fuzz --sets all` deterministically
  reports per-card ability resolution (resolved, legally declined, countered,
  fizzled, intervening-if failed, never resolved, and non-resolving/known
  unreachable) and per-family generator gaps across all ~1,831 catalog cards,
  plus every distinct panic, hang, invariant break, or divergence with a
  minimized replayable receipt.
- `semantic_conformance replay <receipt.json>` reproduces saved ability-fuzz
  failure receipts deterministically, and automated positive-control tests guard
  panic, invariant-break, hang, and minimization behavior in CI.
- Real bugs surfaced by the full-catalog sweep are either fixed here with
  directed regression tests or filed as Tasks in the `engine` wave with
  minimized reproduction receipts.
- All existing MTG-50 conformance tests, forced-decision tests, public API
  checks, and engine size/digest budgets pass cleanly.
