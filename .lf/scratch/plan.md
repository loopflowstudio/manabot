# MTG-649: Use one static rule for creatures that can’t block

## Outcome & demo

Every creature that unconditionally can't block is authored and evaluated through a single static rule—`StaticAbility::Restriction(StaticRestriction { kind: Restriction::CantBlock, scope: StaticScope::This, unless: None })`—spelled at every authoring site as `StaticAbility::restriction(StaticScope::This, Restriction::CantBlock)`, with no remaining empty-predicate `BlockRestriction::CantBlock(CardPredicate::default())` definitions anywhere in the catalog.

The three concepts stay three types, one each: a printed or scoped "can't block" is `Restriction::CantBlock`; "can't block this turn" is `Modification::CantBlock` on an effect record; "can't block [these attackers]" is `BlockRestriction::CantBlock(predicate)`. The wrong spelling regressed three times in a week because it was one line and the right one was five, so this Task makes the right one the short one and keeps exactly one guard, at the authoring boundary.

**What probes on `0f43790005` established:**
- `4433cd3240` (MTG-588, PR #684) already migrated `isd.vampire_interloper`, `fdn.vampire_soulcaller`, and `token.rat` (Redcap Gutter-Dweller's Rat token) to `Restriction::CantBlock` with `StaticScope::This`, removed `Game::cant_block_unconditionally` in favor of `Game::block_prohibition_sources` / `Game::unconditional_block_prohibitions`, and documented `BlockRestriction::CantBlock` as requiring a nonempty attacker predicate (`managym/state/src/card.rs:2119`).
- However, without a catalog guard or debug assertion, three Crimson Vow definitions added after `4433cd3240` regressed to `BlockRestriction::CantBlock(CardPredicate::default())`:
  1. `vow.voltaic_visionary` back face `Volt-Charged Berserker` (`managym/cards/src/vow.rs:1300-1302`), plus its test (`managym/cards/tests/cards/vow.rs:657`) asserting `BlockRestriction::CantBlock(_)`.
  2. `vow.falkenrath_forebear` (`managym/cards/src/vow.rs:2624-2626`).
  3. `vow.blood_hypnotist` (`managym/cards/src/vow.rs:3549-3551`).
- Because `Game::cant_block_unconditionally` is already gone, those three VOW creatures currently have a live bug: `Game::unconditional_block_prohibitions` misses them (so Academy omits their `CantBlock` badge/restriction), and `Game::can_block` / `Game::eligible_blockers` still include them until pairwise `blocker_can_block_attacker` rejects every attacker.
- In addition, `fdn.vampire_soulcaller` has no blocking test, `isd.vampire_interloper` and `token.rat` do not assert `permanent_details` (`PermanentRestriction::CantBlock`), and `unconditional_block_prohibitions` emits duplicate own `RestrictionView` entries if a creature with printed `Restriction::CantBlock` (such as Blood Hypnotist) is also affected by duration-limited `Modification::CantBlock`.

**Headless acceptance check (demo):**

```bash
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  -p managym-cards --test catalog --test observability --test vow --test fdn --test h_l --test a_c \
  -E 'test(every_block_restriction_has_a_nonempty_predicate) | test(every_static_and_cost_variant_reaches_the_learning_tokens) | test(voltaic_visionary) | test(falkenrath_forebear) | test(blood_hypnotist) | test(wanderlight_spirit) | test(vampire_soulcaller) | test(redcap_makes_nonblocking_rats) | test(cr_113_2a_vampire_interloper_cannot_block) | test(void_winnower_keeps_only_even_mana_value_opposing_creatures_from_blocking)')
uv run --no-sync pytest tests/model/test_pinned_pilot.py tests/model/test_checkpoint_binding.py tests/semantic/test_static_ability_tokens.py -q
```

All selected Rust catalog, observability, and card behavior tests pass in debug, and both the pinned `v11` pilot and the champion checkpoint vocabulary bind and replay identically with no `token_renames.rs` changes.

## Source of truth & affected surfaces

| Concept | Canonical source of truth | Consumers | Absent / error behavior |
| --- | --- | --- | --- |
| Unconditional static cant-block | `StaticAbility::Restriction(StaticRestriction { kind: Restriction::CantBlock, scope, unless })` collected into `LayerBoard::restrictions` (`managym/src/flow/statics.rs:933`) | `Game::restriction_sources(board, id, Restriction::CantBlock)` → `Game::block_prohibition_sources` (`managym/src/flow/combat_actions.rs:147-156`) | Absent when abilities are lost in Layer 6 or `unless` holds; creature becomes eligible to block. |
| Duration-limited cant-block | `Effect::ApplyContinuous` with `Modification::CantBlock` (`managym/src/flow/effects.rs:227`) | `Game::cant_block(id)` → `Game::block_prohibition_sources` | Expires normally at `EffectDuration` boundary. |
| Unified unconditional block prohibition | `Game::block_prohibition_sources` (zero-allocation iterator for `can_block`) and `Game::unconditional_block_prohibitions` (deduplicated `Vec<PermanentId>` for `permanent_details`) | `Game::can_block` / `Game::eligible_blockers` (`combat_actions.rs:928-948`), `Game::permanent_details` (`permanent_details.rs:194-245`) | Empty means creature is not unconditionally barred; duplicate same-permanent sources (e.g. own static + `Modification::CantBlock`) collapse to one `RestrictionView { kind: CantBlock, source: None }`, including when an external source sits between them (`[self, Void Winnower, self]` → `[self, Void Winnower]`; adjacent-only `Vec::dedup` is not enough). |
| Attacker-specific block restriction | `StaticAbility::BlockRestriction(BlockRestriction::CantBlock(predicate))` with `predicate != CardPredicate::default()` | `Game::blocker_can_block_attacker` (`combat_actions.rs:969-977`) only (`token.spirit`, `vow.soulcipher_board` / `Cipherbound Spirit`, `vow.wanderlight_spirit`) | Does **not** set `PermanentRestriction::CantBlock` or exclude from `eligible_blockers`. Empty `CardPredicate::default()` is rejected by the catalog guard in `definitions.rs`, the single owner of that authoring rule. The engine keeps no runtime assertion: an empty predicate still yields the right legality answer pairwise, so a debug panic there would guard a catalog convention on the per-pair path. |
| Learning tokens & shipped checkpoints | `managym/src/cards/tokens.rs` (`catalog_tokens`) | `tests/model/test_pinned_pilot.py`, `tests/model/test_checkpoint_binding.py`, `tests/semantic/test_static_ability_tokens.py`, `tests/model/test_record_coverage.py` | **Set-invariant**: `BlockRestriction::CantBlock` remains live via `token.spirit` / `Cipherbound Spirit` / `Wanderlight Spirit`; `StaticAbility::Restriction`, `Restriction::CantBlock`, and `StaticScope::This` are already live via `isd.vampire_interloper`, `fdn.vampire_soulcaller`, `token.rat`, `bfz.void_winnower`, `hob.gollum_the_abandoned`. No `token_renames.rs` entry or policy-input compatibility shim is needed. |
| Catalog-digest fixtures | `ContentPack::content_digest()` (`managym/src/cards/content_pack.rs:235`) | 5 Academy opening fixtures (`managym/academy/fixtures/*-opening-v1.json`) and active conformance receipt trio (`semantic-kernel-w17-v6`, `authored-match-w17-v2`, `authored-match-parity-w17-v2`) | Migrating the 3 VOW cards changes `content_digest` and `state_digest`. Refresh Academy fixtures via `scripts/refresh_academy_fixtures.py` (label-checked) and record a new named conformance receipt trio (`cant-block-static`), preserving all prior frozen receipts unchanged. |

## Boundaries & security

- **Performance & memory:** `Game::block_prohibition_sources` remains zero-allocation on the hot `can_block` path. Source deduplication lives only in `Game::unconditional_block_prohibitions` (called from `permanent_details`). `blocker_can_block_attacker` is unchanged. `StaticAbility::restriction` builds the same `StaticRestriction` value, so serialized definitions and `content_digest` move only for the three migrated VOW cards. Zero `GameState` size change. `bench_steps` and `bench_search` (`managym/perf/baseline.json`) use UR Lessons vs GW Allies and do not hash `content_digest`, so Engine Budget digests and throughput stay unchanged.
- **Build & test limits:** Run Cargo builds with `CARGO_BUILD_JOBS=2` and nextest with `--test-threads 2`, foreground only; no full-size training workloads locally.
- **Security:** No auth, secrets, outbound network, or untrusted input boundaries change. `lf security-review` is not required.

## What goes

- Three empty-predicate `StaticAbility::BlockRestriction(BlockRestriction::CantBlock(CardPredicate::default()))` literals in `managym/cards/src/vow.rs`:
  - `voltaic_visionary` back face `Volt-Charged Berserker` (`vow.rs:1300-1302`)
  - `falkenrath_forebear` (`vow.rs:2624-2626`)
  - `blood_hypnotist` (`vow.rs:3549-3551`)
- The stale `StaticAbility::BlockRestriction(BlockRestriction::CantBlock(_))` assertion in `managym/cards/tests/cards/vow.rs::voltaic_visionary_transforms_when_its_exiled_card_is_played` (lines 650–658) and its now-unused `BlockRestriction` import if unreferenced elsewhere in `vow.rs`.

**Exclusions (preserved unchanged):**
- Attacker-specific `BlockRestriction::CantBlock(predicate)` definitions (`token.spirit`, `vow.soulcipher_board` back face `Cipherbound Spirit`, `vow.wanderlight_spirit`) and all `BlockRestriction::CantBeBlockedBy(predicate)` definitions.
- Duration-limited `Modification::CantBlock` effects (`fdn.rs`, `vow.rs`, `tla.rs`, `psal.rs`) and opponent-scoped `bfz.void_winnower`.
- Frozen historical conformance receipts (`evidence-hob-3-4-skip-empty-combat.json` and older), `managym/src/cards/token_renames.rs`, `tests/fixtures/pinned_pilot/v11/game.json`, `managym/perf/baseline.json`, and `tests/public_api.json`.

## Passes

### Pass 1 — Baseline pilot check, engine invariant, VOW migration, and directed Rust coverage

1. **Before-change baseline:** Ensure `.venv` is synced (`uv sync --locked --python 3.13 --extra dev --extra artifacts --extra play --no-install-package managym`), build and atomically install the baseline CPython 3.13 extension, and run `tests/model/test_pinned_pilot.py` and `tests/model/test_checkpoint_binding.py::test_champion_checkpoint_token_vocabulary_binds` to record baseline parity before any edit.
2. **One short spelling (`managym/state/src/card.rs`, card sets):** Add `StaticAbility::restriction(scope: StaticScope, kind: Restriction) -> Self` beside `controller_has`, building `Self::Restriction(StaticRestriction { scope, kind, unless: None })`. Replace `BlockRestriction::CantBlock(CardPredicate::default())` on `Volt-Charged Berserker`, `Falkenrath Forebear`, and `Blood Hypnotist` (`managym/cards/src/vow.rs`) with `StaticAbility::restriction(StaticScope::This, Restriction::CantBlock)`, and move the four existing own-scope sites (`isd.vampire_interloper`, `fdn.vampire_soulcaller`, `token.rat`, `hob.gollum_the_abandoned` in `managym/cards/src/hob.rs:6251`) onto it so all seven "this creature can't block" definitions read the same. Point the `Restriction::CantBlock` and `BlockRestriction::CantBlock` doc comments at the constructor. The other `unless: None` restriction literals (other kinds or scopes) may stay as they are.
3. **Source deduplication (`managym/src/flow/combat_actions.rs`):**
   - In `Game::unconditional_block_prohibitions`, deduplicate returned `PermanentId`s while preserving first-seen order, non-adjacent repeats included (so a permanent with both printed `Restriction::CantBlock` and `Modification::CantBlock` emits one own `RestrictionView` even with an external source such as Void Winnower between them).
   - No assertion in `Game::blocker_can_block_attacker`; step 4 owns the nonempty-predicate rule.
4. **Catalog-wide guard (`managym/cards/tests/cards/definitions.rs`):** Add `every_block_restriction_has_a_nonempty_predicate` scanning `authored_definitions()` plus `(managym_card_sets().meld_results)()` so no authored front face, back face, token, emblem, or meld result can use `CardPredicate::default()` in `BlockRestriction::CantBlock` or `BlockRestriction::CantBeBlockedBy`.
5. **Directed Rust tests:**
   - `managym/cards/tests/cards/vow.rs`:
     - Update `voltaic_visionary_transforms_when_its_exiled_card_is_played` to assert `Restriction::CantBlock` (`StaticScope::This`), verify Volt-Charged Berserker is excluded from `eligible_blockers` / combat blocks, and reports `PermanentRestriction::CantBlock` (`source: None`) in `permanent_details`.
     - Add directed blocking + `permanent_details` coverage for `Falkenrath Forebear` and `Blood Hypnotist` (including Blood Hypnotist's duration-limited `Modification::CantBlock` on an opponent's creature and deduplicated `permanent_details` when targeting itself). The self-target case is the dedup test: assert exactly one `RestrictionView { kind: CantBlock, source: None }`, so it fails if deduplication is removed.
     - Extend `wanderlight_spirit_blocks_only_fliers` to confirm attacker-specific `BlockRestriction::CantBlock` does **not** report unconditional `PermanentRestriction::CantBlock` in `permanent_details`.
   - `managym/cards/tests/cards/fdn.rs`:
     - Add blocking + `eligible_blockers` + `permanent_details` coverage for `Vampire Soulcaller`.
     - Extend `redcap_makes_nonblocking_rats_and_trades_one_for_a_counter_and_a_card` to assert `eligible_blockers` excludes the Rat tokens and `permanent_details` reports `PermanentRestriction::CantBlock` (`source: None`).
   - `managym/cards/tests/cards/isd.rs`:
     - Extend `cr_113_2a_vampire_interloper_cannot_block` to assert `permanent_details` reports `PermanentRestriction::CantBlock` (`source: None`), and verify that losing all abilities in Layer 6 restores Vampire Interloper's ability to block (CR 113.2a).
   - Re-verify `bfz::void_winnower_keeps_only_even_mana_value_opposing_creatures_from_blocking` and `observability::every_static_and_cost_variant_reaches_the_learning_tokens`.
6. **Pass 1 checks:** Run `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, `cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings`, and the debug nextest targets (`catalog`, `observability`, `vow`, `fdn`, `h_l`, `a_c`, and `rules_tests` for `cr_509_blockers` / `cr_613_continuous_effects`).

### Pass 2 — Extension rebuild, checkpoint/pilot verification, and catalog-dependent fixture refresh

1. **Rebuild and atomically install** the CPython 3.13 extension from `managym/` (`uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels`).
2. **Post-change learning tokens & checkpoint compatibility:**
   - `uv run --no-sync pytest tests/model/test_pinned_pilot.py tests/model/test_checkpoint_binding.py tests/semantic/test_static_ability_tokens.py tests/model/test_record_coverage.py tests/model/test_input_scales.py -q`
   - `uv run --no-sync pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
   - `uv run --no-sync python scripts/public_api.py check`
   Confirm the pinned pilot and champion checkpoint vocabulary pass identically with zero `token_renames.rs` changes and zero `pinned_pilot.py record` churn.
3. **Refresh Academy opening fixtures:**
   - Run `uv run --no-sync python scripts/refresh_academy_fixtures.py` (verifies every recorded offer label matches before writing new `manifest_digest` / `state_digest`).
   - Verify with `uv run --no-sync pytest tests/academy/test_learn_setup.py tests/academy/test_choice_navigation.py tests/academy/test_academy_drift_gates.py -q`.
4. **Record new conformance receipt trio (`cant-block-static`), preserving prior frozen receipts:**
   - Stage a copy of `conformance/semantic-kernel-w17-v6/{manifest.json,phase-matrix.json}`, run `cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- record --root <staged-dir>`, copy its `evidence.json` to `conformance/semantic-kernel-w17-v6/evidence-cant-block-static.json`, and verify all 14 cases keep identical command counts (2,810 total) and outcomes. Update `managym/tests/semantic_conformance_tests.rs` to pin `evidence-cant-block-static.json`.
   - Point `conformance/authored_match_receipt.py` at `conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0-cant-block-static.json` and run `uv run --no-sync python scripts/generate_authored_match_receipt.py`; verify 174 commands and identical offers/events/winner.
   - Update `conformance/authored_match_parity.py` (`RECEIPT_PATH`, `AUTHORITY_SHA256`, `TERMINAL_STATE`) for `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0-cant-block-static.json`, run `uv run --no-sync python -m conformance.authored_match_parity write` and `verify` (confirming `RUL5_PARITY_OK`, 1,050 viewer checks, zero divergence), and document the active receipt in `conformance/README.md`.
5. **Final verification:**
   - Run `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 --test semantic_conformance_tests)`
   - Run `uv run --no-sync pytest tests/academy/test_authored_match_authority.py tests/academy/test_authored_match_parity.py -q`
   - Run `uv run --no-sync python scripts/verify_plan.py run`

## Docs

Edited in place before implementation:
- `docs/engine.md` (`### Blocking restrictions` — three-type rule, Falkenrath Forebear / Blood Hypnotist / Wanderlight Spirit examples, eligibility & `permanent_details` behavior, and catalog nonempty-predicate guard)
- `managym/README.md` (`### Combat declaration and damage rules` — concise summary linking to `docs/engine.md#blocking-restrictions`)
- `managym/cards/AGENTS.md` (`### Effects and abilities` — card-authoring constraint for `StaticAbility::restriction`, `Modification::CantBlock`, and nonempty `BlockRestriction` predicates)
