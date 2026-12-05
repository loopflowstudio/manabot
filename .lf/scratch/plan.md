# MTG-296: Activated abilities may target their own source unless the clause says another

## Outcome & demo

Activated abilities may legally target their own source whenever it matches the clause's `TargetSpec` and `TargetRequirement.another` is `false`, and exclude their own source (at priority availability, target offers, retargeting, and resolution) only when `TargetRequirement.another` is `true` (CR 115, 602.2b, 608.2b, 115.7).

**Probe finding on `main` (`6819b1f63e`):** The engine fix and card-flag updates described in the original brief already landed in earlier PRs (`a2931b6b2f` removed the unconditional source exclusion and marked `Deserter's Disciple`, `Earth Kingdom Protectors`, and `North Pole Patrol` with `another: true`; `45ddf3bca7` unified `AbilitySource` and added an offer-only check on Diaochan; `9e8e89dcc3` unified spell, ability, and trigger target announcement into `managym/src/flow/targeting.rs`). A full audit of all 161 catalog definitions with targeted `ActivatedAbilityDefinition` (plus all `Modification::GrantActivated` grants, tokens, and emblems) found all 13 `"another target"` / `"other target"` activated abilities already carry `another: true`, with zero missing flags and zero false positives.

What remains to close MTG-296 cleanly is the directed Diaochan test where the opponent actually chooses Diaochan (currently `ptk.rs` only checks that Diaochan is offered and then picks a Gray Ogre) plus engine-level regression tests in `managym/src/flow/target_authority_tests.rs` pinning availability, offers, resolution, graveyard activations, and retargeting for `another: false` vs `another: true`.

**Demo (headless acceptance check):**

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter \
  --test n_r -E 'test(diaochan)' --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter \
  -p managym-engine --lib -E 'test(activated_ability_source_targeting)' --test-threads 2
```

Both suites pass in debug:
1. In `managym/cards/tests/cards/ptk.rs`, Diaochan's opponent chooses Diaochan itself and resolution destroys Diaochan (alongside the controller's chosen creature), and when Diaochan is the sole creature on the battlefield her ability is still offered and both players may choose her to destroy her.
2. In `managym/src/flow/target_authority_tests.rs`, activated abilities with `another: false` vs `another: true` prove exact CR 115 / 602.2b / 608.2b / 115.7 polarity across battlefield priority availability, target offers, retargeting, and graveyard activations.

## Source of truth & affected surfaces

- **Canonical rule & single authority:**
  - `TargetRequirement.another` (`managym/state/src/ability.rs`) — defaults to `false`; set via `TargetRequirement::another(...)`, `Effect::another_target(...)`, or explicit struct field.
  - `Game::target_clause_filter` and `Game::target_is_source` (`managym/src/flow/resolution.rs`) — the sole source-exclusion filter shared by every targeting path.
- **Verified consumers (all already clean on `main`):**
  - Target announcement & priority availability: `Game::clause_candidates` (`managym/src/flow/targeting.rs`) called by `activation_targets_available`, `activation_target_action_space`, `advance_activation_targets`, and `announcement_target_action` for both `ActivationSource::Permanent` and `ActivationSource::Card` (as well as spells and triggers).
  - Resolution re-validation (CR 608.2b): `Game::resolution_targets` → `Game::target_fits_clause` (`managym/src/flow/resolution.rs`).
  - Stack retargeting and copied abilities (CR 115.7): `Game::target_change` → `Game::target_fits_clause` (`managym/src/flow/retarget.rs`), plus `Some(target) != live` preventing a stack object from targeting itself (CR 115.5).
  - Interchangeable object folding: `walk_activated_targeting` (`managym/src/flow/interchangeable.rs`) marks the activation source distinct so targeting self vs an identical copy are not collapsed.
  - Self-attachment safety (CR 301.5c): `Game::attach_permanent_to` (`managym/src/flow/resolution.rs`) returns `false` when `attachment == host`, so an animated Equipment targeting itself with `Equip` resolves cleanly without attaching to itself.
  - Card catalog (`managym/cards/src/`): all 13 `"another/other target"` activated abilities already set `another: true`:
    - `tla.rs`: `Deserter's Disciple`, `Earth Kingdom Protectors`, `North Pole Patrol` (all three have existing source-exclusion assertions in `managym/cards/tests/cards/tla.rs`).
    - `fdn.rs`: `Ingenious Leonin`, `Dropkick Bomber`.
    - `fra.rs`: `Liliana the Faultless`, `Theoretical Necromancer` (graveyard activation), `Eardrum Rattler`, `Rescue Girl, First Responder`.
    - `hob.rs`: `Elrond, Moon Reader`.
    - `isd.rs`: `Olivia Voldaren`.
    - `m20.rs`: `Goblin Smuggler`.
    - `vow.rs`: `Alluring Suitor` / `Deadly Dancer`.
- **Absent/error states:**
  - When `another: true` and no non-source candidate exists, `activation_targets_available` returns `false` and priority omits the activation; `begin_activation_targets` returns `Err(AgentError("no legal ability targets"))`; `announcement_target_action` rejects choosing the source with `Err(AgentError("illegal target choice"))`.
  - When `another: false` and only the source matches, `activation_targets_available` returns `true` and choosing the source succeeds.
- **Files modified in this change (docs & tests):**
  - `docs/engine.md` — document `TargetRequirement.another` default (`false`) and source exclusion (`TargetRequirement::another` / `Effect::another_target`) under `### Targets`.
  - `managym/cards/tests/cards/ptk.rs` — add directed Diaochan self-target tests (opponent chooses Diaochan; sole-creature Diaochan activation).
  - `managym/src/flow/target_authority_tests.rs` — add engine rules regression tests for activated-ability source targeting (`another: false` vs `another: true` across availability, offers, resolution, graveyard activations, and retargeting).

## Boundaries & security

- **Performance, digests, and compatibility:** Docs and test-only change; zero runtime code, catalog definition, observation layout, serialized state, conformance receipt, Python replay fixture, or `managym/perf/baseline.json` changes.
- **Replay fixtures noted in the original brief:** `test_retained_drill_prefix_admits_shared_effects` (now `test_controlled_drill_prefix_admits_shared_effects` in `tests/verify/test_shared_effect_transport.py`) and `test_native_and_python_encoders_agree_on_t3_games` already absorbed the behavior change when `a2931b6b2f` landed; no fixture regeneration is needed.
- **Security:** No auth, secrets, outbound data, or untrusted input boundaries touched; `lf security-review` is not needed.

## What goes

- **Deleted:** Nothing.
- **Explicitly excluded / passed over:**
  - `managym/src/agent/ability_description.rs` omits `"another"` in the generic `TargetClause` description formatter (line 2570, unlike `bounded_return_description` at line 1417). Left untouched because `effects_description` feeds action labels and observation descriptions across recorded fixtures without affecting rules legality; if human-readable `TargetClause` wording is desired later, track it separately from CR 115 legality.
  - No prose-scraping catalog test in `definitions.rs`; natural-language heuristics on Oracle text are brittle and the 161-card audit is already verified.

## Passes

### Pass 1: Add directed Diaochan and engine source-targeting regression tests

1. In `managym/cards/tests/cards/ptk.rs`, add a directed test (`diaochan_allows_opponent_or_sole_source_to_choose_diaochan`):
   - **Opponent chooses Diaochan:** Controller activates Diaochan with an opposing Gray Ogre and another friendly Gray Ogre on board; controller chooses the opposing Gray Ogre, opponent chooses `Target::Permanent(diaochan)`; after `settle`, both the opposing Gray Ogre and Diaochan are destroyed (`permanents[diaochan].is_none()`), while the controller's other Gray Ogre survives.
   - **Sole creature on board:** With only Diaochan on the battlefield, `offers_ability(&mut s, diaochan, 0)` is `true`; controller chooses `Target::Permanent(diaochan)`, opponent chooses `Target::Permanent(diaochan)`, and after `settle` Diaochan is destroyed.
   - This is the first test where two clauses of one ability choose the same object (CR 115.3: each instance of "target" is chosen independently). If availability or the second offer fails here, that is an engine defect inside this Task's rule: fix it in `managym/src/flow/targeting.rs`, drop the "test-only" boundary above, and validate digests. Never weaken the assertion or add a second creature to make it pass.
2. In `managym/src/flow/target_authority_tests.rs`, add engine-level regression tests under a shared `activated_ability_source_targeting_*` prefix. Reuse the file's existing pieces: grant the ability with `Modification::GrantActivated` as `chandra_with_granted_ability` does (on a creature source), and read retarget offers with `game.retarget_offer(&Retargeted::Stack(..), &[], true)`. Add no second fixture family:
   - `activated_ability_source_targeting_honors_another_flag_for_availability_offers_and_resolution`: Grant a targeted activated ability (once with `another: false`, once with `another: true`) to a battlefield creature. When alone, `another: false` is offered, targets itself, and resolves against itself; `another: true` is omitted from priority. Once a second creature enters, `another: true` is offered, excludes its source from `Action::ChooseTarget` offers, rejects choosing its source, and resolves against the second creature.
   - `activated_ability_source_targeting_honors_another_flag_on_retarget`: Put a targeted activated ability on the stack (once with `another: false`, once with `another: true`) targeting another creature while the source is still on the battlefield, then run `Decision::Retarget` (`retarget.rs`). Confirm `another: false` offers retargeting onto the source permanent while `another: true` excludes the source permanent.
   - `activated_ability_source_targeting_honors_another_flag_in_graveyard`: Exercise `ActivationZone::Graveyard` targeting a creature card in the controller's graveyard (`another: false` admits the source card itself at announcement time; `another: true` excludes the source card and requires a second creature card in the graveyard). The `another: true` graveyard case is already pinned by `theoretical_necromancer_exiles_itself_and_recovers_another_card` in `managym/cards/tests/cards/fra.rs`, so the new assertions centre on the `another: false` polarity, which no catalog card prints, with one `another: true` contrast on the same fixture.
3. Validate in debug:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test n_r -E 'test(diaochan)' --test-threads 2`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test tla -E 'test(disciple|protectors_sacrifice|north_pole_patrol)' --test-threads 2`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter -p managym-engine --lib -E 'test(target_authority_tests)' --test-threads 2`
   - `uv run --no-sync python scripts/verify_plan.py run` (if dev env is synced; otherwise run the Rust targets above directly plus `cargo clippy`).

## Deferred findings

- **Ability text omits "another" for a generic targeting clause** (`managym/src/agent/ability_description.rs`, the `TargetClause` arm; `bounded_return_description` is the only template that reads `requirement.another`). Legality and offers are correct. Deferred because this diff neither adds to nor edits the description mechanism and rewording moves recorded offer labels. Worth its own Task (about half a day plus `scripts/refresh_academy_fixtures.py`): one helper that words a requirement's target, called by both templates. Confirmed by reading the formatter; no specific card's sentence was rendered.
- **Note:** `Game::target_is_source` is `false` for stack and player targets, so an "another target spell" ability whose source is a spell on the stack would rely on CR 115.5 alone. No catalog card reaches it.
