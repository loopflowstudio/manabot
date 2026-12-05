# MTG-691 batch closure screen

The [report](../../experiments/reports/tla_batch_closure.md) records the four Etude learner IDs at `089437cc159e` under the shared $25 limit (~$9.26 committed). Both exact-quota learners and the seed 40902 control reached u800. The control's ledger, health, probes, 16 reproduced capacity failures and u800 policy are published. Seed 40902 scored 60.0% head to head at matched time. `tla_batch_closure/evals-d13e35cc0f99` (equal updates and the control's two u800 native-v4 sets, queued from `bc650b2e748b`) is waiting for `mini-r2`. When it finishes, publish its scores and execution receipts and write the equal-update section.

Seed 40901's control is still held on the zombie Colab request `3ae718653764`. Cancel and terminate are refused, and so is `etude queue --job complete-games --seed 40901 --resume --rent colab-l4-4x-s2` while the attempt is allocated. After the December 6 05:49 UTC deadline, confirm Etude has released the lock. Run that resume command from frozen training revision `089437cc159e` because `--resume` uses current source and the synced branch has a different engine. Pair GPU class and occupancy, then score both clocks and both sets from the compatible scoring revision `bc650b2e748b`. Complete all evaluations before publication or a recipe decision. Queue evaluations with `etude queue ... --pool mini-r2`. Plain `etude eval` plays them on this laptop. [Rental safeguards](loopflow://etude/task/1921b4)

---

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

### Pass 1: built in `40c4fd7779`

Diaochan self-target test (`ptk.rs`) and three `activated_ability_source_targeting_*` engine tests passed in debug; no engine defect (CR 115.3 double self-target works). Inverting `requirement.another` in `target_clause_filter` fails all three engine tests. `target_authority_tests` (51) and the TLA `another` card tests (4; filter needs `-p managym-cards --test tla`) pass. `verify_plan.py` needs a synced dev venv (not here); local clippy 1.98 fails on untouched `managym-state`/engine lib lints, so lint is deferred to CI.

## Deferred findings

- **Ability text omits "another" for a generic targeting clause** (`managym/src/agent/ability_description.rs`, the `TargetClause` arm; `bounded_return_description` is the only template that reads `requirement.another`). Legality and offers are correct. Deferred because this diff neither adds to nor edits the description mechanism and rewording moves recorded offer labels. Worth its own Task (about half a day plus `scripts/refresh_academy_fixtures.py`): one helper that words a requirement's target, called by both templates. Confirmed by reading the formatter; no specific card's sentence was rendered.
- **Note:** `Game::target_is_source` is `false` for stack and player targets, so an "another target spell" ability whose source is a spell on the stack would rely on CR 115.5 alone. No catalog card reaches it.
