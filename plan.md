# Add explicit `what: ObjectSelector` to `Effect::CounterUnlessPays`

## Outcome & demo

`Effect::CounterUnlessPays` names the spell or ability it acts on via an explicit `what: ObjectSelector` field, removing the implicit `frame.primary_target()` / Ward `frame.context` fallback in `managym/src/flow/resolution.rs`. Ward's `ContextRead::TriggeringObject` read becomes structurally visible to `Effect::reads()` (and `TriggerRule::reads()`), counter-tax spells infer their target requirements through `Effect::target_spec()` like `Effect::Counter`, and all 10 catalog counter-tax spells drop their redundant `targeting` / `TargetClause` wrappers.

**Headless acceptance check (Pass 1):**
```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 \
  -E 'test(reads) | test(counter_unless_pays) | test(ward) | test(authored_target_reads_have_a_placement_authority) | test(rejects_invalid_target_provenance) | test(itll_quench_ya) | test(spell_pierce) | test(syncopate) | test(swallowed_by_leviathan) | test(geistlight_snare) | test(spectral_interference) | test(icy_reception) | test(theorix_charm) | test(confusticate_and_bebother) | test(we_say_thee_nay)'
```
Proving:
- `Ability::ward(cost).trigger_rule().reads(ContextRead::TriggeringObject)` is `true`, while a targeted `CounterUnlessPays { what: ObjectSelector::Target(TargetSpec::spell()), .. }` reports `false` for `TriggeringObject` and `Some(&TargetSpec::spell())` from `target_spec()`.
- A triggered ability with an optional spell target (`up_to(1)`) and `CounterUnlessPays { what: ObjectSelector::Target(TargetSpec::spell()), .. }` does nothing when the target is declined instead of falling back to `frame.context`.
- All 10 migrated catalog spells and Ward pass their behavior tests, `observability`, and `definitions` audits.

**End-to-end check (Pass 2):**
```bash
uv run --no-sync python scripts/build_managym_extension.py
uv run --no-sync python -m pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py
uv run --no-sync python scripts/verify_plan.py run
```

## Source of truth & affected surfaces

**Canonical definition:** `Effect::CounterUnlessPays` in `managym/state/src/ability.rs`:
```rust
CounterUnlessPays {
    what: ObjectSelector,
    cost: PaymentCost,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    x: Option<Box<EffectValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exile_if: Option<CardPredicate>,
}
```

**Engine consumers:**
- `managym/state/src/ability.rs`:
  - Update the doc comment on `Effect::CounterUnlessPays` (lines 4103–4112) to document explicit `what: ObjectSelector`, single-target resolution (empty or multi-target does nothing), inferred targeting, and Ward's `ObjectSelector::Triggering`; also drop the stale "reached only as the clause's chosen target" caveat on `Effect::Counter` (lines 3895–3897) once `Counter` shares `select_stack_targets`.
  - `Ability::ward(cost)` sets `what: ObjectSelector::Triggering`.
  - `Effect::find_selector` moves `Effect::CounterUnlessPays { what: selector, .. }` from the `None` arm into the `f(selector)` arm alongside `Effect::Counter`. This automatically wires `Effect::reads()`, `Effect::target_spec()`, and `Effect::chosen()`.
  - `Effect::reads_directly` keeps `cost.reads(read) || (read == ContextRead::AnnouncedX && x.is_none() && cost.has_x())`.
  - Update unit tests around lines 7588–7616 and add explicit assertions for `Ability::ward` reading `ContextRead::TriggeringObject` and targeted `CounterUnlessPays` inferring `target_spec()` without reading `TriggeringObject`.
- `managym/src/flow/resolution.rs`:
  - Introduce a single stack-target resolution helper pair on `Game` (parallel to `selected_players` / `selected_player` from `29ab1f4cb2`) and route `CounterUnlessPays`, `Counter`, `CopySpell`, and `ChangeTarget` through it instead of maintaining four divergent inline lookups:
    ```rust
    fn select_stack_targets(&self, what: &ObjectSelector, frame: &EffectFrame) -> Vec<Target> {
        match what {
            ObjectSelector::Triggering => frame
                .context
                .filter(|t| matches!(t, Target::StackSpell(_) | Target::StackAbility(_)))
                .into_iter()
                .collect(),
            _ => match frame.slots(what) {
                Some(slots) => slots
                    .map(|slot| slot.target)
                    .filter(|t| matches!(t, Target::StackSpell(_) | Target::StackAbility(_)))
                    .collect(),
                None => self
                    .select(what, frame)
                    .into_iter()
                    .filter(|&id| self.stack_index_of(Target::StackSpell(id)).is_some())
                    .map(Target::StackSpell)
                    .collect(),
            },
        }
    }

    fn select_stack_target(&self, what: &ObjectSelector, frame: &EffectFrame) -> Option<Target> {
        let targets = self.select_stack_targets(what, frame);
        let [target] = targets.as_slice() else {
            return None;
        };
        Some(*target)
    }
    ```
  - `Effect::CounterUnlessPays` (line 5017): `let target = self.select_stack_target(what, frame)?; let index = self.stack_index_of(target)?;`. Absent, illegal, departed, or multi-target selections return `None` (no payment decision; no fallback from empty `frame.targets` to `frame.context`; never silently drops targets 2..N).
  - `Effect::Counter` (line 4073): iterate `self.select_stack_targets(what, frame)` to dispatch `Target::StackAbility` to `counter_ability` and collect `Target::StackSpell` for `counter_spells` (also fixes `Counter` on a triggering `StackAbility`).
  - `Effect::CopySpell` (line 3309): `let original = self.select_stack_target(what, frame)?;` (preserves departed-spell LKI for `Triggering` because `select_stack_targets` does not pre-filter `Triggering` by `stack_index_of`).
  - `Effect::ChangeTarget` (line 3263): `let object = self.select_stack_target(what, frame).filter(|t| self.stack_index_of(*t).is_some())?;` (honors `ClauseTarget(i)` instead of hardcoding `present_primary_target`).
  - Ward's `TriggerCondition::BecomesTargeted` continues to receive `Some(*by)` from `triggers.rs:2098` (left unchanged so unrelated `BecomesTargeted` triggers keep their `trigger_event_label` stack text in `observation.rs`).
- `managym/src/flow/external_position/ability_match.rs` & `managym/src/agent/effect_execution.rs:1928,1960`:
  - No code edits needed; all three read `ContextRead::TriggeringObject` and now automatically see Ward's triggering-object dependency (rejecting incomplete provenance and projecting departed triggering spells for both stacked and pending Ward triggers).
- `managym/src/permanent_details.rs` (line 137):
  - Match `what: ObjectSelector::Triggering` in the Ward recognition arm so only Ward triggers format as `Ward ...`.
- `managym/src/agent/heuristic/knowledge.rs` (line 430):
  - Match `Effect::CounterUnlessPays { what, cost, x, .. }` and call `self.mark(what, Polarity::Harmful)` (matching `Effect::Counter`) instead of unconditionally calling `self.polarity.include(Polarity::Harmful)`.
- `managym/src/agent/ability_description.rs`:
  - `CounterUnlessPays { what, cost, x, exile_if }` formats `"Counter {} unless its controller pays {}{}{}"` using `selector_description(triggering, what)` (matching `Effect::Counter`).
  - `triggering_noun` adds explicit `TriggerCondition::BecomesTargeted` arms (`spell: Some(_) => "spell"`, `abilities_only: true => "ability"`, `_ => "spell or ability"`), so Ward renders `"Counter that spell or ability unless its controller pays ..."` instead of falling through to `"permanent"`.

**Catalog definitions (10 spells across 9 files; Ward expands via `Ability::ward`):**
1. `managym/cards/src/tla.rs` (`itll_quench_ya`): add `what: ObjectSelector::Target(TargetSpec::spell())`, remove `targeting`.
2. `managym/cards/src/ody.rs` (`syncopate`): add `what: ObjectSelector::Target(TargetSpec::spell())`, remove `targeting`.
3. `managym/cards/src/zen.rs` (`spell_pierce`): add `what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate::noncreature()))`, remove `targeting`.
4. `managym/cards/src/vow.rs` (`geistlight_snare`): add `what: ObjectSelector::Target(TargetSpec::spell())`, remove `targeting`.
5. `managym/cards/src/fin.rs` (`swallowed_by_leviathan`): add `what: ObjectSelector::Target(TargetSpec::spell())`, remove `targeting`.
6. `managym/cards/src/dft.rs` (`spectral_interference`): add `what: ObjectSelector::Target(TargetSpec::spell_matching(...))`, remove `p.targeting`.
7. `managym/cards/src/msh.rs` (`we_say_thee_nay`): add `what: ObjectSelector::Target(TargetSpec::spell())` in `counter`, remove `printed.targeting` (`Effect::If` already forwards `target_spec()` via `find_child_effect`).
8. `managym/cards/src/fra.rs` (`icy_reception`): add `what: ObjectSelector::Target(target)`, drop redundant single-mode `Effect::TargetClause` wrapper.
9. `managym/cards/src/fra.rs` (`theorix_charm`): add `what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate::noncreature()))`, drop redundant single-mode `Effect::TargetClause` wrapper.
10. `managym/cards/src/hob.rs` (`confusticate_and_bebother`): add `what: ObjectSelector::Target(TargetSpec::spell())`, drop redundant single-mode `Effect::TargetClause` wrapper.

**Tests & docs:**
- `managym/cards/tests/cards/observability.rs:1266`: add `what: ObjectSelector::Target(TargetSpec::spell())`.
- `managym/cards/tests/cards/definitions.rs`: remove the obsolete Ward-fallback audit special cases (see **What goes**).
- `docs/engine.md` (updated in `write-docs`): removed the bullet reserving the `CounterUnlessPays` triggering-context fallback for Ward and documented stack-object verb selection (`CounterUnlessPays`, `Counter`, `CopySpell`, `ChangeTarget`, and `Ability::ward`) with a Spell Pierce example.

**Downstream digests & checkpoint compatibility (probe findings):**
- **No `token_renames.rs` changes needed.** Probing `managym/src/cards/tokens.rs` and `manabot/policy/binding.py` confirmed:
  - `Effect` does not derive `serde::Deserialize` (it is only serialized to learning tokens and JSON for `TargetAudit` / `definitions_digest`).
  - Tokens emitted by `CounterUnlessPays` (`Variant("Effect::CounterUnlessPays")`, `Structure("/Effect::CounterUnlessPays")`, `Field("what")`, `Field("cost")`, `Field("x")`, `Field("exile_if")`, `Variant("ObjectSelector::Target")`, `Structure("/ObjectSelector::Target")`, `Variant("ObjectSelector::Triggering")`) are all already live in `PROGRAM_VOCABULARY`.
  - Removing `targeting` / `TargetClause` from these 10 spells retires zero tokens (107 cards still emit `targeting` and 477 emit `TargetClause`).
  - `token_renames.rs` only classifies keys that leave `PROGRAM_VOCABULARY`; adding live tokens there would be dead or fail its tests. Pass 2 verifies `test_checkpoint_binding.py` (including `test_champion_checkpoint_token_vocabulary_binds`) and `test_pinned_pilot.py` (whose decks use Gray Ogre / Badgermole Cub, neither touching `CounterUnlessPays`).
- **Definition digests move only for the 10 counter-tax spells** (`StaticAbility::Ward` does not serialize `Effect::CounterUnlessPays` in `PrintedCharacteristics`). Because `tla.itll_quench_ya` is referenced by open-w17 evidence, Academy fixtures, and tactics positions (`playing_around/pay_for_the_counter`, `playing_around/leave_quench_for_the_sweeper`), Pass 2 refreshes affected digests in place via `./scripts/record-conformance`, `uv run --extra dev python scripts/refresh_academy_fixtures.py`, and `uv run --no-sync python -m manabot.tactics validate --admit` (for only the invalidated positions).

## Boundaries & security

- **Performance / layout:** `Effect` is an enum already carrying `ObjectSelector` on 30+ variants; adding `what: ObjectSelector` to `CounterUnlessPays` does not increase `size_of::<Effect>()` or `Game` struct sizes. No hot-loop overhead.
- **No security-sensitive surface:** pure rules-AST and catalog refactor; no auth, secrets, network, or untrusted input boundaries. `lf security-review` is not needed.

## What goes

- `managym/cards/tests/cards/definitions.rs`: delete `has_exactly_one_target`, `has_one_stack_target`, `TargetScope.placement` (only read by the two deleted arms; `Placement` stays for `TargetAudit::modal`), the two `Effect::CounterUnlessPays` fallback arms in `TargetAudit::effect` (lines 908–924), and the two corresponding fallback-rejection test cases in `rejects_invalid_target_provenance` (lines 1252–1256, 1288–1304).
- `docs/engine.md:2043–2044`: delete the bullet *"Reserve the triggering-context fallback in `CounterUnlessPays` for Ward. A spell or activation using it needs one mandatory stack target."*
- `managym/src/flow/resolution.rs:5018–5026`: delete the `frame.primary_target().or_else(|| frame.context.filter(|_| frame.targets.is_empty()))` fallback and its comment.
- **Exclusions:** Do not touch `managym/src/cards/token_renames.rs` (confirmed unnecessary), do not narrow `triggers.rs:2098` (`PermanentTargeted | PlayerTargeted` context capture), and do not rewrite frozen evidence or `tests/fixtures/pinned_pilot/`.

## Passes

### Pass 1: Core AST, resolution, consumers, catalog migration, and Rust tests
1. Add `what: ObjectSelector` to `Effect::CounterUnlessPays`, update doc comments on `CounterUnlessPays` and `Counter`, update `Ability::ward`, move `CounterUnlessPays` into `Effect::find_selector`, and update unit tests in `managym/state/src/ability.rs` (including Ward `ContextRead::TriggeringObject` and targeted `target_spec()` assertions).
2. Add `select_stack_targets` / `select_stack_target` in `managym/src/flow/resolution.rs`, route `CounterUnlessPays`, `Counter`, `CopySpell`, and `ChangeTarget` through them, and remove the `CounterUnlessPays` fallback. Add resolution tests verifying: (a) an optional-target triggered ability with `CounterUnlessPays { what: ObjectSelector::Target(TargetSpec::spell()), .. }` does nothing when declined rather than countering `frame.context`, and (b) a multi-target `CounterUnlessPays` selection does nothing rather than silently dropping extra targets.
3. Update `managym/src/permanent_details.rs`, `managym/src/agent/heuristic/knowledge.rs`, and `managym/src/agent/ability_description.rs` (`CounterUnlessPays` wording + `triggering_noun` for `BecomesTargeted`), with a unit test covering Ward and targeted counter-tax descriptions.
4. Migrate all 10 catalog spells across `tla.rs`, `ody.rs`, `zen.rs`, `vow.rs`, `fin.rs`, `dft.rs`, `msh.rs`, `fra.rs`, `hob.rs`, update `observability.rs`, delete the obsolete fallback audit code/tests in `definitions.rs`, and remove the stale bullet from `docs/engine.md`.
5. Run the Pass 1 `cargo nextest` acceptance command plus `cargo check -p managym --features python`.

### Pass 2: Extension rebuild, fixture/digest refresh, and full verification
1. Rebuild the Python extension atomically with `uv run --no-sync python scripts/build_managym_extension.py`.
2. Run `uv run --no-sync python -m pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py` to confirm historical checkpoints and the pinned pilot load and bind with zero `token_renames.rs` additions.
3. Refresh only affected digests in place: `./scripts/record-conformance`, `uv run --extra dev python scripts/refresh_academy_fixtures.py`, and `uv run --no-sync python -m manabot.tactics validate --admit` for any position whose `definitions_digest` changed due to `tla.itll_quench_ya`. Verify diffs show only expected digest/description updates with unchanged game lines and outcomes.
4. Run `uv run --no-sync python scripts/verify_plan.py run` and fix any remaining test or lint failures.

## Pass 1 done (323ce88eb2)
Built: AST field, `select_stack_target` (CounterUnlessPays only; Counter/CopySpell/ChangeTarget NOT rerouted — deferred, optional), consumers, 10 catalog spells, audit cleanup, unit test, EffectDuration::EndOfCombat compile fix. Rust acceptance filter passed (178). Not yet: resolution tests for declined optional target / multi-target, description test, `cargo check --features python`. Next: Pass 2 (extension rebuild, python tests, fixture/digest refresh, verify_plan).

## Review targets

1. **Split and fix `select_stack_targets` / `select_stack_target` in `managym/src/flow/resolution.rs`:** In the non-slot `None` arm, filter `self.select(what, frame)` by `self.stack_index_of(Target::StackSpell(id)).is_some()` before wrapping as `Target::StackSpell` so off-stack objects are never fabricated as stack spells or counted toward multi-target rejection.
2. **Route `Effect::Counter`, `Effect::CopySpell`, and `Effect::ChangeTarget` through `select_stack_targets` / `select_stack_target` in `managym/src/flow/resolution.rs`:** Bring runtime resolution into agreement with `docs/engine.md` and `managym/state/src/ability.rs`:
   - `Effect::Counter` iterates `select_stack_targets(what, frame)` so `ObjectSelector::Triggering` counters a triggering `Target::StackAbility` as well as spells.
   - `Effect::CopySpell` uses `select_stack_target(what, frame)?`, returning no-op on absent or multi-target selections while preserving departed-spell LKI for `ObjectSelector::Triggering`.
   - `Effect::ChangeTarget` uses `select_stack_target(what, frame).filter(|t| self.stack_index_of(*t).is_some())?`, honoring `ClauseTarget(i)` and returning no-op on absent, departed, non-stack, or multi-target selections.
3. **Add missing resolution tests in `managym/src/flow/resolution_tests.rs`:**
   - A triggered ability with an optional spell target (`TargetRequirement::up_to(1, TargetSpec::spell())`) and `Effect::CounterUnlessPays { what: ObjectSelector::Target(TargetSpec::spell()), .. }` does nothing when the target is declined instead of countering `frame.context`.
   - A multi-target `Effect::CounterUnlessPays` selection does nothing rather than silently dropping targets 2..N.
   - `Effect::Counter { what: ObjectSelector::Triggering, .. }` counters a triggering `Target::StackAbility`.
   - `Effect::ChangeTarget` honors `ObjectSelector::ClauseTarget(1)` and does nothing on a multi-target selection; `Effect::CopySpell` does nothing on a multi-target selection.
4. **Test Ward / `BecomesTargeted` description wording in `managym/src/agent/ability_description.rs`:** Assert `ability_description` on `Ability::ward(...)` (and `BecomesTargeted` spell-only / abilities-only variants) renders `"Counter that spell or ability unless its controller pays ..."` (and `"that spell"` / `"that ability"`), exercising the new `triggering_noun` arms instead of defaulting to `"permanent"`.
5. **Re-run verification after fixes:** Run the targeted `cargo nextest` suite, `cargo check -p managym --features python`, rebuild the extension (`scripts/build_managym_extension.py`) if needed, and run `uv run --no-sync python scripts/verify_plan.py run`.

## Deferred findings

- **Retire `Effect::CopyTriggeringObject` into `Effect::CopySpell { what: ObjectSelector::Triggering, exceptions: vec![], targets: CopyTargets::MayChooseNew }` (separate outcome, medium cost):** `CopyTriggeringObject` (`managym/state/src/ability.rs:4105`, `resolution.rs:3294`) is a legacy `<Verb><Object>` duplicate untouched by this Task; retiring it removes a live token from `PROGRAM_VOCABULARY` (requiring `token_renames.rs` and touching ~15 catalog cards + `triggers.rs` + digests).
- **Drop redundant explicit `TargetRequirement` in `managym/cards/tests/cards/definitions.rs:1314` (separate outcome / trivial cleanup):** `counter_ability_unless_pays` passes `&[TargetRequirement::one(TargetSpec::ability())]` alongside `what: ObjectSelector::Target(TargetSpec::ability())`; passing `&[]` would test inferred ability targeting directly.
- **Note — `triggers.rs:2118` unconditional `BecomesTargeted` context capture (no action):** Keeping `Some(*by)` regardless of `reads_triggering` preserves `trigger_event_label` stack text for unrelated `BecomesTargeted` triggers (e.g., Stormchaser Drake) per `questions.md` #3.
