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
  - `Ability::ward(cost)` sets `what: ObjectSelector::Triggering`.
  - `Effect::find_selector` moves `Effect::CounterUnlessPays { what: selector, .. }` from the `None` arm into the `f(selector)` arm alongside `Effect::Counter`. This automatically wires `Effect::reads()`, `Effect::target_spec()`, and `Effect::chosen()`.
  - `Effect::reads_directly` keeps `cost.reads(read) || (read == ContextRead::AnnouncedX && x.is_none() && cost.has_x())`.
  - Update unit tests around lines 7588–7616 and add explicit assertions for `Ability::ward` reading `ContextRead::TriggeringObject` and targeted `CounterUnlessPays` inferring `target_spec()` without reading `TriggeringObject`.
- `managym/src/flow/resolution.rs` (around line 5017):
  - Resolve the target strictly from `what`, matching `Effect::Counter` / `Effect::CopySpell` for stack abilities and spells:
    ```rust
    let target = match what {
        ObjectSelector::Triggering => frame.context?,
        _ => match frame.slots(what) {
            Some(mut slots) => slots.next()?.target,
            None => Target::StackSpell(self.select(what, frame).into_iter().next()?),
        },
    };
    let index = self.stack_index_of(target)?;
    ```
  - Absent/illegal/departed stack target returns `None` (no payment decision; effect does nothing). No fallback from empty `frame.targets` to `frame.context`.
  - Ward's `TriggerCondition::BecomesTargeted` continues to receive `Some(*by)` from `triggers.rs:2098` (left unchanged so unrelated `BecomesTargeted` triggers keep their `trigger_event_label` stack text in `observation.rs`).
- `managym/src/flow/external_position/ability_match.rs` & `managym/src/agent/effect_execution.rs:1958`:
  - No code edits needed; both read `TriggerRule::reads(ContextRead::TriggeringObject)` and now automatically see Ward's triggering-object dependency (rejecting incomplete provenance and projecting departed pending targets).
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
- `docs/engine.md:2043`: remove the bullet reserving the `CounterUnlessPays` triggering-context fallback for Ward.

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
1. Add `what: ObjectSelector` to `Effect::CounterUnlessPays`, update `Ability::ward`, move `CounterUnlessPays` into `Effect::find_selector`, and update unit tests in `managym/state/src/ability.rs` (including Ward `ContextRead::TriggeringObject` and targeted `target_spec()` assertions).
2. Update `managym/src/flow/resolution.rs` to resolve `CounterUnlessPays` from `what` and remove the fallback; add a resolution test verifying an optional-target triggered ability with `CounterUnlessPays { what: ObjectSelector::Target(TargetSpec::spell()), .. }` does nothing when declined rather than countering `frame.context`.
3. Update `managym/src/permanent_details.rs`, `managym/src/agent/heuristic/knowledge.rs`, and `managym/src/agent/ability_description.rs` (`CounterUnlessPays` wording + `triggering_noun` for `BecomesTargeted`), with a unit test covering Ward and targeted counter-tax descriptions.
4. Migrate all 10 catalog spells across `tla.rs`, `ody.rs`, `zen.rs`, `vow.rs`, `fin.rs`, `dft.rs`, `msh.rs`, `fra.rs`, `hob.rs`, update `observability.rs`, delete the obsolete fallback audit code/tests in `definitions.rs`, and remove the stale bullet from `docs/engine.md`.
5. Run the Pass 1 `cargo nextest` acceptance command plus `cargo check -p managym --features python`.

### Pass 2: Extension rebuild, fixture/digest refresh, and full verification
1. Rebuild the Python extension atomically with `uv run --no-sync python scripts/build_managym_extension.py`.
2. Run `uv run --no-sync python -m pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py` to confirm historical checkpoints and the pinned pilot load and bind with zero `token_renames.rs` additions.
3. Refresh only affected digests in place: `./scripts/record-conformance`, `uv run --extra dev python scripts/refresh_academy_fixtures.py`, and `uv run --no-sync python -m manabot.tactics validate --admit` for any position whose `definitions_digest` changed due to `tla.itll_quench_ya`. Verify diffs show only expected digest/description updates with unchanged game lines and outcomes.
4. Run `uv run --no-sync python scripts/verify_plan.py run` and fix any remaining test or lint failures.
