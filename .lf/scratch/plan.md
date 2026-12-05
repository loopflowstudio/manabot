# MTG-757: Describe every cost modification with one shape (CR 601.2f)

## User-visible outcome

Every static cost modification across `managym` — spell taxes, spell reductions
(self, battlefield, outside-hand, colored spillover, target-dependent),
any-mana casting, activated-ability cost reductions with floors, loyalty cost
adjustments, target-dependent equip reductions, and alternative equip costs —
is described by one `StaticAbility::CostModification(Arc<CostModification>)`
value and evaluated by one CR 601.2f / 602.2b / 606.5 pricing owner:

- **Card authors and FIN 2+ work:** new cost modifiers (such as FIN's
  `Fate of the Sun-Cryst` and `Cloud, Planet's Champion`, or future taxes,
  reductions, and total-cost floors) compose the existing `CostSubject`,
  `CostTarget`, `CostChange`, and `Condition` parts instead of adding new
  `StaticAbility` variants or ad-hoc `PlayerPlayRules` fields.
- **Players and agents (managym, Academy, policy):** every existing card keeps
  its exact behavior, offers, and deterministic game digests. Cost-ordering
  interactions that previously depended on ad-hoc evaluation order now obey
  CR 601.2f uniformly across castability, target filtering, payment preview,
  and payment:
  - all cost increases apply before all cost reductions (including on free casts
    and activations);
  - multiple reductions apply in caster-optimal order (higher per-reduction
    `minimum_mana` floors before lower/zero floors, fixing the latent `main`
    ordering bug where `ActivatedAbilityDefinition::cost_reduction_per` ran
    before `Training Grounds`);
  - total-cost floors (`CostChange::MinimumTotalMana`, Trinisphere) apply last,
    after all increases and reductions;
  - target-dependent battlefield spell modifiers (both reductions and taxes)
    drive castability, target filtering, and payment previews through the same
    seam as self-spell target reductions.

## Acceptance check (demo)

Headless rules + catalog + parity command demonstrating the unified owner,
CR 601.2f cost ordering, token retirement, and zero regression on curated games:

```bash
cd managym && \
  CARGO_BUILD_JOBS=2 cargo test --locked --test rules_tests cr_601_2f && \
  CARGO_BUILD_JOBS=2 cargo test --locked --lib token_renames::tests && \
  CARGO_BUILD_JOBS=2 cargo test --locked -p managym-cards --test observability every_static_and_cost_variant && \
  CARGO_BUILD_JOBS=2 cargo run --release --locked --example bench_steps
```

Expected result:
- Every `cr_601_2f*` cost-ordering test passes (Thalia + Geist on `{R}` = `{R}`;
  Thalia + Trinisphere on `{R}` = `{2}{R}`; activation `{1}` + `+{2}` + Training
  Grounds = `{1}`; activation `{2}` + Training Grounds + `cost_reduction_per` =
  `{0}`; battlefield target reduction/tax castability & target filtering;
  Kíli `{0}` alternative + equip tax `+{1}` = `{1}`; Thalia + Aang on `{R}` =
  `{0}`).
- `token_renames::tests` verifies every retired `StaticAbility::*` and
  `SpellCostReduction` token has a valid disposition.
- `observability` verifies `StaticAbility::CostModification` and every
  `CostSubject` / `CastOrigin` / `ActivationKind` / `CostTarget` / `CostChange`
  / `ManaAmount` variant reaches learning tokens.
- `bench_steps` reproduces the exact curated digest recorded in
  `managym/perf/baseline.json` (`3012881727928954212`) at equal or better
  throughput.

## Source of truth

1. **Data model:** `managym/state/src/cost_modification.rs` (parallel to
   `managym/state/src/permission.rs`), re-exported from `managym_state` and
   carried by `StaticAbility::CostModification(Arc<CostModification>)`:

   ```rust
   pub struct CostModification {
       pub subject: CostSubject,
       #[serde(skip_serializing_if = "Actor::is_you")]
       pub who: Actor,
       #[serde(skip_serializing_if = "Option::is_none")]
       pub target: Option<CostTarget>,
       #[serde(skip_serializing_if = "Option::is_none")]
       pub condition: Option<Condition>,
       pub change: CostChange,
   }

   pub enum CostSubject {
       /// "This spell costs ...": functions in casting zones (CR 113.6f).
       ThisSpell,
       /// Spells matching `predicate` cast from `origin` (CR 601.2f).
       Spells {
           #[serde(skip_serializing_if = "CardPredicate::is_default")]
           predicate: CardPredicate,
           #[serde(skip_serializing_if = "CastOrigin::is_any")]
           origin: CastOrigin,
       },
       /// Activated abilities of sources matching `source` of `kind` (CR 602.2b, 606.5).
       Activated {
           #[serde(skip_serializing_if = "CardPredicate::is_default")]
           source: CardPredicate,
           #[serde(skip_serializing_if = "ActivationKind::is_any")]
           kind: ActivationKind,
       },
   }

   pub enum CastOrigin {
       #[default]
       Any,
       OutsideHand,
   }

   pub enum ActivationKind {
       #[default]
       Any,
       Equip,
       Loyalty,
   }

   pub enum CostTarget {
       /// Targets the static's source permanent (Dwarven Mauler, Cloud, Accursed Witch, Boreal Elemental).
       This,
       /// Targets a permanent matching `predicate`, optionally multiplied per `per_counter`.
       Matching {
           predicate: CardPredicate,
           #[serde(skip_serializing_if = "Option::is_none")]
           per_counter: Option<CounterKind>,
       },
   }

   pub enum ManaAmount {
       /// Generic mana only (CR 118.7a for reductions), dynamically evaluated.
       Generic(EffectValue),
       /// Specific mana symbols (CR 118.7c for reductions: excess colored spills to generic).
       Mana(ManaCost),
   }

   pub enum CostChange {
       Increase(ManaAmount),
       Reduce {
           amount: ManaAmount,
           #[serde(skip_serializing_if = "crate::is_zero")]
           minimum_mana: u8,
       },
       /// CR 601.2f total-cost minimum applied after all increases and reductions (Trinisphere).
       MinimumTotalMana(u8),
       /// CR 118.9 optional alternative mana cost replacing the whole cost (Kíli's {0} equip).
       Alternative(ManaCost),
       /// CR 606.5 signed loyalty counter cost adjustment (Carth the Lion).
       Loyalty(i32),
       /// CR 601.2h spend mana as another type/color (Vizier of the Menagerie).
       SpendMana(ManaSpending),
   }

   pub enum CostTiming {
       TotalCost,
       OnTargets,
   }
   ```

   - **When it is read** is derived (`CostModification::timing(&self) -> CostTiming`:
     `OnTargets` iff `self.target.is_some()`, else `TotalCost`), never stored as
     a separate flag that could drift.
   - **Zone of function** (`managym/src/flow/functioning_abilities.rs`) is
     derived from `subject`: `CostSubject::ThisSpell => FunctionZones::Casting`,
     `CostSubject::Spells { .. } | CostSubject::Activated { .. } => FunctionZones::Default`.
   - **First-equip-each-turn gating** uses existing `PlayerTurnHistory::equip_abilities_activated`
     exposed as `TurnCount::EquipActivations` inside `Condition`, matching how
     Radagast and Momo already express "first spell each turn" via `Condition`
     rather than adding a one-off `CostLimit` enum.

2. **Runtime pricing owner:** `managym/src/flow/cost_modification.rs`.
   - `fold_mana_cost(...)`: the single CR 601.2f fold shared by spells and
     activated abilities, modelled after the three-stage order used across
     Forge (`CostAdjustment.java`: `RaiseCost` -> `ReduceCost` -> `SetCost`),
     XMage (`ContinuousEffects.costModification`: `INCREASE_COST` -> `REDUCE_COST`
     -> `SET_COST`), and Phase (`apply_cost_modifications_in_order_with`:
     raises -> reductions -> Trinisphere floor):
     1. Apply all `Increase`s (`Generic` and `Mana`).
     2. Apply all `Reduce`s sorted by descending `minimum_mana` (caster-optimal:
        floored reductions apply before unfloored reductions; each reduction
        clamps to `cost.mana_value >= minimum_mana`, and `ManaAmount::Mana`
        spills excess colored symbols to generic per CR 118.7c).
     3. Apply the maximum active `MinimumTotalMana(n)` last, adding generic mana
        to bring `mana_value` up to `n`.
     4. Apply `SpendMana(ManaSpending)` to the locked-in cost (CR 601.2h).
   - `Game::spell_priced_by_targets`, `Game::price_spell_cost`,
     `Game::effective_spell_cost`.
   - `Game::activation_priced_by_targets`, `Game::price_activation_cost`
     (folding `power_up`, `reduce_by_source_power`, `cost_reduction_per`,
     `target_cost_reduction`, and battlefield `CostModification`s together),
     `Game::activation_alternative_cost` (applying CR 118.9d increases/reductions/floors
     to the alternative branch), and `Game::loyalty_cost_adjustment`.

## Design choices made for review

Marked for ship-review (also recorded in `.lf/scratch/questions.md`):

1. **Fold `SpendAnyManaToCast` into `CostChange::SpendMana`, keep `AttackTax` separate.**
   - *Chosen:* `SpendAnyManaToCast` (`akh.rs`: Vizier of the Menagerie) is read
     solely inside `price_spell_cost` on the exact same `who`/`predicate`/`condition`
     axes (`managym/src/flow/play.rs:892`), so folding it into `CostChange::SpendMana`
     unifies spell pricing into one loop. `AttackTax` (`hob.rs`: Dáin) is a
     CR 508.1d combat declaration tax (attacking a defending player, never a
     spell/ability, no base cost/reduction/target/CR 601.2f order, wired into
     `must_attack` and `CombatState.attack_tax_charged`), so keeping it separate
     preserves the CR 601.2f boundary.
   - *Passed over:* keeping `SpendAnyManaToCast` separate; or folding `AttackTax`
     into `CostSubject::AttackController`.
2. **Represent Kíli's first-equip gate via `TurnCount::EquipActivations` in `Condition` instead of a `CostLimit` enum.**
   - *Chosen:* `PlayerTurnHistory` already tracks `equip_abilities_activated`
     (`managym/src/flow/turn.rs:245`), right beside `TurnCount::LoyaltyActivations`.
     Exposing `TurnCount::EquipActivations` lets Kíli compose `Condition::AllOf`
     exactly like Radagast (`CastThisTurn`) and Momo (`YourTurn` + `CastThisTurn`),
     eliminating a redundant `CostLimit` field on every `CostModification`.
   - *Passed over:* adding `limit: CostLimit { Unlimited, FirstEquipEachTurn }` on
     `CostModification`.
3. **Include `CostChange::MinimumTotalMana(u8)` (Trinisphere) now and register it in `runtime_tokens()`.**
   - *Chosen:* CR 601.2f's third stage (after increases and reductions) is a core
     part of the Forge/XMage/Phase cost-ordering tests. Registering its token in
     `managym/src/agent/record_vocabulary.rs` ensures synthetic rules/observation
     tests never fail vocabulary admission without adding an unrequested card to
     the catalog.
   - *Passed over:* omitting `MinimumTotalMana` until Trinisphere is added to the
     catalog; or adding Trinisphere to the catalog in this refactor (which would
     shift all definition IDs and churn Academy fixtures).
4. **Keep `ActivatedAbilityDefinition`'s per-ability riders (`cost_reduction_per`, `reduce_by_source_power`, `target_cost_reduction`, `restrictions.power_up`) on `ActivatedAbilityDefinition`, while routing their evaluation through `flow/cost_modification.rs`.**
   - *Chosen:* a card with multiple activated abilities can discount only one
     ability (Voldaren Estate, Waterbending Scroll, FIN's Qiqirn Merchant), so
     those riders belong on `ActivatedAbilityDefinition`, not `StaticAbility`.
     Folding them inside `price_activation_cost` fixes the floored-vs-unfloored
     ordering bug without churning `ActivatedAbilityDefinition`'s token schema.
   - *Passed over:* migrating `ActivatedAbilityDefinition` riders onto a new
     `AbilityCostModification` field in the same change.
5. **Retire all 11 replaced `StaticAbility::*` tokens and `SpellCostReduction` with `None` in `token_renames.rs`.**
   - *Chosen:* matches MTG-726 (`StaticAbility::PlayPermission`), where no
     single old variant monopolizes the unified replacement's learned vector.
   - *Passed over:* mapping `StaticAbility::SpellsCostLess` to `Some("StaticAbility::CostModification")`.
6. **Apply multiple reductions in caster-optimal deterministic order (descending `minimum_mana`), without introducing a manual reduction-order decision.**
   - *Chosen:* matches `managym`'s existing optimal-reduction contract and keeps
     action spaces unchanged. Today all mana reductions are either generic-only
     or spill-to-generic (`ManaCost::reduced_by`), so descending `minimum_mana`
     always yields the unique minimum cost.
   - *Passed over:* Phase's `OrderCostReductions` interactive decision (only
     needed if a colored-only non-spilling reducer is paired with a spilling
     reducer and the player wants to elect to pay *more*).

## Affected surfaces and consumers

- **Engine state & rules (`managym/state/`, `managym/src/`):**
  - `managym/state/src/cost_modification.rs` (new), `managym/state/src/lib.rs`,
    `managym/state/src/card.rs`, `managym/state/src/ability.rs` (`TurnCount::EquipActivations`),
    `managym/state/src/mana.rs` (helper for floored `reduced_by` if `minimum_mana > 0`).
  - `managym/src/flow/cost_modification.rs` (new), `managym/src/flow/mod.rs`.
  - `managym/src/flow/statics.rs`: index `StaticAbility::CostModification` into
    `PlayerPlayRules::{spell_cost_modifiers, activation_cost_modifiers, has_non_target_activation_cost_modifier}`
    (using `Arc::clone`, zero deep copy) and delegate `finalize_characteristics`
    to `price_activation_cost`.
  - `managym/src/flow/play.rs`, `managym/src/flow/payment.rs`,
    `managym/src/flow/mana.rs`, `managym/src/flow/mana/preview.rs`,
    `managym/src/flow/action.rs`, `managym/src/flow/turn.rs`,
    `managym/src/flow/functioning_abilities.rs`, `managym/src/flow/mana/profile.rs`.
  - `managym/src/agent/ability_description.rs` (`TurnCount::EquipActivations`),
    `managym/src/agent/decision_surface.rs` (`target_leaves_cost_payable`),
    `managym/src/agent/record_vocabulary.rs` (`CostChange::MinimumTotalMana`),
    `managym/src/scene/choices.rs` (`spell_priced_by_targets`).
  - `managym/src/cards/token_renames.rs`: retire all 11 old `StaticAbility`
    variant + closing structure tokens and `SpellCostReduction`.
- **Card catalog (`managym/cards/src/`):**
  - Convert all ~35 cards across `akh`, `dka`, `dmu`, `dtk`, `eld`, `fdn`,
    `fin`, `fra`, `hob`, `isd`, `m21`, `mh2`, `mid`, `mor`, `pls`, `rix`,
    `rna`, `roe`, `tla`, `vow`, `war`, `woe`, `wwk` (cards using
    `StaticAbility::costs_less(...)` keep the same call site once that helper
    constructs `StaticAbility::CostModification`).
- **Tests, conformance, and Python consumers:**
  - `managym/cards/tests/cards/observability.rs`, `managym/cards/tests/cards/definitions.rs`,
    `managym/cards/tests/cards/fra.rs`, `managym/src/flow/resolution_tests.rs`,
    `managym/src/flow/statics.rs`, `managym/src/flow/mana/tests/manual_payment/coupled_boards.rs`.
  - `managym/tests/rules/cr_601_casting.rs`, `managym/tests/rules/cr_602_activated_abilities.rs`.
  - `tests/semantic/test_static_ability_tokens.py`, `tests/model/test_effect_vocabulary.py`,
    `tests/model/test_checkpoint_binding.py`, `tests/training/test_warm_fork.py`.
  - `conformance/semantic-kernel-w17-v6/` (`evidence-cost-modifications.json`),
    `conformance/authored-match-w17-v2/`, `conformance/authored-match-parity-w17-v2/`,
    `conformance/README.md`, `managym/tests/semantic_conformance_tests.rs`
    (re-recorded for the new `content_digest`; command counts, offers, outcomes,
    and state digests unchanged; `MATCH_STATE_HASH_VERSION` stays 42).
  - Public API (`managym/__init__.pyi`, `tests/public_api.json`): unchanged;
    verified with `uv run python scripts/public_api.py check`.
  - Docs: `docs/engine.md`, `managym/cards/AGENTS.md`.

## Absent and error states

- **No cost modifiers on board (common case):** `spell_cost_modifiers` and
  `activation_cost_modifiers` are empty; `price_spell_cost` skips the
  battlefield scan entirely, and `finalize_characteristics` preserves its shared
  `Arc<Characteristics>` allocation without cloning.
- **Negative or overflowing dynamic `EffectValue`:** clamped at `0` (`max(0)`)
  and saturatingly converted to `u8::MAX` before adjusting generic mana (matches
  existing `price_spell_cost` behavior for negative creature power such as
  Glamdring or The Great Henge).
- **Condition does not hold / phased-out permanent / non-functioning zone:**
  modifier is skipped cleanly (`functioning_abilities` excludes phased-out
  permanents and non-casting zones for `ThisSpell`). Conditions and values on
  battlefield statics bind `source.controller` as "you" (CR 109.5); `ThisSpell`
  binds the caster and spell object.
- **Target-dependent modifiers before targets are chosen (`targets == None`):**
  - `spell_priced_by_targets` / `activation_priced_by_targets` return `true`,
    so payment preview returns `NeedsChoice` ("Choose targets before previewing
    this target-dependent cost") instead of a misleading price.
  - Castability (`payable_spell_branch`) evaluates legal targets accurately so
    a target-dependent reduction (Luminous Rebuke, Accursed Witch) makes the
    spell castable only if a legal discounted target exists, and a
    target-dependent tax (Boreal Elemental) blocks casting when no untaxed
    legal target exists and filters out unpayable targets during targeting.
- **Cost reduced below floor or zero:** generic mana floors at `0`; per-reduction
  `minimum_mana` never raises a cost that is already below `minimum_mana`
  (only caps how much that reduction may subtract); `MinimumTotalMana(n)` raises
  `mana_value < n` to `n` by adding generic mana and leaves `mana_value >= n`
  untouched.
- **Raw layer view unavailable at activation payment time (synthetic test or
  departed permanent):** falls back to `ability.mana_cost` without panicking.

## Operational boundary

- **Engine performance budget (`managym/perf/baseline.json`):** release
  `bench_steps` and `bench_search` must keep identical digests and stay within
  the CI 10% regression gate (expected neutral-to-faster because empty
  `spell_cost_modifiers` avoids scanning battlefield statics in
  `price_spell_cost`, and `Arc<CostModification>` keeps `size_of::<StaticAbility>()`
  within `managym/src/flow/game.rs` ceilings).
- **Board invalidation & `DerivedCache`:** `has_non_target_activation_cost_modifier`
  and `dynamic_activations` (set when a non-target activation cost modifier has
  a `condition` or non-fixed `EffectValue`) preserve debug cache-consistency
  assertions; `BoardArithmeticProfile::for_static` marks only non-loyalty
  `CostSubject::Activated` modifiers as `writes_non_pt` with their predicate /
  condition / value reads, leaving spell and loyalty modifiers at `None` so
  mana-payment search sees zero extra coupling.
- **Memory & test limits:** all local verification uses bounded unit/card/rules
  tests and release `bench_steps`/`bench_search` with `CARGO_BUILD_JOBS=2` and
  `--test-threads 2`.

## Security and privacy

No authentication, credentials, outbound telemetry, untrusted external parsing,
or viewer-disclosure rules change. `lf security-review` is not required.

## Exclusions

- `StaticAbility::AttackTax` (CR 508.1d combat declaration tax).
- `StaticAbility::SpellsHave` (CR 601.2h keyword payment helpers: Convoke,
  Improvise, Delve).
- `ActivatedAbilityDefinition`'s per-ability fields (`cost_reduction_per`,
  `reduce_by_source_power`, `target_cost_reduction`, `restrictions.power_up`) —
  kept on `ActivatedAbilityDefinition`, routed through the unified CR 601.2f
  pricing fold.
- Adding new catalog cards (such as Trinisphere or FIN 2 cards); FIN 2 lands in
  its own Task on top of this shape.
- Interactive caster-elected reduction-order prompts (only relevant once
  colored-only non-spilling reducers exist alongside spilling reducers).

## What goes

- **11 `StaticAbility` variants deleted from `managym/state/src/card.rs`:**
  `SpellsCostLess`, `SpellsCostMore`, `CostsLess`, `CostsLessIfTargets`,
  `ActivatedAbilitiesCostLess`, `LoyaltyAbilitiesCostAdditional`,
  `EquipTargetingThisCostsLess`, `FirstEquipZeroCost`, `SpendAnyManaToCast`,
  `SpellsCostLessMana`, `SpellsFromOutsideHandCostLess`.
- **Replaced helper struct & method deleted:** `SpellCostReduction` and
  `PrintedCharacteristics::cost_reduction_if_targets`.
- **Replaced board/rule fields and helpers deleted:**
  `StaticKinds::spell_cost_increase`, `PlayerPlayRules::loyalty_adjustment`,
  `PlayerPlayRules::has_activated_cost_reduction`,
  `PlayerPlayRules::equip_target_reduction`,
  `PlayerPlayRules::first_equip_zero`, `Game::activated_cost_reduction`,
  `Game::equip_cost_waivable`, `Game::activation_target_reduction`,
  `Game::target_reduction`, and ad-hoc pricing branches in `flow/play.rs` and
  `flow/statics.rs`.
- **Retired tokens recorded in `managym/src/cards/token_renames.rs`:** open
  `Variant` and closing `Structure` tokens for all 11 deleted `StaticAbility`
  variants, plus `Structure` open/close for `SpellCostReduction`.
- **Must survive:** every card's exact gameplay behavior, `AttackTax`,
  `SpellsHave`, `TargetCostReduction` (still used by
  `ActivatedAbilityDefinition::target_cost_reduction`), `MATCH_STATE_HASH_VERSION`
  (42), `bench_steps`/`bench_search` digests, and the published Python API.

## Passes

### Pass 1: Unified data model, CR 601.2f pricing owner, card migration, and deletion of replaced variants

Proves the unified shape compiles cleanly across the whole Rust workspace and
preserves every existing card's behavior with all 11 old variants deleted in the
same pass.

- Create `managym/state/src/cost_modification.rs` and export from `managym_state`.
- Add `TurnCount::EquipActivations` (`state/src/ability.rs`, `flow/turn.rs`,
  `agent/ability_description.rs`).
- Add `StaticAbility::CostModification(Arc<CostModification>)` and delete all 11
  replaced variants + `SpellCostReduction` + `cost_reduction_if_targets`.
- Create `managym/src/flow/cost_modification.rs` implementing `fold_mana_cost`
  and the unified spell/activation/loyalty/alternative pricing APIs.
- Replace the 5 ad-hoc `LayerBoard` / `PlayerPlayRules` / `StaticKinds` fields
  with `spell_cost_modifiers`, `activation_cost_modifiers`, and
  `has_non_target_activation_cost_modifier`; wire `statics.rs`, `play.rs`,
  `payment.rs`, `mana.rs`, `mana/preview.rs`, `action.rs`,
  `functioning_abilities.rs`, `mana/profile.rs`, `scene/choices.rs`, and
  `agent/decision_surface.rs`.
- Migrate all ~35 card definitions and inline test fixtures.
- Retire all removed tokens in `managym/src/cards/token_renames.rs`, register
  `CostChange::MinimumTotalMana` in `record_vocabulary.rs`, and update
  `observability.rs` and `definitions.rs`.
- Verify: `cargo test --locked --lib`, `rules_tests`, `observability`,
  `definitions`, and every affected card test root pass in debug.

### Pass 2: CR 601.2f cost-ordering & Forge/XMage/Phase scenario suite

Proves every CR 601.2f ordering and targeting interaction across castability,
target filtering, payment preview, and payment, plus exhaustive token coverage.

- Add directed CR 601.2f tests in `managym/tests/rules/cr_601_casting.rs` and
  `managym/tests/rules/cr_602_activated_abilities.rs` covering:
  1. Spell increases before reductions (`Thalia` + `Geist` on `{R}` = `{R}`;
     `Thalia` + `Omniscience` + `Geist` = `{0}`; `Thalia` + self-reduction).
  2. Total-cost floor (`MinimumTotalMana(3)`) applied last (`{R}` + `Thalia` +
     Trinisphere = `{2}{R}`; `{1}{R}` + `Thalia` + `Geist` + Trinisphere =
     `{2}{R}`; free cast + Trinisphere = `{3}`; `{2}{G}` unchanged; conditional
     untapped Trinisphere).
  3. Activation increase before floored reduction (`{1}` + `+{2}` + Training
     Grounds = `{1}`).
  4. Floored reduction before unfloored reduction on activations (`{2}` +
     Training Grounds + `cost_reduction_per` = `{0}`; `{3}` creature-equipment +
     Training Grounds + `Dwarven Mauler` = `{0}` on Mauler / `{1}` otherwise).
  5. Battlefield target-dependent spell modifiers (`Accursed Witch` reduction &
     protection; `Boreal Elemental` tax with/without alternate target & target
     filtering; target increase + reducer).
  6. Alternative cost + cost increase (CR 118.9d: Kíli `{0}` first equip + equip
     tax `+{1}` = `{1}` while waiving nonmana cost).
  7. Colored spillover reduction + increase (`Thalia` + `Aang` on `{R}` = `{0}`).
- Add exhaustive `CostModification` sub-enum token test in `observability.rs`
  and update `tests/semantic/test_static_ability_tokens.py`.
- Verify: new rules tests, `observability`, and `definitions` pass in debug.

### Pass 3: Extension rebuild, conformance receipts, engine budget, docs, and full gate

Proves every consumer (Python policy admission, checkpoints, Academy,
conformance receipts, engine performance budget) agrees with the new authority.

- Rebuild the native Python extension atomically (per `managym/AGENTS.md`) and
  run Python checks (`test_static_ability_tokens.py`, `test_effect_vocabulary.py`,
  `test_checkpoint_binding.py`, `test_warm_fork.py`, `scripts/public_api.py check`).
- Run release `bench_steps` and `bench_search`; verify exact digest match with
  `managym/perf/baseline.json` and no regression >10%.
- Re-record active conformance receipts for the updated `content_digest`
  (`semantic-kernel-w17-v6/evidence-cost-modifications.json`,
  `authored-match-w17-v2`, `authored-match-parity-w17-v2`, `conformance/README.md`,
  `managym/tests/semantic_conformance_tests.rs`), confirming identical command
  counts, outcomes, offers, and state digests. Check Academy fixtures.
- Update `docs/engine.md` and `managym/cards/AGENTS.md` to document
  `StaticAbility::CostModification`.
- Run `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
  and `uv run --no-sync python scripts/verify_plan.py run`.

## Done when

- `StaticAbility` has one `CostModification(Arc<CostModification>)` variant and
  none of the 11 replaced variants or `SpellCostReduction` remain.
- Castability, target filtering, payment preview, characteristic finalization,
  and payment all read `managym/src/flow/cost_modification.rs` as their single
  CR 601.2f / 602.2b / 606.5 pricing authority.
- Every existing card keeps its exact behavior, all Forge/XMage/Phase
  cost-ordering scenarios pass in debug, and all retired tokens pass
  `token_renames::tests` and Python checkpoint-binding tests.
- Release `bench_steps` and `bench_search` match `managym/perf/baseline.json`
  digests within the performance budget, active conformance receipts are updated
  and green, and `scripts/verify_plan.py run` succeeds cleanly.
