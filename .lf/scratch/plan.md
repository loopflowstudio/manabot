# MTG-757: Describe every cost modification with one shape (CR 601.2f)

## User-visible outcome

Every cost modification across `managym` — spell taxes, spell reductions
(self, battlefield, outside-hand, colored spillover, target-dependent),
activated-ability cost reductions (battlefield with floors, and an ability's
own per-permanent, by-power and if-it-targets reductions), loyalty cost
adjustments, target-dependent equip reductions, and alternative equip costs —
is described by one `CostModification` value — carried by
`StaticAbility::CostModification(Arc<CostModification>)` on permanents and by
`ActivatedAbilityDefinition::cost_modifications` for an ability's own "this
ability costs less" text — and evaluated by one CR 601.2f / 602.2b / 606.5
pricing owner:

- **Card authors and FIN 2+ work:** new cost modifiers (such as FIN's
  `Fate of the Sun-Cryst`, `Cloud, Planet's Champion` and `Qiqirn Merchant`,
  or future taxes and reductions) compose the existing `CostSubject`,
  `CostTarget`, `CostChange`, and `Condition` parts instead of adding new
  `StaticAbility` variants, ability riders or ad-hoc `PlayerPlayRules` fields.
- **Players and agents (managym, Academy, policy):** every existing card keeps
  its exact behavior, offers, and deterministic benchmark digests, including the
  order reductions apply in today (see design choice 6). Castability, target
  filtering, payment preview, characteristic finalization and payment read one
  CR 601.2f fold: all increases, then all reductions.

## Acceptance check (demo)

```bash
cd managym && \
  CARGO_BUILD_JOBS=2 cargo test --locked --test rules_tests cr_601_2f && \
  CARGO_BUILD_JOBS=2 cargo test --locked --lib token_renames::tests && \
  CARGO_BUILD_JOBS=2 cargo test --locked -p managym-cards --test catalog cost_modification && \
  CARGO_BUILD_JOBS=2 cargo test --locked -p managym-cards --test observability every_static_and_cost_variant && \
  CARGO_BUILD_JOBS=2 cargo run --release --locked --example bench_steps
```

Expected:
- `cr_601_2f*` tests pass for orderings real cards reach: Thalia + Geist on
  `{R}` = `{R}`; Thalia + Aang on `{R}` = `{0}`; Training Grounds + an
  ability's own reduction (today's order, choice 6); Training Grounds +
  Dwarven Mauler on a creature-equipment equip; Kíli's first equip `{0}`.
- `token_renames::tests` accepts every retired token (ten `StaticAbility`
  variants, `SpellCostReduction`, `TargetCostReduction`, and the three
  `ActivatedAbilityDefinition` rider fields).
- `definitions` asserts every catalog `CostModification` (static or ability)
  is a subject/target/change combination the fold reads.
- `observability` sees `CostModification` and every `CostSubject` /
  `CastOrigin` / `CostTarget` / `CostChange` / `ManaAmount` variant in
  learning tokens.
- `bench_steps` reproduces the curated digest in `managym/perf/baseline.json`
  (`3012881727928954212`) within the engine budget.

## Source of truth

1. **Data model:** `managym/state/src/cost_modification.rs` (beside
   `permission.rs`), re-exported from `managym_state`:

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
       /// The object carrying it: "this spell costs" in casting zones
       /// (CR 113.6f), or "this ability costs" on an ability's own list.
       This,
       Spells { predicate: CardPredicate, origin: CastOrigin },     // CR 601.2f
       Activated { source: CardPredicate, equip: bool },            // CR 602.2b
   }
   pub enum CastOrigin { #[default] Any, OutsideHand }
   pub enum CostTarget {
       This,
       Matching { predicate: CardPredicate, per_counter: Option<CounterKind> },
   }
   pub enum ManaAmount { Generic(EffectValue), Mana(ManaCost) }
   pub enum CostChange {
       Increase(ManaAmount),
       Reduce { amount: ManaAmount, minimum_mana: u8 },
       Alternative(ManaCost),  // CR 118.9: Kíli's {0} equip; a payer's choice
       Loyalty(i32),           // CR 606.5: Carth; implies loyalty abilities
   }
   ```

   - Target-dependence is `target.is_some()`; no `CostTiming` type.
   - Zone of function (`flow/functioning_abilities.rs`): `This` on a static
     functions in casting zones; `Spells`/`Activated` use the default zones.
   - Kíli's first-equip gate is `Condition` over a new
     `TurnCount::EquipActivations` (reads existing
     `PlayerTurnHistory::equip_abilities_activated`).
   - Ability riders become `cost_modifications` entries with `subject: This`:
     per permanent = `Reduce(Generic(EffectValue::Objects{..}))`; by power =
     `Reduce(Generic(EffectValue::Property{source power}))`; if it targets =
     `target: Matching{..}` + `Reduce(Generic(n))`. `restrictions.power_up`
     stays (keyword with a once-per-object limit; amount is the source's whole
     mana cost) and the fold reads it as one more own reduction.

2. **Runtime pricing owner:** `managym/src/flow/cost_modification.rs`.
   - `fold_mana_cost(...)`: increases (all), then reductions in today's order
     (choice 6): the object's own (`This`, incl. `power_up`) → battlefield
     total-cost reductions (each clamped by its `minimum_mana`; Training
     Grounds keeps its floor of one) → target-dependent reductions once
     targets are known. `ManaAmount::Mana` spills excess colored to generic
     (CR 118.7c). Order checked against Forge `CostAdjustment.adjust` (raise →
     reduce → set; ability's own reduction before statics) and XMage
     `ContinuousEffects.costModification`.
   - Spell side: `Game::spell_priced_by_targets`, `Game::price_spell_cost`,
     `Game::effective_spell_cost`. Mana-spending permissions
     (`SpendAnyManaToCast`, `PlayTerms.spending`) stay in their existing merge,
     outside the fold (CR 601.2h).
   - Activation side: `Game::activation_priced_by_targets`,
     `Game::price_activation_cost` (used by `finalize_characteristics`),
     target-dependent reductions subtracted after the finalized cost at
     payment (as today; no raw re-fold), `Game::activation_alternative_cost`,
     `Game::loyalty_cost_adjustment`.

## Design choices made for review

Headless choices; also in `.lf/scratch/questions.md` under MTG-757.

1. **Ability riders fold into the shape (review Q1a; reverses kickoff choice 4).**
   `cost_reduction_per`, `reduce_by_source_power`, `target_cost_reduction` and
   `TargetCostReduction` are deleted; `ActivatedAbilityDefinition` gains
   `cost_modifications: Vec<CostModification>`. `power_up` stays. Passed over:
   keep the fields and share only evaluation, which leaves the split this Task
   was filed to close and duplicates `CostTarget::Matching`.
2. **One token recording covers statics and riders (review Q2a).**
   The kickoff already planned retiring the static tokens with `None`
   (MTG-726 precedent); the three rider fields and `TargetCostReduction`
   retire in the same recording. The existing pinned pilot passed its full
   recorded game with the retirement table.
3. **`SpendAnyManaToCast` stays its own variant (review finding 3; reverses
   kickoff choice 1).** It is CR 601.2h spending, already merged with
   `PlayTerms.spending`; inside `CostChange` it made `target`, `minimum_mana`
   and `Activated` meaningless. Ten variants fold. `AttackTax` stays out
   (CR 508.1d).
4. **Kíli's alternative stays `CostChange::Alternative` (review Q3a).** Gate is
   `TurnCount::EquipActivations` in `Condition`. Passed over: keep
   `FirstEquipZeroCost` as its own variant.
5. **No total-cost floor and no activation-increase or spell-target-tax
   machinery (review finding 2; reverses kickoff choice 3).** No catalog card
   (Trinisphere, Accursed Witch, Boreal Elemental, activation taxes) needs
   them. `Increase` on any subject composes for free; a floor is one variant
   and one stage when Trinisphere arrives.
6. **Keep today's reduction order (review Q4b).** The object's own reductions
   apply before Training Grounds, as on `main`
   (`flow/statics.rs` `finalize_characteristics`: `power_up` →
   `reduce_by_source_power` → `cost_reduction_per` → floored static) and in
   Forge. This keeps "every card keeps its exact behavior" and recorded
   games. Passed over: caster-optimal floored-first (review Q4a, defensible —
   it is what a player choosing the order picks — but a behavior change on
   existing cards that needs a cited rule/ruling, and hard to undo once games
   record it). Ship-review decides.
7. **Retire replaced tokens with `None`** (MTG-726 precedent). Passed over:
   mapping `SpellsCostLess` to `CostModification`.

## Affected surfaces

- **State:** new `state/src/cost_modification.rs`; `state/src/card.rs`
  (variant, `ActivatedAbilityDefinition::cost_modifications`, deletions);
  `state/src/ability.rs` (`TurnCount::EquipActivations`).
- **Flow:** new `src/flow/cost_modification.rs`; `statics.rs`
  (`PlayerPlayRules::{spell_cost_modifiers, activation_cost_modifiers}` via
  `Arc::clone`; `finalize_characteristics` delegates), `play.rs`,
  `payment.rs`, `layers.rs` (rider read at ~1080), `mana.rs`,
  `mana/preview.rs`, `mana/profile.rs`, `action.rs`, `turn.rs`,
  `functioning_abilities.rs`, `interchangeable.rs`; `scene/choices.rs`;
  `agent/{ability_description,decision_surface}.rs`;
  `src/cards/token_renames.rs`.
- **Catalog:** static users across ~23 sets; rider users in `fra`, `eoe`,
  `vow`, `tla`, `hob` (about six cards).
- **Tests and consumers:** `cards/tests/cards/{observability,definitions,fra}.rs`,
  `flow/resolution_tests.rs`, `mana/tests/manual_payment/coupled_boards.rs`,
  `tests/rules/cr_601_casting.rs`, `tests/rules/cr_602_activated_abilities.rs`,
  `tests/semantic/test_static_ability_tokens.py`,
  `tests/model/{test_effect_vocabulary,test_checkpoint_binding}.py`,
  `tests/training/test_warm_fork.py`, active conformance receipts
  (`semantic-kernel-w17-v6`, `authored-match-w17-v2`,
  `authored-match-parity-w17-v2`, `semantic_conformance_tests.rs`;
  new catalog-bound hashes at `MATCH_STATE_HASH_VERSION` 42). Public API
  unchanged (`scripts/public_api.py check`).
- **Docs (drafted in place):** `docs/engine.md` (`#cost-modifications` and the
  `EffectValue` reference), `managym/cards/AGENTS.md`.

## Absent and error states

- No modifiers: empty `spell_cost_modifiers`/`activation_cost_modifiers` skip
  the scan; `finalize_characteristics` keeps the shared `Arc` unless an
  ability has its own modifications, `power_up`, or dynamic mana output.
- Negative/overflowing `EffectValue`: clamp at 0, saturate to `u8::MAX`.
- Condition false, phased out, non-functioning zone: skipped. Battlefield
  statics bind the source controller as "you"; `This` binds the caster and
  object.
- Target-dependent before targets: `*_priced_by_targets` is true and preview
  returns `NeedsChoice`; castability keeps today's handling of own target
  reductions.
- Reductions floor generic at 0; `minimum_mana` only caps what that
  reduction subtracts.

## Operational boundary

Release `bench_steps`/`bench_search` keep digests and stay inside the engine
budget; `Arc<CostModification>` keeps `size_of::<StaticAbility>()` within
`flow/game.rs` ceilings. `BoardArithmeticProfile::for_static` marks only
non-loyalty `Activated` modifiers as `writes_non_pt`. All local checks use
bounded tests with `CARGO_BUILD_JOBS=2` and `--test-threads 2`. No security
or privacy surface changes.

## Exclusions

`AttackTax`, `SpellsHave`, `SpendAnyManaToCast`, `power_up`, total-cost
floors, new catalog cards (FIN 2 lands on this shape in its own Task),
interactive reduction-order prompts.

## What goes

- Ten `StaticAbility` variants: `SpellsCostLess`, `SpellsCostMore`,
  `CostsLess`, `CostsLessIfTargets`, `ActivatedAbilitiesCostLess`,
  `LoyaltyAbilitiesCostAdditional`, `EquipTargetingThisCostsLess`,
  `FirstEquipZeroCost`, `SpellsCostLessMana`, `SpellsFromOutsideHandCostLess`.
- `SpellCostReduction`, `TargetCostReduction`,
  `PrintedCharacteristics::cost_reduction_if_targets`,
  `ActivatedAbilityDefinition::{cost_reduction_per, reduce_by_source_power, target_cost_reduction}`.
- `StaticKinds::spell_cost_increase`, `PlayerPlayRules::{loyalty_adjustment,
  has_activated_cost_reduction, equip_target_reduction, first_equip_zero}`,
  `Game::{activated_cost_reduction, equip_cost_waivable,
  activation_target_reduction, target_reduction}` and the ad-hoc branches in
  `play.rs`/`statics.rs`.
- Their tokens, retired in `token_renames.rs`.
- Must survive: every card's behavior, `AttackTax`, `SpellsHave`,
  `SpendAnyManaToCast`, `power_up`, hash version 42, bench digests, public API.

## Review targets

Concept review 2 (`776487bf36`, `.lf/scratch/concept-review.page.html`) found
all six earlier targets met (rider fields gone; four `CostChange` variants;
no `CostTiming`/`ActivationKind`; the guard's two negatives; Training Grounds
order pinned; `fold_mana_cost` owns increase → reduce). Its one finding: a
modifier still takes a five-field literal wrapped in
`StaticAbility::CostModification(std::sync::Arc::new(..))`, so writing one is
not as short as the card text. Headless choice (review Q1a, recommended): fix
it in this Task. Passed over: ship as built and let FIN 2 add builders — every
new card would copy the `Arc` and two `None`s.

The next concept review passes when:

1. `impl From<CostModification> for StaticAbility` owns the `Arc`; no catalog
   or test call site writes `Arc::new` around a `CostModification`.
2. Builders exist beside the type in `managym/state/src/cost_modification.rs`:
   `CostSubject::spells(predicate)` (origin `Any`), `CostSubject::equip()`,
   `CostModification::{increase, reduce, alternative, loyalty}`, and
   `.who(actor)` / `.when(condition)` / `.if_targets(target)` setters.
   Thalia reads `CostModification::increase(CostSubject::spells(CardPredicate::noncreature()), ManaCost::parse("{1}")).who(Actor::Opponent).into()`.
3. All catalog static sites and ability `cost_modifications` lists use the
   builders; a struct literal remains only where no builder fits (say which).
   Examples in `docs/engine.md#cost-modifications` and
   `managym/cards/AGENTS.md` use the same builders.
4. Nothing serialized moves: no token recording, `bench_steps` digest
   (`3012881727928954212`) or conformance receipt changes; `definitions`,
   `cr_601_2f*`, `token_renames::tests` and `observability` stay green.

## Deferred findings

- **Drop:** total-cost floor stage, activation increases, target-dependent
  spell taxes and raw re-fold at payment (review finding 2) — no catalog card;
  each is one variant/stage when its first card arrives.
- **Drop:** folding `SpendAnyManaToCast` (review finding 3). If it should
  move, its home is beside `PlayTerms.spending` as a separate outcome.
- **Drop (review 2 notes):** the JSON guard is a second description of the
  fold (acceptable; typed `is_priced()` needs a typed walk of every nesting
  site); `Alternative(ManaCost)` means free until a nonzero activation
  alternative arrives (guard rejects it; extend affordability then); stage
  order lives in the callers' `.chain` order (both floor crossings pinned);
  `own_activation_reductions`' cache route is inherited from `main` (a
  separate cleanup if the engine budget allows); two `Activated` matchers are
  required (finalization cannot re-enter the public view).
- **Carried for ship-review:** reduction order (choice 6) kept as on `main`;
  caster-optimal needs a cited ruling.
- **Drop (notes):** `minimum_mana: u8` matches Forge's integer `MinMana`;
  `CastOrigin` serves only Bilbo (revisit as a zone at a second origin);
  `CostModification` vs `effect::Modification` naming — no change.

## Done when

- `StaticAbility` has one `CostModification(Arc<CostModification>)` variant;
  none of the ten replaced variants, `SpellCostReduction`,
  `TargetCostReduction` or the three ability rider fields remain.
- Castability, target filtering, payment preview, characteristic finalization
  and payment price through `managym/src/flow/cost_modification.rs`.
- Every existing card keeps its exact behavior; the `cr_601_2f` tests pass;
  retired tokens pass `token_renames::tests` and Python checkpoint-binding
  tests.
- Release bench digests match `managym/perf/baseline.json` within budget,
  active conformance receipts are updated and green, and
  `scripts/verify_plan.py run` succeeds.
