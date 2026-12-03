# MTG-622: Compose `EffectValue` from reads, arithmetic, and aggregates

## User-visible outcome

Card authors, the rules engine, ability descriptions, and the learning-token
catalog use one small, compositional `EffectValue` algebra (16 variants, down
from 44) instead of adding per-card arithmetic, aggregate, or single-object
property variants for each new set:

- **Arithmetic & CR 107.1b clamping**: negating, offsetting, scaling,
  floor/ceil division, clamping at zero, and upper-capping compose via one
  `EffectValue::Arithmetic { op, left, right }` expression.
- **Aggregates over objects**: `EffectValue::Property { of, property, aggregate }`
  handles scalar properties (`Power`, `Toughness`, `ManaValue`, `ManaSpent`,
  `Counters`) and set properties (`Colors`, `BasicLandTypes`, `CardTypes`,
  `Subtypes`, `Keywords`) with `Aggregate::{Sum, Max, Min, Distinct, MostCommon}`,
  and `EffectValue::Objects { of, in_zone }` handles all object counts.
- **Single-object reads**: `This`, `Target`, `Triggering`, `Attached`, and
  `Paid` properties go through `EffectValue::Property` rather than bespoke
  shortcut variants.
- **Player quantities**: `EffectValue::Player { who, quantity }` handles all
  player life and turn-history counts uniformly over any `PlayerSelector`.
- **Comparisons and cost reductions compose too**: number-comparison
  `Condition` variants become `Condition::Compare` over composed values
  (`Condition::at_least(value, n)` constructor), the four per-count
  `StaticAbility::CostsLess…` variants become `CostsLess { amount }`
  (`StaticAbility::costs_less(value)`), and `LayerValue`/`LayerCount` merge
  into `EffectValue` (concept review, findings 1–2).
- **Self-describing outputs**: `agent/ability_description.rs` and
  `cards/tokens.rs` derive descriptions and learning tokens compositionally
  from one template per piece; gameplay behavior is unchanged for every card
  across all sets.

## Acceptance check (demo)

After syncing onto `MTG-543` and completing all passes:

```bash
cargo test --manifest-path managym/Cargo.toml --lib --tests
cargo test --manifest-path managym/cards/Cargo.toml --tests
# Rebuild and install the matching extension as described in AGENTS.md.
uv run pytest tests/model/test_pinned_pilot.py
uv run python scripts/public_api.py check
```

And Engine Budget against the merge base:

```bash
cargo build --release --locked --manifest-path managym/Cargo.toml \
  --example bench_steps --example bench_search
uv run --no-project --python 3.13 python scripts/engine_budget.py sample \
  --candidate managym/target/release/examples \
  --reference path/to/merge-base-examples
uv run --no-project --python 3.13 python scripts/engine_budget.py compare
```

Expected result:
- `EffectValue` has ~16 variants (0 per-card arithmetic, aggregate, or
  single-object shortcut variants; no compatibility aliases).
- No `Condition` or `StaticAbility` variant whose meaning is "a composable
  number compared or subtracted"; `LayerValue`/`LayerCount` no longer exist.
- Every Rust lib, rules, card, and observability test passes in debug.
- `tests/model/test_pinned_pilot.py` passes without recording a break (all
  retired tokens classified in `managym/src/cards/token_renames.rs`).
- `bench_steps` and `bench_search` match committed digests and stay within
  the 10% Engine Budget ceiling.

## Source of truth

- **Data model**: `managym/state/src/ability.rs` (`EffectValue`, `ArithmeticOp`,
  `ObjectProperty`, `Aggregate`, `PropertyValue`, `PlayerQuantity`, `Scope`).
- **Single evaluator**: `managym/src/flow/value.rs` (`ValueEnv` trait +
  `evaluate_value(env: &impl ValueEnv, value: &EffectValue) -> i32`), shared
  across resolution (`flow/resolution.rs`), layer evaluation (`flow/layers.rs`),
  and static/cost evaluation (`flow/statics.rs`, `flow/play.rs`).
- **Dependency analysis**: `managym/src/flow/layers.rs` (`ReadSet` / `Deps::value`)
  and `managym/state/src/ability.rs` (`EffectValue::{reads, reads_source, is_resolution_only}`).
- **Observability & compatibility**: `managym/src/cards/tokens.rs`,
  `managym/src/cards/token_renames.rs`, `managym/src/agent/ability_description.rs`,
  and `managym/cards/tests/cards/observability.rs`.

## Stack & coordination with `MTG-543`

Steer from Jack Heart (2026-12-01):
> "Refactor, not a card batch: take up the code graph. Stacked on MTG-543."

Audit findings on `jack/mtg-543-close-fra-part-2-choices` (PR #670):
- `MTG-543` already introduced `ObjectProperty::{BasicLandTypes, Subtypes}`,
  `Aggregate::Distinct`, `PropertyValue::{Number, Set}`, `EffectValue::Scaled { factor, divisor, value }`,
  `EffectValue::{CardsDrawnThisWay, CreaturesDiedThisTurn}`, and `Game::permanent_property`,
  and already retired `EffectValue::Half` and `EffectValue::DistinctManaValues`
  (with `token_renames.rs` entries).
- The sync brings in `MTG-543` at `330e73322` alongside `main`'s crate split
  (`639441834`). The parent plan at `330e73322:scratch/plan.md` queues
  Passes 10–12:
  - Pass 11 migrates activation costs onto `ActivatedAbilityDefinition.costs: Vec<PaymentCost>`.
  - Pass 12 includes the value algebra merge, cast-free verbs, each-player
    effects, distinct-name search and fixture updates. The incoming code
    still defines `LayerCount`, `LayerValue` and `PaymentCost`.
- **Plan**
  - Wherever a cost carries an amount (`SpellCostReduction.generic`,
    `StaticAbility::CostsLess`, or `MTG-543`'s `PaymentCost`), use `MTG-543`'s
    cost types and composed `EffectValue`.
  - **This Task merges `LayerValue`/`LayerCount` into `EffectValue`** (review
    Q2, recommended option taken headless; marked for ship-review). It owns
    the evaluator they move onto; two Tasks editing `StaticContinuous` is the
    conflict to avoid. The overlapping value algebra work in MTG-543 Pass 12
    needs coordination before either task lands. The parent plan also calls
    for preserving MTG-542's turn-history reads and MTG-578's distinct-keyword
    behavior when those changes integrate. See `scratch/questions.md`.

## Target `EffectValue` design

Inspired by phase-rs's `QuantityExpr` / `QuantityRef` / `PropertyAggregate`
separation, adapted to `managym`'s compact token vocabulary and zero-allocation
hot paths.

### Surviving `EffectValue` variants (16 total)

1. `Fixed(i32)`
2. `Arithmetic { op: ArithmeticOp, left: Box<EffectValue>, right: Box<EffectValue> }`
   - `ArithmeticOp`: `Add`, `Sub`, `Mul`, `DivDown`, `DivUp`, `Min`, `Max`.
   - Evaluated in `i64`, clamped to `i32::MIN..=i32::MAX`. `DivDown` uses
     `div_euclid` (floor toward −∞, CR 107.1a) and `DivUp` uses
     `(l + r - 1).div_euclid(r)` (ceil); both return `0` when `right <= 0`.
   - Ergonomic helpers on `EffectValue`: `.plus(rhs)`, `.minus(rhs)`,
     `.times(rhs)`, `.negated()` (`Sub(Fixed(0), self)`), `.div_down(rhs)`,
     `.div_up(rhs)`, `.at_least(min)` / `.non_negative()` (`Max(self, Fixed(0))`,
     CR 107.1b), `.at_most(max)` (`Min(self, Fixed(max))`).
3. `Property { of: Box<ObjectSelector>, property: ObjectProperty, aggregate: Aggregate }`
   - `ObjectProperty`: `Power`, `Toughness`, `ManaValue`, `ManaSpent`, `Colors`,
     `BasicLandTypes`, `CardTypes`, `Subtypes(SubtypeCategory)`, `Keywords`,
     `Counters(CounterKind)`.
   - `Aggregate`: `Sum`, `Max`, `Min`, `Distinct`, `MostCommon`.
   - `PropertyValue`: `Number(i32) | Set([u32; PROPERTY_SET_WORDS])`, adding
     `PropertyValue::keywords(&Keywords)` (serves `MTG-578` `DistinctKeywords`)
     and `PropertyValue::card_types(&CardTypes)`.
   - `Aggregate::MostCommon` counts bit frequencies across `Set` words (iterating
     only set bits via `trailing_zeros`, zero heap allocation) or integer
     frequencies for `Number`, returning the greatest count (0 when empty).
     For `Subtypes(Creature)`, `PropertyValue::subtypes` sets all creature-type
     bits on Changeling, reproducing CR 205.3m (`all + max_listed`) exactly.
   - `Aggregate::Min` returns `values.map(PropertyValue::count).min().unwrap_or(0)`.
4. `Objects { of: Box<ObjectSelector>, in_zone: Option<ZoneType> }`
   - Paired with `Scope::YouOwnOpponentsControl` (permanents controller owns
     that an opponent controls).
5. `Player { who: PlayerSelector, quantity: PlayerQuantity }`
   - Constructor: `EffectValue::player(who, quantity)`.
   - `PlayerQuantity`: `LifeTotal`, `StartingLife`, `LifeGainedThisTurn`,
     `LifeLostThisTurn`, `LoyaltyActivationsThisTurn`, `CardsDrawnThisTurn`,
     `PermanentsSacrificedThisTurn`, `SpellsCastThisTurn`, `CardsInHand`.
6. Flat resolution-frame & turn-event reads (11 variants, unchanged token names):
   - `X`, `TargetShare`, `TargetDivision`, `TriggeringAmount`, `ExcessDamage`,
     `LifeLostThisWay`, `CardsDrawnThisWay`, `ManaSpentToCast`,
     `ColorsSpentToCast`, `CreaturesDiedThisTurn`,
     `SpellsCastBeforeTriggering(CardPredicate)`.

### Design choices made for review

1. **One binary `Arithmetic { op, left, right }` variant** (passed over 3
   separate unary/affine variants `Offset` + `Scaled` + `Clamp`).
   - Reason: 1 variant instead of 3 across `EffectValue`, `evaluate_value`,
     `Deps::value`, `reads`/`reads_source`/`is_resolution_only`, and
     `ability_description.rs`, and directly supports dynamic binary expressions
     like `LifeTotal - StartingLife` (retiring `LifeAboveStarting`) and future
     cards ("power plus toughness", "X minus Y") without new variants.
2. **One `Player { who, quantity }` variant** (passed over keeping 8 flat
   player/turn-history variants).
   - Reason: all 8 share one `selected_players(who)` sum loop, one
     `is_resolution_only` check (`!matches!(who, You | EachOpponent)`), one
     `Deps::value` check, and now `CardsDrawnThisTurn`,
     `PermanentsSacrificedThisTurn`, and `SpellsCastThisTurn` work for any
     `PlayerSelector`.
3. **Keep the 11 frame/event reads flat on `EffectValue`** (passed over nesting
   them in `EffectValue::Frame(FrameRead)`).
   - Reason: avoids churning 30+ `EffectValue::X` sites, `heuristic/impact.rs`,
     and `proposed_event.rs`, avoids 2 extra wrapper tokens per `X` in learning
     programs, and avoids 11 no-op rename entries in `token_renames.rs`.
4. **Add `Scope::YouOwnOpponentsControl`** (passed over adding `owned_by_you`
   to player-agnostic `CardPredicate` or keeping `OwnedPermanentsOpponentsControl`).
   - Reason: `matches_view` (`flow/layers.rs:3079`) does not take an asking
     `controller`, whereas `Scope` is already controller-relative in both
     `resolution.rs` and `layers.rs` and generalizes to battlefield verbs
     (Homeward Path / Brand).

5. **`ValueEnv` reads return `Option`** (review finding 3). Real absence (no
   attachment, target gone) is `Some(0)`/empty; "this environment cannot
   answer this read" is `None`, and the layer and static environments
   `debug_assert!` on `None`. `is_resolution_only` is tested against the
   environments (every value the layer env answers is not resolution-only and
   vice versa) rather than trusted as a hand-kept list.
6. **One spelling for filtered counts** (finding 5): filtered counts use
   `Matching { of, predicate }` or the predicate inside `Each`. Bare
   `Moved.count()` counts committed moves. *Changing in Pass 5:*
   `Moved.matching(predicate)` will test the same population as
   `Moved.property(..)` (departed objects by LKI, then live arrivals), not
   only arrivals still present.
7. **`Player` sums over selected players, documented** (finding 6). Exact in
   two-player for `You`/`EachOpponent`; `EachPlayer` "a graveyard has N" stays
   `AnyGraveyardAtLeast`. No player aggregate until a card needs one. Drop the
   "works for any `PlayerSelector`" claim.
8. **`ObjectSelector::Affected`** — a layer-only selector for the object a
   continuous effect affects, replacing `LayerValue::ManaValue` (review Q3,
   recommended direction; marked for ship-review). Resolution and static envs
   answer it `None`. Alternative passed over: keep that read outside
   `EffectValue`, which leaves a second number type for one read.
9. **Keep the name `EffectValue`** (renaming rehashes every token); fix its doc
   comment to "a number read from the game, in whichever context evaluates it".
   Document how `TargetShare` and `TargetDivision` differ on the variants.

## Complete variant collapse map (de-risked against current code)

| Removed variant | Replacement expression | Cards / sites | De-risked nuance |
| --- | --- | --- | --- |
| `NegativeX` | `EffectValue::X.negated()` (`Sub(0, X)`) | `tdm.rs:51` | Preserves signed P/T delta (`-X/-X`). |
| `Half(v)` | `v.div_down(2)` | `tla.rs:10695` (already folded on MTG-543) | `div_euclid(2)` matches floor rounding. |
| `Scaled { factor, divisor, value }` | `value.times(factor)` / `.div_down(d)` | `rna.rs:138` + MTG-543 FRA cards | Single quantity -> single event (CR 119.9). |
| `CardsDrawnMinus { subtract }` | `Player(You, CardsDrawnThisTurn)` (when 0) or `.minus(subtract).at_least(0)` | `mh1.rs:112`, `mkm.rs:45` | `mh1.rs` has `subtract: 0`; `mkm.rs` has `subtract: 1`, clamped at 0. |
| `DeathCountersMinus { kind, subtract }` | `This.property(Counters(kind), Sum).minus(subtract).at_least(0)` | Nine-Lives Familiar | `CreateDelayedTrigger` binds source-property leaves to LKI after departure and folds fixed arithmetic. Other leaves and live source properties keep reading at resolution. |
| `GreatestPowerYouControl { predicate }` | `each_you_control(creature + predicate).property(Power, Max).at_least(0)` | `eld.rs:175`, `gtc.rs:244`, `tla.rs:9351,9395`, `play.rs:575` | **Trap fixed**: `tla.rs:9351,9395` pass `CardPredicate::default()`, so converted predicates must set `card_type: Some(Creature)`. `.at_least(0)` keeps CR 107.1b clamp when all creatures have negative power. |
| `DistinctManaValues { of }` | `of.property(ManaValue, Distinct)` | `fdn.rs:807` (already folded on MTG-543) | Verified in `MTG-543`. |
| `GreatestSharedCreatureType` | `each_you_control(CardPredicate::default()).property(Subtypes(Creature), MostCommon)` | White Lotus Tile | The live helper counts any controlled permanent with effective creature types, including noncreature Kindred permanents. Preserve that observable behavior in the refactor. The layer helper filters creatures, so check for callers before deleting it. |
| `SourcePower` | `This.property(Power, Sum)` | 8 cards (`fdn`, `gtc`, `m21`, `pjou`, `tla`) | Signed power preserved; LKI handled by `Property { of: This }`; `ability.rs:3419` already sets `ContextRead::SourcePower`. |
| `TargetPower`, `TargetToughness` | `Target(spec).property(Power / Toughness, Sum)` | `sos.rs:1089`, `dis.rs:36`, `kld.rs:135` | **Trap fixed**: must use `ObjectSelector::Target(spec)` (not `ClauseTarget(0)`), because `Property` reads `Target(_)` via `primary().and_then(target_property)` which preserves LKI after exile/destroy/library moves. Verified `Effect::find_selector` (`ability.rs:2730`) does not traverse `EffectValue`, so no duplicate target clause is created. |
| `TriggeringPower`, `TriggeringManaValue` | `Triggering.property(Power / ManaValue, Sum)` | `m12.rs:96`, `tla.rs:1237,1720`, `one.rs:50`, `tdm.rs:207` | Identical to existing `Property { of: Triggering }` (`target_property(frame.context, ...)`). Verified `ObjectSelector::Triggering.reads(TriggeringObject) == true`. |
| `AttachedCreaturePower` | `Matching { of: Attached, predicate: creature }.property(Power, Sum).at_least(0)` | `hob.rs:679` | **Trap fixed**: bind `source: Some(permanent)` in `StaticValueEnv` and add `Attached` + `Matching` to `LayerValueEnv`/`StaticValueEnv`; deletes `Game::static_value` special case and `attached_creature_power`. |
| `PowerTappedToPay` | `Paid(How::Tapped).property(Power, Sum).at_least(0)` | `eoe.rs:72` (Station) | Verified `ObjectSelector::Paid(_).reads(PaidCost) == true` (`ability.rs:2451`), so `Effect::paid_cost_amount()` keeps working (`observation.rs:2176`). Clamping sum at 0 matches CR 107.1b. |
| `SpellManaValue(of)`, `SpellManaSpent(of)` | `of.property(ManaValue / ManaSpent, Sum)` | `eoe.rs:176,178`, `tests/cards/fdn.rs:1903,1905` | `target_property` / `spell_info` fallback handles stack spells and countered spell LKI. |
| `BattlefieldMatching { predicate }` | `each_you_control(predicate).count()` | 22 cards | **Trap fixed**: `ResolutionValueEnv` threads `chosen` (`PredicateSource`) into `ObjectSelector::Each` so `EntersWithCounters` + `AsEntersChoose` (Banner of Kinship, `fdn.rs:5069`) matches the chosen creature type before entry. |
| `CreaturesWithCounters` | `each_you_control(CardPredicate { with_counter: true, ..creature() }).count()` | `tla.rs:2686` | `layers.rs:3227` checks `counters.get(PlusOnePlusOne) > 0`; `layers.rs:409` sets `state.counters = true`. |
| `AttackingMatching { predicate }` | `each_you_control(CardPredicate { attacking: true, ..predicate }).count()` | `ori.rs:326`, `tla.rs:9164` | `layers.rs:3228` checks `self.attacking`. |
| `GraveyardMatching { base, predicate }` | `ZoneMatching { zone: Graveyard, owner: You, predicate }.count()` (+ `.plus(base)` if `base != 0`) | `fdn.rs:269`, `tla.rs:2042,2382,6355` | **Trap fixed**: teach `LayerValueEnv`, `Deps::selector`, and `is_resolution_only()` to handle `ZoneMatching` (non-resolution-only). |
| `CardsInHand` | `EffectValue::player(You, PlayerQuantity::CardsInHand)` | FRA and TLA | Hand size is a public player quantity, including for an opponent. |
| `OwnedPermanentsOpponentsControl` | `each(Scope::YouOwnOpponentsControl, default).count()` | `tla.rs:5397` | Supported in both `ResolutionValueEnv` and `LayerValueEnv`. |
| `TriggerDamage` | `TriggeringAmount` | `fin.rs:55` | Already shared the exact same arm in `resolution.rs:463`. |
| `LifeTotal`, `LifeGainedThisTurn`, `LifeLostThisTurn`, `LoyaltyActivationsThisTurn`, `PermanentsSacrificedThisTurn`, `SpellsCastThisTurn` | `Player { who, quantity }` | `blb`, `cmr`, `fdn`, `fra`, `m13`, `m21`, `sok`, `tla` | Sums over `selected_players(who)`. |
| `LifeAboveStarting(who)` | `Player(who, LifeTotal).minus(Player(who, StartingLife))` | `fdn.rs:4359,4371`, `ogw.rs:67` | Algebraic identity: `Σ(life - start) == Σ(life) - Σ(start)` with `i64` arithmetic. |

### Conditions, cost reductions and layer values (review findings 1–2)

| Removed | Composed form |
| --- | --- |
| `ControlsAtLeast` (plain), `BattlefieldAtLeast`, `ControlsUnownedAtLeast` | `Each{scope, predicate}.count()` ≥ n (scope/predicate for "you don't own") |
| `GraveyardAtLeast`, `CardsInHandAtLeast` | `ZoneMatching` count / `PlayerQuantity::CardsInHand` |
| `LifeAtLeast`, `AtMostHalfStartingLife`, `CardsDrawnAtLeast`, `SacrificedThisTurnAtLeast`, `OpponentLostLifeThisTurnAtLeast` | `Player{who, quantity}` compared; half is `StartingLife.div_down(2)` |
| `SourceCountersAtLeast`, `AttachedCountersAtLeast` | `This`/`Attached` `.property(Counters(kind), Sum)` ≥ n |
| `OpponentControlsMoreCreatures`, `OpponentHasMoreCardsInHand` | Compare `You` and `EachOpponent` with battlefield counts or `PlayerQuantity::CardsInHand`. |
| `CostsLessPerPermanent`, `…OnBattlefield`, `…PerGraveyardCard`, `…ByGreatestPower` | `CostsLess { amount }` |
| `LayerCount::YouControl(p)` | `each_you_control(p).count()` |
| `LayerCount::{ColorsAmong, CreatureTypes, GraveyardCardTypes}` | `Distinct` over `Colors`, `Subtypes(Creature)`, `CardTypes` |
| `LayerValue::ManaValue` | `Affected.property(ManaValue, Sum)` |

Stay as they are: `ControlsAtLeast { distinct_names: true }`,
`AnyGraveyardAtLeast`, `UnspentManaAtLeast` (add a player quantity only if
cheap). Card usage today: `ControlsAtLeast` 21, `GraveyardAtLeast` 18,
`SourceCountersAtLeast` 14, `CardsDrawnAtLeast` 4, `BattlefieldAtLeast` 3, cost
variants 8, `LayerValue`/`LayerCount` 37 (~110 sites total).

**Must survive:** `Deps::condition` read sets. A composed condition must give
the same read set through `Deps::value`, or continuous-effect ordering moves.
First counterexample test: a static whose condition is `ControlsAtLeast` over a
predicate a type-changing effect alters orders the same after conversion.

## Affected surfaces and consumers

- `managym/state/src/ability.rs`: `EffectValue`, `ArithmeticOp`, `ObjectProperty`,
  `Aggregate`, `PropertyValue`, `PlayerQuantity`, `Scope`, plus `reads`,
  `reads_source`, `is_resolution_only`, and builder methods.
- `managym/src/flow/value.rs` (new): single generic `ValueEnv` + `evaluate_value`.
- `managym/src/flow/resolution.rs`: `ResolutionValueEnv`, `CreateDelayedTrigger`
  LKI freeze (reads the source and the source has departed),
  `chosen`-aware `ObjectSelector::Each`.
- `managym/src/flow/layers.rs`: `LayerValueEnv` (supporting `This`, `Attached`,
  `Matching`, `Each`, `Zone`, `ZoneMatching`), simplified `Deps::value` and
  `Deps::selector`.
- `managym/src/flow/statics.rs` & `managym/src/flow/play.rs`: `StaticValueEnv`
  (replaces `static_value` special case and `EffectFrame::new` in
  `controller_value`); update `CostsLessByGreatestPower` evaluation (`play.rs:574`).
- `managym/src/flow/proposed_event.rs:555-563`: `EntersWithCounters` description
  uses `value_description` instead of per-variant arms.
- `managym/src/permanent_details.rs:74-80`: Firebending X detection uses
  `!matches!(amount, EffectValue::Fixed(_))`.
- `managym/src/agent/ability_description.rs`: compositional `value_description`
  over the 16 variants (one template per piece, with natural phrasing for
  negation, half rounded down/up, clamp-at-zero, max cap, `MostCommon`, `Distinct`).
- `managym/src/agent/heuristic/{knowledge.rs, impact.rs}`: verify `Fixed`/`X`
  and `Property` checks remain intact (note: `bite` matches `EffectValue::Property`).
- `managym/state/src/{ability.rs,card.rs}`: `Condition`, `StaticAbility`
  cost variants, `LayerValue`/`LayerCount` removed; `condition_holds`,
  `LayerContext::condition`, `Deps::condition` arms deleted with them.
- `managym/cards/src/*.rs`: convert all card definitions using removed variants
  (zero compatibility aliases).
- `managym/src/cards/token_renames.rs`: classify every removed `Variant`,
  non-unit closing `Structure("/EffectValue::...")`, and orphaned `Field`
  (`subtract`, `base`, `factor`, `divisor` where no remaining type emits them).
  `TriggerDamage` maps to `Some("EffectValue::TriggeringAmount")`; split
  variants map to `None`.
- `managym/cards/tests/cards/observability.rs`: update card token assertions
  and add exhaustive witnesses for every `EffectValue`, `ArithmeticOp`,
  `ObjectProperty`, `Aggregate`, and `PlayerQuantity` variant (verifying both
  serialization and non-empty self-description).
- **Docs written ahead of implementation** (read before Pass 1):
  - `docs/engine.md` (`## Cards as programs` — `EffectValue` algebra, examples
    for `StaticAbility::costs_less`, `StaticContinuous` with
    `ObjectSelector::Affected`, and `Condition::at_least`, arithmetic/CR 107.1b
    rules, and context boundaries).
  - `managym/README.md` (updated Station's `EffectValue::PowerTappedToPay`
    reference to the composed `Paid(How::Tapped)` expression).
- **Verified unaffected**: Python bindings (`managym/__init__.pyi`), Academy UI,
  `manabot/` training code, `tests/fixtures/effect-execution-v8.json` (uses
  `Fixed(2)` only), and the pinned pilot game decks (`Gray Ogre`, `Mountain`,
  `Badgermole Cub`, `Forest`).

## Absent and error states

- **Empty object set**: `Sum` -> `0`, `Max` -> `0`, `Min` -> `0`, `Distinct` -> `0`,
  `MostCommon` -> `0`, `Objects` -> `0`.
- **Missing source / target / attachment / LKI**: yields an empty iterator (so
  `0`), never panics.
- **Division by zero or negative divisor**: `DivDown` and `DivUp` return `0`.
- **Integer overflow**: `ArithmeticOp` evaluates in `i64` and clamps to
  `i32::MIN..=i32::MAX`.
- **Negative intermediate values**: preserved through `Arithmetic`, `Property`,
  and comparisons per CR 107.1b; clamped at `0` explicitly via `.non_negative()`
  where the card/rule clamps, or at effect application sites (`DealDamage`,
  `GainLife`, `DrawCards`, `PutCounters`, cost reductions).
- **Out-of-vocabulary tokens**: debug `TokenWriter::into_rules_tokens` panics
  on unregistered runtime tokens; `token_renames::tests` panics on duplicate or
  dangling rename targets; unused future variants (`DivUp`, `Aggregate::Min`,
  `ObjectProperty::Keywords`) are tested via `rules_tokens_unchecked` + unit
  tests rather than artificially injected into runtime vocabulary.

## Operational boundary

- **Performance**: Engine Budget (`bench_steps` + `bench_search`) must stay
  within 10% (target <= 2% delta, digests identical).
- **Hot-path hygiene**:
  - `ValueEnv` uses static dispatch (`&impl ValueEnv`, no trait objects).
  - `GameValueEnv` reads the live board with an optional frame for resolution
    bindings. `controller_value` and `static_value` construct no frame.
  - Board player selectors use two stack slots. Resolution-specific selectors
    use the frame's existing player selection.
  - `Aggregate::MostCommon` and `Aggregate::Distinct` use fixed stack arrays
    over `PROPERTY_SET_WORDS` (eliminating `BTreeMap<String, usize>` heap
    allocations from `greatest_shared_creature_type`).
  - No `game.layer_view` calls inside `LayerValueEnv` (always reads
    intermediate `ctx.view(id)`).

## Security and privacy

Not applicable — internal rules AST and deterministic engine evaluation only
(no auth, credentials, network, telemetry, or untrusted wire boundary changes).
`lf security-review` is not required.

## Exclusions

- Do not implement VOW cards (`MTG-578` will consume `ObjectProperty::Keywords`
  + `Aggregate::Distinct` directly).
- Do not add compatibility aliases in `managym/state` for removed `EffectValue`
  variants.
- Do not re-run `scripts/pinned_pilot.py record` unless an unavoidable
  non-rename break is demonstrated (none expected: pinned pilot decks use no
  collapsed variants).

## What goes

- Removed `EffectValue` variants (~28 variants): `NegativeX`, `Half`, `Scaled`,
  `CardsDrawnMinus`, `DeathCountersMinus`, `GreatestPowerYouControl`,
  `DistinctManaValues`, `GreatestSharedCreatureType`, `SourcePower`,
  `TargetPower`, `TargetToughness`, `TriggeringPower`, `TriggeringManaValue`,
  `AttachedCreaturePower`, `PowerTappedToPay`, `SpellManaValue`,
  `SpellManaSpent`, `BattlefieldMatching`, `CreaturesWithCounters`,
  `AttackingMatching`, `GraveyardMatching`, `CardsInHand`,
  `OwnedPermanentsOpponentsControl`, `TriggerDamage`, `LifeTotal`,
  `LifeAboveStarting`, `LifeGainedThisTurn`, `LifeLostThisTurn`,
  `LoyaltyActivationsThisTurn`, `PermanentsSacrificedThisTurn`,
  `SpellsCastThisTurn`.
- Removed comparison/cost/layer variants listed in the table above.
- Removed duplicate evaluation/helper code:
  - `Game::greatest_shared_creature_type` (`managym/src/flow/statics.rs:1617`)
  - `Game::attached_creature_power` and the 2-arm special case in
    `Game::static_value` (`managym/src/flow/statics.rs:1535-1553`)
  - Duplicated `EffectValue` match arms in `LayerContext::comparison_value`
    (`managym/src/flow/layers.rs:2200-2293`)
  - Variant-specific `DeathCountersMinus` check in `CreateDelayedTrigger`
    (`managym/src/flow/resolution.rs:2733`)
- Preserved: all existing card behavior, directed card tests, pinned pilot
  probabilities and action ranks, `bench_steps`/`bench_search` digests, and
  published Python API (`managym/__init__.pyi`, `scripts/public_api.py`).

## Passes

- Pass 1 is committed as `ea38aa709`. Shared value evaluation powers The Great Henge, Banner of Kinship and Sanguine Indulgence. Thirteen focused debug tests passed, covering arithmetic, selection, layer dependencies, cost pricing and token dispositions. The test build temporarily supplied `count: 1` in two inherited `SacrificeCost` fixtures in `flow/mana/tests/manual_payment.rs`. The fixture edits were restored after the build.

- Pass 2 is committed as `559ead373`. Card programs and their consumers use the 16-value algebra, with 29 retired variants classified and filtering on selectors. Seventeen focused engine tests and 23 directed card tests passed, including White Lotus Tile with a noncreature Kindred permanent, Station with a departed payer, and Nine-Lives Familiar. The two inherited payment fixtures now declare `count: 1`. Full suites, pinned pilot, and Engine Budget remain deferred.

- Pass 2b is committed as `b10a3a05f`. Comparisons, spell discounts, and continuous P/T use the shared evaluator. Off-battlefield CDAs bind the affected printing and same-layer conditions follow their dependency on earlier type changes. The pass classified retired program tokens, including the former layer fields and aliases. Thirty-three focused debug tests passed with an unoptimized test build. The final entry-copy ownership filter passed the library check.

- Pass 3 is committed as `8c71ac6b6`. Exhaustive witnesses pair serialized values with their descriptions, which preserve nesting and explain the set aggregates. The audit found dispositions for 54 removed variants and closing tokens across three stack revisions, plus five orphaned fields. The six new witnesses, four retirement tests, nine description tests and 97 card observability tests passed in an unoptimized debug build. Maze’s End witnesses its dedicated ten-name threshold, and the attack-description assertion follows the inherited wording. The rebuilt CPython 3.13 extension passed the pinned pilot and public API checks against the existing fixtures.

- Pass 4 (validation, `a36fa4398` + notes `bea50d3a3`). Full unoptimized
  debug nextest (`ci` profile, 2 threads): 2,780 passed. The catalog guard's
  retired `SourceCountersAtLeast` match became a typed `Compare` check
  (`a36fa4398`); the six timeouts and three `bench_states` self-tests passed on
  optimized debug rerun. Remaining failures are not this Task's:
  `search_state_contract` ×2 and `match_fixtures` hit MTG-543's fixture drift
  (120/13/572 → 120/16/574; MTG-543 Pass 12 refresh), and the frozen v6
  inventory's 14 trace assertions fail because the content digest moved
  (`077ed2545` → `7fbec7fa9`, `ContentPack::content_digest` hashes card
  definitions) — review with MTG-543's versioned conformance refresh. Release
  C/R/R/C pair against `7420322e6`: every step and search digest matched;
  search wall time +18.6% but search CPU −1.1% under load average 47–171, so
  the timing gate is deferred to the CI runner. Samples in
  `.cache/engine-budget/mtg-622-pass4/`.

### Pass 5 — Where a number can be read (concept review at `19559915c`)

Review on the built change (`scratch/concept-review.html`). Taken headless with
its recommendations: Q1 **a** (keep Raid's `history.attacked` flag; the count
is 0 off your own turn), Q2 **a** (all three findings here, one retirement
round). One 30–50 minute pass:

1. **One owner for read availability (finding 1).** Add
   `ValueNeeds { source, triggering, affected, frame }` and exhaustive
   `needs()` (no `_` arms) on `EffectValue`, `ObjectSelector`, `Condition`;
   `is_resolution_only()` → `needs().frame`, `reads_source()` →
   `needs().source || needs().triggering`, callers unchanged. Extend the
   catalog guard (`managym/cards/tests/cards/definitions.rs`) from `Compare`
   keys to every site holding a value or condition, with what each site gives:
   `CostsLess`/spell cost reduction → `{source}`; continuous modification →
   `{source, affected}`; intervening-if/state trigger → `{source, triggering}`;
   `Effect`/`Effect::If` → all but `affected`. Failures name card and JSON
   pointer. Add one engine test: over the existing exhaustive witnesses, each
   environment (`flow/value.rs` resolution/static `GameValueEnv`, layer env in
   `flow/layers.rs`) answers `None` exactly when `needs()` exceeds what it
   binds. `bind_departed_source` stays as is. Release keeps `unwrap_or(0)`
   (passed over: hard error — would crash training on an authoring mistake
   the catalog test already catches).
2. **Creatures died this turn is a player quantity (finding 2).** Add
   `PlayerQuantity::CreaturesDiedThisTurn`; write
   `EffectValue::CreaturesDiedThisTurn` as `player(EachPlayer, …)` and
   `Condition::CreatureDiedThisTurn` (5 FDN cards) as `Condition::at_least(…, 1)`;
   delete both variants, classify both in `token_renames.rs`; drop the layer
   env's `atom` special case so `atom` means frame reads only. Leave the flag
   conditions (`LandEnteredThisTurn`, `WarpedThisTurn`, `BentAllFourThisTurn`,
   `WasDealtNoncombatDamageThisTurn`, Raid) and the three kept comparisons.
3. **`Moved` reads one population (finding 3).** A `Matching` filter over
   `Moved` tests the same set the unfiltered property read uses (departed
   objects by LKI, then live arrivals), in that one arm. Add a directed test
   for "creature sacrificed this way" counting a sacrificed token. Update
   design choice 6 above and `docs/engine.md` to describe the single
   population. Re-run the four existing `Moved` card tests.
4. **Small:** rename the clamp `EffectValue::at_least(n)` (no card caller) —
   drop it in favor of `.non_negative()` or rename `.floor_at(n)` — so
   `at_least` means only the `Condition` test.

Checks: focused debug tests for the touched areas, the catalog guard,
observability witnesses, `token_renames` tests, the rebuilt extension's pinned
pilot and `scripts/public_api.py check`. No full suite rerun locally.

### Pass 6 — Final acceptance

Re-check the acceptance list against the code after Pass 5; leave the full
debug suite and Engine Budget timing to CI. MTG-543 coordination items stay
open (see `scratch/questions.md`).

## Deferred findings

- `TargetShare` vs `TargetDivision` may be one idea (one card each;
  `resolution.rs:2249` special-cases `TargetDivision` with `Targets`). Merging
  needs a trace of the division path; out of scope here.
- A player aggregate (`Player { who, quantity, aggregate }`) for "a graveyard
  has N" — only when a second card needs it.
