# MTG-543 Plan: Close FRA Part 2 (77 Cards)

**Scope:** all 77 remaining Reality Fracture cards in six batches of
`.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl`
(`04_cast_payment_permissions` 26, `02_resumable_results_choices` 22,
`08_replacements_rules_procedure` 12, `07_characteristics_identity` 11,
`06_preparation` 5, `05_loyalty_tokens_emblems` 1). `MTG-542` owns
`01_existing_composition` and `03_event_history`; do not implement those.

**Base:** `cef3a3206`. The plan (`d19c7d6bb`) was concept-reviewed
(`5f3e3fa38`, `scratch/concept-review.page.html`). Pass 1 closed 11 cards
and supplied Emrakul's ward payment. All five card passes are complete. The
as-built concept review (`420fbad93`, `scratch/concept-review.page.html`)
confirmed F2–F4, F9 and F10 and found five second spellings, which Pass 6 fixes.

**Siblings.** `MTG-491` (CR 616.1 replacement ordering): build replacements on
`ProposedEvent` + `Decision::OrderReplacement` (already on main,
`flow/proposed_event.rs`); no ordering shortcuts. `MTG-541` landed the
printed copy-limit authority in `ac2b7d6bb`. Register `Sphinx's Approach`
with `StaticAbility::AnyNumberInDeck` in Pass 5.

**Placement.** FRA-first printings in `managym/cards/src/fra.rs` (tests
`managym/cards/tests/cards/fra.rs`). Reprints in first-printing modules plus a
`reprints.tsv` row: `mid.rs` slow lands (`Deserted Beach` 38367ee5-154b-44cb-8974-422038d039df,
`Haunted Ridge` b200e822-be36-4e59-bd0e-9d0188a68df8, `Overgrown Farmland`
84a76e0f-49fc-4087-8859-98f4a4deacdf, `Rockfall Vale` eaff0a1e-b65a-422f-8f9f-65fac037047d,
`Shipwreck Marsh` 7579824a-6e46-442b-95ff-03fea4adbba6), `fut.rs` `Tarmogoyf`
(b6876d9e-0908-43ac-8542-09c7aa02b5ba), `dom.rs` `Tetsuko Umezawa, Fugitive`
(16185c50-f7b8-4cea-a129-dfad8e9df781). New `token.forest_tentacle` (3/3 green
Land Creature — Forest Tentacle, `{T}: Add {G}`) and
`emblem.chandra_chill_of_compliance` ("Whenever you cast a spell, draw a card.").

## Design decisions (concept review applied)

The review found the plan correct card by card but cut against the concepts:
about a third of the new variants restated existing ones, and costs were
authored three ways. These decisions replace the original slice designs.
Items marked **[review]** were headless choices; `ship-review` should surface
them with the alternative.

1. **One cost vocabulary (F1).** Every *new* cost part in this Task is a
   `PaymentCost` variant (`managym/state/src/ability.rs`), compiled once to
   `CostComponent` (`managym/src/flow/payment.rs`). Add `AnyOf(Vec<PaymentCost>)`,
   `All(..)` if absent, `Sacrifice(SacrificeCost)` (reuse the existing type),
   `RemoveCounters { from: ObjectSelector, kind, count }`,
   `Exile { what: ObjectSelector }`, `Behold { predicate, count, distinct, exile }`.
   Contexts reach it once: `AdditionalCost::Pay(PaymentCost)` for spells,
   `ActivatedAbilityDefinition.costs: Vec<PaymentCost>` for abilities, ward /
   "unless pays" as today. Castability/activatability ask one
   `can_pay(PaymentCost)`. **[review]** Rule: `costs` holds only parts the
   existing activation flag bag cannot express; new cards reuse flags that
   already say it (`exile_source`, `sacrifice`, …) so there is never a second
   spelling of one part. Alternative passed over: new FRA cards write all
   parts in `costs` (cleaner per card, but two spellings until F15).
   Migrating the flag bag, `PayLifeOrMana`, `ForageOr`, `SacrificeCost.or_mana`
   is deferred (F15).
2. **Behold (F2, CR 701.64).** `PaymentCost::Behold` paid by one
   `CostComponent::Behold` over one `Decision::Behold` (append decision code
   40): offers matching permanents you control (no reveal), matching hand
   cards (reveal only that card to both viewers), decline when optional. Record
   the beheld object as an `ObjectBinding` so "if you beheld" and linked exile
   can read it later (ECL/TDM). Countersculpt is
   `AdditionalCost::Pay(AnyOf[Behold{Jace}, Mana({1})])`; Theorist's Sanctum is
   `EntersTappedUnless(EntryUnless::Pay(Behold{Jace, optional}))`.
3. **Hybrid announcement (F3, CR 601.2b).** Hybrid choice moves out of the
   mana solver to cast announcement, before targets and `effective_spell_cost`
   (`flow/play.rs`), for both two-color and monocolored hybrid, with sequential
   per-pip offers that skip forced ones. The spell entry carries the announced
   nonhybrid cost; `Game::begin_payment` locks it. This also fixes the
   existing bug that `ManaCost::reduced_by` (`state/src/mana.rs:831`) ignores
   hybrid pips (Twinned Vision flashback `{1}{U/R}{U/R}` under a `{U}`
   reducer must owe `{1}{U}` after announcing `{U}{U}`). **[review]** Keep
   `hybrid: Vec<[Color;2]>` unchanged and add
   `monocolored_hybrid: Vec<Color>` (serde default/skip-empty), so existing
   hybrid digests do not move. Alternative passed over: one
   `HybridPip { Pair, Monocolored }` list (one representation, but moves every
   hybrid card's digest). Affordability search may enumerate announcements to
   decide castability; the chosen one must reach cost calculation and payment.
4. **One copy-values function (F4, CR 707.2, 613.2a).** Temporary copy
   (`Hall of Echoes`) is a layer-1 effect record; copiable values are computed
   by one function: printed → form copy → layer-1 records by timestamp. Every
   copy reader (token copies, `EnterAsCopy`, `CopyException` chains,
   `CopiableValues` at `game_object.rs`/`zones.rs`) calls it. Test: Clone
   entering as a copy of Hall-copying-a-legend becomes the legend.
5. **"Number of different X" (F5).** Add `Aggregate::Distinct` to
   `EffectValue::Property { of, property, aggregate }` (power stays signed:
   −2 ≠ +2) and set-valued properties (`Colors`, `Subtypes(SubtypeCategory)`,
   `CardTypes`, `BasicLandTypes`) with a union count. No `DistinctColors`,
   `DistinctPowers`, `DistinctPlaneswalkerTypes`. Fold `DistinctManaValues`
   via a rename entry. Layers: one `LayerCount::Distinct` (covers Domain for
   Fblthp; Tarmogoyf keeps `GraveyardCardTypes` unless trivially folded).
6. **Fold superseded variants (F6).** **[review]** Adopt rename entries in
   `managym/src/cards/token_renames.rs` rather than keeping duplicates:
   `Flashback(ManaCost)` → `Flashback { mana, extra: Vec<PaymentCost> }`
   (12 cards), `CastFromHandWithoutManaCost` → `{ max_mv: Option<EffectValue> }`,
   `EffectValue::Half` → `Scaled { factor, divisor }` (no `FloorDiv`, no
   `LayerValue::ScaledDiv` beside an existing scaler), `AttacksDespiteDefender`
   → `CombatRule`, `DistinctManaValues` → `Property{Distinct}`,
   `EntersTappedUnlessControls` → `EntersTappedUnless(EntryUnless)` (6 cards).
   `tests/model/test_pinned_pilot.py` must pass after the renames; use
   `scripts/pinned_pilot.py record --reason` only if a rename cannot express it.
7. **Choices reuse existing deciders (F7).** Kindred Judgment generalizes
   `Decision::ChooseEntryValue` so its subject is an entering object *or* the
   resolving frame (no `ChooseResolutionValue`, no `EffectFrame.chosen_subtype`
   field beyond what the frame binding needs), and negates with
   `CardPredicate::not` / `Each.except`, not `not_chosen_subtype`.
8. **Outside-the-game is a selection domain (F8, CR 400.11).** **[review]** In
   scope: `SelectCards` gains an outside-game origin and `distinct_names`;
   `Decision::Learn`'s hard-coded Lesson filter (`flow/decision.rs`
   `eligible_lesson`) becomes that domain with a Lesson predicate; the
   opponent's pick generalizes `OpponentSplitsRevealed` beyond the library.
   Removes the plan's two outside-game decision codes. Alternative passed
   over: ship Extrapolate on a fused verb and unify later.
9. **APNAP "each player may" (F9, CR 101.4).** `Effect::EachPlayerMay` +
   one decision: every player answers in APNAP order before anyone acts, then
   effects run per accepting player (simultaneous draws batched). Shape it as
   the general owner; migrating `EachPlayerChoosesToExile`,
   `EachPlayerKeepsCreatures`, `EachPlayerSacrifices` is deferred.
10. **One prohibition (F10).** `StaticAbility::Prohibit { who: Actor, what:
    {Spells, NonmanaAbilities}, while: Condition }` covers Samut's split
    second (`Keyword::SplitSecond` expands into it at registration, like Ward),
    Yuriko's combat lock (opponents only) and Proft's casting condition. One
    gate `Game::nonmana_priority_locked` / `cast_prohibited` checked in
    `play.rs`, `action.rs` and nested `CastDuringResolution`; mana and
    triggered abilities unaffected.
11. **SBA exemption (F11).** Hall of Echoes uses
    `Modification::StateBasedActionDoesntApply(StateBasedAction)` on a player
    record, read through one `Game::sba_exempt(permanent, action)` beside the
    existing static (`flow/sba.rs`); no `LegendRuleDoesntApply`.
12. **Slow lands (F12).** `EntersTappedUnless(EntryUnless)`, `EntryUnless =
    Condition | Pay(PaymentCost)`; slow lands use
    `Condition::ControlsAtLeast { count: 2, predicate: other land }`.
    Simultaneous entrants don't count.
13. **Target-dependent ability reduction (F13).** Warrior's Blades reuses the
    `TargetCostReduction` reduction reading the locked target, shared by
    `effective_spell_cost` and activation pricing; keep filtering targets by
    post-reduction affordability.
14. **Molten Tide (F14, CR 603.7c, 605.1b).** **[review]** A delayed
    triggered mana ability: `CreateDelayedTrigger` with a new
    `DelayedEvent::TappedForMana(predicate)`, `frequency: Each`, end-of-turn
    expiry; `Game::mana_triggers` (`flow/mana.rs`) reads live delayed mana
    triggers beside permanent sources so it resolves immediately, works during
    payment and the planner sees it. Alternative passed over: a player
    `Modification::TriggeredMana` record (works, but names a delayed trigger as
    a continuous effect).

**Kept as planned (review confirmed):** Proliferate as a keyword action with
O(N) incremental offers through `ProposedEvent`; non-spell Aura entry
attachment (CR 303.4f–g) as an entry-batch decision; surveil `this_way`
propagation, `Condition::TargetMatches` LKI fallback, all-zone
`EffectValue::Property`; one `combat_damage_amount` helper that never rewrites
power; seeded random discard from `state.rng`; `SpendPredicate::CastSpell`
restrictions via existing `PooledManaClassData` rows.

## Invariants (every pass)

- Frozen v11 schema: no column insert/reorder, no `policy_input_version` bump,
  append decision codes only (`agent/continuation.rs`, `MAX_DECISION_CODE`
  39 at base). Additive fields `serde(default, skip_serializing_if)`.
- Every new rules variant reaches tokens and observation:
  `managym/cards/tests/cards/observability.rs` guards, `agent/record_vocabulary.rs`
  for runtime tokens, `pytest tests/model/test_effect_vocabulary.py
  tests/model/test_admission.py`.
- Privacy: hand behold reveals only the beheld card; Extrapolate reveals only
  the two chosen sideboard cards. Random discard from `state.rng`. Incremental
  subset decisions are O(N) per step.
- Debug-mode Rust tests (`CARGO_BUILD_JOBS=2 cargo nextest run --profile ci
  --test-threads 2`); rebuild extension after card changes; refresh Academy
  fixtures when definition ids shift.

## Passes

Each pass ends with directed card tests, observability guard, pinned pilot
and `scripts/public_api.py check` for what it touched. `card-perf` stress
states are added in the pass that introduces the primitive.

### Pass 1 — Complete in `8a52922a8`. Eleven cards, the three-permanent ward payment, directed Rust checks, the pinned pilot and public API check passed. Both perf recipes reached their choices at size four.

### Pass 2 — Complete in `adfbef24f`. Twelve casting and mana cards plus Geist from Pass 5. The 86 FRA tests, 97 observability checks, Scryfall conformance, pinned pilot, model admission and public API passed. Five benchmark recipes reached their checkpoints at size four. Timing is deferred to card-perf.

### Pass 3 — Complete in `075db15c7`. Fifteen FRA cards, Proliferate, resumable result choices, outside-game selection, APNAP choices and Aura entry. All 102 FRA tests, 97 observability checks, 8 Scryfall checks and the directed Learn, batch and continuation checks passed. The pinned pilot, model admission, effect vocabulary and public API passed with the rebuilt extension. The three benchmark recipes reached their size-four checkpoints. Timing and Academy fixture refresh remain later work.

### Pass 4 — Complete in `6958bdeb2`. Twelve FRA cards closed. All 111 FRA tests, 97 observability checks, eight Scryfall checks, the Platypus-Bear and distinct-search regressions, token retirements, and native protocol schema checks passed. The rebuilt extension passed 50 Python checks including the pinned pilot, model admission and protocol conformance. The public API snapshot gained the optional noncombat damage history field. The Hall and Karn benchmark recipes reached their size-four resolution checkpoints. Full timing and Academy fixture refresh remain later work.

### Pass 5 — Complete in `29109950d`. Twenty-six cards close all 77 ledger rows in scope. All 138 FRA, one Tarmogoyf, 97 observability and eight printing checks passed. Sphinx's Approach pays in one exile batch after selecting four copies. Fblthp's exact-source shuffle still shuffles the owner’s library after that appearance leaves. The matrix includes signed-power combat, both orders for additive and multiplicative replacements, split-second cascade and Yuriko priority locks, entry suppression, and native privacy and fork checks. The rebuilt extension passed 66 model, API and protocol tests and the public API check. The FRA registry exposes every completed key. The Academy refresh replayed four demos and five decision positions, and all 22 navigation and Learn tests passed. Full timing belongs to card-perf.

### Pass 6 — Fold the second spellings the as-built review found

One pass of about 40 minutes. None of these types has shipped, so most cost
one card edit now and would need a rename entry later.

- **f1 Draw names its player.** Fold `DrawCardsFor` into
  `DrawCards { who: PlayerSelector, count }` (`who` omitted when `You`, so
  existing draw digests do not move; APNAP, CR 121.2c). Convert Arc of Fortune
  and Ancestral Craving. **[review]** Fix `lea.rs::ancestral_recall` to target a
  player in this Task, with a directed test that it targets the opponent
  (opponent draws three). Its learning program moves, so rerun the pinned
  pilot. Alternative passed over: a separate bug Task with this branch adding
  only `DrawCards{who}`; the fix is one line on the type this pass introduces.
  Passed over `ForPlayer{[DrawCards]}`: it would interleave Arc's discards and
  draws per player.
- **f2 Delete `Effect::May`.** Author Verdant Kraken as `Modal{[X], []}`; drop
  its `reads`/`target_spec`/resolution/observability arms.
- **f3 Distinct counts with typed values.** The per-object property read
  returns `PropertyValue::{Number(i32), Set(u32)}`; aggregates fold sets by
  union and numbers by sum, max or distinct. Fold `LayerCount::ColorsAmong(p)`
  into `Distinct{predicate: p, property: Colors}` with one
  `token_renames.rs` entry (one TLA card, `tla.rs:3403`). `CreatureTypes{max}`
  and `GraveyardCardTypes{offset}` stay until the algebra merge (deferred).
  Targets: `state/src/card.rs` `LayerCount`; `state/src/ability.rs`
  `Aggregate`; `flow/layers.rs`, `flow/statics.rs:1425`,
  `flow/resolution.rs:264-307`.
- **f4 `ReplaceTokenCreation.token_name` → `token`**, as on `CreateToken`
  (`state/src/card.rs:675`, `flow/proposed_event.rs:611,2467`, Draconic Visitor).
- **f5 Yuriko's "alone" has one owner.** `AttackSize::AloneAtDefender.matches()`
  returns `true` and the real test lives in `triggers.rs:2711`. Keep one
  place, and compare destinations by `AttackTarget` including the attacked
  player, rather than `Option<target>` where every player attack is `None`.
  **[review]** Reading of CR 506.5 / the FRA text: a creature attacking that
  player's planeswalker does not stop another from attacking the player
  alone (current behavior; the ledger obligation says it "differs from sole
  attacker across all destinations"). Alternative: count any attacker at that
  player or their permanents. Add the directed planeswalker test either way.

Checks: debug FRA and LEA card suites (`CARGO_BUILD_JOBS=2 cargo nextest run
--profile ci --test-threads 2`), the observability guard, rebuilt extension,
`tests/model/test_pinned_pilot.py`, `tests/model/test_effect_vocabulary.py`,
`scripts/public_api.py check`; refresh Academy fixtures only if definition ids
or recorded offer labels move. Learn: whether any recorded fixture digest
depends on `DrawCardsFor`/`May` (expected none, since unshipped).

Also queued, cosmetic and only if f3 already touches it: `EntryChoiceKind` /
`Decision::ChooseEntryValue` naming now covers resolution choices (Rust names
are not serialized). Otherwise leave it.

## Deferred findings

- **F15 cost migration:** move `discard_source`, `discard_card`, `tap_cost`,
  `remove_counters`, `add_counters`, `sacrifice`, `exile_source`, `life_cost`,
  `exile_grantor`, `tap_grantor` into `costs: Vec<PaymentCost>` and fold
  `PayLifeOrMana`, `ForageOr`, `SacrificeCost.or_mana` into `AnyOf`. ~200
  definitions + renames + own pinned-pilot proof; file as its own Task.
- **EachPlayer* migration onto `EachPlayerMay`:** three existing effects,
  renames and replay checks.
- **Unify `EffectValue` and `LayerValue`/`LayerCount` algebras.**
- **Prior art:** how Forge/XMage handle behold receipts, hybrid announcement
  and temporary copies was not checked.
- **Open keywords as one list (review f6):** declare `Keyword::FACT_KEYWORDS`
  beside `keywords!` and iterate it in the encoder (`agent/observation.rs:470`,
  `agent/observation_encoder.rs:1028`) instead of hand-paired `KeywordData`
  bools / `keyword_names`. Small separate Task. `managym.Keywords.split_second`
  stays published, following `changeling` **[review]**; alternative: keep it
  native-only and off the stub.
- **Distinct-name selection and opponent split, one owner (review f7):**
  `SearchDistinctNames{end: OpponentSplits}` onto `SelectCards{distinct_names}`
  + `OpponentChoosesRevealed`; rename entries, replay check through
  `finish_distinct_name_search`, pinned pilot.
- **Cast-free family:** `CopyAndCast`, `Cascade`, `CastFromHandFree`,
  `ExileUntilNonlandCastFree`, `ExileEachLibraryTopCastFree`,
  `CastLibraryTopFree`, `MayCastExiled` → one `CastWithoutPaying{what, budget,
  copy}`; ~15 cards with renames. `LayerValue::Scaled` also duplicates
  `EffectValue::Scaled` pending the algebra merge.
