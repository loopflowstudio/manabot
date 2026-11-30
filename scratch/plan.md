# MTG-543 Plan: Close FRA Part 2 (77 Cards)

**Scope:** all 77 remaining Reality Fracture cards in six batches of
`.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl`
(`04_cast_payment_permissions` 26, `02_resumable_results_choices` 22,
`08_replacements_rules_procedure` 12, `07_characteristics_identity` 11,
`06_preparation` 5, `05_loyalty_tokens_emblems` 1). `MTG-542` owns
`01_existing_composition` and `03_event_history`; do not implement those.

**Base:** `cef3a3206`. **State at realign 1 (2026-11-30):** plan written
(`d19c7d6bb`) and concept-reviewed (`5f3e3fa38`, `scratch/concept-review.page.html`).
No code, tests or perf results exist yet. Every card is pending.

**Siblings.** `MTG-491` (CR 616.1 replacement ordering): build replacements on
`ProposedEvent` + `Decision::OrderReplacement` (already on main,
`flow/proposed_event.rs`); no ordering shortcuts. `MTG-541` (card-printed
copy-limit exceptions): if it lands, register `Sphinx's Approach` through it;
gameplay composes today.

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

### Pass 1 — Cost vocabulary, behold, entry-unless, folds (11 cards)

Delivers decisions 1, 2, 6, 12, 13. Teaches whether `PaymentCost` can carry
every new cost part through one `CostComponent` path and what the renames do
to pinned pilots (the hard-to-undo serialized names).

- `Countersculpt` (Jace permanent: no reveal, `{U}{U}`; Jace in hand: reveal
  only it; else `{1}{U}{U}`; counter then empower Jace 1, creating a Jace
  token if none), `Theorist's Sanctum` (untapped by behold; tapped on decline
  or no Jace; `{2}{U},{T}` empower Jace 2).
- Slow lands ×5 (tapped with 0–1 other lands incl. simultaneous entry;
  untapped with 2+ pre-existing).
- `Guiding Hydra` (`RemoveCounters`), `Gallia, Tragic Host` (`Exile` another
  GY creature card as cost; returns tapped with +1/+1; fizzles if moved),
  `Warrior's Blades` (equip {3} → {1}/{0} by target counters; unaffordable
  targets not offered), `Twinned Vision` (flashback `{1}{U/R}{U/R}` + discard
  via `Flashback{extra}`; hand cast draws 1, flashback draws 2),
  `Emrakul, the Exigent Doom` ward "sacrifice three permanents" only (card
  completes in pass 2).
- Privacy witness: opponent frames before/during/after hand behold; fork +
  replay of the behold Command identical.
- Perf: `behold-hand-board`, `warrior-equip-counters`.

### Pass 2 — Announcement, mana and cast permissions (12 cards)

Delivers decisions 3, 10, 14 and Slices 2, 6, 10 remainder. Teaches whether
announcement-time hybrid keeps affordability search tractable.

- `Karn, Gilded Guardian` (`{2/C}` via `monocolored_hybrid`; all-colored,
  all-generic, mixed; generic reducer applies to the `{2}` branch; Geist of
  Saint Thalia as noncreature negative control; Karn ETB counts distinct colors
  of other artifacts via `Property{Colors, Distinct}`; second Karn witness via
  legend-rule exemption or another multicolor artifact).
- Two-color hybrid reduction regression (Twinned Vision under `{U}` reducer).
- `Gideon's Memorial`, `Pyre Rhymer // Molten Tide`, `Loot, the Nexus`
  (signed distinct powers), `Chandra`'s restricted `{U}` reuses
  `SpendPredicate::CastSpell`.
- `Emrakul, the Exigent Doom` remainder (`EffectDuration::UntilSourceCastFromExile`;
  grant persists if Emrakul leaves exile uncast; cast trigger untaps lands),
  `Uldaros Theorix` (`distinct_card_types` targeting via bipartite match;
  `ExileCopyAndCastBudget`; permanent copies enter as tokens).
- `Omnipresence` (`CastFromHandWithoutManaCost{max_mv}`), `Null Summoner`
  (`GrantPlay.any_mana`), `Thalia, the Survivor` (`SpellsCostMore`, before
  reductions), `Proft, Sinister Mastermind`, `Samut, Tyrant of Naktamun`,
  `Yuriko, Blade of the Mighty` (`Prohibit`; plus `AttackSize::AloneAtDefender`).
- Perf: `karn-twobrid`, `loot-variable-mana`, `molten-mountains`,
  `uldaros-graveyard`, `thalia-omnipresence`.

### Pass 3 — Choices and resolution results (15 cards)

Delivers decisions 7, 8, 9 and Slices 5, 7, 8.

- `Tam, the Possibility` (Proliferate, decision code appended; distinct
  planeswalker types via `Property{Subtypes(Planeswalker), Distinct}`; two
  independent proliferations; player counters).
- Slice 7: `Chandra, Chill of Compliance` (+emblem), `Enlightened Confidant`,
  `Seasoned Cryomancer` (reflexive `WhenYouDo.x`), `Rise of the Deathbringer`
  (`CardsDrawnThisWay`), `Prophesied End`, `Budding Insurgent` (TargetMatches
  LKI), `Clash of Elements` (`PlayerSelector::TargetOwner`, `if_top`),
  `Hexhaven Invigorator` (`DamageRecipientFilter::This`).
- Slice 8: `Extrapolate the Impossible` (outside-game domain; Learn
  regression), `Kindred Judgment`, `Curse-Marred Demon` (random discard
  determinism across clone/replay), `Return to the Light Realms` (Aura
  attachment), `Variable Chaser // Arc of Fortune` (`EachPlayerMay`; NAP
  decides before AP draws), `Hapatra, the Desert Fang`.
- Perf: `tam-proliferate`, `extrapolate-sideboard`, `return-auras`.

### Pass 4 — Characteristics, copy, combat, replacements, prepare tail (12 cards)

Delivers decisions 4, 5 (layers), 11 and Slices 4, 9 remainder, 11.

- `Hall of Echoes` (copy-values function; Clone-of-Hall test; cleanup reverts
  and legend rule applies), `Ghalta the Immovable`, `Loot, the Anomaly`,
  `Tetsuko Umezawa, Fugitive` (`CardPredicate.max_toughness`; signed power),
  `Dark Matter Manipulator` (`Scaled{divisor}`), `Fblthp, Knows the Way`
  (Domain via `LayerCount::Distinct`; `SearchDistinctNames.count:
  EffectValue`).
- `Draconic Visitor` (`ReplaceTokenCreation`, orders with Doubling Season),
  `Karn, Argent Defender` (`SuppressEntersTriggers`; replacements still run).
- `Bloodline Recollector`, `Whiplash Wordsmith`, `Hexhaven Dueling Arena`,
  `Recursive Recruitment` (`Scaled{divisor}`).
- Perf: `hall-of-echoes`, `karn-batch-entry`; re-measure `diverse-statics`,
  `duplicate-creatures`.

### Pass 5 — Composition cards, ledger and cross-batch matrix (27 cards)

No new primitives. Slice 12: `Theoretical Necromancer`, `Ajani's Anguish`,
`Stingcaster Mage`, `Sphinx's Approach`, `Tenured Tethermage`,
`The Echoverse Fulcrum`, `Geist of Saint Thalia`, `Traxos, Academy Guardian`,
`Marwyn, the Clearcutter`, `Winter, Team Player`, `Ghalta the Unstoppable`.
Slice 13: `Tether Technician`, `Hungering Puppetbeast`,
`Something Worth Saving`, `Primal Witchstalker`, `Eye of Jace`,
`Room of Refuge`, `Yuriko, Hope from the Shadows`, `Pia, Aether Ascetic`,
`Yoshimaru, Beloved Companion`, `Tomik, Izzet Sparkmage`,
`Fblthp, Impossibly Lost` (wins before empty-draw SBA), `Hunter's Axe`,
`Puppet Crafting`, `Tarmogoyf`, `Verdant Kraken` (`token.forest_tentacle`),
`Medic's Kitesail`. (`Guiding Hydra` moved to pass 1.) Pass-5 cards that need
no new primitive may be pulled into earlier passes when convenient.

Then update `fra.jsonl`, and run the cross-batch matrix: signed-power combat
(Loot −2/4 + Tetsuko + Ghalta + Loot, the Nexus); replacement chains (Visitor /
Yoshimaru / Tomik with Doubling Season); priority locks vs nested/free casts
(Samut, Yuriko vs Uldaros, Omnipresence, Stingcaster; mana abilities and
triggers allowed); ETB suppression vs replacements (Karn, Argent Defender +
Return to the Light Realms); privacy/replay/fork (behold, Extrapolate,
Curse-Marred Demon, Arc of Fortune, Tam); full `card-perf` sweep.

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
