MTG-705 — See the [HOB 3 plan and handoff checks](../../scratch/plan.md).

# HOB 4: Adventures, casting permissions and layered attachments (MTG-707)

- **Base revision:** `196824659b140e0b46853dcd44f2d1da19f50d76` (includes HOB 2 / MTG-706 and MTG-726 play-permission unification).
- **Cohort:** 32 HOB cards (`faces-permissions` 14 + `layers-attachments` 18). Zero blank cohorts in `uv run python scripts/cards/coverage.py report --set hob --missing`.
- **Status summary:**
  - **Compose directly from today's native rules types:** 16 HOB cards.
  - **Waiting on 12 small shared primitives / unifications (`M1`–`M12`):** 16 HOB cards.
  - **Waiting on another Task's authority:** 0 cards. (The remaining 48 unbuilt HOB cards in `event-history` and `payment-provenance` belong to MTG-705 / HOB 3; the 5 remaining `scoped-results` rows in `review.jsonl` are already authored in `managym/cards/src/hob.rs` and tracked separately.)
- **Review ledger (`review.jsonl`):** All 32 Oracle IDs already carry accurate cohorts and obligations matching `.lf/wave/coverage/research/standard-2026-11/sets/hob.jsonl` and Wizards' Hobbit release notes; no missing cohort assignments. Remove each card's `review.jsonl` row in the slice that admits and tests it.

---

## 1. Cohort sort against current `managym/state/` and `managym/cards/`

Fourteen HOB Adventures (`hob.rs`), `PlayTerms` / `PlayCost` / `PlayDuration` / `LeaveStack` (`state/src/permission.rs`), `GrantKey` / `AbilitySet` / `LinkedAbilitySource` (`state/src/ability.rs`), `Effect::Amass`, `Effect::Attach`, `Effect::RemoveAllCounters`, `Effect::CreateTokenCopy` with `CopyException::Nonlegendary`, `Modification::GrantStatic` promoting Layer-7a CDAs (`Layer::CharacteristicPower`), `Condition::CastFrom`, `CardPredicate::from_battlefield_this_turn`, `ActivationZone::Graveyard`, and all five tokens used by this batch already exist on `196824659b`.

### A. Compose from today's native rules types (16 cards)

| Card | Cohort | Oracle ID | Composition notes |
|---|---|---|---|
| An Unexpected Party // At the Door | `faces-permissions` | `38503d34-f4f9-4eeb-9b1e-4fec1df921b3` | `AsEntersChoose(CreatureType)` + `StaticAbility::continuous(YouControl(ChosenSubtype), pump(2, 2))`; `InsetSpell::Adventure` with `{X}{2}{W}` `Effect::create_tokens("token.dwarf_2_2_r", EffectValue::X)`. |
| Beorn's Hospitality | `layers-attachments` | `d9ed7252-11d1-432b-9101-ac08cd28826d` | Landfall +1/+1 counter on `Target(creature_you_control())`; `{5}{G}{G}` applies indefinite `BecomeCreature`, `AddSubtypes(["Bear"])`, and `GrantStatic(StaticAbility::cda([SetBasePt { lands, lands }]))` (Layer 6 promotes `Layer::CharacteristicPower`). |
| Down in the Valley | `layers-attachments` | `e3491542-569e-48a8-b625-fa7c4aa2792a` | Saga I–IV: I searches basic land to hand; II applies indefinite `GrantTriggered(landfall(create_tokens("token.elf", 1)))` on `This`; III/IV pumps Elves you control `+1/+0` and grants `Vigilance` until end of turn. |
| Dwarven Mattock | `layers-attachments` | `f75bb13b-41fc-4614-b35e-f456069ce9c6` | ETB `Effect::attach_this(Target(permanent_you_control(Dwarf)))`; `StaticAbility::continuous(Attached, [pump(2, 2), GrantStatic(Ward({1}))])`; `ActivatedAbilityDefinition::equip("{3}")`. |
| Enchanted River's Grasp | `layers-attachments` | `fcc9f3bc-0bc3-4189-a4d0-9698594b99a8` | Aura (`Enchant creature`); ETB `Tap(Attached)` + `RemoveAllCounters { from: Attached, kind: None }`; `StaticAbility::continuous(Attached, [LoseAllAbilities])` + `StaticRestriction { scope: Attached, kind: DoesntUntap, unless: None }`. |
| Galion, Elvenking's Butler | `layers-attachments` | `9efb3aa4-0023-4e0e-8bd4-f4dff1b3be66` | Attack trigger: `TargetClause` (`min: 0, max: 1, another: true, creature_you_control()`) + `ApplyContinuous(ClauseTarget(0), SetBasePt { power: This.power, toughness: This.toughness }, EndOfTurn)` (reads LKI if Galion leaves before resolution). |
| Gollum the Abandoned | `faces-permissions` | `8d88facd-cf7e-498e-ab6b-6bd021316162` | `Restriction::CantBlock`; ETB `TargetClause(up_to 1 opponent graveyard card)` exile + `LoseLife(Opponent, 2)` (fizzles as a whole if chosen target becomes illegal, resolves if 0 targets chosen); `ActivationZone::Graveyard` sorcery `{2}` + `Sacrifice(artifact or creature)` returns `This` to hand. |
| Great Ugly-Looking Goblin // Clap! Snap! | `faces-permissions` | `27e17542-549b-4c05-8091-c10a245c916b` | `StaticKeywordGrant(YouControl(creature with PlusOnePlusOne), Menace)`; `InsetSpell::Adventure` `Effect::Amass { subtype: "Goblin", token: "token.goblin_army", count: 2 }`. |
| Gundabad Opportunist | `faces-permissions` | `61773534-8da8-48fa-b51a-73c0a9a751c4` | ETB `exile(library_top(1))` + `GrantPlay { what: Moved, until: ThroughYourNextTurn, terms: PlayTerms { play_lands: true, .. } }`. |
| Iron Hills Stalwart | `layers-attachments` | `bd4ab393-9538-4230-b2a1-bc77099481c9` | Reach, trample; ETB two `TargetClause`s (clause 0: 1 Equipment you control; clause 1: up to 1 creature you control) + `Effect::Attach { attachment: ClauseTarget(0), what: ClauseTarget(1) }`. |
| Mirkwood Pathmaker | `layers-attachments` | `f1b36dde-9cde-46c8-8d5a-9ad93feba41f` | `StaticAbility::cda([SetBasePt { power: each_you_control(Land).count(), toughness: each_you_control(Land).count() }])` (already evaluated in all zones via `pt_cda()` / `off_battlefield_layer_value`). |
| Moment of Glory | `faces-permissions` | `3d39db09-67b7-4a4e-9667-4e1b806f51a5` | `PutCounters(Target(creature_you_control()), +1/+1, 1)` + `If(CastFrom { zone: Some(Graveyard), owner: None }, PutCounters(Each { YouControl, creature, except: Some(Except::Target) }, +1/+1, 1))`; `StaticAbility::Flashback { mana: "{4}{W}", extra: [] }`. |
| Plunder the Trollshaws | `faces-permissions` | `526f520e-b4bb-4215-9c6b-afc298744f06` | `If(CastFrom { zone: Some(Graveyard), owner: None }, draw(2), draw(1))`; `StaticAbility::Flashback { mana: "{3}{U}", extra: [] }`. |
| Snowslope Hunter | `faces-permissions` | `fdf7f144-56e4-4f88-b81a-b85473922355` | Activated: `Sacrifice(another artifact or creature)`, `ActivationRestrictions { own_turn_only: true, once_each_turn: true }`, `exile(library_top(1))` + `GrantPlay(Moved, ThroughYourNextTurn, play_lands: true)`. |
| The Notary Hobbits | `layers-attachments` | `dc20b29b-856e-4d45-99cd-5e12cfc2324d` | ETB with `intervening_if: Some(Condition::SourceMatches(CardPredicate::nontoken()))`: `CreateTokenCopy { count: 2, of: This, exceptions: [Nonlegendary] }`; `{T}: Effect::AddMana { mana: "C", amount: each_you_control(Halfling).count() }` (dynamic mana ability via `mana_parts()`). |
| Tidings of War | `faces-permissions` | `5753f4d6-08d0-4e12-85c5-875ee6441626` | `If(CastFrom { zone: Some(Graveyard), owner: None }, Amass(Goblin, 3), Amass(Goblin, 1))`; `StaticAbility::Flashback { mana: "{3}{R}", extra: [] }`. |

### B. Waiting on small shared primitives (`M1`–`M12`, 16 cards)

| Mechanism | Unlocked HOB 4 cards (16) | Oracle IDs |
|---|---|---|
| **M1** Hone counters (`CounterKind::Hone`, Layer 7c) | Dwalin, Weaponmaster; Sting, Bilbo's Sword | `cee583b7-7cc3-40ea-a227-b760839ec291`, `9779f32c-b1a2-42a3-8e78-14c28c3ad254` |
| **M2** Gift optional cost + turn-long casting prohibition | Bilbo's Gambit | `ef71ef07-8a35-41ec-a851-d95e9e3a221b` |
| **M3** Life-equal-to-mana-value alternative play cost | Inside Information | `66961bcb-f588-47a7-b3f3-12f4ac674477` |
| **M4** Conditional counter-and-exile with exact exiled binding | Thranduil's Decree | `d7cba934-02ad-4677-bb4d-50808b01b4f9` |
| **M5** Shared card-type targeting & control exchange | Bilbo, Luckwearer // Burglar's Plot | `a73d9109-36e0-40ea-ab06-5c5f7eb4ac54` |
| **M6** Conditional flash & `SpellCostReduction` unification | Radagast of Rhosgobel | `84d648c7-655e-4590-a3e0-366a8a4a4cb3` |
| **M7** Aura return attached to a permanent (`Effect::Move.attach_to`) | Eagle's Rescue | `95e1c368-b58a-4e69-9583-587560ad558d` |
| **M8** Attack-only restriction & conditional `ControllerHas` / land play | Chief Warg's Company; Thranduil's Company | `372d7086-b7dc-4b6d-bdf6-e9ed9c995456`, `2c195485-83f9-424f-854a-50c4f5b04182` |
| **M9** Scoped extra-trigger multiplier (`TriggersAdditionalTime`) | Wizard's Staff | `30c3c700-46f4-4a77-8c45-5c7e3a21bd62` |
| **M10** CR 611.2e entry continuous modifications | Supper for Spiders; Tom, Bert, and William | `4d891515-39da-492e-ac19-1aa524245449`, `0ea58cfe-b37c-49a6-a3be-7e60065b8238` |
| **M11** Optional chosen attachment & actual-attachment result | Thorin, Mountain-king; Vow to Erebor | `94917b80-ac32-45ab-b4ee-157ade024bcd`, `f8961618-ae68-4d13-84eb-8b5464ce4971` |
| **M12** Unified inherited activated abilities + CR 607.5 link lifetime | Thranduil, the Elvenking | `4a5f76e7-40be-4b06-9935-4a3b2672e1c2` |

### C. Token catalog (`managym/cards/src/tokens.rs`)

All five tokens required by HOB 4 already exist: `token.dwarf_2_2_r` (At the Door), `token.treasure` (Bilbo's Gambit), `token.wolf_2_2_g` (Chief Warg's Company), `token.elf` (Down in the Valley), and `token.goblin_army` (Clap! Snap!, Tidings of War). Zero new tokens are needed.

---

## Shared mechanisms

### M1 — Hone counters (`CounterKind::Hone`, Layer 7c counter boost)

- **CR & owner:** CR 122.1 (counters with rules meaning), CR 613.4c (Layer 7c P/T modification from counters), Hobbit release notes (each hone counter on an Equipment grants `+1/+0` to equipped creature; works through Equipment ability loss and moves immediately on re-attachment). Single engine owner: `CounterKind::Hone` (`managym/state/src/permanent.rs`) evaluated in `managym/src/flow/layers.rs::evaluate_board` during `Layer::ModifyPower` alongside `+1/+1` and `-1/-1` counters.
- **Wire & observation shape:** Appends `CounterKind::Hone` (`"hone"`) to `CounterKind` and `CounterKind::ALL`. Counters are already encoded as open-ended fact rows (append-only v11 observations; no new tensor columns). Register `"hone"` in `observability.rs`, `cards/tokens.rs`, and `agent/record_vocabulary.rs` / `scene/words.rs` if required by token coverage.
- **Engine precedents:**
  - **Phase:** No precedent found (`crates/engine/src/game/layers.rs` and `crates/engine/src/types/` have no `Hone` counter variant).
  - **Forge:** `forge-game/src/main/java/forge/game/card/CounterEnumType.java:216` (`HONE`) and `forge-game/src/main/java/forge/game/card/Card.java:1862-1870`, plus card scripts `forge-gui/res/cardsfolder/d/dwalin_weaponmaster.txt` and `s/sting_bilbos_sword.txt`. Forge synthesizes a dynamic `StaticAbility` (`Mode$ Continuous | Affected$ Creature.EquippedBy | AddPower$ HoneCounters`) on the Equipment when a hone counter is added.
  - **XMage:** No precedent found (HOB set not yet in `Mage.Sets`).
- **Choice for managym:** Apply hone counters directly in `Layer::ModifyPower` (after Layer 4 type checks and Layer 6 ability loss): for each live, phased-in permanent `p` with `CounterKind::Hone > 0`, if `eval.view(p).has_subtype("Equipment")` and `p.attached_object()` resolves to a live permanent `host`, add the hone count to `eval.view_mut(host).power`. Unlike Forge's synthesized static ability, this cannot be removed by Layer-6 ability loss (`Enchanted River's Grasp`, `Honest Work`), allocates zero `StaticEntry` objects, adds zero inline bytes to `Game` or `Permanent`, and invalidates automatically when counters, attachments, or subtypes change.
- **Affected workload:** Layer evaluation (`bench_layers`, `bench_steps`) only when `has_pt_counters` is true; zero overhead when no permanent carries P/T or hone counters. See Stress shape `S1`.
- **Directed Rust test:** `hob::dwalin_hone_counters_survive_ability_loss_and_follow_reattachment` — Dwalin puts hone counters on an Equipment attached to creature A, an ability-removal effect strips all abilities from the Equipment (A keeps `+N/+0`), then the Equipment equips creature B (A loses `+N/+0`, B immediately gains `+N/+0`); also verify hone counters on a non-Equipment artifact grant nothing.

### M2 — Gift optional additional cost (`AdditionalCost::Gift`) & turn-long casting prohibition (`Modification::CantCast`)

- **CR & owner:** CR 702.174 (Gift: optional additional cost announced at CR 601.2b; for instant/sorcery spells, promised opponent creates the gift before the spell's other effects upon legal resolution; copies inherit gift promise per CR 707.10), CR 601.3a / CR 611.2 (turn-long casting prohibition). Single engine owners: `AdditionalCost::Gift(GiftKind)` (`managym/state/src/card.rs`, `CastOption::Gift` in `managym/src/flow/play.rs` / `decision.rs`, pre-effect gift delivery in `resolution.rs`) and `Modification::CantCast(Box<CardPredicate>)` (`managym/state/src/effect.rs`, folded into `PlayerPlayRules::cast_prohibitions` in `managym/src/flow/statics.rs`).
- **Wire & observation shape:** `AdditionalCost::Gift(GiftKind)` (starting with `GiftKind::Treasure`, extensible for BLB) and `Modification::CantCast(Box<CardPredicate>)` serialize into catalog tokens, shared-effect detail rows, LLM text (`ability_description.rs`), and `observability.rs`. Reuses `PendingChoice::KickerChoice` / `SpellOnStack.kicked` (same compact carrier as `Bargain`, `AlternativeMana`, `ExileFromHandAlternative` — zero `GameState` growth and 2-branch sequential offer under `skip_trivial`) while keeping `GiftKind` explicit in the rules AST and text/offer labels.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/casting.rs:23086-23093` (queues Gift through the target-dependent optional additional cost announcement gate alongside Bargain/Kicker per CR 601.2b + 702.174a) and `crates/engine/src/game/triggers.rs:15001` (`Effect::GiftDelivery`); `crates/engine/src/game/casting.rs:1293-1298` (`is_blocked_by_cant_cast_spells` for Silence-style turn-long prohibitions).
  - **Forge:** `forge-gui/res/cardsfolder/b/bilbos_gambit.txt` (`K:Gift`, `SVar:GiftAbility:DB$ Token`, `STCantBeCast:Mode$ CantBeCast | Caster$ Player`) and `i/into_the_flood_maw.txt`; `forge-game/src/main/java/forge/game/staticability/StaticAbilityCantBeCast.java:36-47`.
  - **XMage:** `Mage/src/main/java/mage/abilities/keyword/GiftAbility.java` (`PromiseGiftCost` + prepended `PromiseGiftEffect`), `Mage.Sets/src/mage/cards/s/Silence.java` (`ContinuousRuleModifyingEffectImpl`), and `Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/GiftTest.java` (`testNoGift`, `testGift`).
- **Choice for managym:** Put `AdditionalCost::Gift(GiftKind)` on the existing `CastOption` / `KickerChoice` announcement path (offering promise vs decline at CR 601.2b, zero extra decision types, preserving `SpellOnStack` inline footprint and copy inheritance under CR 707.10), prepend the promised opponent's gift creation at the start of legal spell resolution (never on fizzle), and represent "players can't cast spells this turn" with `Modification::CantCast(Box<CardPredicate>)` applied via `ForPlayer(EachPlayer, ApplyContinuous(You, CantCast(default), EndOfTurn))` so static `StaticAbility::CantCast` and turn-long continuous effects share one `CastProhibition` check in `play.rs` / `statics.rs`. Note: `Effect::return_to_hand(ObjectSelector::Target(TargetSpec::spell()))` moves a spell from stack to hand without countering it, so uncounterable spells are still returned.
- **Affected workload:** `play.rs` priority cast enumeration checks `cast_prohibitions` (empty slice check on normal turns — zero overhead); `Bilbo's Gambit` adds one binary choice during cast announcement.
- **Directed Rust test:** `hob::bilbos_gambit_gift_order_uncounterable_return_and_prohibition` — promising a gift returns an uncounterable spell to hand, creates opponent's Treasure *before* the return and before imposing the symmetric turn-long prohibition on both players; declining returns the spell with no Treasure and no prohibition; fizzling when target spell leaves grants neither Treasure nor prohibition.

### M3 — Life-equal-to-mana-value alternative play cost (`PlayCost::PayLifeManaValue`)

- **CR & owner:** CR 118.9 (alternative cost), CR 119.4 / CR 119.8 (paying life, life total can't change), CR 107.3b (X must be 0 when cast via alternative cost without X), CR 601.2f (additional costs and tax increases still apply). Single engine owner: `PlayCost::PayLifeManaValue` (`managym/state/src/permission.rs`), priced and enforced in `managym/src/flow/cast_permission.rs` and `managym/src/flow/play.rs`.
- **Wire & observation shape:** Appends `PlayCost::PayLifeManaValue` to `PlayCost` (reaches catalog tokens, shared-effect play-grant descriptions, LLM text, and `observability.rs`). No new v11 columns or `GameState` fields.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/casting.rs:1791` (`TopOfLibraryCastPermission` for Bolas's Citadel) and `crates/engine/src/game/casting.rs:4042` (life payment bounds against `permissions.max_life`).
  - **Forge:** `forge-gui/res/cardsfolder/i/inside_information.txt` and `b/bolass_citadel.txt` (`MayPlayAltManaCost$ PayLife<ConvertedManaCost>`), evaluated in `forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java:502-503`.
  - **XMage:** `Mage.Sets/src/mage/cards/b/BolassCitadel.java` (`BolassCitadelPlayTheTopCardEffect` substituting `new PayLifeCost(card.getManaValue())` for mana cost while keeping additional costs).
- **Choice for managym:** Extend the unified MTG-726 `PlayCost` enum with `PlayCost::PayLifeManaValue`. `PlayPermission::mana_cost` returns `Some(ManaCost::default())` (fixing X = 0 under CR 107.3b and allowing zero-mana-cost / absent-mana-cost faces per CR 118.6a), while `casting_additional_costs` injects `PaymentCost::Life(Fixed(face.mana_value))` into the spell's cost components. Normal `PaymentModel` life checks enforce `life >= mana_value` and `LifeTotalCantChange`, mandatory additional costs and `SpellsCostMore` taxes still apply on top, `PlayCost::is_alternative()` blocks stacking another alternative cost, and `play_lands: true` plays lands with zero life paid. `Inside Information` composes with `TargetClause(opponent)` + `ForPlayer(Target, [exile(library_top(X))])` (preserving `frame.moved` across `RestoreController`) + `GrantPlay(Moved, ThisTurn, PlayTerms { play_lands: true, cost: PayLifeManaValue })`.
- **Affected workload:** `play.rs` cast pricing only when an active `PlayGrant` carries `PlayCost::PayLifeManaValue`. See Stress shape `S2`.
- **Directed Rust test:** `hob::inside_information_exiles_opponent_top_x_plays_lands_and_pays_life_with_taxes` — exiles top 3 of opponent's library (a land, a 3-MV creature, a 5-MV spell while caster has 4 life), plays the land for free, casts the 3-MV creature paying 3 life plus a `{1}` tax (`SpellsCostMore`), verifies the 5-MV spell is not offered (insufficient life), and verifies grants expire at cleanup.

### M4 — Conditional counter-and-exile with exact exiled binding (`Effect::Counter { exile_if }`)

- **CR & owner:** CR 701.6 (counter), CR 614.1 / CR 614.6 (replacement exile only for spells matching the clause), CR 400.7 (exact exiled arrival). Single engine owner: `Effect::Counter` (`managym/state/src/ability.rs`) executed in `managym/src/flow/resolution.rs::counter_spells` and bound via `EventBinding::Countered`.
- **Wire & observation shape:** Replaces `Effect::Counter { what, exile: bool }` with `Effect::Counter { what, exile_if: Option<CardPredicate> }` (`None` = graveyard, `Some(CardPredicate::default())` = always exile, `Some(CardPredicate::permanent())` = exile if permanent spell). Update `observability.rs`, `ability_description.rs`, and `token_renames.rs` if any pinned vocabulary names `Counter::exile`.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/counter.rs:67` ("CR 614.1a: an exile rider only names cards countered by this instruction") and regression `graveyard_permission_exile_rider_exiles_countered_spell` (`counter.rs:802`).
  - **Forge:** `forge-gui/res/cardsfolder/t/thranduils_decree.txt` and `s/spelljack.txt` (`RememberCountered$ True | Destination$ Exile` feeding a `Duration$ Permanent` exile play effect), plus `forge-game/src/main/java/forge/game/ability/effects/CounterEffect.java`. (Forge Issue #7132 highlights a bug when the linked exile permission fails to bind the exact exiled card.)
  - **XMage:** `Mage.Sets/src/mage/cards/s/Spelljack.java` (counters to exile and installs `PlayFromNotOwnHandZoneTargetEffect` with `FixedTarget(cardId, zoneChangeCounter)`).
- **Choice for managym:** Evaluate `exile_if` against the spell *on the stack* (so an Adventure instant/sorcery spell on the stack is NOT treated as a permanent spell even though its front face in exile is a permanent card!), propose `ZoneType::Exile` for matching countered spells and `ZoneType::Graveyard` for non-matching ones, and bind `frame.moved` ONLY to objects that (a) matched `exile_if` on the stack when countered and (b) actually entered exile (so under `Rest in Peace`, countering an instant still exiles it via `Rest in Peace` without binding `frame.moved` for `Thranduil's Decree`'s free-cast grant!). Follow with `Effect::GrantPlay { what: Moved, until: WhileInZone, terms: PlayTerms { cost: WithoutPayingManaCost, .. } }` — `grant_if_exiled` already rejects non-cards (spell copies) and non-exile arrivals.
- **Affected workload:** Resolution of `Effect::Counter` only; zero hot-path overhead.
- **Directed Rust test:** `hob::thranduils_decree_exiles_permanent_spell_and_rejects_instant_under_rest_in_peace` — countering a creature spell exiles it and grants persistent free-cast preserving sorcery timing and mandatory additional costs; countering an uncounterable permanent spell or an instant/Adventure spell (including with `Rest in Peace` on board) grants no cast permission.

### M5 — Shared card-type targeting (`TargetRequirement::shares_card_type`) & control exchange (`Effect::ExchangeControl`)

- **CR & owner:** CR 115.1 / CR 608.2b / CR 608.2h (pairwise shared-card-type target legality at announcement, retargeting, and resolution), CR 701.10a–b (atomic control exchange; no-op when either permanent is missing or both share a controller). Single engine owners: `TargetRequirement::shares_card_type: bool` (`managym/state/src/ability.rs`, enforced in `play.rs`, `triggers.rs`, `resolution.rs`) and `Effect::ExchangeControl { what: ObjectSelector }` (`managym/state/src/ability.rs`, executed in `resolution.rs`).
- **Wire & observation shape:** Adds `shares_card_type` to `TargetRequirement` (skipped when false, preserving existing digests) and `Effect::ExchangeControl { what }` to `Effect` (wired through `observability.rs`, `ability_description.rs`, and `cards/tokens.rs`). Uses existing `Modification::Control` records (two `EffectDuration::Indefinite` records at the same timestamp, zero new `Modification` variants).
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/exchange_control.rs:26-264` (`Effect::ExchangeControl`, verifying both targets exist and belong to distinct controllers before emitting paired Layer-2 control records).
  - **Forge:** `forge-gui/res/cardsfolder/b/bilbo_luckwearer_burglars_plot.txt` and `r/role_reversal.txt` (`TargetsWithSameCardType$ True` + `SP$ ExchangeControl`), backed by `forge-game/src/main/java/forge/game/ability/effects/ControlExchangeEffect.java`.
  - **XMage:** `Mage.Sets/src/mage/cards/r/RoleReversal.java` (`TargetPermanentsThatShareCardType` + `ExchangeControlTargetEffect`).
- **Choice for managym:** Mirror `shares_creature_type` directly: at announcement/retargeting, `can_add_clause_target` requires pairwise non-empty card-type intersection (and prunes first-target candidates with no legal partner); at resolution, `require_shared_card_type` checks every target against `last_known_card_types` of all clause targets (CR 608.2h). Thus if one target leaves the battlefield, the remaining target still shares a card type with the departed target's LKI, so `Burglar's Plot` still resolves (exiling itself on an Adventure, CR 715.3d) while `ExchangeControl` does nothing (CR 701.10a); if both remain and no longer share a card type, both targets become illegal and the Adventure fizzles to the graveyard. When both targets remain legal with different controllers, `Effect::ExchangeControl` installs two `Modification::Control` records at one shared timestamp; same-controller pairs legally resolve as a no-op (CR 701.10b).
- **Affected workload:** Target enumeration only on spells/abilities with `shares_card_type: true` (`O(N^2)` over candidate permanents for the first slot, bounded by battlefield size). See Stress shape `S3`.
- **Directed Rust test:** `hob::burglars_plot_exchange_shared_type_departure_and_same_controller` — exchanges two creatures across controllers; exchanging two creatures with the same controller does nothing and still exiles Bilbo on an Adventure; removing one target before resolution still exiles Bilbo on an Adventure with no exchange; changing one target's type so they no longer share a card type fizzles the Adventure to graveyard.

### M6 — Conditional flash & `SpellCostReduction` unification (`CastSpellsAsThoughFlash`, `SpellCostReduction`)

- **CR & owner:** CR 601.2a / CR 601.3b (flash timing permission locked at announcement), CR 601.2f (cost reduction locked when determining total cost), CR 601.2i (cast history recorded once spell becomes cast). Single engine owner: `StaticAbility::CastSpellsAsThoughFlash` (`managym/state/src/card.rs`, read in `managym/src/flow/statics.rs::has_instant_timing_with_flash`) and `SpellCostReduction` (`managym/state/src/card.rs`, read in `managym/src/flow/play.rs::effective_spell_cost`).
- **Wire & observation shape:** Reshape `StaticAbility::CastSpellsAsThoughFlash` to carry `{ predicate: CardPredicate, condition: Option<Condition> }` (with `skip_serializing_if = "Option::is_none"`). Delete `SpellCostReduction.first_on_own_turn: bool` and migrate its sole caller (`tla.rs::momo_friendly_flier`) to `condition: Condition::AllOf(vec![Condition::YourTurn, Condition::Not(Box::new(Condition::CastThisTurn(predicate)))])` (using the exact same `state.turn.casts.this_turn` reader). Update `observability.rs`, `ability_description.rs`, and `token_renames.rs` if needed.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/casting.rs:6927` (`CastWithFlash` static permission) and `crates/engine/src/game/static_abilities.rs:110`.
  - **Forge:** `forge-gui/res/cardsfolder/r/radagast_of_rhosgobel.txt` (`Mode$ ReduceCost | OnlyFirstSpell$ True` + `Mode$ CastWithFlash | CheckSVar$ Count$ThisTurnCast_Creature.YouCtrl | SVarCompare$ EQ0`) and `forge-game/src/main/java/forge/game/staticability/StaticAbilityCastWithFlash.java:29-38`.
  - **XMage:** `Mage.Sets/src/mage/cards/t/TidalBarracuda.java` / `Mage.Sets/src/mage/cards/n/NaiadOfHiddenCoves.java` (`CastAsThoughItHadFlashAllEffect` with condition predicates on `CastSpellLastTurnWatcher`).
- **Choice for managym:** Composing with existing `Condition::Not(Condition::CastThisTurn(CardPredicate::creature()))` unifies both `Momo, Friendly Flier` (own turn) and `Radagast of Rhosgobel` (any turn) with zero new cast-history fields, tracks spells cast *before* Radagast entered automatically via `state.turn.casts.this_turn`, locks both timing (CR 601.2a) and cost reduction (CR 601.2f) before the spell is recorded at CR 601.2i, and keeps `LayerBoard` free of cast-history invalidation because `has_instant_timing_with_flash` evaluates the optional condition live against `self.state.turn.casts`.
- **Affected workload:** `play.rs` / `statics.rs` spell timing and cost calculation only when `flash_spells` or `SpellsCostLess` is non-empty on the board.
- **Directed Rust test:** `hob::radagast_first_creature_each_turn_flash_discount_and_prior_cast_history` — first creature spell on opponent's turn gets both flash and `{2}` discount; second creature spell on the same turn gets neither; casting a creature before Radagast enters consumes the turn's first creature cast so a later creature after Radagast enters gets neither flash nor discount.

### M7 — Graveyard-to-battlefield Aura return attached to a permanent (`Effect::Move.attach_to`)

- **CR & owner:** CR 303.4f (Aura entering the battlefield attached to a specified object), CR 303.4g (if it cannot legally enchant that object, it remains in its previous zone). Single engine owner: `Effect::Move.attach_to` (`managym/state/src/ability.rs`) lowered to `ZoneEntry.attached_to: Option<AttachmentTarget>` (`managym/src/flow/resolution.rs`, checked in `managym/src/flow/proposed_event.rs` / `zones.rs`).
- **Wire & observation shape:** Generalize `Effect::Move.attach_to` from `Option<PlayerSelector>` to `Option<AttachTarget>` (either `Player(PlayerSelector)` or `Object(ObjectSelector)`, or `ObjectSelector` with `PlayerSelector` preserved via a clean enum `MoveAttachTarget` so existing `vow.rs` stays ergonomic and serialization stays explicit). Update `observability.rs` and `ability_description.rs`.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/change_zone.rs:29` (`AttachTarget` on zone entry enforcing CR 303.4f / 303.4g legality before movement).
  - **Forge:** `forge-gui/res/cardsfolder/e/eagles_rescue.txt` (`DB$ ChangeZone | Defined$ Self | Origin$ Graveyard | Destination$ Battlefield | AttachedTo$ ParentTarget`) and `r/retether.txt`, handled in `forge-game/src/main/java/forge/game/ability/effects/ChangeZoneEffect.java`.
  - **XMage:** `Mage.Sets/src/mage/cards/m/MantleOfTheAncients.java` / `d/DemonicEmbrace.java` (returns Aura from graveyard with attachment target verified against `canTarget` / enchant filter before `moveCards`).
- **Choice for managym:** `ZoneEntry.attached_to` is already `Option<AttachmentTarget>` (`Permanent(ObjectId)` | `Player(PlayerId)`). Extending `Effect::Move.attach_to` to resolve an `ObjectSelector` target permanent and checking pre-entry enchant legality (matching the Aura's `enchant` `TargetSpec` plus `!protected_from_card` per CR 303.4g; if illegal, do not move the Aura out of the graveyard) reuses the exact same `ZoneEntry.attached_to` path as resolving Aura spells, with zero `GameState` size impact.
- **Affected workload:** Resolution of `Effect::Move` with `attach_to.is_some()` only.
- **Directed Rust test:** `hob::eagles_rescue_graveyard_return_checks_power_and_enchant_legality` — returns from graveyard attached to a 1/1 creature you control (making it 3/3 flying); fizzles if target creature is pumped to power 2 before resolution; stays in graveyard (CR 303.4g) if target creature has protection from white/blue or stops being a creature while still a legal target.

### M8 — Attack-only restriction (`Restriction::CantAttack`) & conditional player static (`StaticAbility::ControllerHas` / `AdditionalLandPlay` unification)

- **CR & owner:** CR 508.1c (attack declaration restrictions checked only at declare attackers), CR 305.2 (conditional additional land play). Single engine owners: `Restriction::CantAttack` (`managym/state/src/card.rs`, checked in `managym/src/flow/combat_actions.rs`) and `StaticAbility::ControllerHas { modification, condition }` (`managym/state/src/card.rs`, evaluated in `managym/src/flow/statics.rs` and read in `managym/src/flow/play.rs::additional_land_plays`).
- **Wire & observation shape:** Appends `Restriction::CantAttack` to `Restriction` (already carried by `StaticRestriction { scope, kind, unless }` and projected via existing combat-restriction facts). Reshapes `StaticAbility::ControllerHas` to add `#[serde(skip_serializing_if = "Option::is_none")] condition: Option<Condition>` and migrates `StaticAbility::AdditionalLandPlay` (sole caller: `fdn.rs:3606`) to `ControllerHas { modification: Modification::AdditionalLandPlay, condition: None }`. Update `observability.rs`, `ability_description.rs`, and `token_renames.rs` if needed.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/static_abilities.rs:47` (scoped `CantAttack` with condition) and `crates/engine/src/game/static_abilities.rs:373` / `layers.rs:11849` (`AdditionalLandDrop` / `MayPlayAdditionalLand`).
  - **Forge:** `forge-gui/res/cardsfolder/c/chief_wargs_company.txt` (`Mode$ CantAttack | IsPresent$ Wolf.YouCtrl+Other | PresentCompare$ LE1`), `forge-game/src/main/java/forge/game/staticability/StaticAbilityCantAttackBlock.java:54-76`, and `forge-gui/res/cardsfolder/t/thranduils_company.txt` (`Mode$ Continuous | Affected$ You | AdjustLandPlays$ 1 | IsPresent$ Elf.YouCtrl+Other`, `StaticAbilityContinuous.java:546-547`).
  - **XMage:** `Mage.Sets/src/mage/cards/w/WaywardSwordtooth.java` (conditional `PlayAdditionalLandsControllerEffect` and `CantAttackBlockUnlessConditionSourceEffect`).
- **Choice for managym:** `Restriction::CantAttack` composes with `StaticRestriction.unless` so `Chief Warg's Company` can still block with `< 2` other Wolves and stays attacking if a Wolf dies after attackers are declared. Unifying `StaticAbility::AdditionalLandPlay` into `ControllerHas { modification: Modification::AdditionalLandPlay, condition }` removes a duplicate static variant, evaluates `condition` during `LayerBoard` construction (registering its `ReadSet` so Elf entry/exit invalidates `extra_land_plays`), and lets `additional_land_plays()` read one `Modification::AdditionalLandPlay` vocabulary across both static abilities and continuous records.
- **Affected workload:** Combat attacker eligibility (`combat_actions.rs`) and `LayerBoard` construction only when these statics are present.
- **Directed Rust test:** `hob::chief_wargs_company_attack_restriction_and_thranduils_company_land_allowance` — Chief Warg's Company cannot attack with 0–1 other Wolves (but can block), attacks with 2 other Wolves, and remains attacking if a Wolf is destroyed during combat; Thranduil's Company grants a second land play only while you control another Elf and immediately revokes it if the other Elf leaves before the second land is played.

### M9 — Scoped extra-trigger multiplier (`StaticAbility::TriggersAdditionalTime { scope, condition }`)

- **CR & owner:** CR 603.2d (triggered ability triggers an additional time), CR 603.10a (look-back for LTB/dies triggers of an equipped creature). Single engine owner: `StaticAbility::TriggersAdditionalTime { scope: StaticScope, condition: Option<Condition> }` (`managym/state/src/card.rs`), read in `managym/src/flow/triggers.rs::additional_trigger_times`.
- **Wire & observation shape:** Reshapes `StaticAbility::TriggersAdditionalTime(CardPredicate)` -> `StaticAbility::TriggersAdditionalTime { scope: StaticScope, condition: Option<Condition> }` (migrating sole existing caller `tla.rs:5714` to `StaticScope::YouControl(predicate), condition: None`). Update `observability.rs` and `ability_description.rs`.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/triggers.rs:17837-18438` (`StaticMode::DoubleTriggers` with `LatchedTriggerDoubler` captured before LTB detachment so dying equipped/scoped permanents still double their dies triggers).
  - **Forge:** `forge-gui/res/cardsfolder/w/wizards_staff.txt` (`Mode$ Panharmonicon | ValidCard$ Creature.EquippedBy`), `h/harmonic_prodigy.txt`, `r/roaming_throne.txt`, and `forge-game/src/main/java/forge/game/staticability/StaticAbilityPanharmonicon.java:31-80`.
  - **XMage:** `Mage.Sets/src/mage/cards/h/HarmonicProdigy.java` and `r/RoamingThrone.java` (`ReplacementEffectImpl` intercepting `NUMBER_OF_TRIGGERS`).
- **Choice for managym:** Generalizing `TriggersAdditionalTime` to `{ scope: StaticScope, condition: Option<Condition> }` unlocks `Wizard's Staff` (`StaticScope::Attached`) today and `Bifur, Melodic Rider` (`YouControl(Dwarf)` + `Storied`) in HOB 3 with one unified static. In `triggers.rs`, scan functioning statics across both seats for `StaticScope::Attached` (matching `grantor.attached_object() == Some(source.object)` — and for LTB/dies triggers whose SBA detachment may already have run or when evaluating pre-departure state, preserve pre-departure attachment lookup on `ObjectLki` / pre-batch snapshot so an equipped creature's dies trigger doubles accurately under CR 603.10a!). Also verify `Wizard's Staff`'s two equip routes (`Equip Wizard {1}` and `Equip {3}`) share `ActivatedAbilityDefinition` with distinct `TargetSpec`s so Wizard targets get both offers while non-Wizard creatures get only `Equip {3}`.
- **Affected workload:** Trigger collection (`triggers.rs`) only when `additional_trigger_times` finds a functioning `TriggersAdditionalTime` static. See Stress shape `S4`.
- **Directed Rust test:** `hob::wizards_staff_doubles_equipped_prowess_and_dies_triggers_and_equip_routes` — equipped Wizard gets prowess + double prowess trigger on noncreature cast and double dies trigger when destroyed; non-Wizard creature can only be targeted by `Equip {3}`, not `Equip Wizard {1}`.

### M10 — CR 611.2e entry continuous modifications (`Effect::Move.entry_modifications`)

- **CR & owner:** CR 611.2e (continuous effect that applies to an object as it enters the battlefield applies before entry replacement effects and ETB triggers evaluate its characteristics), CR 205.1a / CR 205.3d (losing other card types and subtypes while retaining supertypes and abilities). Single engine owner: `Effect::Move.entry_modifications: Vec<Modification<EffectValue>>` (`managym/state/src/ability.rs`) lowered to `ZoneEntry.entry_modifications: Option<Arc<EntryModifications>>` (`managym/src/flow/proposed_event.rs`), projected by `EnteringPermanent` in `managym/src/flow/layers.rs`, and installed with the entrant's timestamp in `managym/src/flow/zones.rs` before entry observers run.
- **Wire & observation shape:** Replaces `Effect::Move.add_type: Option<CardType>` (sole caller `bng.rs:125`) with `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub entry_modifications: Vec<Modification<EffectValue>>`. Reuses existing `Modification::{SetTypes, AddTypes, GrantActivated, ...}` records (already observed in v11 `effects` / `effect_details` rows). `ZoneEntry` keeps an `Option<Arc<...>>` so normal zone moves allocate nothing and stay compact.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/layers.rs:8657-8664`, `crates/engine/src/game/triggers.rs:5135-5139` (Xu-Ifit CR 611.2e entry characteristics seen by entry observers), and `crates/engine/src/game/effects/change_zone.rs:1828`.
  - **Forge:** `forge-gui/res/cardsfolder/s/supper_for_spiders.txt` and `t/tom_bert_and_william.txt` (`DB$ ChangeZone | StaticEffect$ Animate`, applying `AddType$ Artifact [& Food] | RemoveCardTypes$ True | RemoveSubTypes$ True` as the card enters).
  - **XMage:** `Mage.Sets/src/mage/cards/m/MyrkulLordOfBones.java` (returns/copies card as enchantment losing all other card types while retaining abilities and legendary supertype).
- **Choice for managym:** Generalize `EntryTypeGrant` / `add_type` into `entry_modifications` instead of inventing a parallel entry-animation hook. Both `EnteringPermanent` (during entry replacement/projection) and `zones.rs` (before `GameEvent::CardMoved` triggers) install every `entry_modifications` record at the entrant's timestamp (`EffectDuration::Indefinite`), and check `view.is_land()` for `land_entered`. For `Supper for Spiders`, returning opponents' creature cards that died this turn with `[SetTypes { types: [Artifact], subtypes: ["Food"] }, GrantActivated(food_sac_ability)]` ensures they enter as noncreature Food artifacts (not triggering creature-ETB abilities, keeping Legendary and other abilities). For `Tom, Bert, and William`, returning with `[SetTypes { types: [Artifact], subtypes: [] }]` enters as a noncreature Legendary Artifact (keeping its sacrifice-draw activation and dies trigger, while its intervening-if `Condition::TriggeringMatches(CardPredicate::creature())` prevents re-triggering if destroyed as an artifact).
- **Affected workload:** `ZoneEntry` carries `Option<Arc<...>>` (8 bytes, `None` on 99.9% of moves; zero allocation on ordinary moves); `EnteringPermanent` only pushes extra resolved layer nodes when `entry_modifications` is `Some`.
- **Directed Rust test:** `hob::supper_for_spiders_and_tom_bert_william_enter_as_noncreature_artifacts` — Supper for Spiders returns only opponents' creatures put into graveyard from battlefield this turn (excluding milled/discarded creatures) as noncreature Legendary Food artifacts (triggering artifact-ETB, not creature-ETB, retaining printed abilities and Food activation); Tom, Bert, and William returns as a noncreature Legendary Artifact after dying as a creature, retains its sacrifice-for-LKI-power-draw ability, and stays in graveyard if destroyed again as an artifact.

### M11 — Optional chosen attachment & actual-attachment tracking (`Effect::Attach`, `Remembered` LKI)

- **CR & owner:** CR 701.3a–b (attach does nothing if already attached to that host or illegal; "when one or more Equipment become attached to that creature this way" counts only newly attached Equipment), CR 603.12 (reflexive trigger), CR 608.2h (LKI for remembered damage source's power). Single engine owner: `Effect::Attach { attachment, what, optional }` (`managym/state/src/ability.rs`) executed in `managym/src/flow/resolution.rs::attach_permanent_to`.
- **Wire & observation shape:** Adds `#[serde(skip_serializing_if = "std::ops::Not::not", default)] pub optional: bool` to `Effect::Attach`, wires `Effect::Attach` into `Effect::chosen()` (so `Chosen` + `optional: true` suspends on existing `Decision::ChooseObject` with decline), and updates `attach_permanent_to` to return `bool` (`true` iff the attachment's `attached_to` actually changed to `host`) and populate `frame.moved` (answering `Condition::Moved` for `WhenYouDo`). Ensure `ObjectSelector::Remembered` property/damage-source reads fall back to `ObjectLki` if the remembered permanent departed before a reflexive trigger resolves (CR 608.2h). Update `observability.rs` and `ability_description.rs`.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/attach.rs:106-483` (`resolve_reflexive_attach`, `prompt_resolution_attachment_choice`, and CR 701.3b check rejecting already-attached Equipment before recording an attachment event).
  - **Forge:** `forge-gui/res/cardsfolder/t/thorin_mountain_king.txt` (`DB$ Attach | RememberAttached$ True | SubAbility$ DBImmediateTrig`, using `TriggerRemembered$CardPower` as `DamageSource`) and `v/vow_to_erebor.txt` (`DB$ Attach | Optional$ True | Choices$ Equipment.YouCtrl | ConditionPresent$ Dwarf`); `forge-game/src/main/java/forge/game/ability/effects/AttachEffect.java`.
  - **XMage:** `Mage.Sets/src/mage/cards/a/ArdennIntrepidArchaeologist.java` / `b/BalanWanderingKnight.java` (multi-Equipment attach tracking actual attachments).
- **Choice for managym:** Reuse `Decision::ChooseObject` for `Vow to Erebor` ("if it's a Dwarf, you may attach an Equipment you control to it" — non-targeted, optional, sequential single choice with `skip_trivial`) and reuse `frame.moved` + `Remember(ClauseTarget(1))` + `If(Moved, WhenYouDo(...))` for `Thorin, Mountain-king` (any-number target Equipment clause + creature target clause). Checking `already_attached` inside `attach_permanent_to` guarantees CR 701.3b: targeting an Equipment already attached to that creature does NOT fire Thorin's reflexive trigger, and choosing 0 Equipment does NOT fire it.
- **Affected workload:** `Decision::ChooseObject` adds one choice per resolution of `Vow to Erebor`; `Thorin, Mountain-king` target selection enumerates Equipment sequentially (`min: 0, max: usize::MAX`). See Stress shape `S5`.
- **Directed Rust test:** `hob::thorin_actual_attachment_reflexive_trigger_and_vow_to_erebor_optional_attach` — Thorin attaching 1+ new Equipment fires the reflexive trigger using the creature's post-equipment power (and LKI if the creature dies before the reflexive trigger resolves); targeting only an Equipment already attached to that creature (or 0 Equipment) does NOT fire the reflexive trigger; Vow to Erebor offers optional non-targeted Equipment attachment only if the target is still a Dwarf at resolution.

### M12 — Unified inherited activated abilities & CR 607.5 link lifetime (`StaticAbility::HasActivatedAbilitiesOf`)

- **CR & owner:** CR 613.1f (Layer 6 ability grant), CR 604.2 (static ability reading graveyard), CR 108.3 (graveyard membership by owner), CR 201.5b (self-reference rebinding via `ObjectSelector::This`), CR 605.1a (fixed & dynamic mana abilities are activated abilities), CR 607.5 + Hobbit release notes (acquired linked abilities lose their link when lost and regained, or when the donating card leaves and re-enters the graveyard). Single engine owner: `StaticAbility::HasActivatedAbilitiesOf { source: InheritedAbilitySource, predicate: CardPredicate }` (`managym/state/src/card.rs`), evaluated in `managym/src/flow/layers.rs::Operation::InheritedActivated`, with acquired-link pruning in `managym/src/flow/zones.rs` / `sba.rs` / `statics.rs`.
- **Wire & observation shape:** Replaces `StaticAbility::HasActivatedAbilitiesOfExiled(CardPredicate)` (sole caller `vow.rs:2336`) with `StaticAbility::HasActivatedAbilitiesOf { source: InheritedAbilitySource, predicate: CardPredicate }` where `InheritedAbilitySource` is `ExiledWithSource | Graveyard(Actor)`. Extends `GrantKey` (or `AbilitySet::Acquired`) with the donating card's `Option<ObjectId>` (or donor-scoped slot) so distinct graveyard cards do not cross-link and a card leaving and returning to the graveyard gets a fresh `ObjectId`. Update `observability.rs`, `ability_description.rs`, and `token_renames.rs` if needed.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/layers.rs:6547, 12861-12871` (`ContinuousModification::GrantAllActivatedAbilitiesOf`) and direct Thranduil regression `thranduil_gains_activated_abilities_of_elf_cards_in_your_graveyard` (`layers.rs:24970-25015`), explicitly testing Elf vs non-Elf, owner vs opponent graveyard (CR 108.3), and graveyard vs battlefield.
  - **Forge:** `forge-gui/res/cardsfolder/t/thranduil_the_elvenking.txt` and `n/necrotic_ooze.txt` (`GainsAbilitiesOf$ Elf.YouOwn | GainsAbilitiesOfZones$ Graveyard`, evaluated in `forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java:829-831, 1035-1036`).
  - **XMage:** `Mage.Sets/src/mage/cards/n/NecroticOoze.java` (`NecroticOozeEffect` adding graveyard creatures' activated abilities in Layer 6) and `Mage.Tests/src/test/java/org/mage/test/cards/single/woe/AgathasSoulCauldronTest.java`.
- **Choice for managym:** Unify `HasActivatedAbilitiesOfExiled` and graveyard inheritance under one `StaticAbility::HasActivatedAbilitiesOf` + `Operation::InheritedActivated`. Four critical invariants:
  1. **Battlefield-functioning filter:** Acquire both `activated_abilities` (filtering `ability.zone == ActivationZone::Battlefield`, so Cycling/Unearth/graveyard-return abilities on dead Elves are not illegally offered from the battlefield) and `mana_abilities` (CR 605.1a), including dynamic mana abilities (`Woodland Weavemaster`, `Elvish Archdruid`).
  2. **Cache invalidation (`ReadSet`):** Record `reads.graveyard_abilities(predicate)` on `ReadSet.state.graveyard` (marking `graveyard.any = true` and predicate fields) so any card entering/leaving your graveyard invalidates `LayerBoard` and `TriggerIndex` / mana caches.
  3. **CR 607.5 acquired link lifetime (zero `Permanent` size bloat):** Distinguish each donor card by its exact `ObjectId` on the acquired `GrantKey` (preventing cross-linking between two Elves in the graveyard and breaking links if the Elf leaves and re-enters the graveyard). To sever links when Thranduil loses all abilities (e.g., `Enchanted River's Grasp`) and later regains them, run `sync_acquired_exile_links()` whenever `self.state.exile_links` contains an `AbilitySet::Acquired(_)` entry after state changes (in `stabilize()` and after `apply_continuous` / `attach` / zone changes): drop any `ExileLink` whose `AbilitySet::Acquired(grant_key)` is no longer present on its creator permanent's evaluated `Characteristics`. On normal boards `exile_links` has no acquired entries — a single fast branch, zero extra fields on `Game` or `Permanent`.
  4. **Once-per-turn / exhaust stability:** Verify `Permanent::activated_this_turn` / `spent_abilities` do not misattribute a used limit if graveyard order changes (or key acquired activation usage by `(GrantKey, donor_ability_index)` if a graveyard Elf has a once-each-turn activation).
- **Affected workload:** `LayerBoard` rebuilds on graveyard moves only when a `HasActivatedAbilitiesOf { source: Graveyard(_), .. }` permanent is on the battlefield; `action.rs` activation enumeration scales linearly with the number of matching activated abilities in your graveyard. See Stress shape `S6`.
- **Directed Rust test:** `hob::thranduil_graveyard_elf_abilities_owner_zone_and_lost_regained_links` — verifies Thranduil gains battlefield activated & mana abilities from Elf cards in *your* graveyard only (not opponent's graveyard, not non-Elves, not battlefield Elves, and does not offer Cycling/graveyard-only activations); verifies self-references (`This`) target/tap Thranduil; verifies linked exile abilities acquired from a graveyard Elf lose their link both when that Elf leaves and returns to the graveyard AND when Thranduil loses all abilities (`Enchanted River's Grasp`) and regains them.

---

## Stress shapes

For `card-perf` — potentially expensive boards introduced or exercised by this cohort:

- **`S1` (Hone counters — `M1`):** `Dwalin, Weaponmaster` + `Sting, Bilbo's Sword` + 8–16 Equipment with hone counters attached across creatures at priority / combat declaration — grows Layer-7c hone accumulation and attachment reads per Equipment.
- **`S2` (Life-cast exile window — `M3`):** `Inside Information` resolved with `X = 8..16` exiling opponent's top cards (mix of lands, cheap spells, expensive spells) at main-phase priority — grows `CastPermissions.grants` and per-grant life/mana affordability checks in `play_routes`.
- **`S3` (Shared-type pair targeting — `M5`):** `Bilbo, Luckwearer // Burglar's Plot` cast on a board with 12–20 mixed nonland permanents (creatures, artifacts, enchantments, artifact creatures) at target-selection decision 1 — grows pairwise card-type compatibility lookahead (`O(N^2)` candidates in `play.rs`).
- **`S4` (Double-trigger prowess storm — `M9`):** 2–4 `Wizard's Staff` attached to creatures with printed triggers + prowess on noncreature cast — grows triggered-ability occurrence expansion and trigger-ordering choices.
- **`S5` (Any-number Equipment attach — `M11`):** `Thorin, Mountain-king` ETB on a board with 8–16 controlled Equipment and 6–8 controlled creatures at sequential target selection — grows distinct target-selection decisions for clause 0 (`0..=N` Equipment).
- **`S6` (Graveyard Elf toolbox — `M12`):** `Thranduil, the Elvenking` on the battlefield with 10–20 Elf cards in your graveyard (including activated mana abilities and non-mana activations) across graveyard churn + priority enumeration — grows `LayerBoard` rebuild work on graveyard moves and `action.rs` activation payability scans per acquired ability.

### MTG-707 card-perf measurements

The synced branch base is `8dff6fcdab`; the measured engine is `c596edada9`.
Both used workspace-default `cargo build -j2 --release --locked` with
`--example bench_steps --example bench_search` on the same Apple M4 Max
(rustc 1.98.1). Each default workload ran once, serially, under
`/usr/bin/time -l`, with the benchmark feature disabled.

| Workload | Base retired instructions | Branch retired instructions | Change | Behavior on both revisions |
|---|---:|---:|---:|---|
| `bench_steps` | 36,733,071,740 | 36,962,835,652 | +0.63% | 512 games, 117,146 steps, zero capped, digest `14376018159429316568` |
| `bench_search` | 654,022,394,944 | 656,504,218,368 | +0.38% | 40 decisions per seed, 8,640 / 7,360 / 6,784 simulations, zero cap hits |

All 120 search action counts and all three full-score BLAKE3 digests matched.

| Seed | Search digest |
|---|---|
| 1 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

The six recipes in `df01862c37` passed all seven debug example tests and
ran through every applicable layer. Sizes were 4, 8, 16
except for Staff at 1, 2, 4. The full run had 357 rows and digest
`be118ac37387d0cff9f066784d1a65be5e52b0fadb11b61e9518fb000c1c2571`.
A temporary copy of the release harness read macOS
`proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately before and
after each layer operation. The table gives the median of the harness's
three samples, excluding fixture setup, the outer fork and digesting. All deterministic
rows matched the stock harness. Peak RSS was 42 MiB across the six boards.

| Shape and operation | Small | Medium | Large | Work observed |
|---|---:|---:|---:|---|
| S1 hone, cold priority characteristics | 21,334 | 33,379 | 56,888 | 11 / 19 / 35 views |
| S1 hone, priority actions | 66,582 | 167,599 | 484,528 | Two offers at each size |
| S1 hone, declare one attacker | 77,123 | 112,053 | 183,757 | One step at each size |
| S2 Inside Information, priority actions after resolution | 39,353 | 63,585 | 115,188 | 5 / 8 / 14 offers, six payment calls at each size |
| S3 Burglar's Plot, cast Adventure to first target | 65,723 | 101,628 | 174,584 | 3 / 5 / 7 first-target offers on the mixed board |
| S4 Staff, cast Crash Through | 158,654 | 253,176 | 424,747 | 4 / 8 / 16 triggers to order |
| S4 Staff, order one trigger | 98,570 | 156,527 | 270,266 | One ordering choice |
| S5 Thorin, select one Equipment | 90,100 | 110,314 | 150,011 | 5 / 9 / 17 initial offers including decline |
| S6 Thranduil, priority actions | 34,799 | 52,719 | 94,350 | 5 / 7 / 11 offers |
| S6 Thranduil, resolve Lantern's exile trigger | 152,921 | 205,740 | 323,366 | One graveyard Elf leaves |

The constructed search uses four worlds, one rollout per offer per world
and a four-step horizon. The instruction counts below include all rollouts
for one reply.

| Search checkpoint | Small | Medium | Large | Simulations |
|---|---:|---:|---:|---|
| S2 Inside Information, grants | 4,265,613 | 8,365,683 | 19,014,408 | 20 / 32 / 56 |
| S4 Staff, trigger ordering | 3,491,414 | 6,479,792 | 21,046,270 | 16 / 32 / 64 |
| S5 Thorin, first Equipment | 6,991,501 | 12,907,883 | 35,210,918 | 20 / 36 / 68 |
| S5 Thorin, next Equipment | 6,632,762 | 11,589,894 | 27,058,218 | 16 / 32 / 64 |
| S6 Thranduil, priority | 17,265,490 | 40,049,961 | 94,309,115 | 20 / 28 / 44 |
| S6 Thranduil, after donor exile | 25,188,044 | 55,442,491 | 131,997,476 | 24 / 32 / 48 |

For S2, 7 / 18 / 30 rollouts reached the horizon. For S4–S6 every rollout
in the table reached it. On S3, casting into the first target decision
scaled approximately linearly over these boards. Its first-target search
cost 9.39 / 12.18 / 24.06 million instructions with 12 / 20 / 28 rollouts.

The S1 control retained the N equipped Ogres and replaced Dwalin with Bear
Cub, Sting with another Dwarven Shortsword, and the hone count with zero.
Its two-offer priority scan retired 66,420 / 161,530 / 477,448 instructions
on the base and 67,023 / 168,466 / 486,868 on the branch. The steep scan
already occurs with ordinary Equipment on the base.

**Route to optimize.** Scope `engine-measure` to the `search` layer at
`staff-prowess/order`, `thorin-equipment/first-equipment` and
`next-target`, `thranduil-elves/priority` and `after-exile`, and
`inside-information/grants`. Doubling from the middle to the largest size raised reply
work by 3.25×, 2.73× / 2.33×, 2.35× / 2.38× and 2.27× respectively.
The ordinary Equipment action scan and other shared, pre-existing costs
belong with `engine-performance`. Both curated benchmarks passed the 2% gate.

Reproduce the card boards with their default sizes from the repository root.

```sh
cargo run -j2 --release --locked --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- hone-equipment inside-information \
  burglars-plot staff-prowess thorin-equipment thranduil-elves
```

### MTG-707 engine-measure

At `06fdbf6ae9` the engine and curated examples have identical source to the
card-perf candidate `c596edada9`. The uninstrumented release readings above
therefore apply against `8dff6fcdab`. Process wall times (base → candidate)
were 3.26 → 2.85 s for steps and 42.50 → 41.14 s for search. Host load
averaged 66.67 over one minute at profiling time. Use the retired-instruction
deltas (+0.63% and +0.38%) for this comparison. The full six-board rerun
matched all 357 deterministic rows and the digest above.

On the M4 Max, `/usr/bin/sample` at 1 ms captured 681 of 1,813 step samples
in observation construction and 2,233 of 2,257 search samples in random
playout (a three-second window). Priority offer generation accounted for
612 search samples and layer-board reads for 486, inclusive and overlapping.
These shared paths and the ordinary Equipment scan measured on the base
belong with `engine-performance`.

For the four routed boards, a temporary copy of the release harness marked
each search call with its checkpoint name for the sampler. It used the
stock three replies per cell, four worlds, one rollout per offer, horizon
four, and the default fixture sizes. The table divides the card-perf
instructions by simulations so the cost of each rollout is visible beside
the increase in legal offers. Sample counts pool the three sizes. Small
counts identify paths to test and have too little precision to rank them.

| Search checkpoint | Thousands of instructions per rollout, small / medium / large | Samples | Where the samples landed |
|---|---:|---:|---|
| Inside Information, grants | 213 / 261 / 340 | 6 | Four in player-action generation, two of those in permission resolution |
| Staff, order | 218 / 202 / 329 | 5 | Two in the rollout's game clone, one of those deep-copying a pending trigger's source snapshot and granted effect |
| Thorin, first Equipment | 350 / 359 / 518 | 7 | Two in trigger placement, two in action folding |
| Thorin, next target | 415 / 362 / 423 | 7 | Two in trigger placement, one in action folding |
| Thranduil, priority | 863 / 1,430 / 2,143 | 23 | Five in activation finalization, including one from a source snapshot |
| Thranduil, after exile | 1,050 / 1,733 / 2,750 | 34 | Eleven in activation finalization, including five from source snapshots |

**Two independent probes.** Each changed one mechanism against the same
unmodified engine and used the card-perf per-operation instruction reader.
These are medians of three complete search replies in millions of instructions.
Both probes reproduced the control's 30 search rows, including simulation
and cap counts, payment witnesses and the score digest
`82edb7282c6f4264d320a4ff9c35ff4c00b2cdaf8b6aa6b626a0b990250ea69b`.
The probes were removed after measurement.

| Probe and checkpoint | Small, control → probe | Medium, control → probe | Large, control → probe |
|---|---:|---:|---:|
| Layer view for source snapshots, Thranduil priority | 17.27 → 16.54 | 40.06 → 38.34 | 92.63 → 88.05 |
| Same probe, after exile | 25.20 → 24.34 | 55.43 → 53.28 | 132.17 → 126.09 |
| Share pending source snapshots, Staff order | 3.49 → 3.52 | 6.48 → 6.57 | 21.04 → 19.04 |

**Performance slice 1 complete in `d186233c04`.** Against synced start `b8233b6cf1`, reading the layer view for permanent LKI saved 4.26 / 4.36 / 4.92% of Thranduil priority search instructions and 3.57 / 3.89 / 4.65% after exile (4 / 8 / 16 donors). All 357 deterministic six-board rows and digest `be118ac37387d0cff9f066784d1a65be5e52b0fadb11b61e9518fb000c1c2571` matched, including payment witnesses and search scores. All nine Thranduil checkpoint comparisons matched ordered actions and grant keys. Curated instructions changed +0.02% for steps and −0.01% for search, with identical 117,147 decisions across 512 games, all 120 search action counts and three score digests. The sync changed the earlier curated baseline. Fourteen directed debug tests passed in 2.7 s after a 64 s build. The pass-scoped diff verifier passed in 356.688 s (2,714 Rust and 234 Python tests). Use this implementation as the control for slice 2 after the next sync.

**Performance slice 2 complete in `b869eb871c`.** Each event-time source owns
one immutable snapshot through trigger placement and resolution. Doubled
occurrences and forks share it while each occurrence owns its order, modes
and targets. The first version converted the snapshot back to an owned
value on placement. That added six allocations (2,148 bytes) per placement
at all three sizes. Carrying the shared snapshot onto the stack removed that
cost. The fork test orders, chooses a mode and targets on one branch after
the source has left and reentered, and checks the untouched occurrence on
the other branch.

Against synced pass start `0a645a9651`, the Staff fixture produced these
median retired instructions per operation. The sizes are 1, 2 and 4 equipped
Guttersnipes, with four occurrences per creature. Parentheses give the
change from the control. Allocation counts are from a separate run of the
same operations with `--allocations`.

| Operation | 4 triggers | 8 triggers | 16 triggers | Allocation calls saved at 4 / 8 / 16 |
|---|---:|---:|---:|---:|
| Cast Crash Through and capture | 147,314 (−7.46%) | 222,694 (−12.69%) | 380,672 (−10.46%) | 23 / 46 / 92 |
| Place one trigger | 98,985 (−3 instructions) | 159,468 (+1.95%) | 267,613 (−1.15%) | 0 / 0 / 0 |
| Fork while choosing order | 27,980 (−38.03%) | 36,433 (−34.78%) | 39,507 (−57.21%) | 24 / 48 / 96 |
| Search from priority | 3,509,978 (−5.68%) | 3,545,958 (−5.06%) | 4,900,364 (−8.81%) | 367 / 414 / 828 |
| Search from trigger order | 3,153,878 (−11.12%) | 6,241,448 (−4.16%) | 17,641,875 (−16.77%) | 696 / 1,728 / 6,528 |

Capture allocated 10,776 / 20,632 / 40,344 fewer bytes. Placement
allocated 736 fewer bytes at each size. Keep the change given cheaper
capture and complete search replies at every size, including the eight-trigger
board. All 357 deterministic rows on the six boards matched, including the
payment and score witnesses, with digest
`be118ac37387d0cff9f066784d1a65be5e52b0fadb11b61e9518fb000c1c2571`.
The six Staff offer lists and nine Thranduil offer/grant lists matched.

The final uninstrumented curated runs retired 37,265,678,550 instructions
for steps and 666,223,811,510 for search (−0.01% / −0.09% against the pass
start). Against the independently built branch base `23f3098b02`, the whole
branch used +1.06% / +0.64%, within the 2% budget. All three builds matched
117,147 decisions in 512 games with zero capped games, all 120 search
action counts and all three full-score digests. Inside Information and
Thorin remain covered by the six-board comparison. Their profiles identified
no further branch-specific work.

Seventeen directed debug tests passed in 2.121 s after a 1 min 52 s build.
The pass-scoped verifier rebuilt the CPython 3.13 extension and passed
2,715 Rust and 234 Python tests in 338.935 s. Workspace Rust formatting passed.
Both planned performance slices are complete.

The focused search run from the repository root is below. For the
instruction comparisons, read `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions`
immediately around the layer operation in `bench_states::run`, excluding
fixture construction, the harness fork and digesting. Use the median of its
three samples. Expected local fixture RSS is about 42 MiB.

```sh
cargo run -j2 --release --locked --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- inside-information staff-prowess \
  thorin-equipment thranduil-elves --layers search
```

### MTG-707 engine-performance review

**Advance from card-perf.** The two profiled changes reduced Thranduil
activation search and Wizard's Staff trigger-order search at every tested
size. At 16 donors, the first change saved 4.92% at priority and 4.65%
after exile. At 16 triggers, the second saved 16.77% on the whole ordering
reply and eliminated 6,528 allocations. Placing one trigger at eight
triggers cost 1.95% more instructions, while the whole reply cost 4.16%
less. These gains use each slice's synced start as its control.

The merge base was `23f3098b02`. The reviewed head `bdabeba344` had the
same engine as measured candidate `b869eb871c`. Both curated drivers were
identical at base and head. The paired, uninstrumented release receipts on
the M4 Max showed **+1.06% steps and +0.64% search retired instructions**
for the whole branch. The step digest was `1676816197134017414` across
117,147 decisions in 512 completed games. All 120 search action counts,
the 8,640 / 7,232 / 6,720 simulations, and all three full-score digests
matched. The final Staff comparison also matched all 357 constructed work
rows and 15 ordered-offer witnesses. The directed debug run passed all 17
tests, including source snapshot serialization, fork-local modes and
targets after reentry, layer invalidation and payment-cache checks.

Fresh CPU samples of the final release found observation construction in
716 of 1,874 step samples. Random playout accounted for 2,236 of 2,259
search samples, including shared priority and layer work. Both sampled
runs reproduced the base behavior receipts. The profiles and the ordinary
Equipment control support an `engine-performance` follow-up on observation
construction, priority enumeration and layer evaluation. The samples cannot
attribute a sub-percent difference to an individual function.

Large-board replies still grow faster than the board size. From the middle
to largest fixture, retired instructions grew 2.83× for Staff ordering
(32 → 64 simulations), 2.30× for both Thranduil checkpoints (28 → 44
and 32 → 48), 2.27× for Inside Information grants (32 → 56), and
2.74× / 2.34× for Thorin's first / next Equipment choices (36 → 68 and
32 → 64). The two-offer hone action scan grew 2.89×, also seen on the
base with ordinary Equipment. The scoped profiles identified shared
permission, target and offer processing on the remaining boards. Neither
those profiles nor the final curated samples identify another HOB-specific
operation worth removing. Keep these recipes in
`managym/examples/bench_states/hob.rs` for the shared-engine follow-up.

---

## Build slices

Ordered **riskiest primitive first**, sized for ~30–50 minutes of implementation each.

### Slice 1 — done in `546a6ae606` (`M12`, Thranduil, the Elvenking)

`StaticAbility::HasActivatedAbilitiesOf { source: InheritedAbilitySource::{ExiledWithSource, Graveyard(Actor)}, predicate }` and `Operation::InheritedActivated` replace the exiled-only pair; `GrantKey.donor` names each donor card's acquired set (serialized only when set); battlefield-only filter (Patchwork Crawler no longer lists Cobbled Lancer's graveyard draw); `Game::release_lost_acquired_links` at stabilization drops `AbilitySet::Acquired` links whose set the creator no longer has. Checks: `cargo test -p managym-cards --test hob --test vow --test observability --test catalog` and engine lib `layers functioning_abilities token_renames exile_link linked` pass. `verify_plan.py run` deferred to the final slice (needs the dev venv + native rebuild). Findings for later passes:
- `GrantKey` grew 12 → 24 bytes (`Option<ObjectId>` donor); the `size_of` ceilings hold. Engine Budget in CI decides if the larger acquired abilities cost anything.
- Once-each-turn/once-per-object activation usage is still keyed by effective ability index (`Permanent::activated_this_turn`), so a graveyard reorder can shift an inherited limited ability's index. Pre-existing for every grant; no HOB card needs it. Recorded in questions.md.
- Link pruning runs only at stabilization, so a set lost and regained inside one resolution keeps its link; this needs two effects within one resolution.

### Slice 2 — done in `9fc4406373` (`M10`, Supper for Spiders; Tom, Bert, and William)

`Effect::Move.entry_modifications: Vec<Modification<EffectValue>>` replaces `add_type`; resolution lowers it to `ZoneEntry.entry_modifications: Option<Arc<EntryModifications>>` (`EntryTypeGrant` / `type_grant` deleted). `EnteringPermanent` adds one layer node per record; `zones.rs` installs indefinite records at the entrant's timestamp before observers; `EntryModifications::is_land` folds Add/SetTypes for `land_entered` and `LandEnteredThisTurn`. bng manifestation migrated to `AddTypes`; token rename `add_type → entry_modifications`. Directed test `hob::supper_for_spiders_and_tom_bert_william_enter_as_noncreature_artifacts`. Checks: `cargo test -p managym-cards --test hob --test a_c --test catalog --test observability` and engine lib `layers:: resolution_tests:: token_renames` pass. Findings:
- Tom's own dies trigger goes on the stack above a Supper cast in response, so Tom returns first as a noncreature artifact under its owner; the test covers that order and uses Thranduil for Supper's legendary retention.
- `verify_plan.py`, pinned-pilot drift (token rename) and Engine Budget remain deferred to the final slice / CI.

### Slice 3 — done in `9b5742956a`, `aad02d5c2e` (`M2`, `M3`, `M4`: Bilbo's Gambit, Inside Information, Thranduil's Decree)

`Effect::Counter` and `CounterUnlessPays` carry `exile_if: Option<CardPredicate>` (read on the stack; token rename `exile → exile_if`); `EventBinding::Countered.exiled` names the spells the instruction itself exiles, so only their exile arrivals bind `Moved` (Dryad Militant's exile binds nothing). `PlayCost::PayLifeManaValue` prices zero mana plus `PaymentCost::Life(mana value)` via `PlayPermission::life_cost`, shared by `spell_cost_branches` and the `RouteCast` signature; cast permissions expose `pay_life` (observation, JSON, Python, protocol schemas, Academy, public API snapshot, learning-token extension). `AdditionalCost::Gift(GiftKind)` / `CastOption::Gift` ride `KickerChoice`; `resolve_spell_object` prepends `ForPlayer(EachOpponent, create gift token)`. `Modification::CantCast(Box<CardPredicate>)` player records fold into `PlayerPlayRules::cast_prohibitions` (`CastProhibition.source` is now `Option`). GrantPlay text now names free and life costs. Directed tests `hob::bilbos_gambit_gift_order_uncounterable_return_and_prohibition`, `hob::inside_information_exiles_opponent_top_x_plays_lands_and_pays_life_with_taxes`, `hob::thranduils_decree_exiles_permanent_spell_and_rejects_instant_under_rest_in_peace`; review rows removed. Checks: `cargo test -p managym-cards --test hob --test m --test n_r --test catalog --test observability`, engine lib `token_renames cast_permission:: play:: resolution_tests:: target_authority_tests:: functioning_abilities card_capture`, and the four protocol schema tests pass. Findings:
- Gift for permanent spells (CR 702.174j, delivered on entry) is not modeled; no HOB card needs it.
- The Adventure-instant half of the Decree obligation is covered by the stack-read predicate, not a directed Adventure fixture; add one in slice 4 with Burglar's Plot.
- `scripts/public_api.py check`, Python/Academy consumers of `pay_life`, `verify_plan.py`, pinned-pilot drift (two token renames) and Engine Budget remain deferred to the final slice / CI.

### Slice 4 — done in `04c7cf03ea` (`M5`, `M7`, `M11`: Bilbo, Luckwearer // Burglar's Plot; Eagle's Rescue; Thorin, Mountain-king; Vow to Erebor)

`TargetRequirement::shares_card_type` (announcement in `can_add_clause_target`, partner pruning now shared by spell and activation targeting via `with_partners`, resolution `require_shared_card_type` over LKI `battlefield.types`); `Effect::ExchangeControl { what }`; `Effect::Move.attach_to: Option<AttachHost>` (`Player` | `Permanent`, vow Radiant Grace migrated) with the CR 303.4g entry gate extended to permanent hosts in `enter_attached_choice`; `Effect::Attach.optional` (declinable `Chosen`), `attach_permanent_to -> bool` (CR 701.3b: already attached does nothing, no new timestamp) binding only moved attachments as `Moved`; `Remembered` property reads and damage source fall back to LKI. Directed tests `hob::burglars_plot_exchange_shared_type_departure_and_same_controller`, `hob::thranduils_decree_treats_an_adventure_on_the_stack_as_a_sorcery`, `hob::eagles_rescue_returns_attached_from_the_graveyard_until_power_exceeds_one`, `hob::thorin_actual_attachment_reflexive_trigger_and_vow_to_erebor_optional_attach` (mutation-checked against the 701.3b guard); review rows removed. Checks: `cargo test -p managym-cards --test hob --test vow --test catalog --test observability`, engine lib `target_authority_tests:: resolution_tests:: token_renames`. Findings:
- Exchange uses two control records with consecutive timestamps rather than one shared timestamp; they affect different objects, so layer order is unchanged.
- Triggered-ability targeting still does not prune partnerless first targets; no trigger uses `shares_*`.
- Eagle's Rescue's target spec is stricter than its enchant spec, so no reachable fixture separates CR 303.4g from target legality; the permanent-host gate is covered only through Aura spells and the return path. No protection-from-color card exists in the pool for that case.
- Program tokens gain `AttachHost::*`, `ExchangeControl`, `shares_card_type` and Attach `optional`; Radiant Grace's program gains an `AttachHost::Player` wrapper. Nothing is retired. Pinned-pilot drift, `verify_plan.py`, Scryfall fixture rows and Engine Budget remain deferred to the final slice / CI.

### Slice 5 — done in `671b0ddfc5` (`M1`, `M6`, `M8`, `M9`: Dwalin, Weaponmaster; Sting, Bilbo's Sword; Radagast of Rhosgobel; Chief Warg's Company; Thranduil's Company; Wizard's Staff)

`CounterKind::Hone` applies in layer 7c to the creature its Equipment equips (survives ability loss, follows re-equip); `CounterKind::modifies_pt` names every P/T counter for both `evaluate_board` and the `change_counters` revision. `CastSpellsAsThoughFlash { predicate, condition }` and `ControllerHas { modification, condition }` ask their source's condition live (`FlashPermission`, `PlayerRule`, `Game::static_player_rules`); the LayerBoard holds rules regardless of condition, so no ReadSet registration was needed. `StaticAbility::AdditionalLandPlay`, `PlayerPlayRules.extra_land_plays` and `SpellCostReduction.first_on_own_turn` are deleted (fdn Loot and tla Momo migrated; tokens retired). `Restriction::CantAttack` (+ `PermanentRestriction::CantAttack` in six protocol schemas and the Academy badge); both `unless` readers now share `restriction_excepted`, which asks the source. `TriggersAdditionalTime(StaticScope)` covers `YouControl` and `Attached` across both seats. Directed tests `hob::dwalin_hone_counters_survive_ability_loss_and_follow_reattachment`, `hob::radagast_first_creature_each_turn_flash_discount_and_prior_cast_history`, `hob::chief_wargs_company_attack_restriction_and_upkeep_wolf`, `hob::thranduils_company_land_allowance_follows_another_elf_and_landfall`, `hob::wizards_staff_doubles_equipped_prowess_and_dies_triggers_and_equip_routes`; six review rows removed. Checks: `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fdn --test tdm --test tla --test catalog --test observability`, engine lib `token_renames layers:: triggers target_authority_tests resolution_tests combat functioning_abilities play::` (199), Rust protocol schema tests (experience, canonical replay, study, study index). Findings:
- `TriggersAdditionalTime` has no `condition` yet: no card in this cohort needs one (Bifur, Melodic Rider in MTG-705 adds it). Other scopes are `unreachable!`.
- Doubling a departed creature's dies trigger reads the Equipment's attachment, which persists until SBAs; if the Staff leaves simultaneously with the creature (a wrath), its doubling is not counted (CR 603.10a look-back of the static is not modeled).
- Advice and recorded-decisions schema checks are Python-side; deferred to CI with pinned-pilot drift, `verify_plan.py`, `public_api.py check` and Engine Budget.

### Slice 6 — done in `cebd0072c3`, `a1c992552f` (16 direct-composition cards, 32 Scryfall rows, Academy digests)

Helpers `lands_you_control_pt`, `if_cast_from_graveyard`, `hob_flashback_spell`; 11 directed hob tests (Hospitality dies as 0/0 under River's Grasp). Handoff checks on `a1c992552f`, all passing: hob/catalog/observability roots, effect-variant witness, `conformance_tests`, `catalog scryfall::`, `state_edit`, release cp313 extension rebuilt, `card_tests.py`, text_observation labels, input_scales, effect_vocabulary/admission/record_coverage, pinned_pilot (zero drift) + checkpoint_binding, `public_api.py check`, `coverage.py report --set hob --missing` = 48 (all MTG-705), Academy fixtures refreshed, `verify_plan.py run` (merge base 31a2adc5c3, whole Task diff) verified in 332 s. Open: Gollum ETB whole-ability fizzle when its only target leaves is untested; Engine Budget and full debug suite go to CI.

### Slice 7 — done in `93a53cb30a` (concept-review fixes)

`TargetRequirement.together: Option<TargetsTogether>` replaces the four booleans; `Game::targets_hold_together` (resolution.rs) serves announcement, partner pruning and resolution with one reading (live, else battlefield LKI; a target with neither drops out), and a failed relation makes every target of the clause illegal. Clause text names all four relations. Tokens: `shares_creature_type → together`, `distinct_card_types`/`same_graveyard` retired (`shares_card_type` never reached main). `additional_trigger_times` calls `matches_static_scope`; its `Attached` arm now resolves a just-departed host through LKI (permanent ids are never reused). Tests `target_authority_tests::other_you_control_doubles_another_permanents_trigger_not_its_own`, `hob::gollum_the_abandoned_enter_trigger_fizzles_when_its_target_leaves`. Checks: `cargo test -p managym-cards --test hob --test tla --test fra --test fdn --test tdm --test catalog --test observability` (1,214 pass), engine lib `target_authority_tests token_renames resolution_tests triggers play::` (176 pass), `public_api.py check` passes; `verify_plan.py run --base a128491d06` verified in 204 s. Pinned-pilot drift deferred to CI: its game (Gray Ogre/Mountain v Badgermole Cub/Forest) holds no card with a renamed field. Trigger doubling now ignores non-permanent sources (none exist among doubled triggers).

## Compress handoff

Tested source `a9df05e21563f16f986efeff49fbb73648aa817f`. Thranduil and
Patchwork Crawler read their donors directly in zone order. Counterspell
payment resumes with the exile decision already made. The interchangeability
test now uses the same controller-rule constructor as the cards.

- `cargo check -p managym-cards` passed. One debug nextest build passed 206
  tests, including all 117 HOB tests, all 3 conformance tests, 12 Scryfall
  catalog tests, and 23 engine state-edit tests. Directed checks also covered
  counterspell payments, inherited abilities, trigger targets and the
  exhaustive effect-token witness.
- The atomically installed CPython 3.13 dev extension passed all 14 selected
  text-observation label and field tests and all 14 input-scale tests.
  The full registered card definitions matched the preceding extension
  byte for byte by SHA-256,
  `a34f5dd558966b5c809f1b8032a7220af3af5240ec57eaaea6b816089a0674dc`.

## Publication review

Synced against `0bd39f924b`. Added the Python experience enum member
for `cant_attack`, so Academy can parse the attack restriction emitted
by the engine. Regenerated five live Academy fixtures against the
synced CPython 3.13 extension. Every recorded command, choice and
decision revision agreed with the prior fixtures.

Both targeted debug Rust runs passed (133 and 51 tests), including the
HOB suite, shared target rules, protocol schemas and copy projections.
All 245 selected Python tests passed, including Academy replay, protocol
parity, the pinned pilot, vocabulary, text and input scales. Academy
passed the frontend type check, 26 board unit tests and all eight browser
choice-navigation tests. The public API snapshot matched.
The full debug suite and Engine Budget run on the PR.

## Review targets

All met per the second concept review (`35e17c50d6`, at `02d1c64202`): one `together: Option<TargetsTogether>` with one checker (`Game::targets_hold_together`); trigger doubling through `matches_static_scope` with the `OtherYouControl` test; Gollum ETB fizzle test. That review also ran `tests/model/test_pinned_pilot.py` on the post-`93a53cb30a` extension: no drift. No further concept fixes on this Task. Remaining checks go to CI: Engine Budget and the full debug suite. Open for ship-review: finding 3 below (file the named-cost Task now or wait).

## Deferred findings

- **File Task — cast-permission view names its cost by flag (concept-review finding 3).** `CastPermissionData` mirrors `PlayCost` as per-variant booleans (`waterbend`, `foretold`, `pay_life`); `WithoutPayingManaCost` and fixed-mana grants are invisible on the permission row (Thranduil's Decree reads as normal cost until the offer prices it). Direct shape: `cost: PlayCostData` serialized by name, old keys as deprecated readers for 0.Y.x. Changes the published observation, protocol schemas, Academy and `tests/public_api.json`, a break nobody approved; `pay_life` follows the existing pattern and is correct. Open for ship-review: file now, or wait for the next cost variant needing a view.
- **Drop — CR 603.10a look-back for Wizard's Staff** leaving simultaneously with its creature (slice 5); needs a wrath with the Staff on board.
- **Drop — Gift on permanent spells (CR 702.174j)**; no HOB card needs it (BLB will).
- **Drop — inherited once-each-turn usage keyed by effective index** (slice 1); no HOB card has a limited Elf activation.

---

## Author synergies and interaction checks

Cross-card interactions to exercise in `managym/cards/tests/cards/hob.rs`:

1. **Hone + ability loss + multi-attach + reflexive damage (`Dwalin, Weaponmaster` + `Sting, Bilbo's Sword` + `Thorin, Mountain-king` + `Enchanted River's Grasp`):** Sting enters with hone counters for opponent's creatures, Dwalin adds another hone counter, Thorin attaches Sting and `Dwarven Mattock` to a Dwarf (computing damage from the Dwarf's post-hone, post-Mattock power), and removing abilities from Sting leaves its hone counter bonus intact.
2. **Graveyard inheritance + ability loss & regain (`Thranduil, the Elvenking` + `Enchanted River's Grasp` + `Galion, Elvenking's Butler` / linked Elf):** Thranduil inherits activated & mana abilities from Elf cards in your graveyard only; attaching and later removing `Enchanted River's Grasp` severs any linked exile created before ability loss (CR 607.5).
3. **Adventure exile vs fizzle (`An Unexpected Party // At the Door`, `Bilbo, Luckwearer // Burglar's Plot`, `Great Ugly-Looking Goblin // Clap! Snap!`):** Resolving an Adventure exiles it and enables casting the permanent face (including X Dwarves on `At the Door`, Amass Goblins 2 on `Clap! Snap!`, and `Burglar's Plot` with one departed target); fizzling `Burglar's Plot` when the two targets no longer share a card type sends it to graveyard with no Adventure cast permission.
4. **Flashback origin vs payment (`Moment of Glory`, `Plunder the Trollshaws`, `Tidings of War`):** Casting from graveyard via Flashback triggers the enhanced branch and exiles on any stack departure (including if countered by `Thranduil's Decree` or returned/redirected); casting from hand takes the base branch.
5. **CR 611.2e noncreature entry (`Supper for Spiders` + `Tom, Bert, and William` + `Down in the Valley` / `Thranduil, the Elvenking`):** Returning a dead legendary Elf via `Supper for Spiders` makes it a Legendary Artifact — Food (does NOT trigger `Thranduil, the Elvenking`'s "another legendary Elf enters" or any creature-ETB trigger, retains its abilities, and gains the Food sacrifice ability).
6. **CDA across zones and Layer 6 -> 7a grant (`Mirkwood Pathmaker` + `Beorn's Hospitality` + `Enchanted River's Grasp`):** `Mirkwood Pathmaker`'s land-count P/T applies in hand, graveyard, library, and battlefield; `Beorn's Hospitality` becomes a Bear creature whose P/T tracks land count dynamically after activation and drops to 0/0 if it later loses all abilities.
7. **Gift + spell return + casting lock (`Bilbo's Gambit` + `Radagast of Rhosgobel`):** Returning an opponent's spell with promised gift gives the opponent a Treasure before the return and locks both players out of casting spells for the turn, overriding Radagast's flash permission (CR 101.2: "can't" beats "can").
8. **Life-alternative exile play + taxes (`Inside Information` + `Gundabad Opportunist` + `Snowslope Hunter`):** `Inside Information` lets you play exiled opponent lands normally and cast spells paying life equal to mana value while still paying mandatory additional costs/taxes; `Gundabad Opportunist` and `Snowslope Hunter` grants persist through end of your next turn and expire cleanly thereafter.
