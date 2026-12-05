# MTG-712 Plan — FIN 2: Structured Choices

## Cohort scope

Part of the *Final Fantasy* (`FIN`) closure (MTG-708). Reconciled against `main` at `7ecaa35f17` (FIN 1, PR #787), `.lf/wave/coverage/review.jsonl`, `.lf/wave/coverage/targets/fin.tsv`, `.lf/wave/coverage/research/standard-2026-11/sets/fin.{md,jsonl}`, Scryfall Oracle text + first-printing metadata, and the Phase, Forge, and XMage engines.

All 48 cards in this cohort are FIN first printings (`reprint: false`), authored in `managym/cards/src/fin.rs` with directed behavior tests in `managym/cards/tests/cards/fin.rs` (`--test fin` root). Three new FIN tokens are added to `managym/cards/src/tokens.rs`:

- `token.knight_2_2_w` — 2/2 white Knight creature token (`tfin.10`, `a7758a0b-9e85-4b4a-bf1c-ffcc6761dbad`, first printing of a vanilla 2/2 white Knight token) for **Battle Menu**
- `token.wizard_0_1_b` — 0/1 black Wizard creature token with `"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent."` (`tfin.14`, `187fe54c-7d0c-4225-9d46-3affbead897d`) for **Cornered by Black Mages**
- `token.bird_2_2_g_landfall` — 2/2 green Bird creature token with `"Whenever a land you control enters, this token gets +1/+0 until end of turn."` (`tfin.16`, `1fbc471d-5948-47fc-b7cc-81cc13a4cd15`) for **Call the Mountain Chocobo**

Existing `token.hero`, `token.treasure`, and `token.food` are reused for **Aerith Rescue Mission**, **Namazu Trader**, **The Gold Saucer**, and **Ignis Scientia**. All creature, artifact, enchantment, and land subtypes across all 48 cards are already present in `managym/state/src/subtype.rs`.

---

## Cohort audit (48 cards)

Every card was checked against `managym/state/src/`, `managym/src/flow/`, `managym/src/agent/`, `managym/cards/src/fin.rs`, and `managym/cards/src/tokens.rs`.

### 1. Need a small shared primitive or unification (12) — built in Slices 1–7

- **Slice 1 (3, includes unification):**
  - **Memories Returning** (`fin.memories_returning`, `fin.63`, `a753abfc-35d3-4faf-ab35-3b51aa778174`, oid `6cdc6548-cb32-437f-850a-9002542ad3d5`) — nested `Effect::Reveal` + `SelectCards` + `OpponentChoosesRevealed` over a single 5-card revealed library pool + Flashback `{7}{U}{U}`; requires unified library-pool visibility and public-reveal propagation on `Decision::SelectCards`.
  - **Choco, Seeker of Paradise** (`fin.choco_seeker_of_paradise`, `fin.215`, `409c305a-52dc-4538-8e72-efcd568eaf49`, oid `7979bf83-5091-4e62-8885-ca1833a97306`) — `Attacks { per: Per::Batch }` (`TriggeringAmount`), two-stage private `SelectCards` (`LibraryTop(TriggeringAmount)` 0..=1 unrevealed to hand, then `Unselected` 0..=N lands tapped, rest graveyard) + landfall `+1/+0`; requires nested library `SelectCards` visibility (`from: None`) for the chooser while remaining hidden from the opponent.
  - **Delivery Moogle** (`fin.delivery_moogle`, `fin.15`, `f58840dc-c641-4092-8b67-9c0d449af715`, oid `60043b87-6008-4cfa-9d8f-6ee6e3f70766`) — Flying; ETB resolution choice between graveyard-only search (`min: 1` per CR 701.23b public-zone search, no shuffle, no `LibrarySearched`) and library-then-graveyard-fallback search (`min: 0` per CR 701.23b hidden-zone search, emits `LibrarySearched`, shuffles library even on graveyard fallback or fail-to-find).
- **Slice 2 (1):**
  - **Opera Love Song** (`fin.opera_love_song`, `fin.147`, `0343916d-1b65-4e95-aef1-e72dbcebf0c4`, oid `22f259b3-9de1-44a1-a89d-f2f1b1249d4d`) — `PlayDuration::UntilYourNextEndStep` expiring at the beginning of the permitted player's next end step (CR 500.4, CR 513.1), plus mode 2 (`one or two target creatures each get +2/+0 until end of turn`).
- **Slice 3 (1):**
  - **The Gold Saucer** (`fin.the_gold_saucer`, `fin.279`, `5363c881-443d-43df-afd8-f81e1a1741a2`, oid `93e38650-ce22-4ab9-b79d-cc7b6477c075`) — `Effect::FlipCoin` + `GameEvent::CoinFlipped` (CR 705), plus `{T}: Add {C}` and `{3}, {T}, Sacrifice two artifacts: Draw a card`.
- **Slice 4 (1):**
  - **Zodiark, Umbral God** (`fin.zodiark_umbral_god`, `fin.128`, `9ba292d5-5139-42ea-950d-0a638445277f`, oid `f1190fb9-72a2-48f8-bc2d-61240f1e9119`) — `Effect::EachPlayerChooses { per_chooser: true, .. }` evaluating `floor(non-God creatures / 2)` per chooser in APNAP order before one simultaneous sacrifice batch, plus `Sacrificed { subject: another(creature) }` -> `+1/+1` counter.
- **Slice 5 (1):**
  - **Swallowed by Leviathan** (`fin.swallowed_by_leviathan`, `fin.79`, `2270642d-fe2a-4265-aff0-a24a43ebe0a1`, oid `1a8185ed-636b-49ad-bf24-2ab02c7fb91e`) — `Effect::CounterUnlessPays { x: Some(graveyard_count), .. }` evaluated after `Surveil { count: 2 }` completes.
- **Slice 6 (3, includes unification):**
  - **Garnet, Princess of Alexandria** (`fin.garnet_princess_of_alexandria`, `fin.222`, `b883df14-8d7b-4f6a-9a6a-2f71f5b6ddda`, oid `8c709873-84b5-46c2-bb29-85b041a6df88`) — multi-permanent `Effect::RemoveCounters` (`chosen: Some(CounterKind::Lore)`) + `EffectValue::CountersRemovedThisWay` over `SelectCards` of Sagas you control with lore counters.
  - **Stiltzkin, Moogle Merchant** (`fin.stiltzkin_moogle_merchant`, `fin.34`, `06a972a4-0c1b-4f12-a5a5-fdea47c4cd35`, oid `958c2a27-9fb1-42b4-a0ef-296584763a98`) — `Effect::GainControl` unified onto `frame.moved` (`Condition::Moved`) recording permanents whose controller actually changed to the target opponent.
  - **Elixir** (`fin.elixir`, `fin.256`, `a4b05d37-df62-475c-8371-735ed2fa1b05`, oid `3e978db3-77ef-4b93-8f8f-e414e27254bd`) — `EventBinding::Shuffle` unified onto `frame.moved` so `EffectValue::Objects { of: Moved, in_zone: Some(ZoneType::Library) }` counts exact nonland cards shuffled into library (still shuffling on 0).
- **Slice 7 (2):**
  - **Qutrub Forayer** (`fin.qutrub_forayer`, `fin.112`, `7475ecf6-23f5-45af-9ef0-ac7923bbc9cb`, oid `500ccb61-83b0-4b1f-ada6-65850ed5a825`) — `CardPredicate.dealt_damage_this_turn: bool` for mode 1 (`Destroy target creature that was dealt damage this turn`) plus existing `TargetsTogether::SameGraveyard` for mode 2.
  - **Light of Judgment** (`fin.light_of_judgment`, `fin.144`, `98bb716d-ca66-445f-9cb3-0fc656c8ebff`, oid `932177b8-70f8-4908-a48f-fe03204daddc`) — `ObjectSelector::AttachedTo(Box<ObjectSelector>)` for untargeted `SelectCards` (`0..=1` Equipment attached to target creature) -> `Effect::Destroy`.

### 2. Compose directly from today's native rules types (36) — built in Slices 8–9

- **Slice 8 (17 — W/U/B + RW/UB + 2 tokens):**
  - **Aerith Rescue Mission** (`fin.aerith_rescue_mission`, `fin.5`, `3123d16c-e1e6-4659-a7a3-2ec6efc6bf08`, oid `14c3e48b-4c4e-4787-8c50-0e3aee19aa23`) — `Modal` mode 1: 3 `token.hero`; mode 2: `TargetClause(up_to(3, creature))` -> `Tap(Targets)` then `SelectCards(ClauseTarget(0), min=1, max=1)` -> `PutCounters(Selected, Stun, 1)`.
  - **Ambrosia Whiteheart** (`fin.ambrosia_whiteheart`, `fin.6`, `f2596767-7d19-4110-86ed-3cfc93ac7483`, oid `2bcc9f11-5b12-433e-9680-0f4b18aa521c`) — `Flash`, ETB `SelectCards(each_other_you_control(default), 0..=1)` -> `return_to_hand(Selected)`, landfall `+1/+0` until EOT.
  - **Ashe, Princess of Dalmasca** (`fin.ashe_princess_of_dalmasca`, `fin.7`, `ffe0596f-ef99-4862-9386-0fe455259995`, oid `db75577d-1001-4088-999f-40684218a07f`) — attack trigger `Effect::look_at_top(5, Artifact, 0, 1, return_to_hand(Selected), LibraryEnd::BottomRandom)`.
  - **Battle Menu** (`fin.battle_menu`, `fin.9`, `240e1466-bd02-423d-b829-234dcd2bfab2`, oid `8af57b80-bbc6-47ce-83f6-34ae8e2f5bd5`) — 4-mode `Modal`: `create_tokens("token.knight_2_2_w", 1)`, `+0/+4` target creature, destroy target creature with `min_power: Some(4)`, gain 4 life.
  - **Magitek Infantry** (`fin.magitek_infantry`, `fin.25`, `b64dc6d7-dd01-4e66-9099-4c90865448df`, oid `563992ff-6fdf-45a0-afc2-7c73c2ec6f74`) — static `+1/+0` while `each_other_you_control(Artifact).count() >= 1`; `{2}{W}`: `search_library(named "Magitek Infantry", 1, [put_onto_battlefield(Selected, true)])`.
  - **Phoenix Down** (`fin.phoenix_down`, `fin.29`, `62e299b0-9ef6-49d3-aa79-384325fed89e`, oid `8cc7e418-cc5e-4aef-9757-874223fccd74`) — two activated abilities sharing `{1}{W}, {T}, Exile this artifact` (same CR 700.2a pattern as `khm.koma_cosmos_serpent`, safe with no usage cap since it exiles itself): return target creature card with `max_mana_value: Some(4)` from your graveyard tapped; exile target permanent with `subtypes_any: [Skeleton, Spirit, Zombie]`.
  - **Combat Tutorial** (`fin.combat_tutorial`, `fin.48`, `ec195607-ac30-4931-acfd-f9d8ac8b047f`, oid `2a483d95-ff99-40b4-9071-6e78585090d5`) — two independent `TargetClause`s: `one(player)` draws 2; `up_to(1, creature_you_control)` gets `+1/+1` counter.
  - **Il Mheg Pixie** (`fin.il_mheg_pixie`, `fin.57`, `ae612312-3a8e-495f-8730-deaaf7505ca1`, oid `c2c47e13-b581-41a8-a4af-542557a6249a`) — `Flying`, attack trigger `Surveil { count: 1 }`.
  - **Rook Turret** (`fin.rook_turret`, `fin.69`, `4572884d-0c0e-41e7-b219-f76b95fdbd01`, oid `c5a6d752-9975-4059-8552-55c6ffb3ab68`) — `Flying`, `when_enters(another_you_control(Artifact))` -> `choose_one([ [draw_cards(1), If(CardsDrawnThisWay >= 1, [discard()])], [] ])`.
  - **Cornered by Black Mages** (`fin.cornered_by_black_mages`, `fin.93`, `688fcf8a-0a44-416a-8086-83acf9a6fe69`, oid `68a58e0b-1506-492e-8ca3-016e520c10ba`) — `ForPlayer(Target(opponent), [sacrifice(creature)])` then `create_tokens("token.wizard_0_1_b", 1)`.
  - **Fight On!** (`fin.fight_on`, `fin.100`, `e1b0739a-dcc4-4034-96d7-69e551b2f36b`, oid `4ab42daa-8726-4973-947d-1d6c32f0ba61`) — `TargetClause(up_to(2, graveyard_card_you_own(creature)))` -> `return_to_hand(Targets)`.
  - **Gaius van Baelsar** (`fin.gaius_van_baelsar`, `fin.102`, `a4ee8ba5-6a79-4652-b2a4-a3dae804bc28`, oid `86d2a45a-e452-4241-8ab4-28a2bb808ffa`) — ETB `TriggerModes`: `each_player_sacrifices` for creature token / nontoken creature / enchantment.
  - **Namazu Trader** (`fin.namazu_trader`, `fin.107`, `f9d25b34-990d-416c-aef7-1b5a73f19dd4`, oid `3d01c351-6dbd-4d63-9843-3aa1a3c039a6`) — ETB lose 1 life + Treasure token; attack trigger `may_sacrifice(Artifact|Creature, another=true)` -> `if_you_do([Surveil { count: 2 }])`.
  - **Poison the Waters** (`fin.poison_the_waters`, `fin.111`, `ff2bafe7-4d0f-464d-b7ba-55a54366fc68`, oid `2c9bf40b-ddcb-4f46-a81e-56b91dfc784f`) — `Modal`: all creatures `-1/-1` until EOT; `RevealHandDiscardChosen(player, Artifact|Creature, optional=false)`.
  - **Resentful Revelation** (`fin.resentful_revelation`, `fin.114`, `945006ea-c6a1-4ee5-abb2-387c2b6d3123`, oid `71d6aa12-4888-458d-9dc8-9954b247a246`) — `SelectCards(LibraryTop(3), 1..=1, [put_in_hand_unrevealed(Selected), move_to(Unselected, Graveyard)])` + `StaticAbility::Flashback("{6}{B}")`.
  - **Giott, King of the Dwarves** (`fin.giott_king_of_the_dwarves`, `fin.223`, `6a7784de-a10d-4ce6-98a5-aaf3e85773b6`, oid `c629fa91-e13c-494b-a95f-a91b7c52035a`) — `DoubleStrike`, single ETB trigger `TriggerSubject::ThisOr(another_you_control(Dwarf | Equipment))` -> `may_discard(1, [draw_cards(1)])` (triggers once even for a Dwarf Equipment).
  - **Locke Cole** (`fin.locke_cole`, `fin.234`, `572feb8c-6976-40a8-8a34-b4db836cca56`, oid `bdcb7aed-3595-4c7e-b9da-543e92de919a`) — `Deathtouch`, `Lifelink`, `DealsCombatDamage(This, Some(AnyPlayer), Object)` -> `draw_cards(1)` then `discard()`.
- **Slice 9 (19 — R/G/RG/GU/Artifact/Land + 1 token + handoff checks):**
  - **Call the Mountain Chocobo** (`fin.call_the_mountain_chocobo`, `fin.131`, `b2e1986c-2852-4843-bdc4-eddb727ba3d4`, oid `a0dd3eb4-f6f1-4bfb-935c-032dd5af3811`) — `search_library(subtype("Mountain"), 1, [return_to_hand(Selected)])` + `create_tokens("token.bird_2_2_g_landfall", 1)` + `Flashback("{5}{R}")`.
  - **Gilgamesh, Master-at-Arms** (`fin.gilgamesh_master_at_arms`, `fin.139`, `1eb81329-fb7a-4347-b96c-9960a5c48e87`, oid `c9432e87-38f6-4889-8f07-ae7cd045e532`) — `AnyOf([Enters(This), Attacks(This)])`: `SelectCards(LibraryTop(6), Equipment, 0..=6)` -> `put_onto_battlefield(Selected, false)`, `If(Moved in Battlefield >= 1, [Remember(Moved), WhenYouDo([If(Samurai >= 1, [SelectCards(Remembered, Equipment, 0..=1, [Attach(Selected, chosen(Samurai))])])])])`, then `put_in_library(Unselected, BottomRandom)`.
  - **Random Encounter** (`fin.random_encounter`, `fin.150`, `3618e283-2df9-4eb9-97b0-96b55ee31cc0`, oid `324493fc-a205-4177-aa94-cf4672844c81`) — `ShuffleLibrary`, `MillCards(4)`, `put_onto_battlefield(CardsThisWay.matching(creature), false)`, `indefinitely(Moved, AddKeywords(Haste))`, `at_next_end_step(Moved, [return_to_hand(Remembered)])` + `Flashback("{6}{R}{R}")`.
  - **Sandworm** (`fin.sandworm`, `fin.155`, `a6e021da-2397-4ad3-a07b-65c701df531a`, oid `e92185f8-579c-4645-9cb8-ef5deb9eebc8`) — `Haste`, ETB `TargetClause(one(Land))` -> `destroy(ClauseTarget(0))`, `ForPlayer(TargetController, [choose_one([ [search_library(basic_land, 1, [put_onto_battlefield(Selected, true)])], [] ])])` (so declining skips search & shuffle).
  - **Suplex** (`fin.suplex`, `fin.164`, `f61693a2-7042-44e0-85ba-9bf12ab94e7e`, oid `2d1bbeda-2e81-4aaa-9494-094ec3dd6c3b`) — `Modal`: 3 damage to target creature + `ExileIfWouldDie` until EOT; exile target artifact.
  - **Clash of the Eikons** (`fin.clash_of_the_eikons`, `fin.180`, `75c18134-f517-4a68-8640-0426b3cd4f6c`, oid `b1c38b70-575d-4d87-bc50-0b77b48ee823`) — `Modal { min: 1, up_to: Some(3) }`: fight (`ClauseTarget(0)` vs `ClauseTarget(1)`), remove 1 lore counter from target Saga you control, put 1 lore counter on target Saga you control.
  - **Coliseum Behemoth** (`fin.coliseum_behemoth`, `fin.181`, `900206f1-7dd6-4db9-a430-73e560fd196b`, oid `076cf4f1-b3d4-4175-b976-938ad851cc0e`) — `Trample`, ETB `TriggerModes`: destroy target artifact or enchantment; draw a card.
  - **Commune with Beavers** (`fin.commune_with_beavers`, `fin.182`, `784287c2-43c5-4210-93ae-cdd33b9acb1b`, oid `9108fffb-90f4-444e-8d3e-46a3d4ff3681`) — `look_at_top(3, Artifact|Creature|Land, 0, 1, return_to_hand(Selected), LibraryEnd::Bottom)` (ordered bottom via `Decision::OrderLibrary`).
  - **Prishe's Wanderings** (`fin.prishes_wanderings`, `fin.193`, `d6e1dee0-e2cd-4899-a3ea-7d0df717c9ab`, oid `bc92988c-d628-45ea-8606-516a1211cef3`) — `search_library(basic_land | Town, 1, [put_onto_battlefield(Selected, true)])` followed directly by `WhenYouDo([put_counters(Target(creature_you_control), PlusOnePlusOne, 1)])` (triggers even on fail-to-find or empty library).
  - **Reach the Horizon** (`fin.reach_the_horizon`, `fin.195`, `c25960e0-5779-4e20-89f3-03950ad9d91c`, oid `14bc29ee-4f84-4e62-8ede-5741b99414c9`) — `search_distinct_names(basic_land | Town, 2, [put_onto_battlefield(Selected, true)])`.
  - **Rydia's Return** (`fin.rydias_return`, `fin.198`, `40a06165-2835-4610-86a1-7f684992fcf2`, oid `0d007479-c5e8-4aa1-b53e-fa962783deee`) — `Modal`: creatures you control `+3/+3` until EOT; return up to two target permanent cards from your graveyard to your hand.
  - **Sazh Katzroy** (`fin.sazh_katzroy`, `fin.199`, `1e2a3566-1390-457e-8077-d776a8671319`, oid `0e5b40dc-debf-48a1-8398-5ea00b5a5166`) — ETB optional search (`choose_one([ [search_library(Bird | basic_land, 1, [return_to_hand(Selected)])], [] ])`); attack trigger `TargetClause(one(creature))` -> `put_counters(ClauseTarget(0), PlusOnePlusOne, 1)` then `put_counters(ClauseTarget(0), PlusOnePlusOne, ClauseTarget(0).property(Counters(PlusOnePlusOne), Sum))`.
  - **Town Greeter** (`fin.town_greeter`, `fin.209`, `49cd4efa-4df4-4257-9a42-60330f7781e2`, oid `9dc61ef6-da22-42a8-b348-dfd5722deadf`) — ETB `MillCards(4)` -> `SelectCards(CardsThisWay, Land, 0..=1, [return_to_hand(Selected), If(Objects { of: Moved.matching(Town), in_zone: Some(Hand) } >= 1, [gain_life(2)])])`.
  - **Gladiolus Amicitia** (`fin.gladiolus_amicitia`, `fin.224`, `442957fc-045d-4db6-b82a-445f172d23e4`, oid `fb5a05d1-baa5-459d-a2e5-438f4a60b82f`) — ETB `search_library(Land, 1, [put_onto_battlefield(Selected, true)])`; landfall `another_target(creature_you_control)` -> `+2/+2` + `Trample` until EOT.
  - **Ignis Scientia** (`fin.ignis_scientia`, `fin.227`, `ab4f9721-5b2c-4371-98a5-3f6714265e57`, oid `23320d55-80cb-4da3-a53c-8c75abdc8c8f`) — ETB `look_at_top(6, Land, 0, 1, put_onto_battlefield(Selected, true), LibraryEnd::BottomRandom)`; `{1}{G}{U}, {T}`: `exile(Target(graveyard_card))` + `If(TargetCardExiled(creature), [create_tokens("token.food", 1)])`.
  - **Lunatic Pandora** (`fin.lunatic_pandora`, `fin.262`, `d6e1e3e7-20d4-42cb-ad22-60356b9e8fdc`, oid `34c65c7f-33ab-4f91-84ce-d0c8f4fc5832`) — `{2}, {T}`: `Surveil { count: 1 }`; `{6}, {T}, Sacrifice this`: `destroy(Target(nonland permanent))`.
  - **The Regalia** (`fin.the_regalia`, `fin.267`, `dc420e79-c483-474f-97cd-e9c6a636c306`, oid `27a7610e-acbe-4a2b-9f61-81b383eb20a5`) — `Haste`, `Crew 1`, attack trigger `RevealUntil(Land, [put_onto_battlefield(Selected, true), put_in_library(Unselected, BottomRandom)])`.
  - **World Map** (`fin.world_map`, `fin.270`, `70d9ab99-ec8a-402e-ba1d-ffa6c4c84a3f`, oid `51d4f95e-aad2-4e5f-9f15-a68bbdf9ab3e`) — `{1}, {T}, Sacrifice this`: search basic land to hand; `{3}, {T}, Sacrifice this`: search any land to hand.
  - **Eden, Seat of the Sanctum** (`fin.eden_seat_of_the_sanctum`, `fin.277`, `e28eac1e-adc7-4f8d-b206-bef09ba07d38`, oid `84856b92-5ce8-47f3-9a1c-78d6a3e26aca`) — `{T}: Add {C}`; `{5}, {T}`: `MillCards(2)` then `OptionalPayment { cost: source(Sacrificed), if_paid: [WhenYouDo([TargetClause(another(graveyard_card_you_own(permanent)), [return_to_hand(ClauseTarget(0))])])], if_declined: [] }`.

### 3. Waiting on an authority another Task owns (0)

None. Every card in MTG-712 builds on today's engine plus Slices 1–7.

---

## Shared mechanisms

### 1. Unified library-pool `SelectCards` visibility and public-reveal propagation (CR 401.2, CR 701.20a, CR 701.23a–b)

- **Owner:** `managym/src/flow/decision.rs` (`Decision::SelectCards { public: bool, .. }`, `Decision::publicly_revealed`, `Decision::revealed_objects`, `Decision::library_inspection`), `managym/src/flow/resolution.rs` (`EffectFrame.this_way_revealed: bool`, `Effect::Reveal`, `Effect::SelectCards`, `Effect::OpponentChoosesRevealed`), `managym/src/agent/observation.rs` (`visit_visible_cards`), `managym/src/flow/selection_sampling.rs` (`VisibleObjects::read_library`), and `managym/src/flow/interchangeable.rs`.
- **Unification:** Today, library cards inside `Decision::SelectCards` are projected by an ad-hoc `from: Some(SelectionDomain::LibraryTop(_))` branch in `observation.rs:3501`, which silently omits library `pool` cards whenever a nested `SelectCards` runs on `ObjectSelector::Unselected` or `ObjectSelector::CardsThisWay` (`from: None`, as in **Choco, Seeker of Paradise** and **Memories Returning**). Unify library-pool visibility onto `Decision` itself (`publicly_revealed()` returns `pool` when `SelectCards { public: true, .. }`, `revealed_objects()` includes library cards in `SelectCards.pool`, and `observation.rs` deletes the special-case `LibraryTop` match arm so `decision.revealed_objects()` and `visible.public()` are the single authority). Also guard `Effect::OpponentChoosesRevealed` against re-emitting duplicate `GameEvent::CardRevealed` events when `frame.selected_revealed` is already true.
- **Wire & observation shape:** `Decision::SelectCards.public` is internal continuation state (`#[serde(skip_serializing_if = "std::ops::Not::not")]`, serialized into `continuation.rs` / `record_vocabulary.rs` if present, zero new v11 columns, zero pinned-pilot drift). Private nested library pools (Choco) appear only to `decision.player()` (and players sharing info); publicly revealed pools (Memories Returning) appear to both players via `visible.public()` and remain pinned through `selection_sampling.rs` and search forks.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/effects/search_library.rs` (`allows_hidden_zone_partial_find` line 393 enforces CR 701.23b hidden-zone-only fail-to-find; `search_participants` line 654 handles `source_zones: &[Zone]`); no single-pool alternating `MemoriesReturning` decision primitive found in `crates/engine/src/game/effects/`.
  - **Forge:** `forge-gui/res/cardsfolder/m/memories_returning.txt` chains 4 `DB$ Dig` sub-abilities with `Reveal$ True | DestinationZone2$ Library | LibraryPosition2$ 0 | SkipReorder$ True`; `c/choco_seeker_of_paradise.txt` chains 2 `DB$ Dig` sub-abilities tracking `Y = X - Remembered$Amount`; `d/delivery_moogle.txt` uses `ChangeZoneEffect.java` `OriginAlternative` (lines 973–995) prompting per zone and shuffling only if `Library` was searched.
  - **XMage:** `Mage.Sets/src/mage/cards/m/MemoriesReturning.java` (`MemoriesReturningEffect` lines 65–129 keeps one `Cards` pool with `cards.retainZone(Zone.LIBRARY, game)` and handles 0–4 card libraries cleanly); `c/ChocoSeekerOfParadise.java` (lines 83–105 retain one `Cards` pool across hand-pick and land-pick); `Mage/src/main/java/mage/abilities/effects/common/search/SearchLibraryGraveyardPutInHandEffect.java` (lines 518–546) sequentially offers library search (setting `needShuffle = true`) then graveyard fallback if nothing found.
- **Choice for managym:** Compose **Memories Returning** from `Effect::Reveal` + nested `SelectCards` + `OpponentChoosesRevealed` and **Choco, Seeker of Paradise** from nested `SelectCards` (zero new `Effect` or `Decision` variants), while fixing the shared `Decision::SelectCards` library-pool visibility and public-reveal propagation. Compose **Delivery Moogle** as a resolution `Effect::choose_one` mirroring XMage's sequential search without complicating `SelectionDomain` with mixed hidden/public zones: mode 0 searches graveyard only (`min: 1` per CR 701.23b public-zone search, no `LibrarySearched`, no shuffle); mode 1 searches library (`min: 0`, emits `LibrarySearched`) with graveyard fallback on decline (`min: 0`, CR 701.23b allows fail-to-find because a hidden zone was searched) and always shuffles library. Action width stays bounded by pool size (<= 5 for Memories Returning, <= attacking Birds for Choco, <= library/graveyard matches for Delivery Moogle).
- **Affected workload:** `visit_visible_cards` and `selection_sampling.rs` on mid-resolution library selections (O(pool size), typically <= 6). Linked stress shape: [`choco-bird-flock-and-memories-pool`](#stress-shapes).
- **Directed Rust tests:**
  - `fin::memories_returning_alternates_revealed_picks_handles_short_libraries_and_forks_cleanly` — 5-card revealed pool stays visible to both seats across all 4 picks (and flashback `{7}{U}{U}`), opponent's 2 picks go to bottom in exact order, short libraries (0, 1, 2, 3, 4 cards) match XMage `MemoriesReturningEffect` termination, and forking midway preserves exact remaining pool and replay identity.
  - `fin::choco_counts_attacking_birds_separates_hand_and_lands_and_preserves_privacy` — attacking with 3 Birds inspects top 3 privately (hidden from opponent in `Observation::for_player` and `sample_world`), taking 1 unrevealed to hand then putting 1 of 2 remaining lands onto battlefield tapped (triggering Choco's landfall `+1/+0`) and milling the last to graveyard; declining hand pick still offers all 3 for lands.
  - `fin::delivery_moogle_separates_graveyard_only_from_library_and_graveyard_search` — graveyard-only branch retrieves MV <= 2 artifact without shuffling known library order or triggering Wan Shi Tong (`LibrarySearched`); library branch triggers `LibrarySearched`, allows library pick OR declining library to fall back to graveyard OR failing to find, and always shuffles; rejects MV >= 3 artifacts.

### 2. End-step play permission expiry: `PlayDuration::UntilYourNextEndStep` (CR 500.4, CR 513.1, CR 611.2a, CR 608.2g)

- **Owner:** `managym/state/src/permission.rs` (`PlayDuration::UntilYourNextEndStep`), `managym/src/flow/cast_permission.rs` (`expire_end_step_cast_grants(active: PlayerId)`), `managym/src/flow/tick.rs` (`on_step_start(StepKind::End)`), `managym/src/agent/play_grant.rs` (`CastPermissionData.until_your_next_end_step`, `PlayGrantExtension.until_your_next_end_step`), `managym/src/agent/ability_description.rs`, `managym/src/agent/record_vocabulary.rs`, `managym/src/agent/continuation.rs`, `managym/cards/tests/cards/observability.rs`, and `manabot/semantic/text_observation.py`.
- **Wire & observation shape:** Append `until_your_next_end_step: bool` (`#[serde(skip_serializing_if = "std::ops::Not::not")]`) to `CastPermissionData` and `PlayGrantExtension` (and update `protocol/*.schema.json` if `CastPermissionData` is in the experience schema; verify with `cargo test --test conformance_tests`). Existing grants omit the field, preserving exact historical token streams and zero pinned-pilot drift; no new fixed v11 columns.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/turns.rs` (line 5946) and `crates/engine/src/game/layers.rs` (`prune_until_next_end_step_effects` line 498, `prune_end_step_casting_permissions` line 977) prune `"until your next end step"` grants at the **beginning** of `Phase::End` for `active_player`, before `hold_step_beginning_triggers` (CR 500.4 + CR 513.1).
  - **Forge:** `forge-gui/res/cardsfolder/o/opera_love_song.txt` (`Duration$ UntilYourNextEndStep`) and `forge-game/src/main/java/forge/game/phase/PhaseHandler.java` (lines 446–453: `case END_OF_TURN` calls `game.getEndOfTurn().executeUntil(active)` before `executeAt()`).
  - **XMage:** `Mage.Sets/src/mage/cards/o/OperaLoveSong.java` (`ExileTopXMayPlayUntilEffect(2, Duration.UntilYourNextEndStep)`), `EndStep.java` (line 36 calls `removeBoESEffects`), `ContinuousEffectsList.java` (lines 74–95), `ContinuousEffectImpl.java` (lines 272–274 `isYourNextEndStep`), and `Mage.Tests/src/test/java/org/mage/test/cards/continuous/UntilNextEndStepTest.java` (8 tests: `testSameTurnTrue`, `testSameTurnFalse`, `testNextTurnTrue`, `testNextTurnFalse`, `testTurnCycleTrue`, `testTurnCycleFalse`, `testOpponentTurnTrue`, `testOpponentTurnFalse`).
- **Choice for managym:** Call `self.expire_end_step_cast_grants(active)` inside `tick.rs::on_step_start` at `StepKind::End`, strictly before emitting `StepStarted { End }` and queuing end-step triggers (CR 500.4). Because grants created *during* your end step arrive after `on_step_start(StepKind::End)` has already run, they naturally survive until the *next* `on_step_start(StepKind::End)` where `active == grant.player` — covering both your next turn's end step AND an additional end step from **Y'shtola Rhul** with zero extra fields on `PlayGrant` and zero `size_of::<GameState>()` growth!
- **Affected workload:** `on_step_start(StepKind::End)` linear retain over active `cast_permissions.grants` (typically 0–4 grants). Linked stress shape: [`opera-love-song-exile-grants-and-end-steps`](#stress-shapes).
- **Directed Rust test:** `fin::opera_love_song_exile_permission_follows_next_end_step_and_yshtola_extra_end_step` — reproduces all 8 timing windows of XMage's `UntilNextEndStepTest` (cast in own Main 1 -> playable in Main 2, expired at own End Step; cast in own End Step -> playable through opponent's turn and own next Main, expired at own next End Step; cast on opponent's turn -> playable on own turn, expired at own End Step), verifies cross-card interaction with FIN 1's **Y'shtola Rhul** (exiled in End Step 1 expires at beginning of Y'shtola's additional End Step 2), and checks mode 2 (`1..=2` creature targets `+2/+0`).

### 3. Coin flips (CR 705.1–705.4)

- **Owner:** `managym/state/src/ability.rs` (`Effect::FlipCoin { on_win: Vec<Effect>, on_lose: Vec<Effect> }`), `managym/state/src/events.rs` (`GameEvent::CoinFlipped { player: PlayerId, won: bool }`), `managym/src/flow/resolution.rs` (`Game::flip_coin`), `managym/src/agent/{ability_description.rs, effect_execution.rs, public_facts.rs, observation.rs, record_vocabulary.rs}`, `managym/src/flow/interchangeable.rs`, `managym/cards/tests/cards/observability.rs`, and `managym/tests/support/`.
- **Wire & observation shape:** `Effect::FlipCoin` serializes into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witness bound to `fin.the_gold_saucer`). `GameEvent::CoinFlipped { player, won }` emits through the existing event stream and `effect_execution.rs` (recording the outcome for replay/presentation). No new `ActionSpaceKind`, no new v11 columns, zero pinned-pilot drift, and zero `size_of::<GameState>()` growth (any test/debug coin override lives in a cold `Option<VecDeque<bool>>` on `Game` or test-only seed helper — better: a tiny `Option<Box<VecDeque<bool>>>` or RNG-driven test harness + `#[cfg(test)]` / `state_edit` hook so production `GameState` stays compact and search forks copy cleanly!).
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/effects/flip_coin.rs` (`FlipSet` lines 50–80, `flip_through_replacement` line 92, tests `flip_coin_emits_event` line 795 and `flip_coin_with_branches_resolves_one` line 817) draws from the game's deterministic `rng` without adding a redundant heads/tails call prompt, emits `GameEvent::CoinFlipped`, and supports CR 705.3 forced-win overrides (for future FIN card *Edgar, King of Figaro*).
  - **Forge:** `forge-gui/res/cardsfolder/t/the_gold_saucer.txt` (`A:AB$ FlipCoin | Cost$ 2 T | WinSubAbility$ DBToken`) and `forge-game/src/main/java/forge/game/ability/effects/FlipCoinEffect.java` (lines 47–100) emits `GameEventFlipCoin` and runs `WinSubAbility` / `LoseSubAbility`.
  - **XMage:** `Mage.Sets/src/mage/cards/t/TheGoldSaucer.java` (`FlipCoinEffect`), `Mage/src/main/java/mage/abilities/effects/common/FlipCoinEffect.java` (lines 60–75), `Mage.Tests/src/test/java/org/mage/test/cards/flipcoin/FlipCoinTest.java` (`test_RandomResult`, `test_StrictMode_MustWorkWithResultSetup`), and `Mage.Tests/src/test/java/org/mage/test/cards/single/fin/EdgarKingOfFigaroTest.java`.
- **Choice for managym:** Per CR 705.1, calling heads vs tails on a win/lose flip is strictly symmetric when no effect cares about heads vs tails, so `Game::flip_coin` draws 1 fair bit from `self.state.rng_mut()` (matching `Effect::SelectCards { random: true }` and `shuffle_library`), avoiding a pointless 2x branching decision under RL/self-play while preserving deterministic replay and exact fork isolation. Emitting `GameEvent::CoinFlipped { player, won }` and centralizing coin flips in `Game::flip_coin` gives future coin-flip triggers and CR 705.3 / Krark's Thumb replacements one single authority. Expose a small `forced_coin_flips: VecDeque<bool>` test/fixture override (or deterministic RNG helper + `Game::push_coin_flip_result` in test support, cleared/cloned cleanly) so tests exercise both win and loss deterministically without magic seeds.
- **Affected workload:** O(1) RNG draw on coin-flip resolution only; zero cost on games without coin flips. Linked stress shape: none (O(1) constant work per activation).
- **Directed Rust test:** `fin::the_gold_saucer_flips_for_treasure_sacrifices_two_artifacts_and_replays_deterministically` — mirrors XMage `FlipCoinTest`: winning flip creates a Treasure token and emits `CoinFlipped { won: true }`; losing flip creates no token and emits `CoinFlipped { won: false }`; identical seeds / forked games produce identical flip outcomes; `{3}, {T}, Sacrifice two artifacts` requires 2 artifacts (can sacrifice two Treasures) and draws 1 card; cannot activate with only 1 artifact.

### 4. Per-chooser simultaneous selection bounds in `EachPlayerChooses` (CR 101.4, CR 701.21a, CR 107.1a)

- **Owner:** `managym/state/src/ability.rs` (`Effect::EachPlayerChooses { per_chooser: bool, .. }`), `managym/src/flow/decision.rs` (`SelectionWalk { min: EffectValue, max: Option<EffectValue>, per_chooser: bool, .. }`, `walk_selection`), `managym/src/flow/resolution.rs` (line 3848), `managym/src/agent/{ability_description.rs, record_vocabulary.rs}`, and `managym/cards/tests/cards/observability.rs`.
- **Wire & observation shape:** Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub per_chooser: bool` to `Effect::EachPlayerChooses`. Every existing `EachPlayerChooses` card omits `per_chooser`, keeping identical serialized tokens and zero pinned-pilot drift. `SelectionWalk` is already `Box<SelectionWalk>` inside `Decision::SelectCards`, so storing `EffectValue` bounds adds zero bytes to `Decision` or `GameState`.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/effects/sacrifice.rs` (`player_scope_all_sacrifice_iterates_each_player` line 2090; dynamic zero-count no-op line 1080) evaluates each player's sacrifice count independently.
  - **Forge:** `forge-gui/res/cardsfolder/z/zodiark_umbral_god.txt` (`DB$ RepeatEach | RepeatPlayers$ Player` with `SVar:Y:Count$Valid Creature.nonGod+RememberedPlayerCtrl/HalfDown`).
  - **XMage:** `Mage.Sets/src/mage/cards/z/ZodiarkUmbralGod.java` (`ZodiarkUmbralGodEffect` lines 94–125) collects each player's `floor(nonGodCount / 2)` choices sequentially in APNAP order into a shared `Set<Permanent>` and then sacrifices them together.
- **Choice for managym:** Keep the existing CR 101.4 APNAP sequential-choice -> single-simultaneous-`Sacrifice` flow in `walk_selection`, and when `per_chooser` is true, evaluate `walk.min` and `walk.max` inside `walk_selection` with `player` as the evaluating controller (`GameValueEnv::resolving` with `controller = player`) right before opening that player's `Decision::SelectCards`. Each player picks sequentially (`N` choices per pick, never `C(N, N/2)` subset expansion), players with 0 or 1 non-God creature auto-skip (`min = max = 0`), and all chosen creatures are sacrificed in one simultaneous batch so Zodiark sees every sacrifice!
- **Affected workload:** `walk_selection` and simultaneous `Sacrifice` trigger matching on boards with many creatures. Linked stress shape: [`zodiark-large-board-half-sacrifice`](#stress-shapes).
- **Directed Rust test:** `fin::zodiark_sacrifices_half_rounded_down_per_player_simultaneously_and_grows_per_creature` — tests asymmetric boards (e.g., AP has 5 non-God creatures + Zodiark -> chooses 2; NAP has 3 non-God creatures + a God -> chooses 1; 1 non-God creature -> chooses 0), verifies AP chooses before NAP, all 3 sacrifices occur simultaneously, Zodiark gets 3 `+1/+1` counters (ignoring Gods and never counting itself if sacrificed), and `Indestructible` survives `Destroy`.

### 5. Dynamic resolution-time cost in `CounterUnlessPays` (CR 608.2h, CR 118.3, CR 118.5)

- **Owner:** `managym/state/src/ability.rs` (`Effect::CounterUnlessPays { cost: PaymentCost, x: Option<Box<EffectValue>>, exile_if: Option<CardPredicate> }`), `managym/src/flow/resolution.rs` (line 4120), `managym/src/agent/{ability_description.rs, record_vocabulary.rs}`, and `managym/cards/tests/cards/observability.rs`.
- **Wire & observation shape:** Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub x: Option<Box<EffectValue>>` to `Effect::CounterUnlessPays` — identical field convention to `Effect::WhenYouDo` and `Effect::CreateDelayedTrigger`. Existing `CounterUnlessPays` cards (ward, Syncopate, It'll Quench Ya!) serialize identically with zero pinned-pilot drift; no new v11 columns.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/effects/counter.rs` (lines 43–48, `counter_resolver_unconditionally_counters_when_unless_pay_consumed_upstream` line 1564) evaluates dynamic `unless_pay` quantities in the resolution pipeline right before countering.
  - **Forge:** `forge-gui/res/cardsfolder/s/swallowed_by_leviathan.txt` (`A:SP$ Surveil | Amount$ 2 | SubAbility$ DBCounter`, `DBCounter:DB$ Counter | UnlessCost$ X`, `SVar:X:Count$ValidGraveyard Card.YouOwn`) evaluates `X` after `Surveil 2`.
  - **XMage:** `Mage.Sets/src/mage/cards/s/SwallowedByLeviathan.java` (`SurveilEffect(2, false)` then `CounterUnlessPaysEffect(xValue)` reading controller graveyard count).
- **Choice for managym:** In `resolution.rs:4132`, compute `let x_val = x.as_ref().map_or(frame.x, |v| self.effect_value(v, frame)); let x = u8::try_from(x_val.max(0)).unwrap_or(u8::MAX);` and pass `cost.with_x(x)` to `PaymentProgress::new`. Because `Surveil { count: 2 }` runs first and commits graveyard/top choices before `CounterUnlessPays` executes, any cards surveiled into your graveyard immediately raise the tax. Also verify `x == 0` allows paying `{0}` freely (or declining to let the spell be countered per CR 118.5) without needing untapped lands.
- **Affected workload:** O(1) graveyard size read at `CounterUnlessPays` resolution. Linked stress shape: none (constant work beyond ordinary mana payment).
- **Directed Rust test:** `fin::swallowed_by_leviathan_surveils_two_before_computing_graveyard_counter_tax` — surveiling 2 cards into an empty graveyard makes the tax `{2}` (opponent with 1 mana cannot pay and spell is countered; opponent with 2 mana can pay `{2}` and spell resolves); keeping both cards on top in chosen order with an empty graveyard yields tax `{0}` (opponent with 0 mana pays `{0}` and spell resolves) and preserves exact top-of-library order.

### 6. Multi-permanent `RemoveCounters` + `CountersRemovedThisWay`, and `frame.moved` unification for `GainControl` & `ShuffleIntoLibrary` (CR 122.1, CR 608.2c, CR 701.24d, CR 714)

- **Owner:** `managym/state/src/ability.rs` (`EffectValue::CountersRemovedThisWay`), `managym/src/flow/decision.rs` (`EffectFrame.counters_removed: i32`, `bind_event_results` including `EventBinding::Shuffle`), `managym/src/flow/resolution.rs` (`Effect::RemoveCounters`, `Effect::GainControl`), `managym/src/flow/value.rs`, `managym/src/agent/{ability_description.rs, record_vocabulary.rs}`, and `managym/cards/tests/cards/observability.rs`.
- **Unification:**
  1. `Effect::RemoveCounters` currently mutates only `.first()` of `self.selected_permanents(from, frame)` and discards the actual removed count. When `chosen: Some(kind)`, iterate over **every** permanent in `self.selected_permanents(from, frame)` (matching `PutCounters`, `Tap`, `Untap`, `RemoveAllCounters`), remove up to `amount` counters of `kind` from each permanent, and store total actual removals in `frame.counters_removed` (read by `EffectValue::CountersRemovedThisWay`, matching `LifeLostThisWay` / `CardsDrawnThisWay` / `ExcessDamage`). When `chosen: None` (player picks counter kinds from one permanent), keep the existing modal kind-selection loop while accumulating actual removals into `frame.counters_removed`.
  2. `Effect::GainControl` clears `frame.moved` / `frame.moved_from` and, after `record_continuous` + `refresh_control()`, records each affected permanent whose controller actually changed to `player` (`before != player && after == player`) — unifying with `Effect::Attach`'s `frame.moved` binding (`resolution.rs:3634`) so `Effect::if_you_do` (`Condition::Moved`) works directly with zero new `Condition` variants.
  3. `decision.rs::bind_event_results` (line 2130) adds `EventBinding::Shuffle { .. }` to the `frame.moved` binding block — unifying with `EventBinding::Moved` so `Effect::ShuffleIntoLibrary` populates `frame.moved` with every card actually moved into the library while still unconditionally shuffling `owner`'s library on 0 cards (CR 701.24d).
- **Wire & observation shape:** `EffectValue::CountersRemovedThisWay` serializes into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witness bound to `fin.garnet_princess_of_alexandria`). `EffectFrame.counters_removed` is internal resolution-frame state (`#[serde(skip_serializing_if = "crate::is_zero")]`), zero new v11 columns, zero pinned-pilot drift.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/effects/counters.rs` (`remove_counter_with_replacement` line 1846, `remove_counter_decrements_clamped` line 6346, `remove_counter_with_replacement_blocked_by_counters_cant_be_removed` line 9568) returns exact removed count; `gain_control.rs` (`give_control_layer_pipeline_transfers_to_recipient` line 1185) publishes controller-change evidence only when control changes; `shuffle.rs` (`shuffle_emits_effect_resolved` line 142) shuffles even when empty.
  - **Forge:** `forge-gui/res/cardsfolder/g/garnet_princess_of_alexandria.txt` (`DB$ RemoveCounter | Choices$ Saga.YouCtrl | RememberAmount$ True`), `s/stiltzkin_moogle_merchant.txt` (`DB$ GainControl | RememberControlled$ True` -> `DB$ Draw | ConditionDefined$ Remembered`), `e/elixir.txt` (`DB$ ChangeZoneAll | RememberChanged$ True | Shuffle$ True` -> `DB$ GainLife | LifeAmount$ Remembered$Amount`).
  - **XMage:** `Mage.Sets/src/mage/cards/g/GarnetPrincessOfAlexandria.java` (sums actual `removeCounters` return values) + **`Mage.Tests/src/test/java/org/mage/test/cards/single/fin/GarnetPrincessOfAlexandriaTest.java`** (`test_Targets_0`, `test_Targets_1`, `test_Targets_2`); `s/StiltzkinMoogleMerchant.java` (line 88 checks `if (permanent.isControlledBy(opponent))` after `processAction()`); `e/Elixir.java` (lines 74–77 `shuffleCardsToLibrary` then `cards.retainZone(Zone.LIBRARY, game)` then `gainLife(cards.size())`).
- **Choice for managym:** Unify all three onto existing `Effect::RemoveCounters`, `EffectValue::*ThisWay`, and `frame.moved` / `Condition::Moved` without adding one-off variants. For Garnet, selecting from Sagas with `with_counter: Some(CounterKind::Lore)` uses sequential `SelectCards` (`N + 1` offers per step, never $2^N$), then removes 1 lore counter from each selected Saga and puts `CountersRemovedThisWay` `+1/+1` counters on Garnet in one batch. For Stiltzkin, checking `before != player && after == player` rejects illegal/departed targets and already-controlled permanents. For Elixir, `EffectValue::Objects { of: Moved, in_zone: Some(ZoneType::Library) }` excludes any card diverted from the library by a replacement effect (matching XMage's `cards.retainZone(Zone.LIBRARY, game)`!).
- **Affected workload:** `SelectCards` over Sagas on Garnet attack; `ShuffleIntoLibrary` over graveyard size on Elixir. Linked stress shape: [`garnet-saga-subset-selection`](#stress-shapes).
- **Directed Rust tests:**
  - `fin::garnet_removes_lore_from_chosen_saga_subset_and_adds_matching_counters` — reproduces all 3 cases of XMage `GarnetPrincessOfAlexandriaTest` (`test_Targets_0`: 0 Sagas -> no choice, deals 2; `test_Targets_1`: 1 Saga -> removes 1 lore to 0 without sacrificing Saga, Garnet gets +1/+1; `test_Targets_2`: 2 Sagas -> removes 1 lore from each, Garnet gets +2/+2 in one batch) + choosing a strict subset (1 of 2 Sagas) and ignoring 0-lore Sagas.
  - `fin::stiltzkin_transfers_other_permanent_and_draws_only_when_control_changes` — transfers another permanent to opponent and draws 1; cannot target Stiltzkin itself; if the targeted permanent leaves the battlefield (or changes controller) in response, opponent gains control of nothing and controller draws 0 cards.
  - `fin::elixir_enters_tapped_shuffles_nonlands_and_gains_life_for_cards_moved_to_library` — enters tapped; exiles itself as cost (so Elixir is not shuffled back); shuffles only nonland cards from graveyard into library (leaving lands in graveyard) and gains exact count of life; still shuffles library when 0 nonlands in graveyard (gaining 0 life); if a replacement (e.g., Rest in Peace) exiles cards instead of entering library, gains 0 life.

### 7. Predicate & selector extensions: `CardPredicate.dealt_damage_this_turn` and `ObjectSelector::AttachedTo` (CR 120.3, CR 301.5, CR 608.2b)

- **Owner:** `managym/state/src/predicate.rs` (`CardPredicate.dealt_damage_this_turn: bool`), `managym/state/src/ability.rs` (`ObjectSelector::AttachedTo(Box<ObjectSelector>)`), `managym/src/flow/statics.rs` (`permanent_matches_predicate`, `lki_matches_predicate`, sharing damage-taken reader with `Condition::TargetDealtDamageThisTurn`), `managym/src/flow/resolution.rs` (`Game::select` for `AttachedTo`), `managym/src/flow/layers.rs` (read-dependency tracking: `dealt_damage_this_turn` marks `history = true`, `AttachedTo` marks `attachments = true`), `managym/src/agent/{ability_description.rs, record_vocabulary.rs}`, and `managym/cards/tests/cards/observability.rs`.
- **Wire & observation shape:** Both `CardPredicate.dealt_damage_this_turn` (`skip_serializing_if = "Not::not"`) and `ObjectSelector::AttachedTo` serialize into catalog tokens, `ability_description.rs`, `record_vocabulary.rs`, and `observability.rs` (witnesses bound to `fin.qutrub_forayer` and `fin.light_of_judgment`). Zero new v11 columns, zero `size_of::<GameState>()` growth, zero pinned-pilot drift.
- **Three-engine precedent:**
  - **Phase:** `crates/engine/src/game/filter.rs` has `FilterProp::WasDealtDamageThisTurn` (line 378) and `FilterProp::AttachedTo { to: AttachmentReferent::DeclaredTarget { .. } }` (line 348).
  - **Forge:** `forge-gui/res/cardsfolder/q/qutrub_forayer.txt` (`ValidTgts$ Creature.wasDealtDamageThisTurn`); `l/light_of_judgment.txt` (`DB$ ChooseCard | MinAmount$ 0 | Amount$ 1 | Choices$ Equipment.AttachedTo Targeted`).
  - **XMage:** `Mage.Sets/src/mage/cards/q/QutrubForayer.java` (`StaticFilters.FILTER_CREATURE_DAMAGED_THIS_TURN`) + `Mage.Tests/src/test/java/org/mage/test/cards/triggers/HoodedAssassinTest.java` (modal ETB where damaged-creature mode is unchoosable when no creature was dealt damage); `l/LightOfJudgment.java` (lines 66–88 builds untargeted `TargetPermanent(0, 1, filter, true)` over `permanent.getAttachments()` matching `SubType.EQUIPMENT`).
- **Choice for managym:**
  1. Add `dealt_damage_this_turn: bool` to `CardPredicate`, reading `permanent.damage_history.taken_this_turn()` (live) and `lki.dealt_damage_this_turn` (LKI), returning `false` on off-battlefield cards, and marking `history = true` in `layers.rs` if ever used in a static ability.
  2. Add `ObjectSelector::AttachedTo(Box<ObjectSelector>)`: evaluates `self.select(host, frame)` and collects every non-phased-out battlefield permanent whose `attached_to == Some(AttachmentTarget::Permanent(host_object))` in battlefield order. Composes directly with `SelectCards`, `Destroy`, `Move`, and `Count`.
- **Affected workload:** `TargetSpec` candidate filtering for Qutrub Forayer (O(creatures)); `Game::select` for `AttachedTo` on Light of Judgment (O(battlefield attachments)). Linked stress shape: none (bounded linear scan on resolution).
- **Directed Rust tests:**
  - `fin::qutrub_forayer_targets_damaged_creature_or_single_graveyard_cards` — mirrors XMage `HoodedAssassinTest`: undamaged creature (and creature whose damage was prevented) cannot be targeted by mode 1 (mode 1 is withheld when no creature was dealt damage this turn); a creature dealt combat or noncombat damage this turn can be destroyed; mode 2 exiles 0, 1, or 2 cards from a single graveyard and rejects selecting one card from each player's graveyard (`TargetsTogether::SameGraveyard`).
  - `fin::light_of_judgment_damages_creature_and_optionally_destroys_attached_equipment` — deals 6 damage to target creature (even lethal damage; SBA runs after resolution so Equipment is still attached during resolution), destroys a chosen Equipment attached to it (including hexproof Equipment, since it is untargeted), ignores Auras attached to it, allows declining (`0`), and fizzles if target creature becomes illegal before resolution.

---

## Stress shapes

Boards to add to `managym/examples/bench_states/fin.rs` and measure in `card-perf` at sizes `4, 8, 16`:

1. **`choco-bird-flock-and-memories-pool`**: `Choco, Seeker of Paradise` + `N` Bird creatures (`Ambrosia Whiteheart` / Bird tokens) attacking + `Memories Returning` in hand with `N` lands/spells on top of library; checkpoints at `DeclareAttackers` commit -> Choco nested `SelectCards` (private `LibraryTop` + `Unselected` land pick) and Memories Returning alternating `SelectCards` / `OpponentSplitsRevealed`; grows `N` looked-at library cards and `N` Bird attackers (caches: `TriggerIndex` batch attack trigger, `VisibleObjects` library projection, `selection_sampling` pins; watch for quadratic offer/observation work in nested `SelectCards`).
2. **`zodiark-large-board-half-sacrifice`**: `Zodiark, Umbral God` entering onto a board where both players control `N` non-God creatures + 2 Gods (`Zodiark`); checkpoint at `EachPlayerChooses` APNAP sacrifice selection and simultaneous `Sacrifice` batch; grows `N` sacrifice candidates per player and `N` `Sacrificed` triggers on Zodiark (caches: `SelectionWalk` per-chooser `EffectValue` evaluation, `interchangeable.rs` folding, `TriggerIndex` `Sacrificed`; must stay linear in `N`, never $C(N, N/2)$).
3. **`garnet-saga-subset-selection`**: `Garnet, Princess of Alexandria` attacking with `N` Sagas (each with lore counters) on the battlefield; checkpoint at Garnet's attack trigger `SelectCards` (`0..=N`) and multi-permanent `RemoveCounters`; grows `N` Saga candidates and `N` lore removals (caches: `LayerBoard` counter-predicate invalidation and `interchangeable.rs` Saga folding; must offer `<= N + 1` actions per step, never $2^N$ subsets).
4. **`opera-love-song-exile-grants-and-end-steps`**: `Opera Love Song` cast across `N` exile play grants alongside `Y'shtola Rhul` and `N` untapped lands; checkpoint at Main 2 priority (playable) and `StepKind::End` step start (expiry); grows `N` active `PlayGrant`s in exile (caches: `cast_permissions.grants` expiry and `PaymentModel` cast-from-exile pricing; watch for superlinear cast-offer scans across `N` exiled grants).

---

## Build order (Slices 1–9)

Each slice is scoped for 30–50 minutes of implementation, riskiest primitive first, preserving complete offers, deterministic replay, exact fork identity, viewer privacy, and frozen v11 input layouts. Every card test lives in `managym/cards/tests/cards/fin.rs` (in `fin.rs::cards()` order) and every upstream XMage/Forge/Phase scenario we reproduce is recorded in `managym/tests/fixtures/external_scenarios.jsonl`.

### Slice 1 — Unify library-pool `SelectCards` visibility + `Memories Returning`, `Choco, Seeker of Paradise`, `Delivery Moogle` (3 cards)

- **Shared engine changes:**
  - `managym/src/flow/decision.rs`: add `public: bool` to `Decision::SelectCards`; return `pool` from `publicly_revealed()` when `public: true`; include library objects from `Decision::SelectCards.pool` in `revealed_objects()` / `library_inspection()`.
  - `managym/src/flow/resolution.rs`: track `this_way_revealed: bool` on `EffectFrame` (set by `Effect::Reveal`, cleared by `MillCards`/`Surveil`); propagate `public` onto `Decision::SelectCards` when selecting from `CardsThisWay` (if revealed) or `Unselected` (if `selected_revealed`); skip re-emitting `GameEvent::CardRevealed` in `Effect::OpponentChoosesRevealed` when `frame.selected_revealed` is already true.
  - `managym/src/agent/observation.rs`: unify `visit_visible_cards` so `Decision::SelectCards` uses `decision.revealed_objects()` and `visible.public()` (deleting the ad-hoc `Decision::SelectCards { from: Some(SelectionDomain::LibraryTop(_)), .. }` branch at line 3501).
  - `managym/src/flow/{selection_sampling.rs, interchangeable.rs}` + `managym/src/agent/{continuation.rs, record_vocabulary.rs}`: verify exact pinning/privacy of private vs public nested library `SelectCards`.
- **Obsolete symbols deleted:** Ad-hoc `Decision::SelectCards { from: Some(SelectionDomain::LibraryTop(_)), .. }` match arm in `managym/src/agent/observation.rs` (replaced by unified `Decision::revealed_objects()` / `publicly_revealed()`).
- **Cards authored (3):** `Memories Returning`, `Choco, Seeker of Paradise`, `Delivery Moogle`.
- **Upstream test citations & Rust tests:**
  - XMage `MemoriesReturning.java` (0–5 card short-library handling) & Forge `memories_returning.txt` -> `fin::memories_returning_alternates_revealed_picks_handles_short_libraries_and_forks_cleanly` (plus viewer-privacy & mid-resolution fork/cold-restore check).
  - XMage `ChocoSeekerOfParadise.java` & Forge `choco_seeker_of_paradise.txt` -> `fin::choco_counts_attacking_birds_separates_hand_and_lands_and_preserves_privacy` (plus `sample_world` privacy check).
  - XMage `SearchLibraryGraveyardPutInHandEffect.java` & Forge `ChangeZoneEffect.java` (`OriginAlternative`) & Phase `search_library.rs::allows_hidden_zone_partial_find` -> `fin::delivery_moogle_separates_graveyard_only_from_library_and_graveyard_search` (cross-card interaction with `Wan Shi Tong` for `LibrarySearched`).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test rules_tests --test observability -E 'test(fin::memories_returning) | test(fin::choco) | test(fin::delivery_moogle) | test(selection_sampling) | test(record_vocabulary) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`.
- **Changed surfaces:** Native engine (`flow/`, `agent/`), learning-token vocabulary (`record_vocabulary.rs`).

### Slice 2 — `PlayDuration::UntilYourNextEndStep` + `Opera Love Song` (1 card)

- **Shared engine changes:**
  - `managym/state/src/permission.rs`: add `PlayDuration::UntilYourNextEndStep`.
  - `managym/src/flow/cast_permission.rs`: add `expire_end_step_cast_grants(active: PlayerId)`, handle `UntilYourNextEndStep` in `grant_player` and `bind_play_grant`.
  - `managym/src/flow/tick.rs`: call `self.expire_end_step_cast_grants(active)` in `on_step_start(StepKind::End)` before emitting `StepStarted { End }` / end-step triggers (CR 500.4).
  - `managym/src/agent/{play_grant.rs, ability_description.rs, record_vocabulary.rs, continuation.rs}` + `managym/cards/tests/cards/observability.rs` + `manabot/semantic/text_observation.py` (plus `protocol/*.schema.json` if `CastPermissionData` is serialized there).
- **Obsolete symbols deleted:** None (pure additive duration variant on existing `PlayDuration` and `PlayGrantExtension`).
- **Cards authored (1):** `Opera Love Song`.
- **Upstream test citations & Rust tests:**
  - XMage `Mage.Tests/src/test/java/org/mage/test/cards/continuous/UntilNextEndStepTest.java` (all 8 cases) + Forge `opera_love_song.txt` + Phase `layers.rs::prune_end_step_casting_permissions` -> `fin::opera_love_song_exile_permission_follows_next_end_step_and_yshtola_extra_end_step` (cross-card interaction with FIN 1's `Y'shtola Rhul`). Record XMage `UntilNextEndStepTest` scenarios in `managym/tests/fixtures/external_scenarios.jsonl`.
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability --test conformance_tests -E 'test(fin::opera_love_song) | test(record_vocabulary) | test(observability) | binary(conformance_tests)'`.
- **Changed surfaces:** Native state/engine, learning tokens (`PlayGrantExtension`), LLM text (`text_observation.py`), protocol schemas (if affected).

### Slice 3 — Coin flips (CR 705) + `The Gold Saucer` (1 card)

- **Shared engine changes:**
  - `managym/state/src/ability.rs`: add `Effect::FlipCoin { on_win: Vec<Effect>, on_lose: Vec<Effect> }`.
  - `managym/state/src/events.rs`: add `GameEvent::CoinFlipped { player: PlayerId, won: bool }`.
  - `managym/src/flow/resolution.rs`: add `Game::flip_coin` using `self.state.rng_mut()` (with deterministic test override hook on `Game` / test support) and execute `Effect::FlipCoin`.
  - `managym/src/agent/{ability_description.rs, effect_execution.rs, public_facts.rs, observation.rs, record_vocabulary.rs}` + `managym/src/flow/interchangeable.rs` + `managym/cards/tests/cards/observability.rs`.
- **Obsolete symbols deleted:** None (pure addition).
- **Cards authored (1):** `The Gold Saucer`.
- **Upstream test citations & Rust tests:**
  - XMage `Mage.Tests/src/test/java/org/mage/test/cards/flipcoin/FlipCoinTest.java` (`test_RandomResult`, `test_StrictMode_MustWorkWithResultSetup`) + Forge `the_gold_saucer.txt` + Phase `flip_coin.rs` (`flip_coin_emits_event`, `flip_coin_with_branches_resolves_one`) -> `fin::the_gold_saucer_flips_for_treasure_sacrifices_two_artifacts_and_replays_deterministically` (win/loss outcomes, deterministic replay & fork isolation, 2-artifact sacrifice cost). Record XMage `FlipCoinTest` in `external_scenarios.jsonl`.
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability -E 'test(fin::the_gold_saucer) | test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`.
- **Changed surfaces:** Native state/engine, learning tokens, `effect_execution.rs`, `ability_description.rs`.

### Slice 4 — Per-chooser `EachPlayerChooses` + `Zodiark, Umbral God` (1 card)

- **Shared engine changes:**
  - `managym/state/src/ability.rs`: add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub per_chooser: bool` to `Effect::EachPlayerChooses`.
  - `managym/src/flow/decision.rs` & `resolution.rs`: store `min: EffectValue`, `max: Option<EffectValue>`, `per_chooser: bool` on `SelectionWalk` (boxed), evaluating per chooser in `walk_selection` when `per_chooser` is true.
  - `managym/src/agent/{ability_description.rs, record_vocabulary.rs}` + `managym/cards/tests/cards/observability.rs`.
- **Obsolete symbols deleted:** None (extends existing `EachPlayerChooses` and `SelectionWalk`).
- **Cards authored (1):** `Zodiark, Umbral God`.
- **Upstream test citations & Rust tests:**
  - XMage `ZodiarkUmbralGod.java` + Forge `zodiark_umbral_god.txt` + Phase `sacrifice.rs::player_scope_all_sacrifice_iterates_each_player` -> `fin::zodiark_sacrifices_half_rounded_down_per_player_simultaneously_and_grows_per_creature` (0/1/2/3/4/5 creatures, God exclusion, APNAP order, simultaneous sacrifices triggering Zodiark once per sacrificed creature, Indestructible).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability -E 'test(fin::zodiark) | test(record_vocabulary) | test(observability)'`.
- **Changed surfaces:** Native state/engine, learning tokens.

### Slice 5 — Dynamic `CounterUnlessPays` (`x: Option<Box<EffectValue>>`) + `Swallowed by Leviathan` (1 card)

- **Shared engine changes:**
  - `managym/state/src/ability.rs`: add `#[serde(default, skip_serializing_if = "Option::is_none")] pub x: Option<Box<EffectValue>>` to `Effect::CounterUnlessPays`.
  - `managym/src/flow/resolution.rs` (line 4132): resolve `x` via `self.effect_value` at resolution time before calling `cost.with_x(x)`.
  - `managym/src/agent/{ability_description.rs, record_vocabulary.rs}` + `managym/cards/tests/cards/observability.rs`.
- **Obsolete symbols deleted:** None (reuses `PaymentCost::with_x` and existing `x: Option<Box<EffectValue>>` convention).
- **Cards authored (1):** `Swallowed by Leviathan`.
- **Upstream test citations & Rust tests:**
  - XMage `SwallowedByLeviathan.java` + Forge `swallowed_by_leviathan.txt` + Phase `counter.rs` -> `fin::swallowed_by_leviathan_surveils_two_before_computing_graveyard_counter_tax` (surveil 2 populates graveyard before tax calculation; kept cards preserve chosen top order; 0-card graveyard allows free `{0}` payment).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability -E 'test(fin::swallowed_by_leviathan) | test(record_vocabulary) | test(observability)'`.
- **Changed surfaces:** Native state/engine, learning tokens.

### Slice 6 — Multi-permanent `RemoveCounters` + `CountersRemovedThisWay` + `GainControl`/`ShuffleIntoLibrary` result bindings + `Garnet`, `Stiltzkin`, `Elixir` (3 cards)

- **Shared engine changes:**
  - `managym/state/src/ability.rs`: add `EffectValue::CountersRemovedThisWay`.
  - `managym/src/flow/decision.rs`: add `counters_removed: i32` to `EffectFrame`; add `EventBinding::Shuffle { .. }` to the `frame.moved` binding match in `bind_event_results`.
  - `managym/src/flow/resolution.rs`: extend `Effect::RemoveCounters` (`chosen: Some(kind)`) to remove counters from every permanent selected by `from` and record actual removals in `frame.counters_removed`; update `Effect::GainControl` to bind `frame.moved` to permanents whose controller actually changed to `player` (unifying with `Effect::Attach`).
  - `managym/src/flow/value.rs` + `managym/src/agent/{ability_description.rs, record_vocabulary.rs}` + `managym/cards/tests/cards/observability.rs`.
- **Obsolete symbols deleted:** None (unifies existing `RemoveCounters`, `GainControl`, and `EventBinding::Shuffle` onto shared result bindings).
- **Cards authored (3):** `Garnet, Princess of Alexandria`, `Stiltzkin, Moogle Merchant`, `Elixir`.
- **Upstream test citations & Rust tests:**
  - XMage `Mage.Tests/src/test/java/org/mage/test/cards/single/fin/GarnetPrincessOfAlexandriaTest.java` (`test_Targets_0`, `test_Targets_1`, `test_Targets_2`) + Forge `garnet_princess_of_alexandria.txt` -> `fin::garnet_removes_lore_from_chosen_saga_subset_and_adds_matching_counters` (cross-card interaction with `Esper Origins` / Sagas and counter replacement). Record all 3 XMage Garnet tests in `external_scenarios.jsonl`.
  - XMage `StiltzkinMoogleMerchant.java` + Forge `stiltzkin_moogle_merchant.txt` -> `fin::stiltzkin_transfers_other_permanent_and_draws_only_when_control_changes`.
  - XMage `Elixir.java` + Forge `elixir.txt` -> `fin::elixir_enters_tapped_shuffles_nonlands_and_gains_life_for_cards_moved_to_library` (cross-card interaction with `Rest in Peace` / exile replacement).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability -E 'test(fin::garnet) | test(fin::stiltzkin) | test(fin::elixir) | test(record_vocabulary) | test(observability)'`.
- **Changed surfaces:** Native state/engine, learning tokens.

### Slice 7 — `CardPredicate.dealt_damage_this_turn` + `ObjectSelector::AttachedTo` + `Qutrub Forayer`, `Light of Judgment` (2 cards)

- **Shared engine changes:**
  - `managym/state/src/predicate.rs`: add `#[serde(skip_serializing_if = "std::ops::Not::not")] pub dealt_damage_this_turn: bool` to `CardPredicate`.
  - `managym/state/src/ability.rs`: add `ObjectSelector::AttachedTo(Box<ObjectSelector>)`.
  - `managym/src/flow/{statics.rs, resolution.rs, layers.rs}`: wire predicate matching (live + LKI + `history` dependency) and `AttachedTo` selection (non-phased-out permanents attached to any selected host + `attachments` dependency).
  - `managym/src/agent/{ability_description.rs, record_vocabulary.rs}` + `managym/cards/tests/cards/observability.rs`.
- **Obsolete symbols deleted:** None (pure predicate/selector extensions).
- **Cards authored (2):** `Qutrub Forayer`, `Light of Judgment`.
- **Upstream test citations & Rust tests:**
  - XMage `Mage.Tests/src/test/java/org/mage/test/cards/triggers/HoodedAssassinTest.java` + `QutrubForayer.java` + Forge `qutrub_forayer.txt` -> `fin::qutrub_forayer_targets_damaged_creature_or_single_graveyard_cards`. Record `HoodedAssassinTest` in `external_scenarios.jsonl` if not already covered.
  - XMage `LightOfJudgment.java` + Forge `light_of_judgment.txt` -> `fin::light_of_judgment_damages_creature_and_optionally_destroys_attached_equipment` (cross-card interaction with hexproof Equipment and Auras).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test fin --test observability -E 'test(fin::qutrub_forayer) | test(fin::light_of_judgment) | test(record_vocabulary) | test(observability)'`.
- **Changed surfaces:** Native state/engine, learning tokens.

### Slice 8 — Composable W/U/B + RW/UB cards + `token.knight_2_2_w` and `token.wizard_0_1_b` (17 cards)

- **Tokens added (`managym/cards/src/tokens.rs`):** `token.knight_2_2_w` (`tfin.10`), `token.wizard_0_1_b` (`tfin.14`).
- **Cards authored (`managym/cards/src/fin.rs`, 17):**
  - White (6): `Aerith Rescue Mission`, `Ambrosia Whiteheart`, `Ashe, Princess of Dalmasca`, `Battle Menu`, `Magitek Infantry`, `Phoenix Down`
  - Blue (3): `Combat Tutorial`, `Il Mheg Pixie`, `Rook Turret`
  - Black (6): `Cornered by Black Mages`, `Fight On!`, `Gaius van Baelsar`, `Namazu Trader`, `Poison the Waters`, `Resentful Revelation`
  - Multicolor (2): `Giott, King of the Dwarves`, `Locke Cole`
- **Obsolete symbols deleted:** None.
- **Directed Rust tests & edge-case checks (`managym/cards/tests/cards/fin.rs`):**
  - `Aerith Rescue Mission` (XMage `AerithRescueMission.java` / Forge `aerith_rescue_mission.txt`): 0 targets valid, 1 of 3 surviving targets gets stun counter even if already tapped, 3 Hero tokens mode.
  - `Ambrosia Whiteheart`: flash timing, decline bounce vs bounce another permanent (cannot bounce self), landfall `+1/+0`.
  - `Ashe, Princess of Dalmasca`: private look-at-5, optional artifact reveal to hand, random bottom remainder.
  - `Battle Menu`: all 4 modes, Magic rejects power <= 3 and destroys power >= 4 (reading layered power).
  - `Magitek Infantry`: `+1/+0` requires *another* artifact; named search enters tapped and allows fail-to-find.
  - `Phoenix Down`: exiles itself as cost, reanimation rejects MV >= 5, exile targets Skeleton/Spirit/Zombie permanents only.
  - `Combat Tutorial`: independent player target and up-to-1 creature-you-control target (0 creatures legal; fizzles only when all chosen targets illegal).
  - `Il Mheg Pixie`, `Rook Turret` (decline draw -> no discard; draw replaced -> no discard), `Cornered by Black Mages` (creates 0/1 Wizard even when opponent has 0 creatures; Wizard pings opponent on noncreature spell cast), `Fight On!` (0/1/2 creature graveyard targets), `Gaius van Baelsar` (all 3 modes chosen at trigger placement, simultaneous APNAP sacrifice), `Namazu Trader` (ETB lose 1 + Treasure; optional other-artifact/creature sacrifice on attack gates surveil 2), `Poison the Waters` (global `-1/-1` vs hand reveal & artifact/creature discard), `Resentful Revelation` (private 3-card pick unrevealed to hand, rest graveyard + Flashback `{6}{B}`), `Giott, King of the Dwarves` (triggers once for self, another Dwarf, an Equipment, and once — not twice — for a Dwarf Equipment; double strike), `Locke Cole` (deathtouch, lifelink, player combat-damage loot).
- **Checks:** `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test fin --test catalog`.

### Slice 9 — Composable R/G/RG/GU/Artifact/Land cards + `token.bird_2_2_g_landfall` + Metadata + Handoff checks (19 cards)

- **Token added (`managym/cards/src/tokens.rs`):** `token.bird_2_2_g_landfall` (`tfin.16`).
- **Cards authored (`managym/cards/src/fin.rs`, 19):**
  - Red (5): `Call the Mountain Chocobo`, `Gilgamesh, Master-at-Arms`, `Random Encounter`, `Sandworm`, `Suplex`
  - Green (8): `Clash of the Eikons`, `Coliseum Behemoth`, `Commune with Beavers`, `Prishe's Wanderings`, `Reach the Horizon`, `Rydia's Return`, `Sazh Katzroy`, `Town Greeter`
  - Multicolor (2): `Gladiolus Amicitia`, `Ignis Scientia`
  - Artifacts (3): `Lunatic Pandora`, `The Regalia`, `World Map`
  - Lands (1): `Eden, Seat of the Sanctum`
- **Obsolete symbols deleted:** None.
- **Directed Rust tests & edge-case checks (`managym/cards/tests/cards/fin.rs`):**
  - `Call the Mountain Chocobo`: Mountain search (nonbasic Mountain works) + 2/2 Bird token with landfall `+1/+0` + Flashback `{5}{R}`.
  - `Gilgamesh, Master-at-Arms` (Forge `gilgamesh_master_at_arms.txt`): ETB and attack triggers; puts arbitrary subset of Equipment from top 6 onto battlefield; reflexive trigger fires iff >= 1 Equipment entered battlefield, optionally attaches one of *those* Equipment to an untargeted Samurai you control (even with shroud), skips when no Samurai or 0 Equipment entered.
  - `Random Encounter`: shuffles then mills 4; puts milled creatures onto battlefield with indefinite haste (survives across turns if return trigger countered/absent); delayed next-end-step trigger returns only still-live milled creatures to owners' hands; Flashback `{6}{R}{R}`.
  - `Sandworm`: destroys target land; target's last controller may decline (no shuffle / no `LibrarySearched`) or search basic tapped; still offers search if land was indestructible.
  - `Suplex`: mode 1 deals 3 + `ExileIfWouldDie` until EOT; mode 2 exiles artifact.
  - `Clash of the Eikons` (Forge `clash_of_the_eikons.txt`): `Choose one or more` (1, 2, or all 3 modes); removing lore does not trigger chapter; adding lore triggers chapter; removing then adding lore on the same Saga re-triggers that chapter!
  - `Coliseum Behemoth`, `Commune with Beavers` (ordered bottom via `Decision::OrderLibrary`), `Prishe's Wanderings` (reflexive counter trigger fires even on fail-to-find or empty library; targets creature only after search completes), `Reach the Horizon` (up to 2 basic/Town with *different names* entering tapped together), `Rydia's Return`, `Sazh Katzroy` (optional Bird/basic search; attack adds 1 `+1/+1` counter then doubles `+1/+1` counters only — leaving other counters untouched and interacting faithfully with Hardened Scales), `Town Greeter` (mill 4, optional land to hand, gains 2 life iff returned card is a Town), `Gladiolus Amicitia` (any land tapped + landfall targets *another* creature you control), `Ignis Scientia` (top-6 land tapped + graveyard exile creates Food iff creature card actually exiled), `Lunatic Pandora`, `The Regalia` (Crew 1 full choices, attack reveal-until-land tapped + random bottom, handles landless library), `World Map`, `Eden, Seat of the Sanctum` (mill 2 -> optional self-sacrifice -> reflexive trigger returns *another* permanent card from graveyard, excluding Eden itself while allowing the cards just milled or another copy of Eden!).
- **Metadata & fixture updates:**
  - Append all 48 FIN cards + 3 new tokens to `managym/tests/fixtures/scryfall_cards.json` (append text, never load/re-dump).
  - Record upstream XMage/Forge scenarios in `managym/tests/fixtures/external_scenarios.jsonl` and verify `external_scenarios_ledger`.
  - Remove the 48 admitted cards' planning rows from `.lf/wave/coverage/review.jsonl`.
  - Add the 4 FIN 2 stress recipes to `managym/examples/bench_states/fin.rs`.
  - Rebuild and atomically install the CPython 3.13 native extension (`managym/_managym.cpython-313-darwin.so`), then run `uv run --extra dev python scripts/refresh_academy_fixtures.py` and `uv run --no-project python scripts/card_tests.py`.
- **Card-batch handoff checks (`docs/development.md#card-batch-handoff-checks`):**
  - From `managym/`:
    - `cargo fmt --all -- --check`
    - `cargo clippy --all-targets --all-features -- -D warnings`
    - `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test fin --test catalog --test observability`
    - `cargo test --test conformance_tests`
    - `cargo test -p managym-cards --test catalog scryfall::`
    - `cargo test -p managym-engine --lib state_edit`
    - `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`
  - From repository root (after atomic extension rebuild):
    - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
    - `uv run --extra dev pytest tests/model/test_input_scales.py -q`
    - `uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py -q`
    - `uv run python scripts/cards/coverage.py report --set fin` (verify 0 problems for FIN 2 cards).

---

## Author's synergies and cross-card interaction checks

1. **Opera Love Song × Y'shtola Rhul (FIN 1):** Exiling top 2 with `Opera Love Song` during End Step 1 grants play permission until your next end step — which expires immediately at the beginning of Y'shtola Rhul's additional End Step 2 (CR 500.4 + CR 513.1).
2. **Garnet, Princess of Alexandria × Clash of the Eikons × Esper Origins (FIN 1):** Removing a lore counter with Garnet or Clash of the Eikons never triggers a chapter or sacrifices a 0-lore Saga; Clash of the Eikons choosing both mode 2 and mode 3 on the same Saga removes 1 lore counter and adds 1 lore counter to re-trigger that chapter cleanly.
3. **Delivery Moogle × Wan Shi Tong (`TLA`):** Choosing graveyard-only mode skips `LibrarySearched` (no Wan Shi Tong trigger, preserves known top-of-library order); choosing library mode emits `LibrarySearched` (triggers Wan Shi Tong) and shuffles even when taking a card from the graveyard fallback or failing to find.
4. **Town Greeter / Prishe's Wanderings / Reach the Horizon × FIN 1 Dual Towns & Adventurer's Inn:** Town subtype predicates compose with both basic lands and nonbasic FIN 1 Towns; `Reach the Horizon` enforces `distinct_names` across mixed basic + Town selections.
5. **Choco, Seeker of Paradise × Ambrosia Whiteheart × Call the Mountain Chocobo (Bird token):** All three Birds attack together to raise Choco's batch count (`Per::Batch` -> `TriggeringAmount = 3`), and lands put onto the battlefield tapped by Choco simultaneously trigger Choco's, Ambrosia's, and the Bird token's landfall abilities.
6. **Zodiark, Umbral God × Gaius van Baelsar × Cornered by Black Mages:** Simultaneous multi-player sacrifices (Zodiark / Gaius) and single opponent sacrifice (Cornered by Black Mages) all trigger Zodiark once per sacrificed other creature while respecting God exclusion and Indestructible.
7. **Sazh Katzroy × Hardened Scales / counter replacements:** Putting one `+1/+1` counter then reading current `+1/+1` counters applies replacement effects independently to both placements (CR 122.6).
8. **Elixir × Rest in Peace / replacement effects:** Cards diverted from the library by a replacement effect do not count toward Elixir's life gain (`in_zone: Some(ZoneType::Library)`), while the library still shuffles.
9. **Eden, Seat of the Sanctum × self-mill & graveyard self-exclusion:** The reflexive trigger sees the 2 cards just milled and another copy of Eden in the graveyard, while `TargetRequirement::another` excludes the sacrificed Eden's own graveyard successor.
10. **Light of Judgment × hexproof Equipment & Auras:** Untargeted `ObjectSelector::AttachedTo` destroys hexproof Equipment attached to the targeted creature (even after lethal 6 damage, before SBA) while never offering attached Auras.
