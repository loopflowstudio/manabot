# HOB 2: Scoped results, amass, and replacement events (MTG-706)

- **Base revision:** `d6d668c2f7aa3ae68fef49d2ee8aa8e48ce479fe`
- **Cohort:** 41 HOB cards.
- **Status summary:**
  - **Compose directly from today's native rules types:** 22 HOB cards.
  - **Waiting on 7 small shared primitives (`M1`–`M7`):** 19 HOB cards.
  - **Waiting on another Task's authority:** 0 cards (no ledger rows deferred).

---

## 1. Cohort sort against current `managym/state/` and `managym/cards/`

Much of the November 2026 audit already landed before `d6d668c2f`: `Effect::ForEachTarget` is resumable (`frame.iteration`), `Effect::{SelectCards, OptionalPayment, Discard, Remember, WhenYouDo}`, `Condition::{CardsThisWayMatch, TargetControlledByYou}`, `ObjectSelector::{CardsThisWay, Moved, CreatedThisWay, DamagedThisWay}`, `EffectValue::ExcessDamage`, `PlayerSelector::TargetController`, `StaticAbility::FlashIf`, `TargetRequirement.up_to_if_kicked`, `ReplacementEffect::{MultiplyTokens, ExileIfWouldDie}`, and `ObjectSelector::Moved` LKI (`moved_from`) are all live. Zero HOB 2 subtypes are missing from `managym/state/src/subtype.rs`.

**Recruit** needs no new `Effect` variant: no card in HOB triggers on or replaces "recruit" as a keyword action. It composes in `managym/cards/src/hob.rs` as a shared helper `recruit()`:
`[Effect::draw_cards(1), Effect::discard_self(1), Effect::If { condition: Condition::CardsThisWayMatch(CardPredicate::nonland()), then: [Effect::create_tokens("token.human_soldier", 1)], otherwise: [] }]`.
`Decision::Discard` already runs through `discard_batch(EventBinding::ThisWay, ...)`, so `frame.this_way` survives replacement effects on the discard (e.g. exile instead of graveyard) and `Condition::CardsThisWayMatch` checks the discarded card's LKI/characteristics.

### A. Compose from today's native rules types (22 cards)

| # | Card | Collector / Scryfall ID | Composition |
|---|---|---|---|
| 1 | **Long-Bodied Grey Dog** | HOB 1 (`d1a1e520-1fe2-4529-8afb-c187bb80da3c`) | Flash, Reach; ETB create tapped `token.treasure`. |
| 2 | **Celebrate the Mountain-king** | HOB 7 (`42fbd61d-e1a6-465d-b1a3-f5ee0869d3af`) | ETB exile up to 1 target nonland permanent an opponent controls `UntilSourceLeaves`; ETB `recruit()`. |
| 3 | **Dwarven Shortsword** | HOB 10 (`f2341cf3-4d2c-4a4f-9aea-8834104a8910`) | ETB create `token.dwarf_2_2_r`, `SelectCards` from `CreatedThisWay` (min 1, max 1) -> `Attach` source to `Selected` (complete choice if Bard doubles tokens; auto-skips under `skip_trivial` for 1 token); equipped +1/+2; Equip `{2}`. |
| 4 | **Esgaroth Garrison** | HOB 13 (`573f67b0-6ce8-4857-a703-4a5728640736`) | CDA `SetBasePt { power: Some(each_you_control(creature).count()), toughness: None }` with printed toughness `5`; ETB `recruit()`. |
| 5 | **Iron Hills Blacksmith** | HOB 16 (`370e09c2-36c5-4662-8350-1db798afad3e`) | Double strike; ETB create `token.axe`. |
| 6 | **Lake-town Lookout** | HOB 18 (`178c4cf6-6b11-40e4-9673-c560d6818a6b`) | Dies trigger: `recruit()`. |
| 7 | **The Mountain-king's Return** | HOB 22 (`68f4893d-e9a5-4f89-ade3-9ab78a834ad5`) | Saga I: `recruit()`; II: return target creature card with MV <= 3 from your graveyard to battlefield; III: put a +1/+1 counter on up to 1 target creature. |
| 8 | **Great Gilded Boat** | HOB 42 (`b2fb3995-5b43-4776-88b2-346d353edee0`) | Vehicle 4/4, Crew 2; `Attacks(you_control(creature), Per::Batch)` -> `recruit()`. |
| 9 | **Long Lake Nuisance** | HOB 45 (`cd5af94d-6321-4834-8e5f-e5d0261b3ef3`) | 3/1 Flying; ETB `recruit()`. |
| 10 | **Roll-Roll-Roll-Roll** | HOB 54 (`a2e4099e-86bd-461f-87fa-7f7850ae7eec`) | Saga I–IV: exile up to 1 target creature or land you control; if you do, create delayed next-end-step trigger returning `Remembered` under `Owner`. |
| 11 | **Sound the Trumpets** | HOB 55 (`dd32a1dd-3541-4572-a717-1deabc14b827`) | Counter target spell; `If(Target.ManaValue <= 2)` -> `recruit()` (`target_property` reads retained `spell_info` even if countered or uncounterable). |
| 12 | **Gnashing of Teeth** | HOB 69 (`5d485d70-c7b9-40a4-9089-5e7f1c2b9213`) | Modal (choose 1): target creature -5/-5 + `ExileIfWouldDie` EOT; or creatures target player controls -1/-1 EOT. |
| 13 | **The Sackville-Bagginses** | HOB 83 (`ed87b471-79f9-45ec-9188-69e970f6121e`) | ETB `OptionalPayment(Sacrifice(another creature or artifact))` -> draw 1 & create `token.treasure`; `Sacrificed(you_control(token))` -> target opponent loses 1 life. |
| 14 | **The Misty Mountains Cold** | HOB 104 (`3d5f35ff-4146-4844-9da5-031461cc8c05`) | Saga I–IV: create `token.treasure`; `If(you_control(Treasure) >= 4)` -> sacrifice this, `WhenYouDo` create `token.dragon_6_6_r_flying`. |
| 15 | **Pinecone Strike** | HOB 107 (`ea174cea-40e5-424e-9734-e39aae6c6b17`) | Modal (`min: 1, up_to: Some(2)`): 3 damage + `ExileIfWouldDie` EOT to target creature; destroy target artifact token. |
| 16 | **Ragged Short Spear** | HOB 108 (`7bf81a8b-52ad-49f5-a3d4-22613cad3a3d`) | ETB `OptionalPayment(Discard(1))` -> draw 2; equipped +2/+0; Equip `{3}`. |
| 17 | **Stone-Giant of High Pass** | HOB 113 (`5f4f4683-ffd2-447a-932b-276f7fa17cca`) | Enters or attacks: create `token.stone_boulder`; `{2}{R}`, sacrifice an artifact: 4 damage to any target. |
| 18 | **Bard's Company** | HOB 146 (`d14aa2ff-7bbd-47a6-8e36-481e56302a62`) | `FlashIf(you_control(Human))`; static other creatures you control +1/+1; enters or attacks: `recruit()`. |
| 19 | **Mirkwood Nurturer** | HOB 160 (`704b45e4-566e-40f6-a33a-9151018b44e5`) | ETB return up to 1 other target permanent you control to hand; if you do, put a +1/+1 counter on this. |
| 20 | **Patient Instructor** | HOB 162 (`e4800508-8bb9-41bb-8712-b55fba7a80a5`) | Vigilance; ETB `recruit()`. |
| 21 | **Silvan Reveler** | HOB 163 (`c71b74fb-fb0c-4953-b536-7a3f283c6918`) | ETB draw 1, discard 1, if `Objects { of: CardsThisWay.matching(Land), in_zone: Some(Graveyard) } >= 1` -> move `CardsThisWay.matching(Land)` to battlefield tapped (honors "from your graveyard" if exile-replaced); `InGraveyard(EntersTheBattlefield(you_control(Land)))` -> `OptionalPayment({1}{G}{U})` -> return `ExactSource` to hand. |
| 22 | **The Black Arrow** | HOB 171 (`ab181190-d53d-4972-8cd5-8e54b45f2276`) | Flash; ETB 1 damage to any target, `Destroy(DamagedThisWay.matching(Dragon))`; equipped +1/+1 and reach; Equip `{1}`. |

### B. Waiting on small shared primitives (19 cards)

| Mechanism | Cards unlocked (19) |
|---|---|
| **M1 — Resumable draw replacements** | `Bard, King of Dale` (HOB 144, `c05c2aa6-29c7-40f8-872e-91099b9225c4`) |
| **M2 — Amass [subtype] N & `ObjectSelector::Amassed`** (built `d31d08609`) | `Azog, Moria's Ruin` (HOB 61, `135da718-affc-46ba-be57-c12c23b54dad`), `Down, Down to Goblin-town` (HOB 65, `b72e193c-e030-4936-9b79-c636eff750e1`), `Gathering of Darkness` (HOB 68, `2ce066be-e5ad-4b93-8245-1b5018990d03`), `Rage into the Valley` (HOB 79, `8651958c-3b94-47a9-a751-faf8f6236a42`), `Rhovanion Rampager` (HOB 82, `5ee45a5e-3650-47b3-8d31-6b1de9e27a14`), `Bothersome Noisemaker` (HOB 89, `cb25b11a-6bf5-4a9a-b60f-d4dcac3816d6`), `Goblin-town Flunkies` (HOB 100, `ccff3782-8609-494c-aeee-cd1436456dd0`), `Misty Mountains Raider` (HOB 105, `6dff14cd-b60b-48f4-9d9f-c9019b55df4c`), `Bolg of the North` (HOB 148, `7b2d2a7f-88e0-45a9-8579-a6736bcd66eb`), `Fearsome Goblin Pair` (HOB 156, `2efe2dc7-3eaa-47f6-b1ae-f974c4a8ae79`), `Goblin Plate Mail` (HOB 157, `cb982607-da37-4894-91a5-cf6307d4d703`), plus `Along the Crooked Way` (with M7) |
| **M7 — Unified graveyard-departure trigger** | `Along the Crooked Way` (HOB 60, `3696d65c-fffd-4685-bb2d-e8769bf476e3`) (also unifies `fin.rs::fang()`) |
| **M3 — Replacement-triggered reflexive occurrences** | `Head of the Hunt` (HOB 75, `3ffe34d4-72f4-4562-a948-8909b9321e59`) |
| **M4 — `WhileSourceOnBattlefield` + `PreventDamageDealtBy`** | `Old Fat Spider Can't See Me` (HOB 50, `4a865cea-f947-4736-8ace-ba478fceeb22`) |
| **M5 — Arbitrary-attachment `Effect::Attach` + `CardPredicate::equipped`** | `Dáin Ironfoot` (HOB 91, `7112e460-9160-4535-ad94-93f1f4ac04cf`) (also unifies `AttachSourceTo`) |
| **M6 — Delayed `x` capture, `PlayerSelector::SourceOwner`, triggered target division** | `The Eagles Are Coming!` (HOB 12, `0bda1b62-47fc-42c2-a841-ccad8ea0db48`), `Gandalf, Wandering Wizard` (HOB 41, `1f8403a2-849c-4a59-b0ed-c8803995028d`), `Gandalf, Spark Starter` (HOB 97, `7c5c6f1c-35cf-4172-b5a1-b73222b0723b`) |

### C. Token catalog (`managym/cards/src/tokens.rs`)

- **Already present (3):** `token.treasure`, `token.human_soldier` (1/1 W), `token.wolf` (2/2 G).
- **New tokens (6):**
  1. `token.goblin_army` — 0/0 black Goblin Army (`THOB` `2e2028b1-34c0-40b6-8f65-79f79a279996`, Slice 2).
  2. `token.axe` — colorless Artifact — Equipment (`named_face("Axe", ...)`), equipped +1/+0, Equip `{2}` (`THOB` `6f7a3999-e341-43bb-9b8f-6c1a05b98906`, Slice 4).
  3. `token.bird_soldier_4_4_w_flying` — 4/4 **white** Bird Soldier with flying (`THOB` `9ed2d2f3-e1b0-41e0-a29d-31624e5e9004`, Slice 4; note Scryfall's THOB token JSON omits `colors: ["W"]`, so explicitly set `Colors::from_iter([Color::White])` per Oracle text).
  4. `token.dwarf_2_2_r` — 2/2 red Dwarf (`THOB` `9fcb3a3f-c0d4-43d4-8549-826a38bfa27d`, Slice 5).
  5. `token.dragon_6_6_r_flying` — 6/6 red Dragon with flying (`TRTR` `84310f84-3e5f-4db8-bff1-16bef64de1a0` — earliest printing; also in THOB, Slice 5).
  6. `token.stone_boulder` — 3/1 colorless Artifact Creature — Wall with Defender (`named_face("Stone Boulder", ...)`, `THOB` `3440e247-a733-4609-9d80-d4a5fc58ae46`, Slice 5).

---

## Shared mechanisms

### M1 — Resumable draw replacements (`Bard, King of Dale`)

- **Comprehensive Rules:** CR 121.2 (drawing multiple cards is one draw at a time), CR 614.5 (each replacement effect applies at most once per event), CR 616.1 (affected player chooses order among competing draw replacements).
- **Single engine owner:** `managym/src/flow/proposed_event.rs` (unifies all draw replacement evaluation and deletes `Game::draw_replacement` in `managym/src/flow/zones.rs`).
- **Representation, wire & observation shapes:**
  - Extend `ReplacementEffect::DrawInstead` in `managym/state/src/ability.rs` with `#[serde(default, skip_serializing_if = "std::ops::Not::not")] except_first_in_draw_step: bool`. Existing `Eruth, Tormented Prophet` keeps identical serialized tokens.
  - Add `ProposedEvent::Draw { player: PlayerId, draw_step: bool }` to `managym/src/flow/proposed_event.rs`.
  - Add `TurnState::cards_drawn_this_draw_step: [u16; 2]` (4 bytes inline in `TurnState`), zeroed on entering `StepKind::Draw` in `tick.rs` and incremented only on a committed draw while `step == StepKind::Draw`.
  - Add `has_draw_replacement: bool` to `StaticKinds` (1 byte, zero-cost fast path when no draw replacement is active on board).
  - Add `draw_applied: Option<Box<Vec<ReplacementId>>>` (8 bytes inline) to `EffectFrame` so child frames spawned by a draw replacement (e.g. Bard's `[DrawCards(2)]`) inherit the parent draw's applied replacement set (CR 614.5), and have `Effect::DrawCards` return/accumulate `cards_drawn` across replaced draws without losing the enclosing `EffectFrame` (e.g. `Recruit` still discards after Bard doubles its draw).
  - Reuses existing `Decision::ChooseReplacement`; no new `Decision` variant, no v11 schema break, no new Scene fact column. `ReplacementEffect::DrawInstead`'s new `except_first_in_draw_step` field is appended to `observability.rs` and `ability_description.rs` / `record_vocabulary.rs`.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/draw.rs` (`start_draw_sequence_with_replacement_applied`, `draw_through_replacement_with_applied`, regression `teferi_ageless_insight_preserves_sub_ability_discard` at L1622) and `crates/engine/src/game/replacement.rs` (`ReplacementEvent::Draw`) propagate applied replacement IDs through nested draws and preserve the parent frame's remaining sub-effects.
  - **Forge:** `forge-game/src/main/java/forge/game/replacement/ReplaceDraw.java` (L60–64: `NotFirstCardInDrawStep` checks `p.numDrawnThisDrawStep() == 0 && ownDraw`), `ReplacementHandler.java`, `forge-gui/res/cardsfolder/b/bard_king_of_dale.txt`, `t/teferis_ageless_insight.txt`.
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/replacement/DrawExceptFirstDrawTwoReplacementEffect.java` forwards `event` into `controller.drawCards(2, source, game, event)` for CR 614.5 dedup alongside `CardsDrawnDuringDrawStepWatcher.java` and `Mage.Sets/src/mage/cards/t/TeferisAgelessInsight.java`.
- **Why this fits managym:** Unifying draw replacements into `proposed_event.rs` eliminates `zones.rs::draw_replacement`'s non-resumable single-choice shortcut, gives complete CR 616.1 choice offers between Bard and Eruth (skipping trivially when only one applies), keeps `Game` inline overhead to 4 bytes + 1 flag bit, and keeps fast-path draws on boards without draw replacements allocation-free for self-play and search forks.
- **Affected workload:** Draw steps and card-draw loops (`bench_steps`, self-play) and multi-replacement draw chains; see `bard-draw-chain` under `## Stress shapes`.
- **As built (`c0b67a694`):** see Slice 1 below; the tests are `hob::bard_draws_two_except_the_first_card_of_each_draw_step`, `hob::bard_doubles_the_cards_drawn_this_way`, `hob::bard_and_eruth_draw_replacements_are_ordered_per_draw`.
- **Directed Rust test (planned):** `hob::bard_king_of_dale_draw_replacements_and_eruth_order` — Scenario: Bard on battlefield during controller's draw step (first draw draws 1, second draw in same draw step draws 2); Bard + Eruth during main phase casting a draw spell (player chooses order: Bard-then-Eruth exiles 4 cards; Eruth-then-Bard exiles 2 cards); two Bards draw 4 cards per non-first draw without infinite recursion; Bard + `Recruit` draws 2 then discards 1.

---

### M2 — Amass [subtype] N & `ObjectSelector::Amassed` (`12 Amass cards`)

- **Comprehensive Rules:** CR 701.47a–e (create 0/0 [subtype] Army token if controller controls no Army creature; choose an Army creature you control; put N +1/+1 counters on it; if it isn't a [subtype], it becomes a [subtype] in addition to its other types; "the Army you amassed" refers to the chosen Army even if N = 0 or counters were replaced, and refers to nothing if no Army exists).
- **Single engine owner:** `managym/src/flow/resolution.rs` (resumable Amass step) + `managym/src/flow/proposed_event.rs` (`EventBinding::Amass` token-creation & counter-placement batches).
- **Representation, wire & observation shapes:**
  - Add `Effect::Amass { subtype: String, #[serde(rename = "token_name")] token: String, count: EffectValue }` and `ObjectSelector::Amassed` in `managym/state/src/ability.rs`.
  - Add `amassed: Option<ObjectId>` on `EffectFrame` (parallel to `this_way` / `damaged_this_way`).
  - Execution runs resumably in 4 stages with zero new `Decision` variants:
    1. Lock `n = evaluate_value(count)` (CR 608.2h).
    2. If controller controls no Army creature, propose `CreateTokens { token, count: 1 }` through `EventBatch` (`EventBinding::Amass`). On resume, if >= 1 controlled Army now exists (including 2 under `Bard, King of Dale`), continue with locked `n`; if 0 exist (e.g. token creation prevented/replaced by a non-Army), set `frame.amassed = None` and finish.
    3. Choose a controlled Army creature via existing `Decision::ChooseObject` (auto-skipped under `skip_trivial` when exactly 1 Army exists; complete sequential offer when >= 2 exist, e.g. Bard doubling or Changelings).
    4. Bind `frame.amassed = Some(army)`, propose `CounterChange(+1/+1, n)` via `EventBatch` when `n > 0` (so counter doublers / prevention apply cleanly), then add `Modification::AddSubtypes(vec![subtype])` (`EffectDuration::Indefinite`, Layer 4) if the chosen Army lacks that subtype in layered characteristics (order matches CR 701.47a: counters before subtype).
  - Append-only v11 observation tokens: `Effect::Amass`, `ObjectSelector::Amassed`, `EventBinding::Amass` added to `observability.rs`, `record_vocabulary.rs`, `ability_description.rs`, and `heuristic/knowledge.rs`. No Scene column changes.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/amass.rs` (`resolve`, `continue_amass_after_token_creation`, `continue_amass_on_army`, `finalize_amass`) splits token creation and counter placement across continuations, but auto-picks the lowest `ObjectId` in `find_army` (L68–82) and mutates `base_card_types` directly (L156–157). Managym improves on both: complete `ChooseObject` offer + Layer-4 `AddSubtypes` effect.
  - **Forge:** `forge-game/src/main/java/forge/game/ability/effects/AmassEffect.java` (L68–123: checks controlled Army, creates token, `chooseSingleEntityForEffect`, `RememberAmass`, `GameEntityCounterTable`, continuous `AddType`), `forge-gui/res/cardsfolder/g/goblin_plate_mail.txt`, `b/bolg_of_the_north.txt`.
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/keyword/AmassEffect.java` (`doAmass` L108–146: creates token if none, prompts when `possibleTargets.size() > 1`, applies `AddCardSubTypeTargetEffect` — note XMage adds subtype before counters whereas CR 701.47a places counters first).
- **Why this fits managym:** Reusing `Decision::ChooseObject` + `EventBatch` keeps branching minimal (1 Army skips trivially under `skip_trivial`) while preserving complete offers for Bard-doubled tokens and Changelings, respects Layer 4 continuously for `layers.rs` / search forks, and cleanly supports follow-up selectors like `Goblin Plate Mail`'s `Attach(This, Amassed)` and `Bolg of the North`'s `Damage(Amassed, Target)` + `ExcessDamage`.
- **Affected workload:** Multi-Army boards (Changelings / Bard token doubling) + spell-trigger chains; see `amass-army-choice` under `## Stress shapes`.
- **Directed Rust test:** `hob::amass_goblins_bard_doubling_and_goblin_plate_mail_choice` — Scenario: `Bard, King of Dale` on battlefield, cast `Goblin Plate Mail` (ETB amass Goblins 2, attach to Army you amassed). Two 0/0 Goblin Army tokens enter; player chooses which receives two +1/+1 counters (the other dies to SBAs as 0/0 after resolution) and `Goblin Plate Mail` attaches to the chosen `Amassed` Army; amassing on a non-Goblin Changeling/Army adds `Goblin` in Layer 4.

---

### M3 — Replacement-triggered reflexive occurrences (`Head of the Hunt`)

- **Comprehensive Rules:** CR 614.6 (a replacement effect's modified event happens instead of the original), CR 603.12 (reflexive triggered ability created only when the action in the replacement actually occurs; uses the stack and can be responded to).
- **Single engine owner:** `managym/src/flow/proposed_event.rs`.
- **Representation, wire & observation shapes:**
  - Extend `ReplacementEffect::ExileIfWouldDie` in `managym/state/src/ability.rs` with `#[serde(default, skip_serializing_if = "Vec::is_empty")] then: Vec<Effect>`. Existing `ExileIfWouldDie` callers (`Gnashing of Teeth`, `Pinecone Strike`, FRA cards) serialize identically with zero token drift.
  - On `PendingEvent`, add `reflexive_triggers: Option<Box<Vec<ReflexiveTriggerPayload>>>` (8 bytes inline, `None` on every ordinary move) recording `{ source, controller, effects, x }` only when `ExileIfWouldDie` with non-empty `then` is actually applied during `apply_proposed_event`.
  - After the event commits in `commit_event_batch` (mirroring `removed_this_way` / `enqueue_inline_trigger` at `proposed_event.rs:1764`), enqueue each recorded reflexive trigger onto `pending_triggers` so it goes on the stack normally (unlike Kalitas's inline token creation).
  - If a competing replacement (e.g. `Gnashing of Teeth`) exiles the creature first, `Head of the Hunt`'s replacement does not apply and queues no Wolf trigger. If `Head of the Hunt` dies simultaneously with opposing creatures (Wrath), its replacement was active as the batch was proposed, so opposing creatures are exiled and each exiled creature queues a reflexive Wolf trigger.
  - Append-only observation tokens: `then` field on `ReplacementEffect::ExileIfWouldDie` wired in `observability.rs` and `ability_description.rs`.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/replacement.rs` (`stash_post_replacement_continuation` at L1083 handles post-replacement continuations; no direct `ExileIfWouldDie` reflexive trigger found).
  - **Forge:** `forge-gui/res/cardsfolder/h/head_of_the_hunt.txt` models this explicitly as `R:Event$ Moved` -> `DB$ ChangeZone` + `SubAbility$ DBImmediateTrigger` (`DB$ ImmediateTrigger` -> `DB$ Token`), contrasting with `k/kalitas_traitor_of_ghet.txt` which creates the token inline inside the replacement.
  - **XMage:** `Mage.Sets/src/mage/cards/k/KalitasTraitorOfGhet.java` implements inline replacement tokens and `ReflexiveTriggeredAbility` implements CR 603.12 reflexive triggers; no HOB `HeadOfTheHunt` card implementation exists yet in XMage.
- **Why this fits managym:** Keeps `PendingEvent` compact (`Option<Box<...>>` = 1 pointer, zero heap allocation on non-reflexive moves), preserves exact CR 603.12 stack interaction (opponents can respond to the Wolf trigger), and respects CR 616.1 when competing exile replacements exist.
- **Affected workload:** Mass creature destruction with `Head of the Hunt` on board; see `head-of-hunt-wrath` under `## Stress shapes`.
- **Directed Rust test:** `hob::head_of_the_hunt_simultaneous_wrath_and_competing_exile` — Scenario: (1) `Head of the Hunt` + two opposing creatures die simultaneously to a board wipe -> both opposing creatures are exiled and two reflexive 2/2 Wolf triggers go on the stack; (2) an opposing creature hit by `Gnashing of Teeth` dies and its controller chooses `Gnashing of Teeth`'s exile replacement first -> creature is exiled, zero Wolf triggers fire.

---

### M4 — `EffectDuration::WhileSourceOnBattlefield` & `Modification::PreventDamageDealtBy` (`Old Fat Spider Can't See Me`)

- **Comprehensive Rules:** CR 611.2b (duration "for as long as [source] remains on the battlefield" starts only if source is currently on the battlefield and persists through control changes until source leaves the battlefield), CR 615.1a / 615.12 (prevention effect created by a resolving spell/ability is an engine prevention effect on damage dealt by the affected object — not a granted ability — so ability removal does not strip it, and "damage can't be prevented" overrides it).
- **Single engine owner:** `managym/src/flow/effects.rs` (duration lifecycle) + `managym/src/flow/proposed_event.rs` (`damage_replacement_candidates`).
- **Representation, wire & observation shapes:**
  - Add `EffectDuration::WhileSourceOnBattlefield` in `managym/state/src/effect.rs`. In `effects.rs`, applying an effect with `WhileSourceOnBattlefield` is a no-op if `source_object` is no longer on the battlefield (CR 611.2b); `end_effects_on` removes it when `source_object` leaves the battlefield; `end_effects_for_control_change` does **not** end it (unlike `WhileSourceControlled`).
  - Add `Modification::PreventDamageDealtBy` in `managym/state/src/effect.rs`, appended to `EFFECT_RECORD_NAMES` in `managym/src/agent/record_vocabulary.rs` (append-only v11).
  - In `proposed_event.rs::damage_replacement_candidates`, inspect active continuous effects targeting `damage_source` for `Modification::PreventDamageDealtBy` and emit a `ModifyDamage { PreventAll }` replacement candidate (so CR 615.12 "damage can't be prevented" and CR 616.1 replacement ordering work automatically without extra branching).
  - Add descriptions/tokens in `ability_description.rs`, `observability.rs`, and `heuristic/knowledge.rs`. No Scene column changes.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/replacement.rs` models damage-prevention shields in the damage replacement pipeline; no direct `WhileSourceOnBattlefield` + `PreventDamageDealtBy` card precedent found.
  - **Forge:** `forge-gui/res/cardsfolder/o/old_fat_spider_cant_see_me.txt` uses `Duration$ AsLongAsInPlay` paired with `forge-game/src/main/java/forge/game/replacement/ReplaceDamage.java`, but grants the keyword text `"Prevent all damage that would be dealt by CARDNAME."` (which ability-removal effects would erroneously strip).
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/PreventDamageByTargetEffect.java` subclasses `PreventionEffectImpl` with `Duration.WhileOnBattlefield`, keeping prevention off the target's ability list so ability removal cannot clear it.
- **Why this fits managym:** Modeling prevention as a continuous `Modification` consulted by `damage_replacement_candidates` avoids granting a fake ability (preserving CR 615.1a under `LoseAllAbilities`), reuses the existing damage-replacement pipeline for CR 615.12/616.1, adds zero per-object memory, and reuses `end_effects_on` cleanup on zone exit.
- **Affected workload:** Damage events on boards with active continuous effects (O(active continuous effects targeting `damage_source`), negligible on ordinary boards; covered alongside `head-of-hunt-wrath` / Saga IV cleanup).
- **Directed Rust test:** `hob::old_fat_spider_duration_control_change_ability_loss_and_unpreventable` — Scenario: Saga chapters I–III prevent all damage dealt by a target creature; (1) opponent gains control of the Saga -> prevention remains active; (2) affected creature loses all abilities -> damage is still prevented; (3) "damage can't be prevented" effect lets damage through; (4) chapter IV resolves and Saga is sacrificed -> prevention ends immediately.

---

### M5 — Arbitrary-attachment `Effect::Attach` & `CardPredicate::equipped` (`Dáin Ironfoot`)

- **Comprehensive Rules:** CR 701.3a–b (attach an object other than the source to a target permanent), CR 301.5c (Equipment attached to a creature makes it "equipped"), CR 603.12 (single reflexive trigger attaches all Axe tokens created by the trigger — including 2 under Bard — to the chosen creature).
- **Single engine owner:** `managym/src/flow/resolution.rs` (attachment execution) + `managym/src/flow/{statics,layers}.rs` (`CardPredicate::equipped` matching & read-set tracking).
- **Representation, wire & observation shapes:**
  - Unify `Effect::AttachSourceTo { what }` into:
    ```rust
    Effect::Attach {
        #[serde(default = "ObjectSelector::this", skip_serializing_if = "ObjectSelector::is_this")]
        attachment: ObjectSelector,
        what: ObjectSelector,
    }
    ```
    in `managym/state/src/ability.rs`, deleting `Effect::AttachSourceTo` and registering `(Variant, "Effect::AttachSourceTo", Some("Effect::Attach"))` + `(Structure, "/Effect::AttachSourceTo", Some("/Effect::Attach"))` in `managym/src/cards/token_renames.rs` so existing TLA+FDN checkpoints inherit the learned vector and existing callers serialize identically (`attachment: This` skipped).
  - Generalize `resolution.rs::attach_source_to` -> `attach_permanent_to(attachment_id, host_id)` (preserving Aura spell `FrameCompletion::Spell` handling when `attachment` is `This`). For `Dáin Ironfoot`: `[CreateToken("token.axe", 1), If(CreatedThisWay.count() >= 1, [Remember(CreatedThisWay), WhenYouDo([Attach(Remembered, Target(creature_you_control))])])]`.
  - Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] equipped: bool` to `CardPredicate` in `managym/state/src/predicate.rs`. Matches battlefield permanents that have at least one non-phased-out permanent attached to them with subtype `"Equipment"` in layered characteristics (distinct from Auras).
  - Update `CardPredicate::only_card_types`, `layers.rs` static read-set classification (an `equipped` predicate depends on attachments + Layer 4 subtypes), `mana/profile.rs`, `ability_description.rs`, `observability.rs`, and `heuristic/knowledge.rs`.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/attach.rs` (`Effect::Attach { attachment, .. }`, `resolve_attachment_ids`, `resolve_reflexive_attach`) already uses one unified `Attach` effect for source and non-source attachments.
  - **Forge:** `forge-game/src/main/java/forge/game/ability/effects/AttachEffect.java` supports an optional `Object$` parameter for non-source attachments, and `forge-gui/res/cardsfolder/d/dain_ironfoot.txt` uses `Creature.equipped+attacking` (note: Forge's `RememberEach$ True` erroneously queues two separate triggers under token doubling; our `Remember(CreatedThisWay)` + single `WhenYouDo` faithfully follows CR 603.12).
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/AttachEffect.java` and `Mage/src/main/java/mage/filter/predicate/permanent/EquippedPredicate.java` (`anyMatch(attachment -> attachment.hasSubtype(SubType.EQUIPMENT, game))`).
- **Why this fits managym:** Eliminates a split vocabulary (`AttachSourceTo` vs a hypothetical `AttachRememberedTo`), preserves checkpoint compatibility via `token_renames.rs`, keeps `CardPredicate::equipped` O(attachments on host) with proper layer read-set invalidation, and lets `Dwarven Shortsword` + `Dáin Ironfoot` share one attachment path.
- **Affected workload:** Combat-phase anthem evaluation (`layers.rs` cache invalidation on attach/unattach) and Bard + Dáin token creation; bounded by attachment count on attacking creatures.
- **Directed Rust test:** `hob::dain_ironfoot_bard_double_axe_and_equipped_vs_aura` — Scenario: (1) `Dáin Ironfoot` + `Bard, King of Dale` -> ETB creates two Axe tokens and puts **one** reflexive trigger on the stack attaching both Axes to one target creature you control; (2) when Dáin attacks, an attacking creature with an Equipment gains double strike, while an attacker with only an Aura (and Dáin itself) does not.

---

### M6 — Delayed-trigger captured count (`DelayedTrigger.x`), `PlayerSelector::SourceOwner`, and triggered-ability target division (`The Eagles Are Coming!`, `Gandalf, Wandering Wizard`, `Gandalf, Spark Starter`)

- **Comprehensive Rules:** CR 603.7 / 608.2h (delayed trigger captures a value determined when the creating effect resolves, e.g. the count of creatures actually returned to hand by `The Eagles Are Coming!`), CR 108.3 (`SourceOwner` — `Gandalf, Wandering Wizard` puts itself into its **owner's** library even if stolen by an opponent), CR 603.3d / 601.2d (triggered ability dividing damage among targets locks integer >= 1 shares when placed on the stack; if a target becomes illegal, its share is lost).
- **Single engine owners:**
  - `managym/src/flow/{resolution,triggers}.rs` & `managym/state/src/trigger.rs` (delayed `x` capture and `PlayerSelector::SourceOwner`).
  - `managym/src/flow/{game,play,triggers}.rs` (`DivisionParent::Trigger` sharing `begin_division` / `advance_division`).
- **Representation, wire & observation shapes:**
  - `Effect::CreateDelayedTrigger`: add `#[serde(default, skip_serializing_if = "Option::is_none")] x: Option<Box<EffectValue>>` (mirrors `Effect::WhenYouDo`, zero serialization drift on existing delayed triggers). `DelayedTrigger` gets `#[serde(default, skip_serializing_if = "crate::state::is_zero")] pub x: i32` (4 bytes), evaluated when `CreateDelayedTrigger` resolves and copied to `PendingTrigger.x` when the delayed trigger fires.
  - `PlayerSelector::SourceOwner` in `managym/state/src/ability.rs`: resolves owner of `frame.source()` via live object, LKI snapshot, or `objects.provenance` (so even if Gandalf left the battlefield before its trigger resolves, its owner is still known; note `Gandalf, Wandering Wizard`'s library placement checks that `ExactSource` is still on the battlefield).
  - Triggered target division: add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub target_divisions: Vec<i32>` to `PendingTrigger` and `TriggeredAbilityOnStack`, and add `DivisionParent::Trigger(Box<TriggerPlacement>)` to the existing division state machine in `play.rs` / `game.rs`. When placing a triggered ability whose `TargetRequirement` has `divide: Some(total)` and `targets.len() >= 2`, invoke the existing `begin_division` -> `Decision::DivideAmount` -> `advance_division` flow (auto-assigning `[total]` when 1 target is chosen), then push onto the stack where `stacked.target_divisions()` already drives `Effect::DealDividedDamage`.
  - No new `Decision` variant; no Scene column changes. Append `PlayerSelector::SourceOwner` and `CreateDelayedTrigger.x` to `observability.rs`, `record_vocabulary.rs`, `ability_description.rs`, and `heuristic/knowledge.rs`.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/delayed_trigger.rs` (L471–507 snapshots the returned-object count into `QuantityExpr::Fixed` on the delayed trigger) and `crates/engine/src/game/triggers.rs` (L15335, L15959, L16305, L41358 implement CR 603.3d target division during trigger placement).
  - **Forge:** `forge-gui/res/cardsfolder/t/the_eagles_are_coming.txt` (`RememberObjects$ Remembered` + `TokenX:Remembered$Amount`) and `b/bogardan_hellkite.txt` (`TargetMin$ 1 | TargetMax$ 5 | DividedAsYouChoose$ 5` on an ETB trigger).
  - **XMage:** `Mage.Sets/src/mage/cards/b/BogardanHellkite.java` (`TargetAnyTargetAmount(5)` on `EntersBattlefieldTriggeredAbility`); no HOB Eagles/Gandalf cards yet in XMage.
- **Why this fits managym:** Reusing `Decision::DivideAmount` and `Effect::WhenYouDo`'s `x: Option<Box<EffectValue>>` pattern avoids parallel mechanisms, bounds `Gandalf, Spark Starter` to at most 3 targets (3 damage with >= 1 per target), preserves exact fork/replay state, and keeps `DelayedTrigger` inline (+4 bytes).
- **Affected workload:** Multi-target bounce & upkeep token bursts, plus ETB divided damage on wide boards; see `gandalf-spark-division` and `eagles-kicked-bounce` under `## Stress shapes`.
- **Directed Rust tests:**
  1. `hob::the_eagles_are_coming_kicked_captures_actual_returned_count` — Scenario (corrected in 4b per rulings): kicked Eagles targets 3 owned creatures + 1 token, one creature leaves in response; the 2 remaining creatures and the token reach hand and are counted (tokens count); the next upkeep creates exactly 3 Bird Soldiers, even after a returned card left the hand, and no later upkeep creates more.
  2. `hob::gandalf_wandering_wizard_owner_library_when_stolen` — Scenario (corrected in 4b per Oracle: "{6}: Gandalf's owner shuffles him into their library and draws three cards"): opponent steals Gandalf and activates it -> Gandalf goes into its **owner's** library and the owner draws 3; if Gandalf leaves in response, it stays where it went and the owner still draws 3.
  3. `hob::gandalf_spark_starter_divided_damage_and_illegal_target` — Scenario: Gandalf ETB divides 3 damage as 2 + 1 across two creatures; first target is removed in response -> second target still takes exactly 1 damage (not 3).

---

### M7 — Unified graveyard-departure trigger (`TriggerCondition::LeavesGraveyard` — `Along the Crooked Way` & `Fang, Fearless l'Cie`)

- **Comprehensive Rules:** CR 603.10a (zone-change triggers that watch cards leaving a graveyard look back in time to just before the move, firing once per matching card for "Whenever a [predicate] card leaves your graveyard" and once per event batch for "Whenever one or more cards leave your graveyard").
- **Single engine owner:** `managym/src/flow/triggers.rs` (unifies and deletes `TriggerCondition::CardsLeaveYourGraveyard`, migrating its sole user `fin.rs::fang()`).
- **Representation, wire & observation shapes:**
  - Replace `TriggerCondition::CardsLeaveYourGraveyard` in `managym/state/src/ability.rs` with:
    ```rust
    TriggerCondition::LeavesGraveyard {
        whose: Actor,
        #[serde(default, skip_serializing_if = "CardPredicate::is_any")]
        predicate: CardPredicate,
        per: Per,
    }
    ```
    - `Along the Crooked Way`: `LeavesGraveyard { whose: Actor::You, predicate: CardPredicate::creature(), per: Per::Object }`.
    - `Fang, Fearless l'Cie` (`fin.rs`): `LeavesGraveyard { whose: Actor::You, predicate: CardPredicate::any(), per: Per::Batch }`.
  - In `triggers.rs::drain_pending_events`, for each `Event::CardMoved { from: Some(ZoneType::Graveyard), to, kind: ObjectKind::Card, .. }` where `to != ZoneType::Graveyard`: check pre-batch `graveyard_sources` (`TriggerIndex` bucket), match `whose` against the moved card's owner and `recorded_object_matches_predicate` against its pre-move characteristics. Queue one trigger per matching card when `per == Per::Object`, or deduplicate per `(source, ability_index)` per event batch when `per == Per::Batch`.
  - `CardsLeaveYourGraveyard` is FIN-only (not in TLA+FDN champion checkpoint); verify with `test_checkpoint_binding.py` and add a `token_renames.rs` retirement entry only if any historical fixture references it. Update `observability.rs`, `record_vocabulary.rs`, `ability_description.rs`, and `heuristic/knowledge.rs`.
- **External engine precedents:**
  - **Phase:** `crates/engine/src/game/triggers.rs` (L27855 `TriggerMode::ChangesZone` with `origin: Some(Zone::Graveyard)` and predicate filter).
  - **Forge:** `forge-gui/res/cardsfolder/a/along_the_crooked_way.txt` and `s/syr_konrad_the_grim.txt` (`T:Mode$ ChangesZone | Origin$ Graveyard | Destination$ Any | ValidCard$ Creature.YouOwn`).
  - **XMage:** `Mage/src/main/java/mage/abilities/common/CardsLeaveGraveyardTriggeredAbility.java` (batch + `FilterCard`) and `Mage.Sets/src/mage/cards/s/SyrKonradTheGrim.java` (per-card `ZONE_CHANGE` from `Zone.GRAVEYARD`).
- **Why this fits managym:** Follows the exact `whose + predicate + per: Per` pattern already used by `Attacks` and `EntersTheBattlefield`, removes a single-card special case (`CardsLeaveYourGraveyard`), and reuses `TriggerIndex`'s existing `graveyard_sources` bucket with zero extra scan on boards without graveyard-departure triggers.
- **Affected workload:** Mass graveyard exile with `Along the Crooked Way` on board; see `along-crooked-way-mass-exile` under `## Stress shapes`.
- **Directed Rust test:** `hob::along_the_crooked_way_per_creature_and_batch_exile` — Scenario: three creature cards and two noncreature cards are exiled from controller's graveyard in one simultaneous batch -> triggers exactly 3 times (amassing Goblins 1 three times), while noncreature departures and opponent graveyard departures do not trigger; `fin::fang_*` regression still fires once per batch.

---

## Stress shapes

For `card-perf` (`managym/examples/bench_states/hob.rs`, registered in Slice 6):

- **`bard-draw-chain`** (linked: `M1`): `Bard, King of Dale` + `Eruth, Tormented Prophet` + N consecutive draws (`Rage into the Valley` / `Recruit` chain, N = 4, 8, 16); decision reached: `ChooseReplacement` on draw; grows: chained replacement decisions and per-draw `EventBatch` evaluations (plus zero-overhead control without Bard/Eruth via `StaticKinds`).
- **`amass-army-choice`** (linked: `M2`): N distinct controlled Army creatures (Goblin Army + Bard-doubled tokens / Changelings) + `Bothersome Noisemaker` / `Goblin Plate Mail` resolving amass; decision reached: `ChooseObject` for Army selection; grows: distinct Army offers and Layer-4 `AddSubtypes` active effects.
- **`along-crooked-way-mass-exile`** (linked: `M7`, `M2`): `Along the Crooked Way` + N creature cards in graveyard exiled simultaneously; step reached: trigger collection & placement (`ChooseTriggerOrder`); grows: N per-card triggers queued simultaneously from a single batch.
- **`head-of-hunt-wrath`** (linked: `M3`, `M4`): `Head of the Hunt` + N opposing creatures dying simultaneously (with optional competing `ExileIfWouldDie`); decision reached: `ChooseReplacement` + N reflexive Wolf triggers; grows: batch `PendingEvent` count and reflexive trigger queue size.
- **`gandalf-spark-division`** (linked: `M6`): `Gandalf, Spark Starter` entering onto a battlefield with N legal creature targets; decision reached: target selection & `DivideAmount` among 1–3 targets; grows: distinct legal targets while verifying division branching stays capped at 3 targets.
- **`eagles-kicked-bounce`** (linked: `M6`): Kicked `The Eagles Are Coming!` with N owned creatures on battlefield; decision reached: sequential "any number" target selection + upkeep token creation (doubled with Bard); grows: sequential target picks and simultaneous token creation batch size.

---

## Card performance check

**Route to `optimize`.** The default `bench_search` used 2.24% more retired
instructions on this branch with identical action scores. Scope
`engine-measure` to that regression and the search replies at four HOB
checkpoints: `amass-army-choice/army`, `gandalf-spark-division/targets`,
`head-of-hunt-wrath/wolves` and `along-crooked-way-mass-exile/triggers`.
Pre-existing shared engine costs belong in `engine-performance` Tasks.

### Curated matchup

Built the same locked release examples at the synchronized Task base and
candidate, using the workspace default members without the `benchmark`
feature. Each binary ran once with its default arguments on the same host.
`/usr/bin/time -l` measured the process directly.

| Workload | Base `8936514ea0` instructions | Candidate `b3b7644e24` instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,870,708,673 | 37,356,792,548 | +1.32% |
| `bench_search` | 653,034,819,459 | 667,654,619,757 | +2.24% |

Both builds completed all 512 games in 117,146 steps with digest
`14376018159429316568`. Search matched at every decision on legal action
count and matched each seed's full score digest, with 40 decisions per
seed and zero simulation caps.

| Search seed | Simulations | BLAKE3 score digest on both builds |
|---|---:|---|
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

### HOB boards

Measured candidate `b3b7644e24` on an Apple M4 Max with macOS 26.7.4 and
Rust 1.98.1. The release `bench_states` harness ran all six HOB recipes at
N = 4, 8 and 16, through every default layer. Payment calls and expanded
payment states were zero in all 315 rows. To measure the work in each cell,
a temporary copy of the example read macOS `ri_instructions` immediately
around the layer operation. Values below are medians of three, excluding
fixture setup and the harness's outer fork. The copy reproduced every stock
work counter and digest.

| Recipe | Search checkpoint | Instructions per search reply, millions (4 / 8 / 16) | Simulations per reply | Instructions to resolve the spell or ability, thousands (4 / 8 / 16) |
|---|---|---:|---:|---:|
| `bard-draw-chain` | replacement | 5.61 / 5.54 / 5.71 | 8 / 8 / 8 | 203 / 217 / 243 |
| `amass-army-choice` | army | 4.67 / 10.44 / 28.67 | 16 / 32 / 64 | 174 / 210 / 293 |
| `along-crooked-way-mass-exile` | triggers | 4.14 / 2.51 / 5.56 | 16 / 32 / 64 | 161 / 237 / 393 |
| `head-of-hunt-wrath` | wolves | 4.97 / 3.04 / 8.07 | 16 / 32 / 64 | 190 / 313 / 568 |
| `gandalf-spark-division` | targets | 8.49 / 16.46 / 40.07 | 28 / 44 / 76 | 107 / 129 / 174 |
| `eagles-kicked-bounce` | upkeep | 6.82 / 10.64 / 20.71 | 8 / 8 / 8 | 199 / 321 / 641 |

The resolution column measures one `step:resolve` through the next decision.
For Bard that step reaches the first replacement choice. Gandalf's subsequent
`divide` checkpoint used 4.02 / 4.89 / 6.97 million instructions at eight
simulations each. Selecting one Army cost 101 / 125 / 170 thousand instructions
and selecting one Gandalf target cost 67 / 84 / 120 thousand. Search from those
choices grew to 6.14× and 4.72× the size-4 instruction count, respectively.

Four steps can finish ordering four simultaneous triggers. Sizes 8, 12 and
16 keep the rollout in the larger queue and use 32, 48 and 64 simulations.
Across those sizes, Head's `wolves` search took 3.04 / 5.24 / 8.07 million
instructions. Along's `triggers` search showed a smaller increase at
2.51 / 3.99 / 5.56 million. Doubling the larger queue from 8 to 16 cost
2.65× for Head and 2.22× for Along. The Eagles upkeep search took
10.64 / 15.56 / 20.71 million at a fixed eight simulations across the same
three sizes.

Stock all-layer digests, with the six recipes in harness order, were
`924688d1e805726190d2c5fe9b5d27bf147a088092f1331bd93ed59ccff67641`
for `--sizes 4` (105 rows) and
`b922d65b52fe45f7c506e6f8457325ab334b5a12651bcf37d3940bb75f989ea2`
for `--sizes 8,16` (210 rows). Peak RSS was 42 MiB at size 4. A 4× projection
for size 16 was 167 MiB on the 128 GiB host. The larger run peaked at 42 MiB.

## Engine measurements

**Record a draw without invalidating the entire board.**
The candidate spent 4.34% of curated search samples in the turn-based draw,
up from 2.67% on base. Steps that recorded a draw accounted for 87% of the
extra instructions inside `Env::step` on the separate random-play workload.

### Curated comparison

The native sources at `6333548590` are identical to the card-performance
candidate `b3b7644e24`. A second run against `8936514ea0` used the CI
workspace release build, default arguments and no benchmark counters.
The preceding table supplies the original instruction baseline and digests.
These wall times and instruction counts come from independent, unsampled
processes measured with `/usr/bin/time -l` on the same M4 Max.

| Workload | Base wall | Candidate wall | Base retired instructions | Candidate retired instructions |
|---|---:|---:|---:|---:|
| `bench_steps` | 3.40 s | 3.37 s | 36,885,428,824 | 37,378,899,093 (+1.34%) |
| `bench_search` | 42.14 s | 48.69 s | 653,010,120,580 | 667,598,853,323 (+2.23%) |

Host contention limits wall-time comparisons. Steps again matched on all
117,146 decisions' aggregate digest. All three search score digests, action
counts, simulation counts and cap hits matched between builds.

Separate 1 ms macOS `sample` profiles covered the three default search seeds
on both builds. The denominator is stacks inside `flat_mc_scores`. The
turn-based draw is the direct `turn_tick → draw` (base) or
`turn_tick → run_draws` (candidate) call. It accounted for 2,076/77,869 and
2,223/51,209 samples respectively. Excluding its nested
`move_object_with_entry` left 170 and 1,019 samples. On the candidate,
685 of those 1,019 passed through `drain_pending_events`, 525 through
`trigger_index` and 414 through `evaluate_board`. Those counts overlap.
The base also matches draw triggers later in the step, so time under a
different caller alone cannot establish extra work.

A temporary copy of `bench_steps` read macOS `ri_instructions` immediately
around each `Env::step`. It grouped nonterminal steps by whether the
per-seat draw counts, summed at the end of the step, increased (counting
from zero across a turn boundary). Both builds produced the stock digest.

| Step group | Steps on each build | Base instructions | Candidate instructions | Difference |
|---|---:|---:|---:|---:|
| Recorded a draw | 14,867 | 7,309,320,645 | 7,715,660,444 | +406,339,799 |
| Other nonterminal steps | 101,767 | 28,754,294,116 | 28,812,266,379 | +57,972,263 |
| Terminal steps | 512 | 225,572,619 | 226,904,559 | +1,331,940 |

With the benchmark counters enabled, those same draw steps rebuilt 79,872
layer boards and 73,498 trigger indexes on base, versus 95,406 and 89,032
on the candidate. Draw steps account for 15,534 of the 15,727 additional
rebuilds of each kind across all steps. The stock counter-enabled
`bench_steps` reproduced the rise from 238,566 to 254,293 boards and from
191,146 to 206,873 trigger indexes.

### HOB search profiles

The stock release `bench_states` run repeated all six recipes at sizes 4,
8 and 16. Its 105-row and 210-row digests matched the card-performance
receipts above. For CPU sampling only, a temporary copy selected one
size-16 checkpoint per process and used 16 worlds × 4 rollouts. It kept the
four-step horizon, seed 23 and the harness's three replies. Only stacks
inside search count below. Instructions per simulation use the ordinary
4-world replies from the preceding measurements.

| Checkpoint | Thousands of instructions per simulation, size 8 → 16 | Size-16 CPU samples |
|---|---:|---|
| Army choice | 326 → 448 | 66/76 in `Game::step`, including 18 in `layer_board` and 15 in `advance_target_selection` |
| Gandalf targets | 374 → 527 | 119/134 in `random_playout`, 31/134 in `layer_board`, 4/134 in `trigger_requirements` |
| Head's Wolves | 95 → 126 | 6/20 in `Game::clone`, 6/20 in `flush_triggers` |
| Along's triggers | 78 → 87 | 6/17 in `Game::clone`, 4/17 in `layer_board` |

At sizes 8 and 16, both trigger-order searches made 32 and 64 simulations
and rebuilt 168 and 328 boards respectively. Army choice also doubled its
simulations. Gandalf went from 44 to 76. Each search scores every legal
action on a growing board. The short trigger profiles support only coarse
attribution. They leave no separate HOB-specific optimization to schedule.
Shared board evaluation, game cloning and ordering large trigger queues
remain follow-ups for `engine-performance` if those workloads warrant them.

### Performance slice 1 — Completed draws advance the history revision

Implemented in `1c85601c51` from pass start `1f265358f6`. After the
library-to-hand move, `TrackedState::record_draw` updates the active
player's step flag and returns the drawing seat's ordinal for `CardDrawn`.
The regression test compares a committed active-player draw with the same
zone move in a fork. Only the draw advances the history revision once more.

| Default workload | Before, retired instructions | After, retired instructions | Change | After vs. Task base | After wall |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 37,378,899,093 | 37,014,632,685 | −0.97% | +0.35% | 2.98 s |
| `bench_search` | 667,598,853,323 | 655,718,650,284 | −1.78% | +0.41% | 46.94 s |

The prior profile supplies the before and Task-base measurements above.
The sync at pass start changed no native sources. The candidate used the
same locked workspace release examples and default arguments on the M4 Max.
All 512 games completed in 117,146 steps with the recorded digest. All three
search score digests and simulation counts matched, with zero cap hits.

The counter-enabled step run (3.01 s) returned to the Task base's 238,566
layer boards and 191,146 trigger indexes, eliminating 15,727 rebuilds of
each. The six HOB recipes kept both aggregate digests above and every row's
output and payment witness. Total layer boards in the 105 size-4 rows fell
from 1,800 to 1,738 (0.70 s), and in the 210 size-8/16 rows from 5,734 to
5,595 (0.07 s). No row rebuilt more boards. Peak RSS was 43 MiB or less.

The debug layer and payment checks and HOB benchmark self-test passed
(18 tests, 58.30 s including build and the first regression-test attempt).
The first fixture had played out its library. The corrected regression
uses a fresh game and passed in 41.97 s including compilation.

The pass-scoped verifier (`--base 1f265358f6`) passed in 517.41 s with
2,672 Rust tests and 231 Python tests. The card checks include Bard's
first draw, Bard and Eruth's replacement order, Eruth on an empty library,
second-draw trigger ordinals and history-dependent power. The full suites
and the Engine Budget comparison on the CI runner remain for CI.

### Performance review — advance

The draw-history change removed all 15,727 excess layer-board rebuilds and
all 15,727 excess trigger-index rebuilds in curated play. The search
instruction saving reproduced. The smaller step saving varied across runs.

The review rebuilt the locked release examples without benchmark counters
on the same M4 Max at `7dceb44439`. Its native sources match `1c85601c51`.
The synchronized base `4c92fda1b4` and measured base `8936514ea0` have
identical Rust sources and lockfile. The base numbers below come from the
earlier run, and the candidate numbers are fresh unsampled processes.

| Default workload | Review retired instructions | vs. base | vs. before the fix | Review wall |
|---|---:|---:|---:|---:|
| `bench_steps` | 37,390,758,270 | +1.37% | +0.03% | 17.19 s |
| `bench_search` | 657,068,868,575 | +0.62% | −1.58% | 153.84 s |

Host contention precludes a wall-time gain claim. Both the unsampled
and separately sampled runs reproduced the 117,146-step digest across
512 completed games and all three full search score digests, with the
same simulation counts and zero cap hits. The draw-revision regression
and eight Bard debug tests also passed in review.

In a 75 s, 1 ms search profile, 2,108 of 61,172 samples inside
`flat_mc_scores` were in the turn-based draw. Of the 630 outside
`move_object_with_entry`, nine reached `trigger_index` and zero reached
`evaluate_board` (previously 525 and 414 out of 1,019). Pending event
dispatch accounted for 232 of the 630 and replacement questions for 121.
Only four landed in frame construction. A separate step profile found 26
turn-based draw samples outside the zone move among 5,426 in `Env::step`.
Neither profile identified a second redundant rebuild or a substantial
draw-specific allocation hotspot.

The HOB measurements flagged superlinear search growth at the Army,
Gandalf and two trigger-order checkpoints as legal choices and board size
increased. Their profiles identified shared rollout, layer, clone and
trigger work. All 315 HOB rows retained their witnesses after the fix.
Those shared costs remain with `engine-performance`. The full suites and
the CI Engine Budget remain pending.

## Build slices

Finished slices (details in their commits and the commit messages):

- Slice 1 — `c0b67a694`: `M1`, Bard. Draws are `ProposedEvent::Draw` in one `EventBatch` per draw bound `EventBinding::Draw { owed, start }`; `DrawInstead` sets `PendingEvent.instead`; `Game::draw`/`draw_replacement` deleted; "first draw in the draw step" reads `TurnState.active_drew_this_step`. No `StaticKinds` fast path was built.
- Slice 2 — `d31d08609` + `32e9e314f`: `M2` + `M7`, 12 Amass cards. `Effect::Amass` runs in place; `EventBinding::Amass` drops the requeued locked instruction when the token was replaced away; the Army is an ordinary `ChooseObject`; `EffectFrame.amassed` backs `ObjectSelector::Amassed`. Token rename `CardsLeaveYourGraveyard -> LeavesGraveyard`.
- Slice 3 — `b045c6b0e`: `M3` + `M4`, Head of the Hunt, Old Fat Spider. `ExileIfWouldDie.then` -> `PendingEvent.reflexive`; `PreventDamageDealtBy` is a `ModifyDamage { PreventAll }` candidate; v11 duration category 6 -> 7 (sized reading).
- Slice 4a — `d1aa39aea`: `M5`, Dáin, `token.axe`. `Effect::Attach { attachment, what }` replaces `AttachSourceTo` (token rename); one `attach_permanent_to`. Dáin grants double strike (Oracle; the sketch's menace was wrong).
- Slice 4b — `d84cf5232`: `M6`, Eagles, both Gandalfs, Bird Soldier token. `DelayedTrigger.x`, `PlayerSelector::SourceOwner`, triggered division through `DivisionParent::Trigger`. Tests follow Oracle where sketches were wrong.
- Slice 5 — `8ffb97526`: 22 composing cards, `recruit()`, Dwarf / 6/6 Dragon / Stone Boulder tokens; catalog-only.
- Slice 6 — `d95755c45` + `e50839b79` + `bcce0e30f`: six stress states in `managym/examples/bench_states/hob.rs`, 41 Scryfall rows, Academy fixtures, receipts `hob-2-scoped-results`; registered the `draw` execution field and `EventBinding::{Draw, Amass}` tokens that Slices 1/2 missed. Debug bench growth (amass-army-choice 16/58/319 ms, gandalf-spark-division 41/214/617 ms at N = 4/8/16) is in the rollout search layer; `card-perf` judges it in release.

### Pass 7 — concept-review fixes — done `3d7f07f47`

`BattlefieldFacts.equipped` and its snapshot scan deleted (`DerivedStatus::Departed` answers `false`). **In-layer `equipped` path kept:** the MTG-671 catalog guard checks explicit graveyard/exile zone references for payment, not layer read sets, and the layer dependency oracle compares probe boards, so a static reading `equipped` through the live `permanent_equipped` path would not be caught. `effect_execution.rs` lists `amassed` (test `hob::amass_shows_the_chosen_army_while_a_counter_replacement_is_pending`, Doubling Season + Caradora). `trigger_requirements` calls `Game::effective_clause_max`. Checks: `--test hob` 90 / `observability` 101 / `catalog` 22 ok (94 s with build); engine lib `record_vocabulary equipped division effect_execution` 21 ok; `cargo check -p managym --features python` ok. Deferred to CI: `test_pinned_pilot.py` / record coverage for the new `amassed` execution text (needs a release extension rebuild).

## Review targets

All met at concept-review pass 8 (`cb46c17b5`, page `.lf/scratch/concept-review.html`): no `BattlefieldFacts.equipped` and the in-layer path's reason recorded; `amassed` in the effect-execution view with its directed test; `trigger_requirements` caps through `Game::effective_clause_max`. Pass 8 rebuilt the release extension at `cb46c17b5`: `test_pinned_pilot.py`, `test_record_coverage.py`, `test_effect_vocabulary.py` 39 ok; `--test hob` 90 ok (this settles pass 7's CI deferral). No new findings for this Task; next step is `ship-review`.

## Deferred findings

- **File Task — unify spell division (review finding 4).** Spells divide through two vocabularies: `PrintedCharacteristics.division` -> `PendingChoice::DivideAmongTargets` -> `SpellOnStack.target_shares` -> `EffectValue::TargetShare` (only Biogenic Upgrade, `managym/cards/src/rna.rs` 166), and `TargetRequirement.division` -> `DivideAmount` -> `target_divisions` -> `EffectValue::TargetDivision`, which this branch extended to triggers. Work: move Biogenic Upgrade to `TargetRequirement.division`, rename `TargetShare -> TargetDivision` in `token_renames.rs`, delete `DivideAmongTargets`, `target_shares` and their observation/Scene/continuation/payment arms; needs a pinned-pilot check and fresh Academy fixtures. Reason: pre-existing, unchanged by this diff, and it changes one card's action space. Recommended: file now (`ship-review` decides).
- The draw-path measurement and the scoped fix are recorded under **Engine measurements**.
- **Drop (note) — Dáin under Bard** attaches both Axes with one reflexive trigger (CR 603.12); Forge queues two. No Oracle ruling checked.
- **Drop (note) — two total computations.** `trigger_division_total` and `effective_clause_max` both compute `announcement_division_total`; thin wrappers, not a finding.
- **Drop (note) — `draw_step` naming.** `ProposedEvent::Draw.draw_step` means the turn-based draw (presentation); Bard reads the step kind. Correct, easy to misread.
- **Not verified:** the `WhileSourceOnBattlefield` badge on a rendered Academy board.

## Handoff check log

Tested commit `bcce0e30f` (native sources unchanged since `d95755c45`, from
which the release extension was built and installed). All checks pass:

| Check | Result | Time |
|---|---|---|
| `cargo test --test conformance_tests` | 3 ok | 37 s with build |
| `cargo test -p managym-cards --test catalog scryfall::` | 11 ok | 38 s with build |
| `cargo test -p managym-engine --lib state_edit` | 23 ok | <1 s |
| `cargo test -p managym-cards --test hob --test fin --test vow --test catalog --test observability` | 89 / 20 / 314 / 22 / 101 ok | 9 s |
| `cargo nextest … --test semantic_conformance_tests` (new receipts) | 20 ok | 5 s |
| `cargo test --example bench_states --features benchmark` | 7 ok | 2 s |
| `cargo test -p managym-engine --lib record_vocabulary` | 4 ok | <1 s |
| `scripts/card_tests.py` | ok | 17 s |
| release extension rebuild + atomic install | ok | 124 s |
| `scripts/refresh_academy_fixtures.py` | 5 openings refreshed | 12 s |
| `generate_authored_match_receipt --check`, `authored_match_parity write` | ok | 10 s |
| `pytest tests/semantic/test_text_observation.py -k "label or every_observed_field"` | 14 ok | 2 s |
| `pytest tests/model/test_input_scales.py test_effect_vocabulary.py test_admission.py test_checkpoint_binding.py test_record_coverage.py test_pinned_pilot.py` | 78 ok | 35 s |
| `pytest tests/semantic/test_current_content.py` | 19 ok | <1 s |
| `scripts/verify_plan.py run --base 467df788b` (slice 6 pass; 285 pytest) | ok | 258 s |

Deferred to CI: Engine Budget (release `bench_search`/`bench_steps`; draws
go through the batch path since Slice 1), the full Rust and Python suites,
and `scripts/verify_plan.py` over the whole branch.

### Compress handoff

Tested source `9e6b670709`. Completed draw batches transfer their remaining
draws and replacement instructions to the resolving frame. Amass checks the
same Army predicate before and after token creation. A two-seat regression
checks that a doubled draw finishes for the active player before the other
player draws, and that the next instruction counts all six cards.

| Check | Passed |
|---|---:|
| Card catalog type check | yes |
| HOB card tests | 90 |
| Eruth and Fang regressions in VOW and FIN | 5 |
| Card catalog, including all 11 Scryfall checks | 22 |
| Conformance | 3 |
| Engine state edits | 23 |
| Record vocabulary and draw-history revision | 5 |
| Card observability | 101 |
| Benchmark example self-tests | 7 |
| Two-seat draw order and count | 1 |
| Text labels, observed fields and policy input scales | 28 |

The focused nextest run used two build jobs and two test threads. The
two-seat regression ran separately. The Python checks used the atomically
installed CPython 3.13 dev extension built from the tested source.

### Draft publication check

Synced onto `main` at `712cb51d8b` without conflicts. All 214 focused Rust
tests passed, covering HOB, observability, printed-card conformance and seeded
semantic conformance. Old Fat Spider's Academy badge now includes its
source-bound duration. The badge regression reproduced the missing duration
before the fix, and all 13 badge tests and the Svelte type check passed after it.
