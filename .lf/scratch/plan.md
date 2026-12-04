# HOB 2: Scoped results, amass, and replacement events (MTG-706)

- **Base revision:** `d6d668c2f7aa3ae68fef49d2ee8aa8e48ce479fe`
- **Cohort:** 42 cards (41 HOB cards + `Tarmogoyf` [FRA], moved from HOB 1).
- **Status summary:**
  - **Already defined & tested on `main`:** 1 (`Tarmogoyf` — `fut.tarmogoyf`, reprinted in `fra`).
  - **Compose directly from today's native rules types:** 22 HOB cards.
  - **Waiting on 7 small shared primitives (`M1`–`M7`):** 19 HOB cards.
  - **Waiting on another Task's authority:** 0 cards (no ledger rows deferred).

---

## 1. Cohort sort against current `managym/state/` and `managym/cards/`

Much of the November 2026 audit already landed before `d6d668c2f`: `Effect::ForEachTarget` is resumable (`frame.iteration`), `Effect::{SelectCards, OptionalPayment, Discard, Remember, WhenYouDo}`, `Condition::{CardsThisWayMatch, TargetControlledByYou}`, `ObjectSelector::{CardsThisWay, Moved, CreatedThisWay, DamagedThisWay}`, `EffectValue::ExcessDamage`, `PlayerSelector::TargetController`, `StaticAbility::FlashIf`, `TargetRequirement.up_to_if_kicked`, `ReplacementEffect::{MultiplyTokens, ExileIfWouldDie}`, and `ObjectSelector::Moved` LKI (`moved_from`) are all live. Zero HOB 2 subtypes are missing from `managym/state/src/subtype.rs`.

**Recruit** needs no new `Effect` variant: no card in HOB triggers on or replaces "recruit" as a keyword action. It composes in `managym/cards/src/hob.rs` as a shared helper `recruit()`:
`[Effect::draw_cards(1), Effect::discard_self(1), Effect::If { condition: Condition::CardsThisWayMatch(CardPredicate::nonland()), then: [Effect::create_tokens("token.human_soldier", 1)], otherwise: [] }]`.
`Decision::Discard` already runs through `discard_batch(EventBinding::ThisWay, ...)`, so `frame.this_way` survives replacement effects on the discard (e.g. exile instead of graveyard) and `Condition::CardsThisWayMatch` checks the discarded card's LKI/characteristics.

### A. Already defined on `main` (1 card)

| Card | Set / ID | Current status on `d6d668c2f` |
|---|---|---|
| **Tarmogoyf** | `fut` (`fut.tarmogoyf`, reprinted in `fra`) | Defined in `managym/cards/src/fut.rs:138` (`managym_cards_shared::tarmogoyf_printed()`), mapped to `fra` in `managym/cards/src/reprints.tsv:240`, marked `"implemented"` in `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl:116`, tested in `managym/cards/tests/cards/fut.rs:114` (`tarmogoyf_counts_distinct_types_across_both_graveyards`), `som.rs`, and `m3c.rs`. Verified in Slice 5 (`--test d_g fut::`); no duplicate definition. |

### B. Compose from today's native rules types (22 cards)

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

### C. Waiting on small shared primitives (19 cards)

| Mechanism | Cards unlocked (19) |
|---|---|
| **M1 — Resumable draw replacements** | `Bard, King of Dale` (HOB 144, `c05c2aa6-29c7-40f8-872e-91099b9225c4`) |
| **M2 — Amass [subtype] N & `ObjectSelector::Amassed`** | `Azog, Moria's Ruin` (HOB 61, `135da718-affc-46ba-be57-c12c23b54dad`), `Down, Down to Goblin-town` (HOB 65, `b72e193c-e030-4936-9b79-c636eff750e1`), `Gathering of Darkness` (HOB 68, `2ce066be-e5ad-4b93-8245-1b5018990d03`), `Rage into the Valley` (HOB 79, `8651958c-3b94-47a9-a751-faf8f6236a42`), `Rhovanion Rampager` (HOB 82, `5ee45a5e-3650-47b3-8d31-6b1de9e27a14`), `Bothersome Noisemaker` (HOB 89, `cb25b11a-6bf5-4a9a-b60f-d4dcac3816d6`), `Goblin-town Flunkies` (HOB 100, `ccff3782-8609-494c-aeee-cd1436456dd0`), `Misty Mountains Raider` (HOB 105, `6dff14cd-b60b-48f4-9d9f-c9019b55df4c`), `Bolg of the North` (HOB 148, `7b2d2a7f-88e0-45a9-8579-a6736bcd66eb`), `Fearsome Goblin Pair` (HOB 156, `2efe2dc7-3eaa-47f6-b1ae-f974c4a8ae79`), `Goblin Plate Mail` (HOB 157, `cb982607-da37-4894-91a5-cf6307d4d703`), plus `Along the Crooked Way` (with M7) |
| **M7 — Unified graveyard-departure trigger** | `Along the Crooked Way` (HOB 60, `3696d65c-fffd-4685-bb2d-e8769bf476e3`) (also unifies `fin.rs::fang()`) |
| **M3 — Replacement-triggered reflexive occurrences** | `Head of the Hunt` (HOB 75, `3ffe34d4-72f4-4562-a948-8909b9321e59`) |
| **M4 — `WhileSourceOnBattlefield` + `PreventDamageDealtBy`** | `Old Fat Spider Can't See Me` (HOB 50, `4a865cea-f947-4736-8ace-ba478fceeb22`) |
| **M5 — Arbitrary-attachment `Effect::Attach` + `CardPredicate::equipped`** | `Dáin Ironfoot` (HOB 91, `7112e460-9160-4535-ad94-93f1f4ac04cf`) (also unifies `AttachSourceTo`) |
| **M6 — Delayed `x` capture, `PlayerSelector::SourceOwner`, triggered target division** | `The Eagles Are Coming!` (HOB 12, `0bda1b62-47fc-42c2-a841-ccad8ea0db48`), `Gandalf, Wandering Wizard` (HOB 41, `1f8403a2-849c-4a59-b0ed-c8803995028d`), `Gandalf, Spark Starter` (HOB 97, `7c5c6f1c-35cf-4172-b5a1-b73222b0723b`) |

### D. Token catalog (`managym/cards/src/tokens.rs`)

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
- **Directed Rust test:** `hob::bard_king_of_dale_draw_replacements_and_eruth_order` — Scenario: Bard on battlefield during controller's draw step (first draw draws 1, second draw in same draw step draws 2); Bard + Eruth during main phase casting a draw spell (player chooses order: Bard-then-Eruth exiles 4 cards; Eruth-then-Bard exiles 2 cards); two Bards draw 4 cards per non-first draw without infinite recursion; Bard + `Recruit` draws 2 then discards 1.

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
- **Directed Rust test:** `hob::dain_ironfoot_bard_double_axe_and_equipped_vs_aura` — Scenario: (1) `Dáin Ironfoot` + `Bard, King of Dale` -> ETB creates two Axe tokens and puts **one** reflexive trigger on the stack attaching both Axes to one target creature you control; (2) an attacking creature with an Equipment gets +1/+0 and menace, while an attacking creature with only an Aura does not.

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
  1. `hob::the_eagles_are_coming_kicked_captures_actual_returned_count` — Scenario: kicked Eagles targets 2 owned creatures + 1 token (and 1 creature with an Unearth-style exile-if-would-leave replacement); only the 2 non-token non-exiled creatures actually reach hand; next upkeep creates exactly 2 white 4/4 Bird Soldier tokens (even if one returned card was cast beforehand).
  2. `hob::gandalf_wandering_wizard_owner_library_when_stolen` — Scenario: opponent steals Gandalf; opponent casts a spell while Gandalf is on battlefield -> Gandalf goes into its **owner's** library third from top (not controller's); if Gandalf leaves the battlefield in response, it stays where it went.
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

## Build slices

Ordered riskiest primitive first, each sized for ~30–50 minutes of implementation.

### Slice 1 — Resumable draw replacements (`M1`) + `Bard, King of Dale`

- **Cards unlocked (1):** `Bard, King of Dale` (HOB 144).
- **Files:**
  - `managym/state/src/{ability,game_state}.rs` (`DrawInstead.except_first_in_draw_step`, `TurnState.cards_drawn_this_draw_step`).
  - `managym/src/flow/{proposed_event,zones,tick,resolution,statics}.rs` (`ProposedEvent::Draw`, `StaticKinds.has_draw_replacement`, `EffectFrame.draw_applied`, delete `zones.rs::draw_replacement`).
  - `managym/src/agent/{ability_description,record_vocabulary}.rs`, `managym/cards/tests/cards/observability.rs`.
  - `managym/cards/src/hob.rs`, `managym/cards/tests/cards/hob.rs`.
- **Card test roots & focused Cargo filters (run from `managym/`):**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test vow --test observability hob::bard vow::eruth observability::every_effect_variant_reaches_the_learning_tokens`
  - `CARGO_BUILD_JOBS=2 cargo test --test rules_tests draw`
- **Interactions:** Bard first-draw-step exemption vs second draw in same draw step; Bard + `Eruth, Tormented Prophet` CR 616.1 ordering; two Bards CR 614.5 non-recursion; Bard token doubling (`MultiplyTokens`); Bard + draw-then-discard frame continuity.
- **Surfaces changed:** Native rules (`ReplacementEffect::DrawInstead` optional field), LLM text (`ability_description.rs`), append-only learning tokens (`observability.rs`). No Python/Scene/v11 layout break; preserves viewer privacy and replay/fork identity.
- **Cache & scaling:** `StaticKinds.has_draw_replacement` cached with existing static-kind scan so draw-replacement-free boards pay O(1) branch and zero allocation; `EffectFrame.draw_applied` allocates only during an active draw replacement.
- **Obsolete symbols deleted:** `Game::draw_replacement` (`managym/src/flow/zones.rs`).

### Slice 2 — Amass (`M2`) + unified graveyard-departure trigger (`M7`) + 12 Amass cards

- **Cards unlocked (12):** `Along the Crooked Way` (HOB 60), `Azog, Moria's Ruin` (HOB 61), `Down, Down to Goblin-town` (HOB 65), `Gathering of Darkness` (HOB 68), `Rage into the Valley` (HOB 79), `Rhovanion Rampager` (HOB 82), `Bothersome Noisemaker` (HOB 89), `Goblin-town Flunkies` (HOB 100), `Misty Mountains Raider` (HOB 105), `Bolg of the North` (HOB 148), `Fearsome Goblin Pair` (HOB 156), `Goblin Plate Mail` (HOB 157).
- **Tokens added (1):** `token.goblin_army` (`managym/cards/src/tokens.rs`).
- **Files:**
  - `managym/state/src/ability.rs` (`Effect::Amass`, `ObjectSelector::Amassed`, `TriggerCondition::LeavesGraveyard`).
  - `managym/src/flow/{resolution,proposed_event,triggers,trigger_index}.rs` (`EventBinding::Amass`, `EffectFrame.amassed`, `LeavesGraveyard` matching & `Per::Object`/`Per::Batch`).
  - `managym/src/agent/{ability_description,record_vocabulary,heuristic/knowledge}.rs`, `managym/cards/tests/cards/observability.rs`.
  - `managym/cards/src/{tokens,fin,hob}.rs` (migrate `fin.rs::fang()` to `LeavesGraveyard { whose: You, predicate: any(), per: Batch }`), `managym/cards/tests/cards/{hob,fin}.rs`.
- **Card test roots & focused Cargo filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fin --test observability`
  - `CARGO_BUILD_JOBS=2 cargo test --test rules_tests trigger`
- **Interactions:** `Bard, King of Dale` + `Goblin Plate Mail` (two 0/0 Armies -> player picks which receives counters and equipment); `Bolg of the North` LKI + source removal + excess damage -> Amass Goblins X; `Azog, Moria's Ruin` 0-target / indestructible / 0-power creature; `Along the Crooked Way` + multi-creature graveyard exile + `Fang` batch regression; `Down, Down to Goblin-town` tapped-or-attacking exile + amass; `Rage into the Valley` draw + amass under Bard.
- **Surfaces changed:** Native state/effects (`Effect::Amass`, `ObjectSelector::Amassed`, `TriggerCondition::LeavesGraveyard`), LLM text, heuristic knowledge, append-only learning tokens (`observability.rs`, `record_vocabulary.rs`). Complete `ChooseObject` offers under `skip_trivial`.
- **Cache & scaling:** `TriggerIndex.graveyard_sources` already indexes graveyard-departure triggers (O(1) skip when empty); Amass adds at most one Layer-4 `AddSubtypes` continuous effect per distinct subtype added to a non-matching Army (skipped if subtype already present).
- **Obsolete symbols deleted:** `TriggerCondition::CardsLeaveYourGraveyard` (`managym/state/src/ability.rs` and all match arms).

### Slice 3 — Replacement reflexive triggers (`M3`) + source-on-battlefield prevention (`M4`) + 2 cards

- **Cards unlocked (2):** `Old Fat Spider Can't See Me` (HOB 50), `Head of the Hunt` (HOB 75).
- **Files:**
  - `managym/state/src/{ability,effect}.rs` (`ExileIfWouldDie.then`, `EffectDuration::WhileSourceOnBattlefield`, `Modification::PreventDamageDealtBy`).
  - `managym/src/flow/{proposed_event,effects,resolution}.rs` (`PendingEvent.reflexive_triggers`, `WhileSourceOnBattlefield` start/end lifecycle, `damage_replacement_candidates` check for `PreventDamageDealtBy`).
  - `managym/src/agent/{ability_description,record_vocabulary,heuristic/knowledge}.rs`, `managym/cards/tests/cards/observability.rs`.
  - `managym/cards/src/hob.rs`, `managym/cards/tests/cards/hob.rs`.
- **Card test roots & focused Cargo filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test observability hob::head_of_the_hunt hob::old_fat_spider observability::every_effect_variant_reaches_the_learning_tokens`
  - `CARGO_BUILD_JOBS=2 cargo test --test rules_tests replacement`
- **Interactions:** `Head of the Hunt` simultaneous Wrath death (exiles opposing creatures, queues reflexive Wolf triggers); `Head of the Hunt` vs competing `ExileIfWouldDie` (no Wolf when other exile replacement wins); `Old Fat Spider Can't See Me` control change (persists), Saga IV sacrifice (ends), target losing all abilities (persists, CR 615.1a), "damage can't be prevented" (overrides, CR 615.12).
- **Surfaces changed:** Native rules (`ExileIfWouldDie.then`, `WhileSourceOnBattlefield`, `PreventDamageDealtBy`), LLM text, append-only `EFFECT_RECORD_NAMES` / learning tokens. No Scene or Python layout change.
- **Cache & scaling:** `PendingEvent.reflexive_triggers` is `Option<Box<...>>` (0 heap allocations on ordinary events); `PreventDamageDealtBy` scans only active continuous effects targeting `damage_source` during damage events.
- **Obsolete symbols deleted:** None (pure additive extensions).

### Slice 4 — Unified `Effect::Attach` & `equipped` (`M5`) + delayed `x` / `SourceOwner` / triggered division (`M6`) + 4 cards

- **Cards unlocked (4):** `The Eagles Are Coming!` (HOB 12), `Gandalf, Wandering Wizard` (HOB 41), `Dáin Ironfoot` (HOB 91), `Gandalf, Spark Starter` (HOB 97).
- **Tokens added (2):** `token.axe`, `token.bird_soldier_4_4_w_flying` (`managym/cards/src/tokens.rs`).
- **Files:**
  - `managym/state/src/{ability,card,game_object,predicate,trigger}.rs` (`Effect::Attach`, `CardPredicate::equipped`, `PlayerSelector::SourceOwner`, `CreateDelayedTrigger.x`, `DelayedTrigger.x`, `PendingTrigger.target_divisions`, `TriggeredAbilityOnStack.target_divisions`).
  - `managym/src/flow/{resolution,statics,layers,triggers,game,play}.rs`, `managym/src/mana/profile.rs` (`attach_permanent_to`, `equipped` read-set & predicate, `DivisionParent::Trigger`, delayed `x`, `SourceOwner`).
  - `managym/src/cards/token_renames.rs` (`Effect::AttachSourceTo` -> `Effect::Attach`).
  - `managym/src/agent/{ability_description,record_vocabulary,heuristic/knowledge}.rs`, `managym/cards/tests/cards/observability.rs`.
  - Caller updates for `Effect::Attach`: `managym/cards/src/{fra,eld,fdn,m12,tla,ths,xln,hob}.rs` (plus `tokens.rs`, `tests/cards/hob.rs`).
- **Card test roots & focused Cargo filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fra --test d_g --test fdn --test m --test tla --test s_z --test observability hob::dain hob::the_eagles hob::gandalf observability::every_effect_variant_reaches_the_learning_tokens`
  - `CARGO_BUILD_JOBS=2 cargo test --test rules_tests divide`
- **Interactions:** `Dáin Ironfoot` + `Bard, King of Dale` (1 reflexive trigger attaches both Axes); equipped vs Aura-enchanted attacker; `The Eagles Are Coming!` kicked vs unkicked, token/exile-replaced creatures excluded from returned count, returned card cast before upkeep still creates its Bird Soldier; `Gandalf, Wandering Wizard` stolen by opponent returns to owner's library (or does nothing if removed in response); `Gandalf, Spark Starter` 1/2/3-target division and illegal-target share loss.
- **Surfaces changed:** Native rules, `token_renames.rs` (preserves checkpoint vector inheritance), LLM text, heuristic knowledge, append-only learning tokens. Complete sequential division offers via existing `Decision::DivideAmount`.
- **Cache & scaling:** `CardPredicate::equipped` registers attachment & subtype reads in `layers.rs` static read-set so layer cache invalidates cleanly on equip/unequip without polling every step; `DivisionParent::Trigger` allocates only when a triggered ability divides across >= 2 targets.
- **Obsolete symbols deleted:** `Effect::AttachSourceTo` (`managym/state/src/ability.rs` and all match arms, mapped in `token_renames.rs`).

### Slice 5 — Composing HOB batch (22 cards) + remaining tokens + `Tarmogoyf` verification

- **Cards unlocked (22 HOB cards + 1 already-landed FRA verification):** All 22 cards in Section 1B (`Long-Bodied Grey Dog`, `Celebrate the Mountain-king`, `Dwarven Shortsword`, `Esgaroth Garrison`, `Iron Hills Blacksmith`, `Lake-town Lookout`, `The Mountain-king's Return`, `Great Gilded Boat`, `Long Lake Nuisance`, `Roll-Roll-Roll-Roll`, `Sound the Trumpets`, `Gnashing of Teeth`, `The Sackville-Bagginses`, `The Misty Mountains Cold`, `Pinecone Strike`, `Ragged Short Spear`, `Stone-Giant of High Pass`, `Bard's Company`, `Mirkwood Nurturer`, `Patient Instructor`, `Silvan Reveler`, `The Black Arrow`) + verify `fut.tarmogoyf` in `--test d_g`.
- **Tokens added (3):** `token.dwarf_2_2_r`, `token.dragon_6_6_r_flying`, `token.stone_boulder` (`managym/cards/src/tokens.rs`).
- **Files:** `managym/cards/src/{tokens,hob}.rs`, `managym/cards/tests/cards/hob.rs` (add shared `recruit()` helper in `hob.rs`).
- **Card test roots & focused Cargo filters:**
  - `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test d_g --test catalog fut::tarmogoyf`
- **Interactions (author synergy suite at end of `hob.rs`):**
  - `Recruit` + `Bard, King of Dale` (draws 2, discards 1 nonland, creates **2** Human Soldiers) + exile-replacement on discard (nonland still triggers token via `CardsThisWayMatch`).
  - `Dwarven Shortsword` + `Bard, King of Dale` (creates two 2/2 Dwarves; player chooses which one to attach to via `SelectCards` from `CreatedThisWay`).
  - `Silvan Reveler` + discard-exile replacement (exiled land is NOT in graveyard, so it does not enter tapped) vs ordinary land discard (enters tapped) + graveyard landfall return.
  - `The Black Arrow` + `Old Fat Spider Can't See Me` (prevented 1 damage does NOT destroy the Dragon because `DamagedThisWay` is empty).
  - `Pinecone Strike` / `Gnashing of Teeth` + `Head of the Hunt` (competing `ExileIfWouldDie` ordering).
  - `Sound the Trumpets` on uncounterable MV <= 2 spell (still recruits).
  - `The Misty Mountains Cold` with 4 Treasures + `The Sackville-Bagginses` token-sacrifice life-loss trigger.
- **Surfaces changed:** Catalog definitions & tokens only; zero engine or Python schema changes.
- **Cache & scaling:** No new caches; `Esgaroth Garrison` uses existing `pt_cda()` Layer 7a read-set cache.
- **Obsolete symbols deleted:** None.

### Slice 6 — Stress states, fixtures, ledger, and card-batch handoff checks

- **Scope:**
  1. Add the 6 stress recipes from `## Stress shapes` to `managym/examples/bench_states/hob.rs`.
  2. Append Scryfall entries for all 41 HOB cards (and any missing token printings) to `managym/tests/fixtures/scryfall_cards.json`, and update `.lf/wave/coverage/research/standard-2026-11/sets/hob.jsonl` statuses.
  3. Refresh Academy fixtures (`uv run python scripts/refresh_academy_fixtures.py`) and conformance receipts if catalog digests shift.
  4. Run catalog & observability guards:
     - `uv run --no-project python scripts/card_tests.py`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test observability -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)')`
     - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test hob --test fin --test vow --test d_g --test catalog)`
     - `(cd managym && cargo test --example bench_states)` (or matching stress-state smoke filter).
  5. Run all **[card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks)** and record results + tested commit in `.lf/scratch/plan.md`:
     - `(cd managym && cargo test --test conformance_tests)`
     - `(cd managym && cargo test -p managym-cards --test catalog scryfall::)`
     - `(cd managym && cargo test -p managym-engine --lib state_edit)`
     - Rebuild and atomically install the native extension (`managym/AGENTS.md#rust-commands-and-bindings`), then from repo root:
       - `uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
       - `uv run --extra dev pytest tests/model/test_input_scales.py -q`
       - `uv run --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_checkpoint_binding.py tests/model/test_record_coverage.py -q`
- **Obsolete symbols deleted:** None.

---

## Handoff check log

_To be populated by `card-implement` on Slice 6 completion with commit SHA and pass/fail status for each check._
