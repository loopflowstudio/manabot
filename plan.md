# EOE 2 · 58 Standard cards

Base is merged EOE 1, `337f8e818` / [PR #949](https://github.com/manabot-community/manabot/pull/949). The native report measures 65/261 admitted, indexed and verified, with 196 missing. This second cohort aims for 123/261, leaving 138 Standard cards before any concurrent additions. It does not close the set. Use the EOE target's Oracle IDs, not a collector-number range, to decide membership. Author first printings in `managym/cards/src/eoe.rs`. No EOC, EOS, Limited-only cards, or synthetic card definitions to stand in for missing cards. Keep existing Lander/Robot definitions and register a printed token only if its required characteristics differ. The audit below describes a build plan, not tests that have passed.

## Shared mechanisms

### Blocking role at price lock — Dark Endurance

CR 509.1g, 506.4 and 601.2c/f–h. The only planned new rules read is **blocking**, reused by the existing `CostTarget::Matching` path. Derive it from committed combat membership, never the declaration queue, the attacker's blocked flag, or simply presence of an opposing attacker. Unify the live role reads in `flow/statics.rs` / `flow/layers.rs` behind the combat authority, sharing the blocking half of `permanent_in_combat` and retaining existing serialized predicate keys. Don't add a cached flag to Permanent or a parallel cost formula. Extend frozen/departed predicate facts only if an actual retained caller needs them. A blocked attacker is not a blocker, and a blocker can remain blocking after its attacker leaves combat. Reuse existing price/target feasibility and invalidate from committed combat changes. Preserve the nominal mana value.

- Phase `layers.rs::evaluate_source_is_blocking_*` exercises membership, `attacker_control_change_leaves_blocker_blocking_for_blocking_grants` exercises the orphaned blocker, and `casting.rs` owns target/cost sequencing. [Phase layers](https://github.com/phase-rs/phase/blob/main/crates/engine/src/game/layers.rs) · [Phase casting](https://github.com/phase-rs/phase/blob/main/crates/engine/src/game/casting.rs)
- Forge's Dark Endurance uses a blocking target filter on the ordinary spell reduction. Its `SacrificeCostTest` exercises payment feasibility without reusing sources. No direct Dark Endurance test found in the inspected test tree. [Forge card](https://github.com/Card-Forge/forge/blob/master/forge-gui/res/cardsfolder/d/dark_endurance.txt) · [Forge cost tests](https://github.com/Card-Forge/forge/blob/master/forge-gui-desktop/src/test/java/forge/ai/simulation/SacrificeCostTest.java)
- XMage attaches a target-filtered cost effect to the spell and derives blocking from `Combat`. No dedicated Dark Endurance test found in the inspected test tree. [XMage card](https://github.com/magefree/mage/blob/master/Mage.Sets/src/mage/cards/d/DarkEndurance.java) · [XMage blocking predicate](https://github.com/magefree/mage/blob/master/Mage/src/main/java/mage/filter/predicate/permanent/BlockingPredicate.java)

At one mana verify the committed blocker is the only payable target, even after its attacker leaves combat. At full price offer both the blocker and nonblockers. Remove the blocker from combat, repeat on the other player's turn and under `skip_trivial`, and replay/fork at target selection and payment. Check offered target and price in Observation, Scene, text and rendered Academy, including the one-target auto-progression. No new scene node if existing cost/target records suffice. Delete no published symbols. Fold duplicated live membership conditionals into the shared lookup if introduced.

### Existing authorities to exercise, not fork

**Private selection and ordering.** CR 701.25 and 400.7. `Effect::SelectCards` already binds the looked prefix, selected and unselected objects (compare FDN's selection sending the unselected cards to the graveyard). Hound must put exactly one of the first two in hand, no reveal, and put the other in the graveyard. It is not surveil and emits no Surveilled event. `Effect::Surveil` already evaluates dynamic count, moves the selected graveyard subset together, orders the rest, and emits after ordering. Keep the resolved window in the suspended frame and the viewer ledger, not separate deck clones or all-subset action enumeration. Forge Dig uses `NoReveal` and remainder destination, and `SurveilEffect` dispatches its own operation. XMage Hound separates the two destinations, and `SurveilTest` covers both-to-yard, mixed positions, reversed both-kept order and X=1/2. Phase: no matching Hound/Surveil regression identified in the inspected modules. Compare branch restore during each real choice, with 0/1/2 cards, an unselected privately known card, a public graveyard arrival, and ordered draw suffix. Assert opponent Observation/Scene/text/Academy and `known_decklist` never learn private identities or order. [Forge Hound](https://github.com/Card-Forge/forge/blob/master/forge-gui/res/cardsfolder/c/codecracker_hound.txt) · [Forge surveil](https://github.com/Card-Forge/forge/blob/master/forge-game/src/main/java/forge/game/ability/effects/SurveilEffect.java) · [XMage surveil tests](https://github.com/magefree/mage/blob/master/Mage.Tests/src/test/java/org/mage/test/cards/abilities/oneshot/library/SurveilTest.java)

**Cast, permission and payment.** CR 601.2, 702.51 (convoke), 702.185 (warp), 305.2–3 (land plays). Reuse `StaticPlay` and `PlayKeyword::Warp`, `PaymentReceipt`, `AdditionalCost::Convoke`, `ManaRestriction` / `SpendPredicate`, `CostModification` and committed turn history. `PlayScope::Zone` plus land predicate grants graveyard land plays, not activated abilities. Extra plays use `AdditionalLandPlay` through the existing player static and share the turn count with hand land plays. Keep spending context by spell or activation source, including nonbattlefield artifacts. Phase `mana_payment.rs` tests restricted Hydraulic Helper mana and generic/colored/colorless convoke distinctions. Its `payment_transaction.rs` separates admissible payment from commitment and `types/mana.rs` tests restricted allocation. XMage `ConvokeTest` checks no mana spent, overlap with mana activations, hybrid and colorless restrictions, and cast-from-graveyard sequencing. `WarpTest` checks same/later turn availability, phasing, and Timeline Culler. Forge `AiConvokeTest.aiKeepsElvesForHeritageDruidBeforeConvoking` is a resource-competition scenario, not permission to prune offers to the AI's preferred line. Forge `CastFromOwnZoneTest` checks owner authority for flashback/foretell, a useful analogue for exact Warp exile access. Use shared offer paths for automatic and interactive payment, preserving every meaningfully distinct feasible contributor/spend mode. Per-consumer check cost source, mode and exact object, never show hidden zone identities to a nonviewer. [Phase mana payment](https://github.com/phase-rs/phase/blob/main/crates/engine/src/game/mana_payment.rs) · [Forge convoke tests](https://github.com/Card-Forge/forge/blob/master/forge-gui-desktop/src/test/java/forge/ai/AiConvokeTest.java) · [XMage convoke tests](https://github.com/magefree/mage/blob/master/Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/ConvokeTest.java) · [XMage warp tests](https://github.com/magefree/mage/blob/master/Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/WarpTest.java)

**Thresholds, layers and copies.** CR 702.184, 722, 613, 611.2c, 707.2/9, 303.4f–g. Use EOE's station helpers, `CounterKind::Charge`, layer-granted abilities and types, `ApplyContinuous`, `UntilYourNextTurn`, and `CopyException::Legendary`. For Mouth, bind both the affected object set and resolving controller, not a live opponent-creature filter or source lifetime. For Atomic, set base P/T and a combat restriction independently of attachment. For Adagia, copy copiable values, then add legendary as a copy exception and use ordinary token entry/Aura attachment. For Rescue Skiff, an Aura entering without casting picks legal attachment without targeting it. Phase `layers.rs` tests next-turn vs cleanup expiry and uses a static source index. XMage Station tests insufficient/sufficient charge and multiple strata (Entropic Battlecruiser). Forge Adagia adds legendary inside CopyPermanent, and `SimultaneousEntryReplacementTest.cloneCannotCopyAForestAnimatedByLifeAndLimbEnteringWithIt` distinguishes the entry proposal from effective state. No exact Forge Station regression located. Check all live projections at threshold minus one, threshold, and after counters are removed, with no duplicated hot fields or public retained-ID leakage. [Phase layers](https://github.com/phase-rs/phase/blob/main/crates/engine/src/game/layers.rs) · [Forge entry tests](https://github.com/Card-Forge/forge/blob/master/forge-gui-desktop/src/test/java/forge/game/replacement/SimultaneousEntryReplacementTest.java) · [XMage Station tests](https://github.com/magefree/mage/blob/master/Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/StationTest.java)

**Exact events and results.** CR 603.2/6/10, 608.2b/h, 700.1 and 400.7. Use current `TriggerSubject`, `TriggeringAmount`, source LKI and scoped target/result selectors. Starwinder uses one combat hit to a player per controlled source, not the total damage across all attackers or noncombat damage. Rayblade observes simultaneous departure from the pre-event state and excludes tokens. Ouroboroid uses one value over a simultaneous counter batch, not a pump loop. Emergency Eject separates target legality from success of destruction and binds the affected object's last controller. Use the existing event batch and viewer-safe journal, no broad event rescan. XMage `SyrVondamSunstarExemplarTest` exercises simultaneous death/LKI in the same set. Forge `LeavesBattlefieldByUnlessCostTest.munitionsTriggersWhenSacrificedToDaretti` catches departure triggers during a resolving cost. Phase `trigger_index.rs`, `triggers.rs`, `ledger.rs`, `replacement.rs` show indexed source and commit ownership, not a reason to port the index or journal. Check event source, amount and legal target in every active consumer, and clone/restore at order/target choices. [Phase trigger index](https://github.com/phase-rs/phase/blob/main/crates/engine/src/game/trigger_index.rs) · [Forge departure test](https://github.com/Card-Forge/forge/blob/master/forge-gui-desktop/src/test/java/forge/game/trigger/LeavesBattlefieldByUnlessCostTest.java) · [XMage simultaneous departure tests](https://github.com/magefree/mage/blob/master/Mage.Tests/src/test/java/org/mage/test/cards/single/eoe/SyrVondamSunstarExemplarTest.java)

## Slices

Use the [card test guide](../../managym/cards/tests/cards/README.md). Root each witness in `managym/cards/tests/cards/eoe.rs`, use real Commands through a `Scenario`, and give branch candidates distinguishable identities. Run filters from `managym/` as `CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test d_g eoe::<prefix> -- --test-threads 2`. No symbol deletion expected except local duplicate live combat reads if the first slice exposes them. No parser, IR, public API, budget or frozen v11 changes.

1. **Blocking price** — built in `5ecf3c389`. Both `eoe2_blocking_` tests passed (target and payment restore, stale Command, Observation target, orphan, off-turn, tax and nominal value). Immutable boxed names retain the 904-byte Effect ceiling without changing their serialization. Scene/text/rendered Academy and full metadata census remain batch-handoff checks.
2. **Private windows** (4 cards, `eoe2_private_`). Reuse shared selections/ordering. Test the XMage SurveilTest matrix on Whale and Sweeper, measure count at resolution on Download, test Hound's mandatory singleton and keep its other candidate hidden until it becomes public. No new primitive anticipated.
3. **Permissions and payments** (14 cards, `eoe2_payment_`). Forge AI/ownership and XMage Warp/convoke scenarios above. Distinguish same-price normal/warp, hybrid sides, fizzled and countered paths, returned incarnation, cast history versus resolution, restricted artifact spell versus ability, and blue payment plus Station-sacrifice overlap in the follow-on. For Icetill spend three land plays with a second grant (existing Azusa analogue), test landfall on graveyard plays and no cycling grant.
4. **Station and layer composition** (14 cards, `eoe2_station_`). Threshold/copy tests above. Set up temporary effects before and after Atomic's trigger, remove attachment before cleanup, and play a new creature after Mouth resolves. Exercise lower threshold attack trigger while Dawnsire is not a creature, choose zero targets, and verify both thresholds tear down independently. Use real payments for Susur Secundi, including source tap, life and paid-creature power LKI. For the Aura copy and reanimation, choose hexproof but not illegal enchant/protection and test no legal attachment. Drop a dependency from this cohort rather than approximate a failed required rules path.
5. **Bounded events/results** (25 cards, `eoe2_results_`). Exercise the XMage simultaneous-departure and Forge departure/cost cases above as appropriate. Test indestructible vs illegal targets, independent targets, union counting without duplicates, effect sampling after earlier instructions, and exact LKI after source departure. Then execute the [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks), including fixture/printing refresh, scoped coverage, native rebuild and rulings census, named Rust witnesses, semantic text and policy checks and rendered Academy scenarios when native facts/choices change. Do not change or refresh unrelated frozen inputs.

### Card-by-card audit

The Oracle IDs below are from the Standard section of the native missing report. “Compose” means the listed types can express the rule, not that a consumer or fixture has already passed.


#### Blocking price

- **Dark Endurance** · `ded4009d-be23-4e36-a7a3-9e07230712ee` · extend with CostTarget::Matching and committed combat role. At reduced mana only a committed blocker can be chosen. Test an orphaned blocker, a blocked attacker, and price lock with a stale command.

#### Private selection

- **Codecracker Hound** · `ae791b61-5825-4987-a8c2-80813758d3f7` · compose with StaticPlay::warp and SelectCards / Unselected. Normal and warped entry privately split one of the first two cards to hand and the remainder to graveyard. One goes to hand when alone; zero is a no-op.
- **Starbreach Whale** · `076865e9-ee10-4a87-9180-4274202d37c1` · compose with StaticPlay::warp and Surveil. Normal and Warp entry both surveil two. Reverse both retained cards and fork at ordering.
- **Cerebral Download** · `f27889b9-40d9-4cc7-b8af-8716c53c44f5` · compose with Surveil with EffectValue::Count and Draw. Count artifacts once on resolution, including artifact creatures once. Commit the graveyard partition and kept order before drawing three.
- **Wurmwall Sweeper** · `320ed2ec-ef06-41fb-ac8a-72579f11544c` · compose with Surveil and charge-gated Station characteristics. Complete both kept-card orderings before continuing. Charge four animates and losing a counter removes flying and creature status.

#### Permission and payment

- **Vote Out** · `7efe9fe5-d93c-46a6-afbd-9655a902c6bc` · compose with AdditionalCost::Convoke and Destroy. Exercise multicolored generic and matching-color contributions, then prohibit reuse of a creature tapped or sacrificed for mana.
- **Steelswarm Operator** · `770b2097-5178-42d2-be6c-393b4bfe3727` · compose with ManaRestriction, SpendPredicate and separate mana abilities. One blue only for artifact spells, two blue only for artifact-source activations including a legal off-battlefield artifact ability. Can't mix modes or spend on a nonartifact.
- **Gigastorm Titan** · `ef06e10c-553b-45b8-abf0-1d2e87c22128` · compose with CostModification and Condition::CastThisTurn. An earlier countered spell qualifies but Titan's own announcement cannot discount itself. Preserve mana value.
- **Mental Modulation** · `448d9391-9d15-4aa1-87b3-a1d755666c03` · compose with CostModification and Condition::YourTurn. Own-turn generic discount applies after increases. A tapped legal target still permits draw, an illegal target does not.
- **Embrace Oblivion** · `0fad5713-c09c-43d3-9cc0-10c65aead488` · compose with AdditionalCost::Sacrifice and union predicates. Select artifact or creature exactly once, including artifact creatures. If a legal target is then sacrificed to pay the cost, the spell was legally cast but will fail to resolve with no remaining legal target.
- **Slagdrill Scrapper** · `7f1edf4c-46a1-426d-8ce9-757a4c27367d` · compose with Activated tap/sacrifice payment. Another artifact or land, no source reuse. Pay the tap and sacrifice before drawing.
- **Icetill Explorer** · `109cdefd-e8cc-4ac7-b6ba-2cfdef8d780f` · compose with PlayerHas AdditionalLandPlay, StaticPlay::Zone and landfall. Hand and graveyard share one play count; additive grants, no graveyard cycling access or off-main-phase play.
- **Mechanozoa** · `1aeb43f7-4d8a-4648-9c13-fd101081b448` · compose with StaticPlay::warp, Tap and CounterKind::Stun. An already tapped legal opposing artifact or creature still gets stun; artifact creature isn't offered twice.
- **Starfield Shepherd** · `42fa99ab-d35f-4439-ab00-fe99bad626ac` · compose with StaticPlay::warp and typed search/reveal/shuffle. Basic Plains or creature of mana value at most one; test X=0 in library, no-match search and revealed identity.
- **Starwinder** · `face2dc0-37ba-4efe-b900-b5521567c943` · compose with StaticPlay::warp and DealsDamage / TriggeringAmount. Each controlled creature's actual combat damage to a player binds its own optional draw, excluding noncombat and planeswalker damage.
- **Pinnacle Emissary** · `522e8db5-857e-492f-afed-d60cd2ce3dcd` · compose with Hybrid Warp and Cast trigger. Every artifact cast triggers Drone before spell resolution, including a countered spell. Drone cannot block a nonflier.
- **Drix Fatemaker** · `583102f8-7232-4fbb-a715-087448536bb2` · compose with Warp, targeted counter and layer grant. Counter placement can target any creature; conditional trample applies only to controlled counter bearers and tears down on counter removal.
- **Rayblade Trooper** · `792da586-a687-428c-a10e-75431249df5b` · compose with Warp, Died trigger, pre-batch LKI. A simultaneous wipe counts Trooper itself and each qualifying nontoken creature, not tokens with counters or creatures without counters.
- **Mightform Harmonizer** · `8e025cda-71c5-4d06-8436-decd408667af` · compose with Warp and ApplyContinuous with signed resolution value. Double current power as a signed additive delta, including negative and zero; don't continuously recompute.

#### Layer and station

- **Rescue Skiff** · `112aaaf0-3301-4f79-9640-d36c75a0fb30` · compose with Station and typed graveyard targeting/entry. Creature-or-enchantment targets; untargeted Aura attachment on entry honors enchant and protection, allows hexproof, and fails safely without a legal host.
- **Specimen Freighter** · `fb84b94c-dc8c-4182-9b96-abd092b20981` · compose with Station, plural targets and defending-player binding. Choose 0–2 non-Spacecraft creatures, continue on surviving legal targets, and mill the defending player when the charged ship attacks.
- **Fell Gravship** · `1a82be68-3b74-4dfc-9068-3abea61db709` · compose with Mill then SelectCards in graveyard. Choose any eligible creature or Spacecraft, not just cards milled by the trigger.
- **Susurian Dirgecraft** · `f1d826d1-d2da-46ce-b1db-81393c88d865` · compose with Station and ForPlayer sacrifice. Each opponent makes their own nontoken-only choice, including when no legal nontoken exists.
- **Infinite Guideline Station** · `cda39514-86c9-483e-8d95-fd08138ce33a` · compose with Station and multicolored predicate count. Entry makes tapped Robots; attack draws at current count. Each multicolored permanent counts once, including source when applicable.
- **Dawnsire, Sunstar Dreadnought** · `afc9436b-8cad-4916-929d-ff33a37b42d5` · compose with Independent charge strata and committed attack trigger. At ten charge, any attack can trigger optional 100 damage to creature/planeswalker even before the ship animates at twenty.
- **Mouth of the Storm** · `832fbb1f-0ff5-4d6c-b1ee-2231923a6f64` · compose with ApplyContinuous UntilYourNextTurn. Snapshot opponents' present creatures and the effect controller. New arrivals stay unaffected; effect end isn't tied to source or control changes.
- **Illvoi Light Jammer** · `cbc0b136-544d-45a6-be3e-cd21a573bf19` · compose with Flash, Attach and ApplyContinuous. Separate hexproof duration from attached stat bonus; moving equipment doesn't move its prior hexproof.
- **Atomic Microsizer** · `048c3b0b-48ef-42f5-a2af-90aa1d133296` · compose with Attack trigger and layer 6/7b modifications. Choose zero or one target; timestamped base 1/1 and cannot-block-it apply independently until cleanup without losing counters or additive modifiers.
- **Meltstrider's Gear** · `1d6742a3-592b-4e67-8cc6-56e2962ad7c7` · compose with Targeted Attach, Equip and attached statics. Entry can attach only to a legal controlled creature; attached bonus and reach follow subsequent equipment movement.
- **Sledge-Class Seedship** · `bcd086ce-de5c-4b34-92a1-ece22055e479` · compose with Station attack and SelectCards from hand. Offer optional private creature selection, allow decline and reveal only the object that enters.
- **Extinguisher Battleship** · `cce3dcc3-57bb-4b95-8b70-337c67bb3c4e` · compose with Targeted Destroy then simultaneous DealDamage. Illegal sole target cancels whole instruction, but an indestructible legal target doesn't cancel the four-damage batch.
- **Adagia, Windswept Bastion** · `70d35dbd-1d91-4a2a-a643-6870d168f4f5` · compose with Station and CopyException::Legendary. Use copiable values, not counters or animation. Include an Aura, a copy-of-copy, and a same-name nonlegendary original.
- **Susur Secundi, Void Altar** · `50d6cadc-07e4-479e-90f4-e3a20f769bab` · compose with Station, composite payment and Paid power LKI. At 12 charge expose mana, tap, life and sacrifice payment, then draw using exact departed creature power.

#### Events and results

- **Dual-Sun Technique** · `89ec0f03-47d0-4657-8987-95e680404f24` · compose with ApplyContinuous and existing counter predicate. Target controlled creature; current +1/+1 counter controls draw, not whether double strike was new.
- **Emergency Eject** · `da363da1-aecf-4d49-8e77-8dc56981a741` · compose with Destroy and exact target controller binding. Indestructible target still gives its controller a Lander; illegal sole target does not. Verify LKI owner/controller difference.
- **Focus Fire** · `6c4514be-fda7-45e8-83fe-04d49e2b932c` · compose with InCombat predicate and de-duplicated Count. One attacking-or-blocking target, 2 plus current creature-or-Spacecraft union once per object.
- **Cryogen Relic** · `106e9c0d-67a2-4db7-97d9-03e1ea1b40b5` · compose with Entry/departure triggers and optional activated target. Sacrifice with zero targets and still draw for departure. With a legal tapped target, put the stun counter only on resolution.
- **Beamsaw Prospector** · `bbe740f8-6e7c-4cfd-9134-9bf8d5f48cf5` · compose with Dies and predefined Lander. Die rather than exile, then exercise the resulting Lander's own paid basic-land search and tapped land entry.

- **Depressurize** · `abcb5321-c295-4abf-8622-7de79679d27a` · compose with ApplyContinuous then power condition and Destroy. Read updated effective power after reduction including other modifiers, even if destruction is prevented.
- **Dubious Delicacy** · `697b8045-0edb-4f7b-a933-4d41ec2b53d5` · compose with Food subtype, flash, optional entry target and separate costs. Decline entry target; compare the two sacrifice activations and pay another Food cost with this nontoken artifact.
- **Hylderblade** · `64ca59b8-6e90-46c8-8047-6172b9c84226` · compose with Void history, targeted Attach and Equip. Warped cast or nonland departure enables end-step attach; ordinary land departure doesn't.
- **Hymn of the Faller** · `ab1379b7-0016-4d2a-a83b-952666e43b89` · compose with Surveil, Draw, LoseLife and Void. Complete surveil, draw and lose life before conditional second draw. Inspect committed Void history at the suffix.
- **Lightless Evangel** · `b162ccf8-e0c2-46ae-84e7-dff2b6fceec1` · compose with Sacrificed with another disjoint-union subject. A sacrificed artifact creature triggers once; a destroyed creature and source itself do not qualify.
- **Umbral Collar Zealot** · `12db6263-75c2-442f-a1a5-7af7915f8f9f` · compose with Activated sacrifice then Surveil. Require another creature/artifact, preserve distinct donors, and allow repeat activation without reusing a donor.
- **Invasive Maneuvers** · `4c376349-1a50-4215-8a40-f702da81eb7b` · compose with Condition on current subtype and DealDamage. Add or remove Spacecraft in response. Resolve for five or three using the current board, even for a noncreature Spacecraft.
- **Kavaron Turbodrone** · `3ebb8542-5d1d-4f0b-92a9-5a98425860fd` · compose with Sorcery-speed tap activation and ApplyContinuous. Reject out-of-window and sick-source activation; pump and haste are temporary.
- **Molecular Modifier** · `d0e58b8e-2c41-4602-a905-c2a6086ecf70` · compose with BeginningCombat targeted ApplyContinuous. Target a controlled creature, preserve first strike and the buff through combat, then expire both.
- **Nebula Dragon** · `724b4a59-9c69-4f2b-a436-72183c62f1ff` · compose with Targeted ETB DealDamage. Exercise player, creature and planeswalker targets and targeted illegality.
- **Rig for War** · `05bbd557-e2c0-4855-8fe6-00527fa39878` · compose with ApplyContinuous. One target gets +3/+0, first strike and reach through cleanup, including off-turn creature.
- **Biosynthic Burst** · `3abd2342-f783-4871-ac78-1a54b35722c2` · compose with PutCounters, ApplyContinuous and Untap. One controlled target; counter persists while keyword grants expire. Stun replacing untap doesn't prevent earlier instructions.
- **Blooming Stinger** · `ab282bb1-900e-40b8-9821-8e2de88927bc` · compose with Targeted ETB temporary keyword. Another controlled creature gets deathtouch; the source's own printed keyword is independent.
- **Diplomatic Relations** · `57b75be4-9229-4a48-a59e-a0f812f38637` · compose with Two target clauses and DealDamage from chosen source. Read power after buff; damage is dealt by the creature, not the spell. Recheck each target independently.
- **Edge Rover** · `b907d375-b715-446b-8966-79959feb9f58` · compose with Dies and controller-agnostic token creation. Every player gets their own Lander from a single death event.
- **Glacier Godmaw** · `300e48df-7f7f-47ff-b450-8ba7bd1b1c67` · compose with ETB Lander and landfall ApplyContinuous. Source is trample, not reach. Resolve team haste/vigilance/+1/+1 for current set; a later arrival doesn't inherit it.
- **Icecave Crasher** · `b9650a0e-5795-42ff-84c6-6040e5cf4c90` · compose with Landfall and ApplyContinuous. Each own land entry grants +1/+0 until cleanup, independently of printed trample.
- **Intrepid Tenderfoot** · `94023b23-339a-426e-85cc-cc361ef68754` · compose with Sorcery-speed counter activation. Pay repeatedly when legal, preserving earlier +1/+1 counters; no activation under opposed priority.
- **Ouroboroid** · `50d6fd91-23d3-4d32-804f-6233e4386904` · compose with BeginningCombat, source power LKI and simultaneous PutCounters. Take one current/LKI power reading before counting any added counters, including the source's.
- **Sami's Curiosity** · `5f532b7f-cb76-4be7-b361-0106c561dcb2` · compose with GainLife and token creation. Gain two before Lander creation; observe both events and pay the Lander ability separately.


## Authoritative ruling witnesses

Use the WotC rules and [EOE release notes](https://magic.wizards.com/en/news/feature/edge-of-eternities-release-notes) to determine outcomes. Cross-engine tests supply adversarial inputs only. The Scryfall WotC bulk snapshot from 2026-12-08 has 48 distinct canonical ruling hashes on 23 of these 58 cards; the other 35 have none. Below each hash uses the same normalization as `scripts/rulings_census.py`. Implement these as named Rust tests under the matching slice filter, sharing one fixture across hashes only when it actually asserts each claim. After registering definitions and printing records, rerun `uv run --no-project python scripts/rulings_census.py --set eoe --dump-missing`, join these hashes to registered keys, and populate the EOE sharded ledger and `eoe.none.txt`. At the baseline that census found 62 rulings on 70 existing cards, no missing/stale rows, and three existing Dominion Bracelet `needs` entries. Leave those entries intact.

**Adagia, Windswept Bastion**

- `36a89b8fe135` — Inspect printed striation and prove each listed ability takes effect at its respective threshold, including a multi-stratum Spacecraft comparison (CR 722.2).
- `9b7450ed64c9` — Planet with no printed mana ability yields no intrinsic mana, while Adagia offers its printed white ability (CR 305.6, 205.3).
- `b2049625fcbd` — Eleven vs twelve charge unlocks precisely the copy activation (CR 722.2).
- `fd4d0be47ae9` — Station offer taps one other untapped controlled creature at sorcery timing, and charge appears on resolution (CR 702.184).
- `c163b00bf33a` — Copy an Aura and attach to a legal hexproof host without targeting. Exclude a protected or otherwise illegal host. With no candidate do not create the token (CR 303.4f–g).
- `c21fa70369ae` — New animation of continuously controlled Spacecraft enables attack, animation of newly acquired one doesn't (CR 302.6).
- `8921d1cfb903` — A nonlegendary permanent and its same-name legendary token both remain (CR 704.5j).
- `30b56a75e0f8` — Add charge out of band and remove it to assert grant and animation teardown (CR 722.2).
- `febb474677ed` — Allow Station again above the final threshold (CR 702.184).
- `58741334a069` — Target a permanent copying another and copy its copiable values with the exception (CR 707.2, 707.9).
- `4cd72165aa41` — Change contributor power while pending; remove it in a second case and verify LKI (CR 608.2h, 702.184).
- `84d69da6f6c2` — Copy printed ETB trigger and entry replacement in separate subcases, asserting post-entry result and trigger (CR 603.6a, 614.1c, 707.2).
- `779e9c8822d9` — Copy a modified, tapped, counter-bearing and attached permanent, and a crewed artifact. Strip all noncopiable state (CR 707.2).
- `e90da0f819ac` — Copy an animated Station artifact or Station Planet and verify printed Station and striations remain while counters/live grants don't (CR 707.2, 722.2).
- `fef4bfb4573e` — Copy a token made with characteristic values different from a same-named printed object. Preserve creation values, add legendary (CR 707.2, 707.9).
- `8186dbbddea4` — Tap negative-power creature and assert charge doesn't change (CR 107.1b, 702.184).

**Atomic Microsizer**

- `94a39ddf426c` — Layer 7b timestamp wins against an earlier set effect while layer 7c adjustments and +1/+1 counters still apply (CR 613.4b–c).

**Beamsaw Prospector**

- `472545b620be` — Use Emergency Eject's illegal-target case for targeted Lander-creation regression (CR 608.2b).
- `90498a315d17` — Create the predefined colorless Lander and pay its mana/tap/sacrifice cost to search, enter tapped and shuffle (CR 111.10).

**Cerebral Download**

- `ba07d97b067c` — Change artifact count before resolution, then commit one inspected prefix and use its user-selected order for draw (CR 608.2h, 701.25).

**Codecracker Hound**

- `651baf683a16` — With one library card put it directly in hand, with no impossible assignment or draw event (CR 609.3).

**Dark Endurance**

- `889b8c10da1e` — Calculate blocker discount after tax, demonstrate no changed mana value (CR 601.2f, 202.3).

**Dubious Delicacy**

- `8b5c04dc737f` — Pay Ragost's Food cost with printed Food if Ragost is admitted by the slice, otherwise use existing Food-sacrifice consumer (CR 111.10, 601.2h).
- `9290a00995f5` — Pay one Food-sacrifice activation and assert the same object isn't a candidate for another (CR 118.10).

**Emergency Eject**

- `a691c3015b0e` — Remove sole target in response and show no Lander (CR 608.2b).

**Extinguisher Battleship**

- `48fff70fbbe7` — Remove sole target in response and show no damage batch (CR 608.2b).

**Focus Fire**

- `2d94ad69a598` — Change controlled population in response and check one sampled damage amount (CR 608.2h).
- `2184009d846b` — One animated Spacecraft and one ordinary creature add only two to the baseline damage (CR 608.2h).

**Gigastorm Titan**

- `889b8c10da1e` — After an earlier cast, apply external increase and normal reduction at total cost lock, unchanged mana value (CR 601.2f, 202.3).

**Icetill Explorer**

- `bd82f7f566eb` — Combine two additional-land sources and play three lands total from both eligible zones (CR 305.2).
- `b6047a6c3535` — A land in the graveyard is playable but offers no cycling or other ungranted activation (CR 305.1, 602.2).
- `46e4b81d5d63` — On opponent turn, in combat and with a nonempty stack, no graveyard land play is offered (CR 305.2–3).

**Invasive Maneuvers**

- `02691c5470ec` — Change Spacecraft control after announcement and measure actual damage (CR 608.2h).

**Mental Modulation**

- `c0e60b280083` — Remove the only target before resolution and assert no draw (CR 608.2b).
- `889b8c10da1e` — Own-turn discount with an imposed increase gives correct price, unchanged mana value (CR 601.2f, 202.3).

**Mightform Harmonizer**

- `f6dfa0bdc8cf` — Add another power effect before doubling and remove it after, retaining the signed sampled delta (CR 701 doubling, 613.4c).
- `bee70ee456cd` — Double negative power and verify reduction, not zero or positive increase (CR 107.1b, 701 doubling).

**Mouth of the Storm**

- `5a2009c8e86c` — Resolve with one opponent creature, add another, remove source and change affected creature's controller. Only original is modified until captured controller's next turn (CR 611.2c, 613).

**Ouroboroid**

- `aceeffd8eb7a` — Source receives counters in the same batch as two other creatures, all getting the pre-batch amount (CR 608.2h).
- `0e9d2a739264` — Remove source after trigger and use departed effective power, not printed power (CR 608.2h).

**Pinnacle Emissary**

- `e742cfa1f2e8` — Counter artifact spell underneath triggered ability, then resolve the trigger to create Drone (CR 603.3, 113.7a).

**Rayblade Trooper**

- `7178c9f765f8` — Use a simultaneous wipe with Trooper and a second qualifying creature, plus a token and nonqualifying creature. Resolve two triggers (CR 603.6c, 603.10).

**Rescue Skiff**

- `6ec37fbb48c2` — Return Aura onto hexproof without targeting the host. With no legal enchant recipient it stays in the graveyard (CR 303.4f–g).

**Starfield Shepherd**

- `f7ee86215773` — Select an X-cost creature with mana value at most one in library (CR 202.3e).

**Steelswarm Operator**

- `4a53cf4590a2` — Spend the two restricted blue on an artifact-source nonbattlefield ability, reject a comparable nonartifact activation (CR 106.6, 602.2).

**Vote Out**

- `06cdd5a6c4c1` — Offer a multicolored creature paying generic or a selected matching color under shared convoke, no mana pool deposit (CR 702.51).
- `918640b23789` — Tap or sacrifice a creature during mana production and confirm it can't also convoke that cast (CR 601.2g–h, 702.51).
- `82f7375440f1` — Apply tax and reduction before convoke contributions; include a shared convolving alternate-cost fixture if no card combines the terms (CR 601.2f, 702.51).

## Stress shapes

Use deterministic legal boards at widths 4/8/16 with the same build/seed pair and `CARGO_BUILD_JOBS=2`, stepping Commands and forking at the listed decision. Extend the EOE boards in `managym/examples/bench_states/eoe.rs` only for shapes not already represented. Measure covered board shapes and baseline ordinary step/Search-64 separately. Compare exact replay within equivalent paths, action count, fixed-simulation retired instructions and peak RSS. No GPU for these checks.

| Cards | Sampled step | Growth axis |
|---|---|---|
| Dark Endurance, Focus Fire, Specimen Freighter | Cast or trigger target selection | Blockers vs blocked attackers and noncombat objects, exact partially funded target branches, optional two-target populations |
| Steelswarm Operator, Vote Out, Embrace Oblivion | Payment offer and partial payment | Interchangeable vs distinguishable sources, hybrid/color eligibility, convoke/mana competition, sacrifice candidates |
| Codecracker Hound, Cerebral Download, Whale, Sweeper | Inspect, partition, order, then resolve draw suffix | Inspected library prefix and retained permutations represented as sequential choices, no eager permutation enumeration |
| Icetill Explorer, Pinnacle Emissary | Priority and end step | Graveyard land candidates, simultaneous permitted Warp exiles and artifact cast triggers |
| Adagia, Sledge-Class Seedship, Rescue Skiff | Station offer and copy/entry continuation | Untapped contributors, charge-strata count, copy candidates, Aura hosts and distinct exact retained copies |
| Infinite Guideline Station, Rayblade Trooper, Starwinder, Ouroboroid, Extinguisher Battleship | Commit token, death, damage or counter batches | Permanent count, token multiplicity, simultaneous departing sources and distinct optional triggers |
| Mouth of the Storm, Atomic Microsizer | Apply/remove duration and fork | Captured object counts and overlapping timestamped records that must not affect new arrivals |

## Ownership and closure

EOE 1 is the only cohort prerequisite. Reuse the shared execution, payment and layer owners from MTG-241/242/244. No selected card needs an unfinished external Task's rule authority. MTG-783 owns solver scaling and MTG-715 owns the FIN permissions/costs batch. If payment growth is exposed, hand them the exact fixture and continue with existing correct offer/payment behavior rather than duplicating their changes or requiring their landing. Leave Ragost, Lightstall Inquisitor, Mm'menon (Right Hand), the replacement-heavy and other high-coupling cards to a subsequent EOE cohort. This leaves other Tasks' work and existing unresolved rulings intact.

Limited is separate from this batch. At actual set closure, reconcile main, Special Guests and Stellar Sights membership, implement remaining cards and complete mechanic-ruling closure. Run `uv run python scripts/cards/refresh_collation.py --set eoe`, promote `eoe` into `CLOSED_LIMITED_SETS` and `CLOSED_COLLATIONS` with its generated `managym/cards/src/collation/eoe.json`, and require `uv run python scripts/cards/coverage.py report --set eoe --close eoe` and `uv run python scripts/cards/validate_collation.py --table --set eoe` to exit zero. Paste the latter table into the closing PR. Do not mark Limited closed here.
