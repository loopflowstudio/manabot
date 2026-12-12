# MSH Limited Closure Plan: Remaining 46 MAR Bonus-Sheet Cards

Close Marvel Super Heroes (`msh`) Limited completely for Task `32f709`.

Already on `main`:
- 276/276 MSH Standard main-set cards.
- Validated booster collation in `managym/cards/src/collation/msh.json` (`validate_collation --table --set msh` passes with all z-scores within `±1.4`).
- Frozen 17Lands PremierDraft trophy/pool corpus in `experiments/data.manifest.json` and `tests/fixtures/trophy_pool_cards/msh.json`.

Remaining work: implement all **46 missing MAR bonus-sheet cards** (in their first-printing set JSON files across 34 sets, including 4 new set files: `5dn`, `big`, `rex`, `sld`), add the 0/0 Construct token (`tdom`), close **152 Wizards Oracle rulings** (across 33 cards + 13 zero-ruling cards) and 2 unblocked CR examples (`509.1b #1`, `702.1c #1`), and flip MSH Limited closure gates. No cards in this cohort are waiting on another Task's authority.

---

## Real-Engine Audit (46 Cards)

Audited directly against `managym/state/src/` and `managym/src/flow/` rather than stale `.lf/wave/coverage/review.jsonl` tags (which predate `ceef5fc25` Spree/Suspend/Overload, `ReplacementEffect::Regenerate`, `AsEntersMove` devour, `ChooseValue(Parity)`, `SetsLandType`, `AdditionalTriggers`, `EachPlayerChooses`, and per-object `ApplyContinuous` doubling).

- **29 cards compose directly from existing primitives** (plus 1 new token in `tokens.json` and 1 tooling fix for digit-leading set code `5dn`):
  Archangel of Thune (`m14`), Beast Within (`nph`), Bedlam (`usg`), Chaos Warp (`cmd`), Cyberdrive Awakener (`nec`), Defense of the Heart (`ulg`), Dig Through Time (`ktk`), Don't Move (`rex`), Escape to the Wilds (`eld`), Extinction Event (`iko`), Final Showdown (`otj`), Force of Vigor (`mh1`), Harbinger of the Seas (`mh3`), Horn of Greed (`sth`), Iron Man, Titan of Innovation (`sld`), Light of Promise (`m21`), Massacre Girl (`war`), Privileged Position (`rav`), Reconnaissance Mission (`iko`), Righteous Fury (`p02`), Seize the Day (`ody`), Show and Tell (`usg`), Simulacrum Synthesizer (`big`), Steelshaper's Gift (`5dn`), Steely Resolve (`ons`), Sundering Growth (`rtr`), Sword of Fire and Ice (`dst`), Three Steps Ahead (`otj`), Unnatural Growth (`mid`).
- **17 cards need shared engine mechanisms or surgical CR extensions** (detailed in `## Shared mechanisms`):
  - **Risky / multi-seam mechanisms (10 cards):** Captain America, First Avenger (`sld`), Ephemerate (`mh1`), Storm, Force of Nature (`sld`), Dauthi Voidwalker (`mh2`), Concerted Effort (`rav`), Lord of Atlantis (`lea`), Ravenous Tyrannosaurus (`rex`), Narset's Reversal (`war`), Black Panther, Wakandan King (`sld`), Fury of the Horde (`csp`).
  - **Surgical 1-field/1-variant extensions & bug fix (7 cards):** Fiery Emancipation (`m21`), Fight to the Death (`arb`), Final Act (`m3c`), Mechanized Production (`aer`), Primal Vigor (`c13`), Roaming Throne (`lci`), Wolverine, Best There Is (`sld`).

### New Set Files and `5dn` Digit-Leading Module Guard
Four first-printing sets do not yet exist in `managym/cards/data/`:
- `big` (Simulacrum Synthesizer) -> mount in `managym/cards/tests/a_c.rs`
- `rex` (Don't Move, Ravenous Tyrannosaurus) -> mount in `managym/cards/tests/n_r.rs`
- `sld` (Black Panther, Captain America, Iron Man, Storm, Wolverine) -> mount in `managym/cards/tests/s_z.rs`
- `5dn` (Steelshaper's Gift) -> Rust forbids `mod 5dn;`. Mount `#[path = "cards/5dn.rs"] mod _5dn;` in `managym/cards/tests/a_c.rs`, and teach `scripts/card_tests.py` (`behavior_mounts` / `card_test_ownership` / `filterset`) and `managym/tests/rules/ledger_guard.rs` (`registered_modules`) the canonical mapping `set_code -> f"_{set_code}" if set_code[0].isdigit() else set_code`. `managym/cards/build.rs` and `scryfall.rs` already key by file stem `5dn`.

Note on Dauthi Voidwalker's set: Scryfall's earliest paper printing is prerelease promo `pmh2`, while its first regular printing is `mh2`. Use `mh2.dauthi_voidwalker` (`mh2` regular printing ID) unless `check_scryfall.py` requires the promo — `check_scryfall.py` checks only that `card["set"] == key_set`, and `mh2.json` already exists.

---

## Shared mechanisms

### 1. Unattach Cost & Cost-Derived Target Division (Captain America, First Avenger)
- **Precedent:**
  - **Phase:** No precedent for Captain America's `Unattach` cost + divided damage.
  - **Forge:** `forge-gui/res/cardsfolder/c/captain_america_first_avenger.txt` uses `Cost$ 3 Unattach<Equipment.Attached+cmcEQX/...> | Announce$ X | DividedAsYouChoose$ X` (hijacks `X` to resolve the CR 601.2d/601.2h ordering).
  - **XMage:** `Mage.Sets/src/mage/cards/c/CaptainAmericaFirstAvenger.java` introduces `CaptainAmericaFirstAvengerUnattachCost implements EarlyTargetCost` so the Equipment is chosen before target/division announcement. (XMage bug to avoid: `canPay` only checks `!permanent.getAttachments().isEmpty()`, falsely offering activation when only an Aura or MV-0 Equipment is attached.)
- **CR rule & noun:** CR 701.3d (**unattach**), CR 602.2b & CR 601.2d (announcing a **division** among targets, minimum 1 per target). Official Secret Lair release notes clarify the player chooses which Equipment to unattach before choosing targets and damage division so its mana value is fixed for CR 601.2d.
- **Single owner:** `PaymentCost::Unattach(Box<CardPredicate>)` (`managym/state/src/ability.rs`), `How::Unattached` (`managym/state/src/payment.rs`), and `CostComponent::Unattach` (`managym/src/flow/payment.rs`). Do **not** hijack `AnnouncedX` (`Decision::ChooseX`) for a non-X ability.
- **managym choice:**
  - `PaymentCost::Unattach(Box<CardPredicate>)` represents `"Unattach a [predicate] from this permanent"`. Only battlefield permanents currently attached to the activation's source matching the predicate qualify.
  - When an activation's `TargetRequirement.division` reads `EffectValue::Property { of: Paid(How::Unattached), property: ManaValue }`, the activation opens by choosing the Equipment to unattach (filtering to attached Equipment whose mana value is `>= clause.min`, so MV-0 Equipment like Bone Saw cannot be thrown when 1–3 targets require at least 1 damage each). The chosen `ObjectId` is pinned on the pending activation (still physically attached until CR 601.2h cost payment, so rollback leaves state untouched), supplies `division` during CR 601.2c/d targeting and division, and is unattached (via `unattach_permanent`) during CR 601.2h with `Contribution { object, how: How::Unattached }`.
  - When `Unattach` is not read by `division`, it pays in normal CR 601.2h cost order.
- **Consumer projection:** `record_vocabulary.rs` (`PaymentCost::Unattach`, `How::Unattached`), `ability_description.rs`, `effect_execution.rs` (`EXECUTION_TEXT`), `decision_context.rs`, `scene/words.rs` & `scene/choices.rs` (`AskTerm::Unattach`), `text_observation.py` (label coverage), `Academy` (`decision_view.rs`). Legacy `v11` untouched.
- **Test scenarios:**
  1. Unattach one MV-3 Equipment, divide 3 damage across 1, 2, or 3 targets (e.g., 2+1 across two targets); Equipment remains on battlefield unattached.
  2. One of two divided targets becomes illegal before resolution -> remaining legal target still takes only its announced share (CR 608.2b).
  3. Multiple Equipment attached with different MVs (e.g., MV 2 and MV 5) -> player chooses which Equipment first, then divides that Equipment's MV; rollback cancels cleanly without unattaching.
  4. MV-0 Equipment or Aura only attached -> Throw is not legally offered.
  5. "... Catch" attaches an Equipment you control without paying equip cost, and can legally choose 0 targets.

### 2. Rebound (Ephemerate)
- **Precedent:**
  - **Phase:** `crates/engine/src/game/effects/rebound.rs` (`arm_rebound`) + `crates/engine/tests/integration/issue_6461_ephemerate_rebound_timing.rs` + `ephemerate_token_no_entry.rs`. Critical bug Phase fixed (#6461): rebound originally granted an `UntilEndOfTurn` play permission instead of casting **during resolution** of the upkeep delayed trigger (CR 608.2g).
  - **Forge:** `forge-gui/res/cardsfolder/e/ephemerate.txt` (`K:Rebound`), handled in stack resolution replacement.
  - **XMage:** `Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/ReboundTest.java` (cast from hand exiles on resolve, recasts free on next upkeep then goes to GY, countered spell does not rebound, fizzled spell does not rebound).
- **CR rule & noun:** CR 702.88 (**Rebound** — static ability on the stack creating a self-replacement on resolution and a one-shot delayed triggered ability at the beginning of your next upkeep) + CR 608.2g (cast during resolution, ignoring timing permissions) + CR 616.1 (competing graveyard replacements).
- **Single owner:** Append `Keyword::Rebound` to `for_each_keyword!` (`managym/state/src/card.rs`), plus `ReplacementEffect::Rebound` (internal or implicit from `Keyword::Rebound` on a resolving spell in `managym/src/flow/proposed_event.rs`). Keep `Keyword::Rebound` as the single authored field so cards just declare `"keywords": ["rebound"]` and Scryfall keyword conformance matches automatically.
- **managym choice:**
  - When a resolving spell finishes its instructions and proposes `ZoneMove` to its owner's graveyard (CR 608.2n) — **never** on counter or all-targets-illegal fizzle — if the spell is a non-copy card with `Keyword::Rebound` and was cast from its controller's hand (`spell.cast_from == Some(ZoneType::Hand)` and `card.owner == spell.controller`, CR 702.88a), offer the rebound self-replacement (`Exile` instead of `Graveyard`) through the standard `proposed_event` replacement pipeline so CR 616.1 ordering against competing replacements (e.g., Rest in Peace, Dauthi Voidwalker, Flashback) works faithfully.
  - Only when the rebound replacement is actually applied (and puts the card into exile) do we install a one-shot delayed trigger (`DelayedEvent::Whenever(BeginningOf { step: Upkeep, whose: You })`, `DelayedFrequency::Once`, `DelayedExpiry::Never`, `remember: [exiled_card]`, `program: [Effect::MayCast(CastWindow { from: Remembered, cost: WithoutPayingManaCost })]`).
  - Casting during upkeep trigger resolution uses `MayCast` (not `GrantPlay`), so declining or having no legal targets leaves the card permanently in exile (CR 608.2g, Phase #6461), and casting it from exile means `cast_from == Some(ZoneType::Exile)`, so rebound does not re-arm on the second resolution.
  - Multiple instances of rebound are redundant (CR 702.88c).
- **Consumer projection:** `Keyword::Rebound` appends to `for_each_keyword!` (preserves prior indices/tokens); `record_vocabulary.rs`, `ability_description.rs`, `decision_view.rs`, `Scene`, `text_observation.py`, `Academy` project the waiting delayed trigger and resolution `MayCast` automatically via existing delayed-trigger / `MayCast` paths.
- **Test scenarios:**
  1. Cast Ephemerate from hand -> resolves, flickers creature, exiles itself; at beginning of your next upkeep, delayed trigger offers optional free cast from exile (accept -> flickers again, goes to graveyard).
  2. Decline rebound cast (or no legal target on upkeep) -> Ephemerate stays in exile, no lingering cast permission later that turn (Phase #6461), no trigger on later turns.
  3. Countered or all-targets-illegal fizzle -> goes to graveyard, no rebound exile or delayed trigger (XMage `ReboundTest`).
  4. Cast from graveyard/exile (e.g., Dauthi Voidwalker, Flashback) or spell copy -> rebound does not apply.
  5. Flickered token ceases to exist and does not return (Phase `ephemerate_token_no_entry`, ruling #2); flickered creature drops Auras to GY, unattaches Equipment, loses counters (ruling #1).
  6. Competing graveyard replacement (e.g., Dauthi Voidwalker or Rest in Peace) -> affected player orders replacements (CR 616.1); if opponent's Dauthi Voidwalker exiles it with a void counter instead, rebound's delayed trigger is NOT created.

### 3. Storm & Next-Spell Storm Grant (Storm, Force of Nature)
- **Precedent:**
  - **Phase:** `crates/engine/tests/integration/granted_storm_snapshot.rs` (critical bug: Storm grants must be latched onto the spell at cast finalization BEFORE the spell enters the turn cast ledger) and `chatterstorm_storm.rs`.
  - **Forge:** `forge-gui/res/cardsfolder/s/storm_force_of_nature.txt` (`ForgetOnCast$ Instant.YouCtrl,Sorcery.YouCtrl` continuous `AddKeyword$ Storm`).
  - **XMage:** `Mage.Sets/src/mage/cards/s/StormForceOfNature.java` (`NextSpellCastHasAbilityEffect(new StormAbility(), filter)`) and `Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/StormTest.java` (0/1/2/3/4 prior spells, original spell countered still resolves storm copies, copies don't increment storm count, flashback counts as cast).
- **CR rule & noun:** CR 702.40 (**Storm** — triggered ability on the stack: "When you cast this spell, copy it for each other spell that was cast before it this turn. If the spell has any targets, you may choose new targets for any of the copies." CR 702.40b: multiple instances trigger separately.)
- **Single owner:**
  - Append `Keyword::Storm` to `for_each_keyword!` (`managym/state/src/card.rs`).
  - Add `Modification::NextSpellHasStorm(Box<CardPredicate>)` (`managym/state/src/effect.rs`) alongside `NextSpellFree` / `NextSpellCost` (all follow the exact same player-scoped one-shot continuous-record lifecycle, expiring at `EndOfTurn` or when consumed by casting a matching spell).
  - Add `storm: u8` on `SpellOnStack` (mirroring `replicate: u8` / `conspire: u8`, no hot-table bloat — `SpellOnStack` only exists while on the stack).
- **managym choice:**
  - At spell cast commitment (in `play.rs`, BEFORE recording the spell in `turn.casts`, matching Phase `granted_storm_snapshot.rs` and `NextSpellFree`/`NextSpellCost`), count printed `Keyword::Storm` (0 or 1) + every active `Modification::NextSpellHasStorm(pred)` on the caster matching the spell, consume ALL matching `NextSpellHasStorm` records on that player, and store the count in `spell.storm`.
  - In `triggers.rs::cast_triggers` (right beside `replicate` at line 3203), for each `0..spell.storm` (CR 702.40b: separate triggers per instance!), enqueue one inline cast trigger whose program is:
    `Effect::Repeat { count: EffectValue::SpellsCastBeforeTriggering { who: Actor::AnyPlayer, spells: Box::new(CardPredicate::default()) }, effect: Box::new(Effect::CopyTriggeringObject) }`.
  - Existing `EffectValue::SpellsCastBeforeTriggering` (`resolution.rs:911`) already counts strictly earlier casts (`cast.ordinal < this.ordinal`) across all players, excludes spell copies, and reads `turn.casts` even if the original spell was countered! Existing `CopyTriggeringObject` already reads `frame_departed` LKI if the original was countered and offers `MayChooseNew` retargeting per copy!
  - Guarded by the existing `player_effects` scan on cast (zero overhead when no `NextSpellHasStorm` record exists).
- **Consumer projection:** `Keyword::Storm`, `Modification::NextSpellHasStorm` in `record_vocabulary.rs`, `ability_description.rs`, `observation.rs`, `observation_encoder.rs`, `effect_execution.rs`, `Scene`, `text_observation.py`, `Academy`. Legacy `v11` untouched.
- **Test scenarios:**
  1. Storm deals combat damage -> next instant/sorcery cast gets storm copying once for each prior spell cast by EITHER player this turn; each copy gets independent retargeting; second instant/sorcery that turn does NOT get storm.
  2. Creature spell cast after Storm connects does NOT consume the grant; subsequent instant still gets storm.
  3. Multiple storm grants (e.g., double strike or two combat phases) -> next instant/sorcery gets 2 independent storm triggers (CR 702.40b), each creating `K` copies.
  4. Countering the storm spell before the storm trigger resolves still creates all `K` copies via departed LKI (XMage `testStormSpellCountered`), and spells cast in response to the storm trigger do NOT increase `K`.
  5. Copies created by storm (or Narset's Reversal) do NOT increment storm count for later spells (CR 707.10).
  6. Modal / Spree / X / kicked spell given storm preserves its announced modes, X, and paid costs on every copy.

### 4. Legacy Evasion Keywords: Shadow, Fear, and Landwalk (Dauthi Voidwalker, Lord of Atlantis, Concerted Effort)
- **Precedent:**
  - **Phase:** `crates/engine/src/game/combat.rs` lines 3126, 4262, 4308, 8824–9030, 21305 (`Keyword::Shadow`, `Keyword::Fear`, `Keyword::Landwalk(qualifier)` with `static_kind_present` fast-path gating).
  - **Forge:** `forge-game/src/main/java/forge/game/keyword/Landwalk.java` (`KeywordWithType`) + `CombatUtil.java`.
  - **XMage:** `ShadowAbility`, `FearAbility`, `LandwalkAbility` / `IslandwalkAbility`.
- **CR rule & noun:**
  - CR 702.28 (**Shadow**): creature with shadow can block or be blocked ONLY by creatures with shadow (mutual restriction!).
  - CR 702.36 (**Fear**): creature with fear can't be blocked except by artifact creatures and/or black creatures.
  - CR 702.14 (**Landwalk**): creature with `[type]walk` can't be blocked as long as defending player controls a land with the stated quality (e.g., Island subtype — including nonbasic Islands under Harbinger of the Seas, CR 305.7).
- **Single owner:**
  - Append `Keyword::Shadow` and `Keyword::Fear` to `for_each_keyword!` (`managym/state/src/card.rs`). Bitset words scale automatically (0 extra bytes on `Keywords` until 64-bit boundary, `Copy`).
  - Add `StaticAbility::Landwalk(CardPredicate)` (or `LandwalkQuality` — `CardPredicate` already handles basic land subtypes like `subtype: "Island"`, `nonbasic`, `snow`, `legendary`, etc., matching CR 702.14a's arbitrary `[type]walk` without a split subtype enum! And it is a static ability so it participates in Layer 6 grants/losses and `Modification::GrantStatic` for Concerted Effort and Lord of Atlantis!).
  - Cache `landwalk: SmallVec<[CardPredicate; 0]>` or `Vec<CardPredicate>` (boxed or empty-zero-alloc slice on `Characteristics`, only populated when a creature actually has landwalk — zero cost on ordinary boards, matching `Characteristics.protection_from`!).
- **managym choice:**
  - Check all three in `managym/src/flow/combat_actions.rs::can_block_single` (lines 1133–1142, right beside `Keyword::Flying`) AND mirror in `managym/src/agent/heuristic/combat.rs` so native heuristics understand them too:
    - **Shadow (CR 702.28b):** `if attacker_keywords.has(Keyword::Shadow) != blocker_keywords.has(Keyword::Shadow) { return false; }` (blocks neither direction across the shadow boundary!).
    - **Fear (CR 702.36b):** `if attacker_keywords.has(Keyword::Fear) && !(blocker_view.types.is_artifact() || blocker_view.colors.contains(Color::Black)) { return false; }`.
    - **Landwalk (CR 702.14c):** for each landwalk predicate on `attacker_view`, if the defending player (blocker's controller) controls any battlefield permanent matching `CardType::Land` + predicate, return `false`. (Note: CR 702.14c checks defending player's lands; in 1v1, blocker's controller IS the defending player.)
  - Also unblocks `cr_examples.jsonl` `CR 509.1b #1` (Shadow + Flying stacked evasion)!
- **Consumer projection:** `Keyword::Shadow`, `Keyword::Fear` serialize via `Keywords` bitset; `StaticAbility::Landwalk` projects via `ability_description`, `record_vocabulary.rs`, `Characteristics` -> `Observation`/`Scene`/`text_observation`/`Academy` (just like `protection_from`!). Legacy `v11` untouched.
- **Test scenarios:**
  1. Shadow creature cannot be blocked by non-shadow, cannot block non-shadow, CAN block and be blocked by another shadow creature; Shadow + Flying requires BOTH shadow and (flying or reach) (`CR 509.1b #1`, Dauthi Voidwalker ruling #1).
  2. Fear creature cannot be blocked by white/green/colorless non-artifact creature; CAN be blocked by black creature or artifact creature (including animated noncreature artifact).
  3. Lord of Atlantis grants +1/+1 and islandwalk to **other** Merfolk controlled by EITHER player (not self); unblockable if defending player controls a basic Island OR a nonbasic land turned into an Island by Harbinger of the Seas; blockable if defending player controls no Island.

### 5. Ability-Sharing Trigger Effect (Concerted Effort)
- **Precedent:**
  - **Phase:** No precedent.
  - **Forge:** `forge-gui/res/cardsfolder/c/concerted_effort.txt` (`DB$ PumpAll | KW$ Flying & Fear & First Strike & Double Strike & Landwalk & Protection & Trample & Vigilance | SharedKeywordsZone$ Battlefield`).
  - **XMage:** `Mage.Sets/src/mage/cards/c/ConcertedEffort.java` — iterates creatures you control at resolution, checks each simple keyword and extracts every `LandwalkAbility` and `ProtectionAbility` instance on friendly creatures, then creates `Duration.EndOfTurn` continuous grants for each.
- **CR rule & noun:** CR 611.2c (the set of affected creatures and the shared abilities are locked in as the triggered ability resolves; creatures entering later do not gain them, and removing Concerted Effort or the original creature later does not revoke them) + CR 702.1c (distributing individual landwalk and protection qualities, `cr_examples.jsonl:165`).
- **Single owner:** `Effect::ShareAbilities { from: ObjectSelector, to: ObjectSelector, keywords: Keywords, protection: bool, landwalk: bool, duration: EffectDuration }` (`managym/state/src/ability.rs`). Directly serves Concerted Effort and future Odric, Lunarch Marshal / Cairn Wanderer–style sharing without one-card variants.
- **managym choice:**
  - At resolution, resolve `from` and `to` battlefield permanents once (CR 611.2c).
  - Union `(view.keywords & keywords)` across all `from` permanents; if non-empty, emit one `Modification::AddKeywords(shared)` record over `to` for `duration`.
  - If `protection`, collect deduplicated `StaticAbility::Protection(quality)` qualities present on `from` permanents (resolving `SourceQuality::ChosenColor` via the source permanent's chosen color if any!), and emit one `Modification::GrantStatic(Box::new(StaticAbility::Protection(q)))` per distinct quality over `to` for `duration`.
  - If `landwalk`, collect deduplicated `StaticAbility::Landwalk(pred)` predicates present on `from` permanents, and emit one `Modification::GrantStatic(Box::new(StaticAbility::Landwalk(pred)))` per distinct predicate over `to` for `duration`.
  - Unblocks `cr_examples.jsonl` `CR 702.1c #1`!
- **Consumer projection:** `observability.rs` exhaustive `Effect` witness, `record_vocabulary.rs`, `ability_description.rs`, `effect_execution.rs`. Runtime grants reuse existing `Modification::AddKeywords` and `Modification::GrantStatic` continuous records (zero new fact kinds!).
- **Test scenarios:**
  1. Concerted Effort ruling #3 exact scenario: creature A (flying + protection from red), creature B (islandwalk + protection from green), creature C (vigilance) -> all three gain flying, islandwalk, vigilance, protection from red, and protection from green until end of turn (`CR 702.1c #1`).
  2. Triggers on **both** players' upkeeps and expires at cleanup.
  3. Removing Concerted Effort or the source creature after resolution keeps the granted abilities until end of turn (ruling #2); a creature entering later in the turn does NOT gain them (CR 611.2c).
  4. Non-listed abilities (e.g., deathtouch, lifelink, hexproof, shadow) are NOT shared; Fear IS shared.

### 6. Graveyard Replacement With Exile Counter & Exiled-Card Counter Predicate (Dauthi Voidwalker)
- **Precedent:**
  - **Phase:** `crates/engine/src/game/replacement.rs` (graveyard move replacement attaching exile counters).
  - **Forge:** `forge-gui/res/cardsfolder/d/dauthi_voidwalker.txt` (`R:Event$ Moved | Destination$ Graveyard | ValidCard$ Card.!token+OppOwn | ReplaceWith$ Exile` with `WithCountersType$ VOID`; activation `Choices$ Card.OppOwn+counters_GE1_VOID | ChoiceZone$ Exile`).
  - **XMage:** `Mage.Sets/src/mage/cards/d/DauthiVoidwalker.java` + `DauthiVoidwalkerTest.java` (from battlefield, from stack when countered, regression test #13089: must NOT apply while Dauthi Voidwalker is in hand/library!).
- **CR rule & noun:** CR 614.1a / 614.6 (graveyard replacement putting a counter on the exiled card) + CR 122.1 (counters on cards in exile persist independently of the permanent that put them there) + CR 701.9c (discarded card still triggers discard abilities and exposes characteristics in exile).
- **Single owner:**
  - Append `CounterKind::Void` to `CounterKind` (`managym/state/src/permanent.rs`).
  - Add `ReplacementZone::ExileWithCounter(CounterKind)` (or optional `counter: Option<CounterKind>` on `GraveyardInstead` skipped when `None` so zero existing definition digests/tokens move!). Prefer `counter: Option<CounterKind>` on `ReplacementEffect::GraveyardInstead` (with `#[serde(default, skip_serializing_if = "Option::is_none")]`) — minimal diff, preserves all existing `"to": "Exile"` definitions!
  - Teach `Game::off_battlefield_matcher` (`managym/src/flow/statics.rs`) to evaluate `predicate.with_counter` against `self.state.object_counters` for non-battlefield cards (exiled cards with void/stash/croak/dream/time counters).
- **managym choice:**
  - Dauthi Voidwalker's replacement: `GraveyardInstead { what: Matching { whose: Whose::owned_by(Opponent), predicate: default, include_tokens: false }, to: Exile, counter: Some(Void) }`. Because `include_tokens: false`, opponent tokens still die (ruling #4) and nontoken opponent creatures are exiled without dying (ruling #3). `FunctionZones::Default` ensures it only functions on the battlefield (XMage #13089).
  - Activated ability: `{T}, Sacrifice this`: `SelectCards { from: ZoneOf { player: EachOpponent, zone: Exile }, predicate: { with_counter: Void }, min: 1, max: 1, effects: [GrantPlay { what: Selected, until: ThisTurn, terms: { play_lands: true, cost: WithoutPayingManaCost } }] }`.
  - Verify `Discards` triggers and `CardsThisWay` see the discarded card in exile (ruling #2).
- **Consumer projection:** `CounterKind::Void` in `permanent.rs` / `record_vocabulary.rs` / `ability_description.rs` / `text_observation.py` / `Academy`. Exiled card counters are already projected via existing `object_counters` facts (used by Suspend/Tinybones/Grolnok/Goliath).
- **Test scenarios:**
  1. Opponent's creature dies -> exiled with a void counter, no dies trigger; opponent's token dies -> goes to graveyard normally and triggers dies abilities (rulings #3, #4).
  2. Opponent's spell resolves or is countered -> exiled with void counter (XMage `test_FromStack`).
  3. Opponent discards a card -> exiled with void counter, discard triggers still fire and read its characteristics (ruling #2).
  4. Dauthi Voidwalker #1 exiles a card, leaves, Dauthi Voidwalker #2 activates and plays that exiled card free this turn (marker lives on the exiled card, not linked to Voidwalker #1!).
  5. Free play obeys normal timing (sorcery/land only on main phase, ruling #6), forces `X = 0` (ruling #5), disallows other alternative costs while still allowing/requiring additional costs like kicker/spree (ruling #7).
  6. Dauthi Voidwalker in hand/library/graveyard does NOT exile opponent's graveyard moves (XMage #13089).

### 7. Simultaneous Excess-Damage-Instead Spillover (Ravenous Tyrannosaurus)
- **Precedent:**
  - **Phase:** No precedent for `excess_to_controller` spell/ability spillover.
  - **Forge:** `forge-gui/res/cardsfolder/r/ravenous_tyrannosaurus.txt` (`DB$ DealDamage | ExcessDamage$ TargetedController`).
  - **XMage:** `Mage.Tests/src/test/java/org/mage/test/cards/damage/ExcessDamageTest.java` (`testExcessDamageRegular`, `testExcessDamageAlreadyDamaged`, `testExcessDamageDeathtouch`, `testExcessDamageIndestructible`, `testExcessDamagePlaneswalker`). Note XMage's bug in `DamageWithExcessEffect.java:52-57`: it deals damage to the creature and then to the controller sequentially instead of simultaneously.
- **CR rule & noun:** CR 120.4a (**excess damage** on an instruction stating "excess damage is dealt to [that creature's controller] instead") + Ravenous Tyrannosaurus rulings #2–3: lethal damage is computed BEFORE replacement/prevention effects (ignoring indestructible, counting marked damage, deathtouch = 1, planeswalker-creature = max(toughness - damage, loyalty)), then lethal damage to the creature and excess damage to its controller are dealt **simultaneously** (each then subject to damage replacement/prevention).
- **Single owner:** Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] excess_to_controller: bool` on `Effect::DealDamage` (`managym/state/src/ability.rs`) — or `excess_to: Option<PlayerSelector>` (default `None`, skipped when absent so zero existing definitions move). `excess_to: Option<PlayerSelector>` also covers future Flame Spill / Ram Through / Toralf-like cards with `TargetController`!
- **managym choice:**
  - In `Effect::DealDamage` (`resolution.rs:4538`), when `excess_to` is `Some(player_sel)` and a target is a battlefield creature (or creature-planeswalker/battle), compute `lethal` using the existing `excess_for_damage` formula (`damage.rs:111`, reading deathtouch from source keywords and toughness/marked damage/loyalty/defense from live permanent, ignoring indestructible & damage replacements/prevention).
  - Split `amount` into `to_creature = amount.min(lethal)` and `excess = (amount - to_creature).max(0)`.
  - Propose `ProposedEvent::Damage { target: Object(creature), amount: to_creature }` (if `to_creature > 0`) AND `ProposedEvent::Damage { target: Player(controller), amount: excess }` (if `excess > 0`) in the **same** `event_batch` so both resolve simultaneously and damage replacements (like Fiery Emancipation or Wolverine) apply to each independently!
- **Consumer projection:** `observability.rs`, `record_vocabulary.rs`, `ability_description.rs`. No new decision or fact kind.
- **Test scenarios:**
  1. 6/6 Tyrannosaurus attacks and targets a 2/2 -> deals 2 to creature and 4 simultaneously to its controller.
  2. Already-damaged 4/4 (with 2 marked damage) -> deals 2 to creature and 4 to controller (XMage `testExcessDamageAlreadyDamaged`).
  3. Indestructible 2/2 -> still calculates lethal = 2, deals 2 to creature (survives) and 4 to controller (XMage `testExcessDamageIndestructible`, ruling #2).
  4. Tyrannosaurus with deathtouch -> lethal = 1, deals 1 to 5/5 creature and 5 to controller (XMage `testExcessDamageDeathtouch`).
  5. Combined with Fiery Emancipation (triple damage) -> split happens BEFORE tripling: 6 damage to 2/2 splits as 2 + 4, then triples to 6 to creature and 12 to controller (ruling #3).
  6. Devour 3: sacrifice 2 creatures on entry -> enters with 6 `+1/+1` counters (12/12); cannot devour creatures entering simultaneously (ruling #1); attack trigger can choose 0 targets.

### 8. Copy-Then-Bounce-Then-Retarget Multi-Target Spell (Narset's Reversal)
- **Precedent:**
  - **Phase:** No Narset's Reversal specific test.
  - **Forge:** `forge-gui/res/cardsfolder/n/narsets_reversal.txt` (`SP$ CopySpellAbility | MayChooseTarget$ True | SubAbility$ DBReturn`).
  - **XMage:** `Mage.Sets/src/mage/cards/n/NarsetsReversal.java` (`CopyTargetStackObjectEffect` then `ReturnToHandTargetEffect`). Note: both Forge and XMage retarget BEFORE returning the original to hand, which subtly lets the copy target the original spell that is about to leave the stack, violating CR 608.2c!
- **CR rule & noun:** CR 608.2c (instructions execute in printed order: copy the spell, **then** return the original to its owner's hand, **then** choose new targets for the copy — so the original is already off the stack when choosing new targets!) + CR 707.10c + CR 115.7d.
- **Single owner:** `Effect::ChangeTarget` (`managym/state/src/ability.rs` & `managym/src/flow/retarget.rs`).
- **managym choice:**
  - Currently `Effect::ChangeTarget { what, may_keep }` checks single-target spells, whereas `retarget.rs::next_retarget` ALREADY handles arbitrary multi-target `Retargeted::Stack(target)` objects!
  - Allow `Effect::ChangeTarget { what: CreatedThisWay, may_keep: true }` (or add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] any_number: bool`) to call `next_retarget(frame.controller, Retargeted::Stack(copy), Vec::new(), true)` for spells with 0, 1, or N targets (0 targets = no-op; N targets = optional per-slot retargeting keeping illegal targets unchanged if no legal replacement exists, ruling #3).
  - Author Narset's Reversal cleanly as:
    1. `CopySpell { what: Target, targets: CopyTargets::Keep }` (places copy on stack under your control, binds `CreatedThisWay`)
    2. `Move { what: Target, to: Hand }` (returns original to owner's hand without countering!)
    3. `ChangeTarget { what: CreatedThisWay, may_keep: true, any_number: true }` (optional retargeting of any subset of the copy's targets AFTER original has left the stack!).
- **Consumer projection:** `observability.rs`, `record_vocabulary.rs`, `ability_description.rs`. Uses existing `Decision::Retarget`.
- **Test scenarios:**
  1. Copy + bounce a single-target spell (Lightning Bolt) and redirect copy to opponent; original returns to owner's hand.
  2. Original spell is ALREADY off the stack when choosing new targets for the copy (e.g., copying Counterspell cannot target the bounced Counterspell).
  3. Copy a 0-target instant/sorcery (Divination), a multi-target spell (change 0, 1, or both targets), a modal/Spree/X/kicked/divided spell (copy preserves modes, X, division, paid costs — rulings #1, #4, #5, #6, #7).
  4. Works on an uncounterable spell (returns to hand without countering — ruling #9).
  5. Copying a spell copy returns the copy to hand where it ceases to exist as SBA (ruling #10); copy does not fire cast triggers (ruling #2).

### 9. Counter-Movement Result Binding (Black Panther, Wakandan King)
- **Precedent:**
  - **Phase:** No precedent.
  - **Forge:** `forge-gui/res/cardsfolder/b/black_panther_wakandan_king.txt` (`DB$ MoveCounter | RememberAmount$ True`, then `GainLife | LifeAmount$ X | ConditionCheckSVar$ X` and `Draw`).
  - **XMage:** `Mage.Sets/src/mage/cards/b/BlackPantherWakandanKing.java` tracks `countersRemoved` and gains that much life + draws 1 if `> 0`.
- **CR rule & noun:** CR 122.5 (**moving a counter** = removing it from the first object and putting it onto the second; if either is impossible, nothing moves; replacement effects like Primal Vigor/Doubling Season apply to the placement). Wait: under CR 122.5, how many counters are "moved this way" when Primal Vigor doubles the placement? The number of counters **removed from the source and placed onto the destination** — i.e., if 2 counters are removed from the land and Primal Vigor puts 4 onto the creature, 2 counters were removed and 4 were placed; per CR 122.5 + 614.6, track `frame.counters_moved` from the committed removal event in the `MoveCounters` batch (or verify: the batch's committed removal count is exact, and 0 if destination couldn't receive counters or source had 0!).
- **Single owner:** `EventBinding::CountersMoved` (`managym/src/flow/proposed_event.rs` & `decision.rs`), `EffectFrame.counters_moved: i32`, `EffectValue::CountersMovedThisWay` (`managym/state/src/ability.rs`).
- **managym choice:**
  - Change `Effect::MoveCounters` (`resolution.rs:2949`) from `EventBinding::None` to `EventBinding::CountersMoved`, clearing `frame.counters_moved = 0` at start of `MoveCounters` (including early-return paths when 0 counters move!) and binding the committed moved count on batch completion.
  - Author Black Panther's Mine Vibranium with `MoveCounters`, then `If { condition: Compare(CountersMovedThisWay, Ge, 1), then: [GainLife(CountersMovedThisWay), DrawCards(1)] }`. (No new `Condition` variant needed — composes with `Condition::Compare`!)
- **Consumer projection:** `record_vocabulary.rs`, `ability_description.rs`, `effect_execution.rs` (`counters moved` field in `EffectFrame` projection).
- **Test scenarios:**
  1. Survey the Realm triggers on Black Panther entering AND another friendly creature entering, putting a `+1/+1` counter on target land you control.
  2. Mine Vibranium moves 3 `+1/+1` counters from land to creature -> gain 3 life and draw 1 card.
  3. Target land has 0 `+1/+1` counters, OR target creature can't have counters put on it (CR 122.5) -> 0 counters moved, no life gained, no card drawn, counters stay on land.
  4. Target animated land moving counters onto itself (same object, CR 122.5) -> nothing moved, no life, no draw.

### 10. Multi-Card Exile-From-Hand Pitch Cost (Fury of the Horde)
- **Precedent:**
  - **Phase:** `crates/engine/src/game/payment_transaction.rs` (multi-card cost selection).
  - **Forge:** `ExileFromHand<2/Red/...>` in `forge-game/.../cost/`.
  - **XMage:** `Mage.Tests/src/test/java/org/mage/test/cards/watchers/FuryOfTheHordeTest.java` (attacking twice, only creatures that attacked untap).
- **CR rule & noun:** CR 118.9 (**alternative cost**), CR 601.2h (paying costs — cannot exile the spell being cast for itself, ruling #5).
- **Single owner:** `PaymentCost::ExileFromHand` (`managym/state/src/ability.rs`) and `CostComponent::ExileFromHand` (`managym/src/flow/payment.rs`).
- **managym choice:**
  - Add `count: u8` (default 1, skipped in serialization when 1, or keep a clean struct form that deserializes legacy 1-card `ExileFromHand(pred)` without shifting existing Force of Negation / Force of Vigor tokens!). Specifically, add `PaymentCost::ExileMultipleFromHand` OR `#[serde(untagged)]` / default `count = 1` on `CostComponent::ExileFromHand { predicate, remaining: u8 }` while keeping existing `PaymentCost::ExileFromHand(Box<CardPredicate>)` token-identical for `count == 1` (check `ability.rs` serialization — e.g. `ExileFromHand { predicate, #[serde(default = "one", skip_serializing_if = "is_one")] count: u8 }` if tuple->struct preserves or check `token_renames.rs`; if tuple variant is pinned by `test_pinned_pilot.py`, verify before changing and use `ExileFromHandCount { predicate, count }` or `PaymentCost::All(vec![ExileFromHand(red), ExileFromHand(red)])`!).
  - **WAIT — CHECK `PaymentCost::All(vec![ExileFromHand(red), ExileFromHand(red)])`!** Check `payment.rs` when two `CostComponent::ExileFromHand` components sit in `owed`: if `can_pay` checks `count >= 2` distinct eligible cards (excluding self and already-reserved cards in `payment.reserved`!), then `PaymentCost::All` composes directly with zero new `PaymentCost` variant, AND `payment.rs` just needs to count aggregate `ExileFromHand` demand in `can_pay_components`! Verify that in Slice 4 — if `PaymentCost::All` handles distinct reservation cleanly, that's even cleaner (zero schema/token change)!
- **Consumer projection:** Existing `CostComponent::ExileFromHand` already projects across `Observation`, `Scene` (`AskTerm::ExileFromHand`), `text_observation`, `Academy`, and `known_decklist` / `possible_worlds`!
- **Test scenarios:**
  1. Exile 2 other red cards from hand to cast Fury of the Horde for free; cannot exile Fury of the Horde for itself; alternative cost NOT offered with only 1 other red card in hand (rulings #4, #5).
  2. Additional costs (e.g., Thalia `{1}`) still paid on top of alternative cost (ruling #3); sorcery timing unchanged (ruling #2).
  3. Untaps ONLY creatures that attacked this turn (not non-attacking tapped creatures); inserts extra combat + extra main after current main phase; does NOT insert phases if cast outside a main phase via flash/effect (ruling #1).

### 11. Surgical Single-Field / Single-Variant CR Completions (7 Cards)
Each is a 1-field or 1-variant CR completion on an already-owned type:

| Card | Existing Owner | Exact Addition | CR & Precedent | Consumer Projection |
|---|---|---|---|---|
| **Fiery Emancipation** | `DamageTransform` (`state/src/card.rs`) | Add `DamageTransform::Triple` (keeps `Double` untouched for pinned pilots; `proposed_event.rs` multiplies `amount * 3`, `DuplicateFoldKey::Triple`) | CR 614.1a / 616.1; XMage `FieryEmancipationTest` | `record_vocabulary.rs`, `ability_description.rs`, `observation.rs` |
| **Fight to the Death** | `CardPredicate` (`state/src/predicate.rs`) | Add `blocking: bool` and `blocked: bool` wired to existing `CombatState::is_blocking` / `CombatState::is_blocked` (`combat.rs:138-166`) | CR 509.1g–h (`CombatState` already keeps `blocked` & `orphaned_blockers` when partners leave combat!) | `ability_description.rs`, `layers.rs::matches` |
| **Final Act** | `Effect::RemoveAllCounters` (`flow/resolution.rs:3233`) | Also iterate `self.selected_players(from, frame)` and clear `player.counters` via `change_player_counters` (poison, energy, etc.) | CR 122.1; Final Act ruling #2 | Existing `Effect::RemoveAllCounters` + `Player` counter facts |
| **Mechanized Production** | `Condition` (`state/src/ability.rs`) | Add `Condition::ControlsSameNameAtLeast { count: usize, predicate: CardPredicate }` (mirror of `ControlsDistinctNamesAtLeast`; ignores empty/face-down names per CR 201.2a) | CR 201.2a; Mechanized Production rulings #2, #3 | `record_vocabulary.rs`, `ability_description.rs`, `layers.rs` |
| **Primal Vigor** | `ReplacementEffect::MultiplyTokens` (`state/src/card.rs`) | Add `#[author(default = Actor::You)] #[serde(default, skip_serializing_if = "Actor::is_you")] who: Actor` (default `You` preserves all existing definitions/tokens; Primal Vigor sets `Actor::AnyPlayer`) | CR 614.1a / 616.1g; Primal Vigor rulings #1–4 | `record_vocabulary.rs`, `ability_description.rs`, `proposed_event.rs` |
| **Wolverine, Best There Is** | `PermanentHistoryFlag` (`state/src/permanent.rs`) & `Condition` (`state/src/ability.rs`) | Add 1-bit `PermanentHistoryFlag::DealtToAnotherCreatureThisTurn = 32` (set in `damage.rs::commit_damage` when `source_perm != target_perm && target_is_creature`, cleared at turn end) + `Condition::SourceDealtDamageToAnotherCreatureThisTurn` | CR 120.1 / 603.4; Phase `wolverine_best_there_is_dealt_damage_counter.rs` (guard: must NOT trigger when Wolverine damaged only a player or himself!) | `record_vocabulary.rs`, `ability_description.rs`, `observation` (no new columns; 1 bit in existing `u8` flags!) |
| **Roaming Throne** | `triggers.rs::for_each_covering_additional_trigger` (`managym/src/flow/triggers.rs:2658`) | **Bug fix:** allow `source.lki.is_some()` when `lookup_current_permanent(source.object)` is `Err` (so dies/LTB triggers of another creature of the chosen type double per CR 603.2d / 603.10a!), and verify triggered mana abilities (`TriggeredManaAbility`) also consult `additional_triggers`! | CR 603.2d / 603.10a; Roaming Throne LCI release notes | No schema change (pure engine correctness fix) |

---

## Slices (Riskiest Primitive First)

Run all Cargo commands from `managym/` with `CARGO_BUILD_JOBS=2` and `--test-threads 2`.

### Slice 1 — Captain America, First Avenger (`Unattach` Cost + Cost-Derived Division)
- **Engine work:** `PaymentCost::Unattach`, `How::Unattached`, `CostComponent::Unattach`, early Equipment selection when `TargetRequirement.division` reads `Paid(How::Unattached)`, consumer projections (`record_vocabulary`, `ability_description`, `effect_execution`, `decision_context`, `scene`, `text_observation`).
- **Card (1):** `sld.captain_america_first_avenger` (creates `data/sld.json`, `tests/cards/sld.rs`, mounted in `tests/s_z.rs`).
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test s_z sld::`
  - `cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`

### Slice 2 — Ephemerate (Rebound) & Storm, Force of Nature (Storm)
- **Engine work:**
  - `Keyword::Rebound`, resolution graveyard-move self-replacement -> one-shot upkeep delayed trigger with `Effect::MayCast(CastWindow { from: Remembered, cost: WithoutPayingManaCost })` (CR 702.88, Phase #6461).
  - `Keyword::Storm`, `Modification::NextSpellHasStorm`, `SpellOnStack.storm`, pre-record cast latching (Phase `granted_storm_snapshot`), per-instance cast trigger enqueuing `Repeat(SpellsCastBeforeTriggering(AnyPlayer), CopyTriggeringObject)` (CR 702.40).
  - Consumer projections (`record_vocabulary`, `ability_description`, `effect_execution`, `observation`, `scene`, `text_observation`).
- **Cards (2):** `mh1.ephemerate`, `sld.storm_force_of_nature`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test m --test s_z -- mh1::ephemerate sld::storm`
  - `cargo test -p managym-engine --lib retarget`

### Slice 3 — Legacy Evasion (`Shadow`, `Fear`, `Landwalk`), Void Exile Replacement & Ability Sharing
- **Engine work:**
  - `Keyword::Shadow` (CR 702.28), `Keyword::Fear` (CR 702.36), `StaticAbility::Landwalk(CardPredicate)` (CR 702.14), `combat_actions.rs` + heuristic combat checks.
  - `CounterKind::Void`, `GraveyardInstead.counter: Option<CounterKind>`, `off_battlefield_matcher` checking `object_counters` for `CardPredicate.with_counter`.
  - `Effect::ShareAbilities` (CR 611.2c / 702.1c).
  - Promote `cr_examples.jsonl` `CR 509.1b #1` and `CR 702.1c #1` from `needs` to `tested`.
- **Cards (3):** `mh2.dauthi_voidwalker`, `rav.concerted_effort`, `lea.lord_of_atlantis`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test m --test n_r --test h_l -- mh2::dauthi rav::concerted lea::lord_of_atlantis`
  - `cargo test --test rules_tests cr_examples`

### Slice 4 — Excess Spillover, Copy-Bounce-Retarget, Counter-Move Binding & 2-Card Pitch
- **Engine work:**
  - `Effect::DealDamage.excess_to: Option<PlayerSelector>` (CR 120.4a simultaneous lethal+excess proposal before replacements/prevention).
  - `Effect::ChangeTarget.any_number: bool` (retargeting `Retargeted::Stack` copies of 0/1/N-target spells after bouncing the original).
  - `EventBinding::CountersMoved` + `EffectFrame.counters_moved` + `EffectValue::CountersMovedThisWay`.
  - Multi-card `ExileFromHand` pitch payment (verify `PaymentCost::All([ExileFromHand, ExileFromHand])` distinct reservation in `payment.rs`, or add `count` on `CostComponent::ExileFromHand`).
- **Cards (4):** `rex.ravenous_tyrannosaurus` (creates `data/rex.json`, `tests/cards/rex.rs`, mounted in `tests/n_r.rs`), `war.narset_s_reversal`, `sld.black_panther_wakandan_king`, `csp.fury_of_the_horde`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test a_c --test n_r --test s_z -- csp::fury rex::ravenous war::narset sld::black_panther`

### Slice 5 — Surgical CR Extensions & Roaming Throne LKI Fix
- **Engine work:**
  - `DamageTransform::Triple`, `CardPredicate.{blocking, blocked}`, `Effect::RemoveAllCounters` over `Players`, `Condition::ControlsSameNameAtLeast`, `ReplacementEffect::MultiplyTokens.who`, `PermanentHistoryFlag::DealtToAnotherCreatureThisTurn` + `Condition::SourceDealtDamageToAnotherCreatureThisTurn`, and `triggers.rs::for_each_covering_additional_trigger` LKI + triggered-mana-ability fix.
  - Also verify `Mechanized Production` ruling #10–11 (`frame_attached_object` when Aura & host leave simultaneously vs host leaves first and SBA bins the unattached Aura — fix Aura SBA `attached_to` clearing if needed!).
- **Cards (7):** `m21.fiery_emancipation`, `arb.fight_to_the_death`, `m3c.final_act`, `aer.mechanized_production`, `c13.primal_vigor`, `lci.roaming_throne`, `sld.wolverine_best_there_is`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test a_c --test h_l --test m --test s_z -- aer::mechanized arb::fight c13::primal lci::roaming m21::fiery m3c::final_act sld::wolverine`

### Slice 6 — Composing Cards Batch 1 (15 Cards)
- **Non-trivial external/ruling edge cases to test in this slice:**
  - **Archangel of Thune** (`m14`): simultaneous combat lifelink by 2 creatures triggers twice, 1 lifelink creature hitting multiple blockers/player triggers once; lethal damage kills creatures before counters resolve (rulings #1–3).
  - **Beast Within** (`nph`): legal indestructible target still creates 3/3 Beast (`token.beast_3_3_g`); illegal target fizzles with no Beast (ruling #1).
  - **Bedlam** (`usg`): overrides `BlocksEachCombat` / `MustBeBlocked`; removing Bedlam restores blocking.
  - **Chaos Warp** (`cmd`): shuffles into **owner's** library even under opponent's control; shuffling a token still shuffles owner's library before revealing top card (ruling #4); revealed nonpermanent or unattachable Aura stays on top of library (rulings #2–3); illegal target does not shuffle (ruling #1).
  - **Cyberdrive Awakener** (`nec`): capture noncreature artifacts before applying `BecomeCreature` + `SetBasePt(4, 4)` (use `Remember` first so `SetBasePt` hits the same set and leaves already-creature artifacts' base P/T untouched!); newly animated artifacts gain flying from its static.
  - **Defense of the Heart** (`ulg`): intervening-if checked at both upkeep trigger AND resolution (ruling #1); leaving battlefield while trigger is on stack still resolves search (ruling #2).
  - **Dig Through Time** (`ktk`): Delve pays generic mana only, can't exile > generic requirement, MV stays 8, works with additional costs (XMage `DelveTest`, rulings #1–3); 2 cards to hand without triggering draw, remaining 5 bottom in chosen order.
  - **Don't Move** (`rex`): destroys tapped creatures on resolution; delayed trigger destroys creatures that become tapped on either player's turn until your next turn, expires at your next turn's beginning (XMage `DontMoveTest`); entering tapped does NOT trigger (ruling #1).
  - **Escape to the Wilds** (`eld`): exiled cards playable through end of your next turn (obeying normal timing, leaving exile when cast); extra land play applies THIS turn only and works on non-exiled lands too (rulings #1–4).
  - **Extinction Event** (`iko`): parity chosen on resolution with no priority response; 0 is even, battlefield `{X}` is 0, non-copy token is 0, copy token copies MV (rulings #1–3).
  - **Final Showdown** (`otj`): Spree modes in printed order (`LoseAllAbilities` -> non-targeting `Chosen` indestructible -> `Destroy` all); choosing all 3 saves the chosen creature; abilities granted later aren't lost (rulings #1–2 + shared Spree rulings).
  - **Force of Vigor** (`mh1`): pitch alternative offered only on opponent's turn; 0, 1, or 2 targets including 0-target pitch cast.
  - **Harbinger of the Seas** (`mh3`): suppresses nonbasic land ETB triggers & enters-tapped replacements (rulings #1–2), replaces land types/abilities with Island / `{T}: Add {U}` while preserving name/supertypes/other card types (rulings #3–4), still applies if Harbinger loses abilities in layer 6 (ruling #5).
  - **Horn of Greed** (`sth`): triggers on playing a land from hand or exile; does NOT trigger on putting a land onto battlefield via effect (ruling #1).
  - **Iron Man, Titan of Innovation** (`sld`): creates Treasure, may sacrifice that same Treasure (MV 0 -> searches exact MV 1 artifact, enters tapped) or another noncreature artifact (LKI MV + 1); declining skips search.
- **Cards (15):** `m14.archangel_of_thune`, `nph.beast_within`, `usg.bedlam`, `cmd.chaos_warp`, `nec.cyberdrive_awakener`, `ulg.defense_of_the_heart`, `ktk.dig_through_time`, `rex.don_t_move`, `eld.escape_to_the_wilds`, `iko.extinction_event`, `otj.final_showdown`, `mh1.force_of_vigor`, `mh3.harbinger_of_the_seas`, `sth.horn_of_greed`, `sld.iron_man_titan_of_innovation`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test a_c --test d_g --test h_l --test m --test n_r --test s_z -- cmd::chaos eld::escape iko::extinction ktk::dig m14::archangel mh1::force_of_vigor mh3::harbinger nec::cyberdrive nph::beast otj::final_showdown rex::don_t_move sld::iron_man sth::horn ulg::defense usg::bedlam`

### Slice 7 — Composing Cards Batch 2 (14 Cards) + `5dn` Guard + Construct Token
- **Infra/token prep:**
  - Add `token.construct_artifact_count` (`tdom`, `c5eafa38-5333-4ef2-9661-08074c580a32`, 0/0 colorless Construct artifact creature with `"This creature gets +1/+1 for each artifact you control"`) to `managym/cards/data/tokens.json`.
  - Add digit-leading set module support (`5dn` -> `#[path = "cards/5dn.rs"] mod _5dn;` in `tests/a_c.rs`, `scripts/card_tests.py`, `managym/tests/rules/ledger_guard.rs`).
  - Create `data/big.json` (`tests/cards/big.rs` in `a_c.rs`) and `data/5dn.json` (`tests/cards/5dn.rs` in `a_c.rs`).
- **Non-trivial external/ruling edge cases to test in this slice:**
  - **Light of Promise** (`m21`): ability is granted to enchanted creature (its controller's life gain triggers it, not Aura controller's); lethal damage prevents saving; lifelink batching rules (rulings #1–3).
  - **Massacre Girl** (`war`): initial `-1/-1` kills 1-toughness creature via SBA *after* delayed trigger is created -> starts chain; creatures entering later unaffected by earlier resolutions; leaves-battlefield Massacre Girl still creates delayed trigger; deaths before ETB resolves don't trigger; simultaneous deaths trigger multiple times; Massacre Girl excluded (rulings #1–5).
  - **Privileged Position** (`rav`): hybrid `{G/W}` mixed payment; grants hexproof to OTHER permanents you control, not self; you can still target your own permanents.
  - **Reconnaissance Mission** (`iko`): triggers per creature dealing combat damage to a player (not planeswalker), optional draw; cycling `{2}` from hand (ruling #1).
  - **Righteous Fury** (`p02`): counts tapped creatures actually destroyed on either side (excludes indestructible/regenerated, includes creatures whose graveyard move was replaced by exile); gains 2 life per destroyed creature.
  - **Seize the Day** (`ody`): untaps target (even if already untapped) and inserts combat+main after current main phase; works from flashback and exiles on resolution/counter/fizzle; illegal target fizzles with no extra phases; cast outside main phase untaps without adding phases; cast in opponent's main phase gives opponent the extra combat (rulings #1–9).
  - **Show and Tell** (`usg`): APNAP private hand choice (second chooser does NOT see first chooser's pick, CR 101.4a), simultaneous entry, APNAP "as enters" replacement choices (ruling #2), Aura entering cannot enchant another permanent entering simultaneously and stays in hand if no legal object already on battlefield!
  - **Simulacrum Synthesizer** (`big`): scry 2 on entry; another artifact you control with MV >= 3 entering creates Construct token counting itself (at least 1/1); battlefield `{X}` counts as 0 (rulings #1–2).
  - **Steelshaper's Gift** (`5dn`): searches only Equipment cards (not other artifacts), reveals, puts in hand (no draw trigger), shuffles.
  - **Steely Resolve** (`ons`): chooses creature type on entry; matching creatures on BOTH sides (including changelings) gain shroud (untargetable by either player); non-matching creatures remain targetable.
  - **Sundering Growth** (`rtr`): hybrid `{G/W}{G/W}`; destroys artifact/enchantment then populates (non-targeting choice of creature token you control, copies copiable values/token-copies without counters/non-copy effects, triggers ETB/as-enters; legal indestructible target still populates; illegal target fizzles without populating; 0 creature tokens -> no-op; rulings #1–7).
  - **Sword of Fire and Ice** (`dst`): `+2/+2` + protection from red and blue on equipped creature; combat damage to player triggers Sword (NOT creature) dealing 2 damage to any target and Sword's controller drawing; illegal target fizzles with no draw (ruling #1).
  - **Three Steps Ahead** (`otj`): Spree modes (counter spell, token copy of artifact or creature you control, draw 2 discard 1); partial target illegality resolves remaining legal modes + mode 3, all-targets-illegal fizzles (rulings #1–6 + shared Spree rulings).
  - **Unnatural Growth** (`mid`): triggers at beginning of EACH combat; snapshots current P/T of each friendly creature independently; two copies double 2/2 -> 4/4 -> 8/8; later pump does not retroactively double (ruling #1).
- **Cards (14):** `m21.light_of_promise`, `war.massacre_girl`, `rav.privileged_position`, `iko.reconnaissance_mission`, `p02.righteous_fury`, `ody.seize_the_day`, `usg.show_and_tell`, `big.simulacrum_synthesizer`, `5dn.steelshaper_s_gift`, `ons.steely_resolve`, `rtr.sundering_growth`, `dst.sword_of_fire_and_ice`, `otj.three_steps_ahead`, `mid.unnatural_growth`.
- **Deleted symbols:** None.
- **Test roots & filters:**
  - `cargo test -p managym-cards --test a_c --test d_g --test h_l --test m --test n_r --test s_z -- _5dn:: big:: dst::sword iko::reconnaissance m21::light mid::unnatural ody::seize ons::steely otj::three_steps p02::righteous rav::privileged rtr::sundering usg::show war::massacre`

### Slice 8 — Authoritative Rulings Ledger, Snapshots, MSH Limited Closure & Handoff Checks
1. **Format, rebuild extension, and refresh metadata snapshots:**
   - `(cd managym && MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog)`
   - `uv run python scripts/build_managym_extension.py`
   - `uv run python scripts/cards/refresh_printings.py`
   - `uv run python scripts/refresh_card_fixture.py`
2. **Authoritative Oracle rulings closure (152 rulings across 33 cards + 13 zero-ruling cards):**
   - Run `uv run --no-project python scripts/rulings_census.py --dump-missing` across the catalog.
   - Populate every shard (`managym/tests/fixtures/oracle_rulings/<set>.jsonl` and `<set>.none.txt`):
     - **Zero-ruling cards (13):** `5dn.steelshaper_s_gift`, `lea.lord_of_atlantis`, `mh1.force_of_vigor`, `nec.cyberdrive_awakener`, `ons.steely_resolve`, `p02.righteous_fury`, `rav.privileged_position`, `sld.black_panther_wakandan_king`, `sld.captain_america_first_avenger`, `sld.iron_man_titan_of_innovation`, `sld.storm_force_of_nature`, `sld.wolverine_best_there_is`, `usg.bedlam`.
     - **Shared rulings reuse:** Match existing `summary` and classification for identical `ruling_hash` rows (notably the 12 shared Spree rulings already in `otj.jsonl` for Final Showdown and Three Steps Ahead, and shared lifelink/2HG rulings across Archangel of Thune & Light of Promise).
     - **Out-of-scope dispositions:** Two-Headed Giant rulings (Archangel of Thune, Concerted Effort, Light of Promise -> `"Two-Headed Giant"`) and Spree `+` frame symbol reminders (already `"informational"` in `otj.jsonl`).
     - **In-scope tested witnesses:** Every remaining ruling wired to its registered `cards::<set>::<fn>` witness from Slices 1–7!
   - Run `uv run --no-project python scripts/rulings_census.py` -> assert **0 missing rulings, 0 missing zero-ruling cards, 0 stale rows**.
   - Run `uv run --no-project python scripts/judge_qa_census.py check` -> resolve any newly-unblocked or stale Q&A rows.
3. **Close MSH Limited gates:**
   - Add `"msh"` to `CLOSED_LIMITED_SETS` in `scripts/cards/coverage.py`.
   - Add `"msh"` to `CLOSED_COLLATIONS` in `managym/cards/tests/cards/scryfall.rs`.
   - Remove `"MSH"` from `_UNCOLLATED` in `manabot/recipes/limited_pools.py` so `limited_format("MSH")` uses `managym.format.Limited.of_boosters(["msh"])`.
   - Rebuild extension (`uv run python scripts/build_managym_extension.py`).
   - Verify closure commands:
     - `uv run python scripts/cards/coverage.py report --set msh --close msh` -> **exit 0, 0 problems, 339/339 collation cards admitted, 100% trophy pool playability**.
     - `uv run python -m scripts.cards.validate_collation --table --set msh` -> record table + trophy/pool counts for PR description.
     - `doppler run -p manabot -c prd -- uv run --extra dev --extra artifacts python -m pytest tests/training/test_trophy_corpora.py -q`
     - `uv run --extra dev python -m pytest tests/training/test_pack_collation.py tests/infra/test_card_coverage_audit.py -q`
4. **Full card-batch handoff checks (`docs/development.md#card-batch-handoff-checks`):**
   - `uv run --no-project python scripts/card_tests.py`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo fmt --all -- --check)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo clippy --all-targets --all-features -- -D warnings)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test conformance_tests -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --lib printings:: -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests oracle_rulings -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests mechanic_rulings -- --nocapture --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test --test rules_tests cr_citations -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-engine --lib state_edit -- --test-threads 2)`
   - `(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)')`
   - `uv run --extra dev python -m pytest tests/infra/test_check_scryfall.py tests/infra/test_card_coverage_audit.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py tests/model/test_input_scales.py -q`
   - `uv run --extra dev python -m pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q`
   - Verify `tests/training/test_limited_pools.py` (or any recipe tests covering `manabot/recipes/limited_pools.py`).
   - Do **not** touch Academy fixtures, conformance receipts, tactics admissions, or `.lf/wave/coverage/review.jsonl` unless an existing referenced card or `MATCH_STATE_HASH_VERSION` actually changes (avoid moving `MATCH_STATE_HASH_VERSION`!).

---

## Stress shapes

Boards from this cohort that can scale copies, triggers, replacements, or choices (for `card-perf` / `bench_states`):

| Shape | Cards | Step / Operation | Growth Axis | Performance Guard |
|---|---|---|---|---|
| **Multi-instance Storm retargeting** | Storm, Force of Nature + targeted instant (Lightning Bolt / Three Steps Ahead) | Stack resolution of Storm triggers (`Decision::Retarget`) | `prior_spells × storm_instances × legal_targets` | Pool/record gate: `NextSpellHasStorm` scanned only when player has active `NextSpellHasStorm` records; zero cost on ordinary casts. |
| **Roaming Throne trigger fan-out** | K Roaming Thrones + M creatures of chosen type | Trigger collection on ETB / combat / dies (`triggers.rs`) | `K × M` trigger occurrences per batch event | Existing `trigger_doubler` board flag skips scan when no `TriggersAdditionalTime` static exists on board. |
| **Primal Vigor exponential tokens/counters** | K Primal Vigors + token/counter creator (Simulacrum Synthesizer / Archangel of Thune) | `proposed_event` replacement resolution + Layer 7c static count | `2^K` tokens/counters; `N` Construct tokens × `N` artifacts | Existing `DuplicateFoldKey::Tokens` folds identical `MultiplyTokens` replacements so order choices do not explode! |
| **Massacre Girl death cascade** | Massacre Girl + N staggered-toughness creatures (1/1, 2/2, …, N/N) | Delayed trigger chain after ETB SBA | `N` delayed triggers firing -> `O(N²)` continuous `-1/-1` records & layer rebuilds | Measure `bench_layers` / `bench_states` with N=16 staggered creatures. |
| **Concerted Effort ability matrix** | Concerted Effort + N creatures carrying M distinct protection/landwalk qualities | Upkeep trigger resolution + Layer 6 rebuild | `N` affected creatures × `(1 + distinct_protections + distinct_landwalks)` continuous records | Deduplicate protection & landwalk qualities before emitting records; emit one `AddKeywords` record for all shared bitset keywords. |
| **Captain America division space** | Captain America + E attached Equipment (MV up to D) + T legal targets | Activation announcement (`Unattach` choice -> 1–3 targets -> damage division) | `E` Equipment choices + `C(T, 1..=3)` targets × compositions of `D` | Sequential choice (pick Equipment -> pick target 1..3 -> allocate share per slot), never Cartesian enumeration; skip MV-0 Equipment. |
| **Dauthi Voidwalker global graveyard watch** | Dauthi Voidwalker + large boards / mill / mass destruction | `proposed_event` graveyard replacement check + exile counter predicate scan | Every card move to opponent's graveyard; `K` void-marked cards in exile | `object_counters` is sparse (empty on ordinary games), so `off_battlefield_matcher` skips lookup when `predicate.with_counter.is_none()`. |
| **Simulacrum Synthesizer Construct army** | K Simulacrum Synthesizers + N MV≥3 artifacts entering | ETB triggers + Layer 7c `+1/+1` per artifact statics on each Construct | `K × N` Constructs each reading artifact count in layers | Shared `LayerBoard` artifact count avoids `O(N²)` per-Construct board rescans. |
| **Multi-mode Spree / 5-mode Final Act** | Final Act (5 modes), Final Showdown (3 Spree), Three Steps Ahead (3 Spree) | Cast mode selection (`Decision::ChooseMode`) | Sequential mode picks + Done (`O(modes)` per step, never `2^modes`) | Existing sequential mode-choice machinery already bounded. |
| **Show and Tell simultaneous entry** | Show and Tell with both players holding N eligible permanents with ETB/as-enters choices | `EachPlayerChooses` -> simultaneous `Move` batch | 2 private hand choices + APNAP replacement ordering | Existing `EachPlayerChooses` + simultaneous batch pipeline. |

## Pass 1 findings (no code committed; orientation only)
- Slice 1 hook points: activation announce at `managym/src/flow/play.rs` ~3866 (`PendingChoice::ActivationX` precedent for an early pre-target choice; card-zone path ~4268) -> add an analogous pre-target `PendingChoice` for the Unattach pick. Division total is evaluated in `flow/targeting.rs::target_limit` (~l.558) via `EffectFrame::at_announcement`; it must read the pinned Equipment's MV there. `PaymentCost` enum at `state/src/ability.rs:3086`; cost payment in `flow/payment.rs` (`CostComponent`).
- `5dn` guard touch points: `scripts/card_tests.py` `behavior_mounts`/`card_test_ownership` (module stem vs file stem `5dn.rs`; ROOT_ITEM regex), `managym/tests/rules/ledger_guard.rs::registered_modules` (`file = format!("{name}.rs")` must map `_5dn` -> `5dn.rs`). Best done together with the first 5dn card so it is testable.
- Next pass: build Slice 1 (Captain America) end to end, starting with the `PaymentCost::Unattach` variant + `How::Unattached`, then the pre-target choice, then `data/sld.json` + `tests/cards/sld.rs` mounted in `tests/s_z.rs`.

## Pass 2 result (Slice 1 foundation, committed)
- Done: `PaymentCost::Unattach(Box<CardPredicate>)`, `How::Unattached`, `CostComponent::Unattach` (candidates = permanents attached to source matching predicate; paying sets `attached_to = None` and contributes `How::Unattached`), plus description/note/vocab/decision_context/action-label sites. `cargo check -p managym` clean. No tests run yet; no card data yet.
- Not done: early pick. `EffectFrame::at_announcement` has no receipt; `TargetContext.spent` is `PaymentReceipt::none()` for activations (`targeting.rs:269 activation_target_context`). Plan: add a pinned-Equipment field to `ActivatedTargeting` (game.rs:664) and to `ActivationX`/`ActivationHybrid` carry-through, set `frame.spent` from it in `target_limit`'s `announcement()` closure, and evaluate division `Property{of: Paid(Unattached), ManaValue}`. Entry points: `play.rs` ~3866 (permanent) and ~4268 (card zone) -> new `PendingChoice` for the pick before `begin_activation_hybrid`; `begin_activation_targets` at play.rs:4455.
- Alternative to try first (smaller): pay the `Unattach` component at announcement, before targets, when `division` reads `Paid(How::Unattached)`, storing the receipt on `ActivatedTargeting` (snapshot rollback restores attachment).
- Remaining: scene `AskTerm::Unattach` (`scene/words.rs`, `scene/choices.rs:2133`), `text_observation.py`, Academy decision_view, `data/sld.json` Captain America, `tests/cards/sld.rs` + `tests/s_z.rs` mount.

## Pass 3 result (design only, no code)
- Chosen design: new `PendingChoice::ActivationUnattach { player, source, ability_index, ability, copiable_ability, x }` between `ActivationHybrid` and `ActivatedTarget`, entered from `begin_activation_hybrid` end (`play.rs:3358`) only when the ability's `division` reads `Paid(How::Unattached)`. Action = `SelectCard { object }` over `CostComponent::Unattach` candidates with MV >= clause.min (MV-0 excluded). Choosing it stores `unattached: Option<ObjectId>` on `ActivatedTargeting` (game.rs:664) and a `PaymentReceipt` with `contribute(object, How::Unattached, Toward::Printed)`; `TargetContext.spent` borrows it (`activation_target_context` targeting.rs:269) and `target_limit`'s `announcement()` sets `frame.spent`. Equipment stays attached until CR 601.2h.
- At payment (`pay_activation`, play.rs:4492 -> `begin_payment`): pre-seed the Payment so the `Unattach` component is already resolved to the pinned object (pass pinned id via `Operation::Activation` or filter candidates in `cost_objects` to it) rather than asking again.
- PendingChoice sites to mirror from `ActivationHybrid`: game.rs (enum, `player()`), action.rs (~1152 label, ~1750 action space, ~1890, ~2255 dispatch), interchangeable.rs (1298, 1305, 3307), decision_view.rs:1129, decision_context.rs:953, agent/continuation.rs:986, agent/observation.rs:1311, scene/choices.rs:2022, play.rs:3586, conformance/coverage/choose.rs.
- Next pass: implement the above, then `AskTerm::Unattach`, `sld.json`, `tests/cards/sld.rs`.

## Pass 4 result
- Built `PendingChoice::ActivationUnattach` + `ActivatedTargeting.spent` + `begin_payment_pinning` (42df01914), plus `sld.json` Captain America and `sld::` tests (passing; mana cost must be WUBRG order `{W}{U}{R}`).
- Remaining for Captain America: MV-0 / Aura-only / rollback / lost-target tests; printings, Scryfall fixtures, rulings ledger refresh; Python text_observation + Academy check; viewer JSON for the pin (`spent` is serde(skip)).
- Next: Slice 2 (Ephemerate, Storm).

## Pass 5 result
- Added Aura-only Throw test (sld::, 3 pass). MV-0 Equipment test skipped: no printed MV-0 Equipment card exists (only tokens), the `min` filter is covered by the MV>=clause.min candidate code.
- Still open for Captain America: rollback/lost-target tests, handoff checks (printings, Scryfall fixture, rulings ledger for `sld`, Python text_observation/Academy), viewer JSON for pin (`spent` stays serde(skip); Equipment visible as attached until payment).
- Next: Slice 2 (Ephemerate, Storm); run Captain America handoff checks together with the final slice.

### Pass 7
Rebound + Ephemerate committed, test green. Next: rebound tests (decline, counter, cast-from-graveyard, competing replacement); scene token for `ReboundExile`; check text_observation/Academy/Python keywords pick up `rebound`; verify Ephemerate scryfall_id; then Storm per §3 and `sld.storm_force_of_nature`. Deferred: handoff checks, `cargo test -p managym-engine --lib retarget`.

## Pass 9 note
- 10511d617: engine lib tests were not compiling (Unattach in scene/choices.rs, ActivatedTargeting.spent); fixed. `cargo test -p managym-engine --lib record_vocabulary` (4) and `--lib scene` (66) pass with ReboundExile registered. Note `-p managym` has no lib tests; use `-p managym-engine`.
- Next: countered-Ephemerate and cast-from-graveyard/exile rebound tests (mh1.rs ~L715); check text_observation.py/Academy/keywords for `rebound` and Ephemerate scryfall_id; then Storm (§3) + sld.storm_force_of_nature; deferred handoff checks and `--lib retarget`.

### Pass 10
- Countered-Ephemerate test added and green (3 ephemerate tests pass). Python/Academy/text_observation have no per-keyword lists (no `conspire` hits), so `rebound` projects generically; nothing to edit. Ephemerate scryfall_id `0fd57894-…` verification deferred to printings/Scryfall refresh handoff.
- Next: Storm per §3 (`Keyword::Storm`, `Modification::NextSpellHasStorm`, `SpellOnStack.storm`, latch before `turn.casts` in play.rs, cast trigger beside replicate in triggers.rs) + `sld.storm_force_of_nature` tests in `managym/cards/tests/s_z.rs`. Deferred: handoff checks, `--lib retarget`.
- Pass 11: Storm done (Keyword::Storm, NextSpellHasStorm, SpellOnStack.storm, sld.storm_force_of_nature + 3 tests, committed). Next: next slice per plan after Slice 2; deferred handoff checks (printings/Scryfall/rulings, Python/Academy), `--lib retarget`, Ephemerate scryfall_id.
- Pass 12: decision only. Slice 2 complete. Next: Slice 3 (Shadow/Fear/Landwalk, Void exile replacement, ShareAbilities; mh2.dauthi_voidwalker, rav.concerted_effort, lea.lord_of_atlantis). Handoff checks still deferred.
- Pass 13: Slice 3 part 1 committed (Shadow/Fear/Landwalk, CounterKind::Void, GraveyardInstead.counter, off_battlefield with_counter, dauthi_voidwalker, lord_of_atlantis + tests). Remaining: Effect::ShareAbilities + rav.concerted_effort, cr_examples 509.1b #1 / 702.1c #1 -> tested, consumer projections check (`cargo test -p managym-engine --lib record_vocabulary`, observability filter for Landwalk/ShareAbilities). Deferred as before.

## Pass 15 (Slice 3 part 2)
- Done: `Effect::ShareAbilities`, `rav.concerted_effort` + test, cr_examples 509.1b/702.1c tested, observability witnesses (ShareAbilities, Landwalk via granted statics, NextSpellHasStorm, Void via ALL), rules_tests GraveyardInstead.counter fix. Observability, catalog, cr_examples, record_vocabulary pass.
- Not covered: fear-is-shared case in Concerted Effort test (no printed-fear card).
- Remaining (final slice): handoff checks (printings, Scryfall incl. Ephemerate/Storm/Concerted IDs, rulings ledger, Python/Academy), retarget lib test, Captain America edges, printed-Storm test, heuristic combat awareness of shadow/fear/landwalk, scene/text_observation spot check of Landwalk.

### Pass 16 (final slice, part 1)
- Done: engine `--lib retarget` fixed+green; Ephemerate scryfall_id corrected (was oracle id); printings/Scryfall/Oracle rulings refreshed for mh1/mh2/rav/sld/lea (+2 Dauthi witnesses); cr_citations 702.40b fix; heuristic shadow/fear blocking (combat.rs `can_block`) + test; printed-Storm tests already exist (brain_freeze/empty_the_warrens).
- Passing: oracle_rulings, mechanic_rulings, cr_citations, conformance_tests, catalog, printings::, state_edit, judge_qa_census check.
- Deferred (env lacks `etude`, shared venv resolves to main checkout): pytest test_check_scryfall/test_card_coverage_audit, text_observation, input_scales.
- Remaining: Captain America rollback/lost-target tests (sld.rs); heuristic landwalk (needs defender lands; may skip); scene/text_observation spot check of Landwalk; full `observability` run.

### Pass 17 (final slice, part 2)
- Done: Captain America rollback (assert_exact_restore) + lost-target tests in sld.rs; full `observability` (115) green.
- Skipped: heuristic landwalk (needs defender lands; not cheap). Landwalk projection already witnessed in observability via granted statics.
- Deferred to CI/etude machine: pytest test_check_scryfall, test_card_coverage_audit, text_observation, input_scales.

---

## Review targets

Updated by `card-review` (built review Pass 4 at `19fdb15c2`, decision: `advance`; no new concept added since Pass 3 so `concept-review.page.html` skipped per skill rule, and all cross-consumer checks passed):

- **Pass 3 Target #1 (Aura LKI stale `attached_to`):** **Met** (`fb56f67d7`). `identity.rs:379` and `resolution.rs:2216` filter `AttachmentTarget::Permanent(host)` through `lookup_current_permanent(*host).is_ok()`; `aer.rs:427` asserts zero Burnished Harts after `settle`; simultaneous departure switched from sequential `Austere Command` to overloaded `Cyclonic Rift` (`a_c mechanized_production`: 12/12 pass).
- **Pass 3 Target #2 (`StaticAbility::Landwalk` `"Islandwalk"` formatting & policy subtype encoding):** **Met** (`fb56f67d7`, `19fdb15c2`). Shared `landwalk_description` in `static_ability.rs:14` used by both `static_ability.rs:73` and `observation.rs:2262` (`landwalk_names_a_bare_subtype_as_one_word` + `lea::lord_of_atlantis_islandwalk_is_observed_as_one_word` pass). Live Python probe on the rebuilt `.so` confirms `Observation` (`['Islandwalk']`), `Experience` v1 (`['Islandwalk']`), `text_observation` (`'Islandwalk'`, no `'Island landwalk'`), and `ObservationEncoder` fact row `[124, 11, 16055, 60680, 23906, 17449, 6, 0]` (`id = StaticAbility::Landwalk`, `detail = Island`, `TokenKind::Text = 6`).
- **Pass 3 Target #3 (edge witnesses, `.so` rebuild, cross-consumer re-verification):** **Met** (`054656e29`, `19dbf4c79`, `cf048ec79`, `7dbfbad01`, `19fdb15c2`). `rex.rs` deathtouch + Fiery Emancipation split (6/6), `csp.rs` Thalia tax + tapped non-attacker (5/5), `sld.rs` Wolverine regen/damage-taken (3/3), `lci.rs` Roaming Throne simultaneous dies/LKI (4/4), and `cr_examples.jsonl` `702.14d` drop `"landwalk"` all verified. Cross-consumer checks green at `19fdb15c2`: `cargo fmt --all -- --check`, `observability` (115), `catalog` (56), `format::collation::tests` (9), `oracle_rulings` (1), `mechanic_rulings` (2), `cr_citations` (3), `conformance_tests` (5), `experience_protocol_tests` (9), `rulings_census.py` (0 missing / 0 stale across 4571 catalog cards, 9590 tested / 1 ignored / 138 needs / 328 out-of-scope; +165 lines on branch), `judge_qa_census.py check` (0 missing / 0 stale), `coverage.py report --set msh --close msh` (exit 0; 276/276 Standard, 334/334 Limited, Problems: None), `validate_collation.py --table --set msh` (all `|z| <= 1.4`), `managym.unsupported_cards` on `tests/fixtures/trophy_pool_cards/msh.json` (0/339 unsupported), `public_api.py check` (pass), and Python pytest (311 passed, 19 skipped).

No open blocking review targets remain.

## Deferred findings

- **PR body checklist for MSH Limited closure:** Include the `uv run --no-project python scripts/cards/validate_collation.py --table --set msh` table (all `|z| <= 1.4`), the trophy-corpus playable/total pool count (all 339/339 distinct cards in `tests/fixtures/trophy_pool_cards/msh.json` supported; full `experiments/data/msh/pools-v1/corpus.json` pool count checked where frozen data is available), and both ledger counts (`rulings_census.py`: 0 missing / 0 stale, +165 lines; `judge_qa_census.py check`: 0 missing / 0 stale; 1 new `needs` row for `m3c.final_act` `ddb5` player counter kinds).
- **Test-hygiene polish in `c13.rs`, `csp.jsonl`, and `sld.rs` (for `ship-review`):** `c13.rs:49` (`primal_vigor_doubles_plus_one_counters_but_not_other_kinds`) only moves a `+1/+1` counter and does not yet assert a non-`+1/+1` counter is untouched (`ModifyCounters` `kind` filtering is already unit-tested in `proposed_event.rs:7372`); `csp.jsonl` `aa7095df1a75` still points at `fury_of_the_horde_exiles_two_red_cards_for_an_extra_combat` rather than the new `fury_of_the_horde_still_pays_a_cost_increase_when_pitching` witness; `sld.rs:243` witnesses damage dealt *to* Wolverine + regeneration rather than Wolverine dealing damage to himself (`statics.rs:3000` enforces `object != source`).
- **Minor doc-comment typos in `managym/cards/tests/cards/m21.rs`:** Line 730 says "a 6/5 trampler ... assigns 2 and 4, dealing 6 and 12" while the test uses 5/5 Siege Wurm (2 and 3 -> 6 and 9); line 769 says "Three damage on a 3/3 would not kill it" instead of "One damage on a 3/3 would not kill it". Fix in `ship-review` / cleanup.
- **Wolverine departed-creature damage visibility (`managym/src/agent/observation.rs:2296`):** `PermanentData.damaged_permanents` filters to live permanents (`lookup_current_permanent`), so if Wolverine kills a creature with damage, `damaged_permanents` empties while `SourceDamagedCreatureThisTurn` still triggers at end step. Revisit in `ship-review` / follow-up if policy play needs an explicit permanent-history bit for damaged-another-creature-this-turn.
- **Heuristic landwalk awareness (`managym/src/agent/heuristic/combat.rs`):** Shadow and Fear are handled in `Fighter::can_block`, while Landwalk was skipped because `Fighter` does not inspect defending player's lands. Defer to `ship-review` / separate follow-up unless Limited play reveals misblocks against Islandwalk.
- **`Effect::ShareAbilities` with `SourceQuality::ChosenColor` (`managym/src/flow/resolution.rs:2896`):** Currently clones `StaticAbility::Protection(SourceQuality::ChosenColor)` verbatim; resolve `ChosenColor` from the donor's `permanent.chosen` into `SourceQuality::Color(c)` if a printed-chosen-color protection creature is added later.
- **`oracle_rulings/sth.jsonl` summary wording (`sth.horn_of_greed` `01641773d5df`):** Summary says "Burgeoning" from its reused witness; reword to name Horn of Greed during cleanup.
- **Non-division `PendingChoice::Pay` `Unattach` `Scene` test:** `scene/choices.rs:2168` handles `CostComponent::Unattach` in `component_offers`, while `scene_keeps_announced_unattach_attached_until_payment` exercises `ActivationUnattach`; add a synthetic `PendingChoice::Pay` `Unattach` test if a non-division caller arrives.
- **Environment-deferred checks (CI):** `cargo-nextest` (live `scripts/card_tests.py` JUnit sweep), `vitest` (`academy/ui` node_modules), `tests/training/test_trophy_corpora.py` against frozen `experiments/data/msh/pools-v1/corpus.json` (not present in local checkout), and `tests/semantic/test_text_observation.py` (local `.venv` `anyio`/`typing_extensions` mismatch; `capture_text_decision` verified live on `Lord of Atlantis`, full file passed prior to `.venv` drift).

### Pass 18
- Done: Scene projects non-printed `StaticAbility::Landwalk` (scene/mod.rs effective_characteristics); `--lib scene` 67 pass. Review target 1 remainder (Observation/text_observation/badges) still open.
- Next: review targets 2 (Unattach spent serialization, component_offers, CR 601.2h timing), 3 (Storm migration), 4, 5, then Slices 4-8 (40 MAR cards).

## Pass 19 result
- `cargo test -p managym-engine --lib scene` 67/67 pass on 11df58b9f. Next: (b) scene unit test for PendingChoice::Pay Unattach, (c) project announced Unattach in decision_view.rs read_activation via DecisionProgram field, (d) Storm migration, (e) Dauthi rulings reclass, (f) external-engine tests, (g) slices 4-8.

### Pass 20
(b) done: scene test `scene_keeps_announced_unattach_attached_until_payment` (managym/src/scene/tests.rs) passes. Next: (c) project announced Unattach in decision_view.rs `read_activation` via DecisionProgram field; then (d)–(g).

## Pass 21 finding
Tightening `scene_keeps_announced_unattach_attached_until_payment` to require `AskTerm::Unattach.word()` in `ask_text` FAILS (ask_text is the announced activation program, not the term word; `ask_term` is set separately at choices.rs ~2067 for ActivationUnattach and ~568 for cost payment). (c) is therefore real: decide where Unattach shows (ask_term vs ask_text) and assert on `scene.ask_term`, not `ask_text`. Next pass: inspect how other tests read ask_term (grep `ask_term` in scene/tests.rs), assert on it, then finish (c) projection.

## Pass 22 finding
`ask_on` only sets `holder`; the Scene builder (scene/mod.rs ~1359) prepends `ask_term.word()` to `ask_text`, so Unattach should appear when ActivationUnattach is pending. In `scene_keeps_announced_unattach_attached_until_payment`, after the second `step_offer` the ask is a ~60-entry activation program with NO `AskTerm::Unattach.word()` (3, 2053925288). So the scene at that point is NOT in ActivationUnattach/Unattach-cost state: either the test's second step_offer already advanced past it (Unattach paid or skipped, contradicting the "still attached" assert only if attached_to was cleared — it passed) or the pending choice is another stage. Next: print the actual PendingChoice variant (grep `enum PendingChoice` for the field on Game) before asserting anything. No code changed; test reverted.

### Pass 22 result
Unattach projection (c) done: `read_activation`/targeting set `program.remembered` from `paid_as(How::Unattached)`, Scene emits `Selected` edge; test covers ActivationUnattach, ActivatedTarget, DivideAmount, stack. scene:: 67/67. Next: (d) Storm migration, (e) Dauthi rulings reclass, (f) external-engine tests, (g) slices 4-8 (remaining 40 MAR cards + MSH closure).

### Pass 23 result
Storm migration (d) done, commit "Author printed Storm cards as Keyword::Storm": scg/tsp/cmd use `keywords:["storm"]`; tests green. Left tdm.stormscale_scion (frozen, CopySpell Keep) and sos Elder Dragon (TriggeredGrant) untouched. Not done: spell_keywords effective read at play.rs/decision.rs:2692. Next: (e) Dauthi rulings reclass, (f) external-engine tests, (g) slices 4-8.

Dauthi rulings reclass (e) done: 6379153006f0/c5b4f2c62227 now `tested` (mh2.rs `dauthi_voidwalker_play_permission_keeps_sorcery_timing`, `..._keeps_timing_and_additional_costs`); discard assertion (history[1].cards_discarded) added. Next: (f) external-engine tests (Captain America, Ephemerate, Storm, Dauthi hand/stack #13089/test_FromStack, Lord of Atlantis, Concerted Effort), then (g) slices 4-8.

### Pass 25
- Done (f, partial): ephemerate fizzle test, lord_of_atlantis opponent-merfolk + Breeding Pool islandwalk test (committed). Remaining in (f): Captain America "...Catch", Ephemerate competing-Dauthi/cast-from-exile, Storm extras (stacking, creature spell, opp spell count, countered storm), Dauthi #13089/test_FromStack, Concerted Effort cleanup expiry/fear. Then spell_keywords at play.rs:3743 / decision.rs:2692, slices 4-8.

### Pass 26
- Done: sld.rs `storm_grant_is_not_consumed_by_a_creature_spell` (committed). Remaining in (f): Storm stacking grants, opponent spell count, countered storm spell; Captain America "...Catch"; Ephemerate+Dauthi/cast-from-exile (mh1.rs); Dauthi #13089/test_FromStack (mh2.rs); Concerted Effort cleanup (rav.rs). Then spell_keywords at play.rs:3743/decision.rs:2692, slices 4-8. Run tests via `cd managym && cargo test -p managym-cards --test s_z <name>` (a_c/d_g/h_l/m/n_r/s_z binaries).

### Pass 27
- No new tests. Finding: the shared test support has no cast-as-player-1 helper, and the Storm "opponent's spell counts" witness needs one. `cast_as(` appears in soi.rs, m10.rs and msh.rs, so grep those for a pattern to reuse. Do this first next pass.
- Remaining in (f), unchanged from Pass 26: Storm stacking grants, opponent spell count, countered storm spell; Captain America "...Catch"; Ephemerate+Dauthi/cast-from-exile (mh1.rs); Dauthi #13089/test_FromStack (mh2.rs); Concerted Effort cleanup (rav.rs). Then spell_keywords at play.rs:3743/decision.rs:2692, slices 4-8.
- Pass 28: Storm opponent-spell witness added (sld.rs, committed); P1 casts via pass_priority + force_new_card_in_hand(s,1,..) + cast_card. Remaining (f): stacking grants, countered storm spell, Captain America Catch, Ephemerate+Dauthi, Dauthi 13089/test_FromStack, Concerted Effort.

- Pass 29: Storm stacking-grants witness added (sld.rs, committed). Remaining (f): countered storm spell (needs counterspell helper), Captain America Catch, Ephemerate+Dauthi/cast-from-exile (mh1.rs), Dauthi 13089/test_FromStack (mh2.rs), Concerted Effort (rav.rs); then spell_keywords play.rs:3743/decision.rs:2692, slices 4-8.
- Pass 30: countered-storm-spell witness added (sld.rs; helper pattern from cmr.rs Counterspell flow), 6/6 storm_grant pass. Next: Captain America Catch (sld.rs), Ephemerate+Dauthi/cast-from-exile (mh1.rs), Dauthi 13089/test_FromStack (mh2.rs), Concerted Effort (rav.rs), spell_keywords play.rs:3743/decision.rs:2692, slices 4-8.
- Pass 31: sld.rs captain_america_catch test (committed). Next: Ephemerate+Dauthi/cast-from-exile (mh1.rs), Dauthi #13089/test_FromStack (mh2.rs), Concerted Effort cleanup (rav.rs), spell_keywords, slices 4-8.
- Pass 32: Ephemerate competing-Dauthi test (mh1.rs, green). Remaining (f): Ephemerate cast-from-exile, Dauthi 13089/test_FromStack (mh2.rs), Concerted Effort cleanup (rav.rs); then spell_keywords play.rs:3743/decision.rs:2692, slices 4-8.
- Pass 33: Ephemerate cast-from-exile test (mh1.rs, green, committed). Remaining (f): Dauthi 13089/test_FromStack (mh2.rs), Concerted Effort cleanup (rav.rs); then spell_keywords play.rs:3743/decision.rs:2692, slices 4-8.
- Pass 34: Dauthi #13089 (in hand) and test_FromStack (opponent's resolving spell exiled w/ void counter) witnesses added (mh2.rs, green). Remaining (f): Concerted Effort cleanup (rav.rs); then spell_keywords play.rs:3743/decision.rs:2692, slices 4-8. Handoff checks still deferred.
- Pass 35: Concerted Effort shared fear + cleanup-expiry witness (rav.rs, green). Remaining (f): spell_keywords play.rs:3743/decision.rs:2692, slices 4-8. Handoff checks deferred.
- Pass 36: rebound reads spell_keywords (effective); no card grants rebound so no new witness; storm left (grants counted separately). Remaining: slices 4-8.
- Pass 37: committed token.construct_artifact_count (tdom). Next: 5dn mount mapping, then slice 4 engine work (excess_to, ChangeTarget.any_number, CountersMoved, 2-card pitch) and 29 composable cards.
- Pass 38: 5dn mapping (_5dn -> 5dn.rs) in scripts/card_tests.py + ledger_guard.rs, check green; mount lands with first 5dn card (Steelshaper's Gift). Next: composable cards (Steelshaper's Gift, Simulacrum Synthesizer, Sword of Fire and Ice, Beast Within...), slice 4.

### Pass 39 result
Steelshaper's Gift authored (88c7a6cd1): `data/5dn.json`, `tests/cards/5dn.rs`, `_5dn` mount in `a_c.rs`; `cargo test -p managym-cards --test a_c -- _5dn::` passes; `card_tests.behavior_mounts` maps `5dn`. `cargo nextest` not installed here, so full `card_tests.py` run is deferred to CI. Next: Simulacrum Synthesizer (`big`), Sword of Fire and Ice (`dst`), Beast Within (`nph`) with ruling witnesses; then Slice 4. Ruling witnesses for Steelshaper's Gift (none testable beyond search/reveal) still to be ledgered in the final slice.

### Pass 40 result
Committed Simulacrum Synthesizer (big, 26322452d), Sword of Fire and Ice (dst), Beast Within (nph) with tests; 5dn test now uses the Sword. Narrow tests green. Ruling witnesses for these and Steelshaper's Gift still to be ledgered in the final slice. Next: Slice 4 (DealDamage.excess_to, ChangeTarget.any_number, EventBinding::CountersMoved, 2-card pitch payment), then remaining composable cards, then handoff checks.

### Pass 41 recon (no code changed)
Slice 4 not started in code. Findings for next pass: `Effect::MoveCounters` is at `managym/src/flow/resolution.rs:2962` and batches with `EventBinding::None` (line ~3047); model the new binding on `EventBinding::CountersPut` (touch points: `flow/decision.rs:2815`, `flow/statics.rs:3106` `frame.counters_put`, `agent/effect_execution/execution_note.rs:709`, `agent/record_vocabulary.rs:639`, `agent/ability_description.rs:1537`). Start with CountersMoved (smallest, unlocks Black Panther), then excess_to, any_number, and check `PaymentCost::All` of two `ExileFromHand` in `flow/payment.rs` before adding any variant.

### Pass 42 (CountersMoved) — a925855e9
Added `EventBinding::CountersMoved`, `EffectFrame.counters_moved`, `EffectValue::CountersMovedThisWay` (sum of committed removals; reset at MoveCounters start). Projected in record_vocabulary, ability_description, execution_note, effect_execution. Engine check + value_tests/record_vocabulary pass. Black Panther card itself and its directed tests not yet authored (sld set file). Next: DealDamage.excess_to, ChangeTarget.any_number, check PaymentCost::All of two ExileFromHand.

### Pass 43 — Black Panther
Committed Black Panther, Wakandan King (sld.json; scryfall id is the sld printing 3a93a12d; mana cost written `{W}{G}` per build.rs canonical order) with 4 green tests (move-all/life/draw, zero counters, same-object Dryad Arbor, Survey the Realm). Next: DealDamage.excess_to, ChangeTarget.any_number, check PaymentCost::All of two ExileFromHand in flow/payment.rs, then remaining composable cards. Ruling witnesses/handoff checks still deferred.

Pass 44: committed `Effect::DealDamage.excess_to_controller` (CR 120.4a; split in `Game::split_excess_to_controller`, damage.rs; ability_description projected; rules_tests `excess_damage_goes_to_the_creatures_controller_after_lethal_damage` green). Finding: `PaymentCost::All(vec![ExileFromHand(p), ExileFromHand(p)])` already expands to two components in payment.rs `from_cost` — no new variant for Force of Vigor-style 2-card pitch. Next: author `rex.json` (Ravenous Tyrannosaurus using excess_to_controller + Devour 3, Don't Move) with n_r.rs mount, then `ChangeTarget.any_number` (Narset's Reversal), then remaining composable cards. Handoff checks deferred.

### Pass 46 — Narset's Reversal
No `any_number` flag needed: `ChangeTarget{may_keep:true}` already walks every slot. Only fix: `select_stack_targets` now resolves `CreatedThisWay` to stack copies. `war.narset_s_reversal` authored with a directed test (copy, original returns to hand, copy retargeted). Ruling witnesses (modal/X/divided copies, uncounterable, copy-of-copy) deferred to the final slice. Next: remaining composable cards from the 29-card list not yet committed (check `git log` vs list), then final slice.

- Pass 35 (38aa5fb05): Bedlam, Chaos Warp, Archangel of Thune added. Chaos Warp TargetClause needs "min":1,"max":1 (default is up-to, so nothing is auto-targeted). Next: Cyberdrive Awakener, Dig Through Time, Final Showdown, Three Steps Ahead, Harbinger of the Seas, Iron Man, Seize the Day, Show and Tell; Sundering Growth blocked on populate.
- Pass 37: Massacre Girl authored (war.json + chain test, green). Delayed expiry is `ThisTurn`, 'other than self' is `except: "This"`. Remaining unauthored: Sundering Growth (rtr) — needs a populate effect (CR 701.36; no Effect variant exists). Next: add Populate effect + Sundering Growth + test, then handoff checks (rulings ledger, card_tests.py, extension rebuild, refreshes).
- Pass 38: Sundering Growth authored (rtr) by composing SelectCards(creature tokens you control) + CreateTokenCopy of Selected — no `Effect::Populate` added (a wrapper adding no meaning; 4 tests incl. indestructible target, fizzle, no token). Also fixed `catalog` audits that earlier passes broke (Reconnaissance Mission ChooseOne→May; Massacre Girl added to V11 delayed code 3 list). All 46 composable cards now authored. Remaining: final-slice handoff — Oracle ruling witnesses/ledger (Massacre Girl rulings #2–5 etc.), scripts/card_tests.py, extension rebuild, printings/Scryfall/rulings refreshes, Python checks.

## Pass 40 (commits c4d5d954d, next): ruling closure in progress
- Extension rebuilt; `refresh_printings.py` run and committed (census only sees new cards after this).
- Massacre Girl: 5/5 rulings witnessed (war.rs) and ledgered in `oracle_rulings/war.jsonl`.
- Remaining: 102 stubs from `uv run --no-project python scripts/rulings_census.py --dump-missing` (stdout JSONL). Largest: three_steps_ahead 18, final_showdown 14, narset_s_reversal 10, seize_the_day 9, sundering_growth 7, chaos_warp 5, harbinger_of_the_seas 5. Write witnesses per card, append rows to `managym/tests/fixtures/oracle_rulings/<set>.jsonl`, add zero-ruling cards to `<set>.none.txt`. Test paths are `cards::<set>::<fn>`; run via `cargo test -p managym-cards --test <a_c|d_g|h_l|m|n_r|s_z> <name>`.
- Then: `refresh_card_fixture.py --bulk .cache/scryfall/default-cards.jsonl.gz`, `scripts/card_tests.py`, handoff Rust/Python checks, 509.1b #1 / 702.1c #1 CR examples.

## Pass 41 note
Reused existing witnesses/prefilled rows for 41 rulings (commit "Reuse existing witnesses..."); 61 stubs remain across 20 cards (`rulings_census.py --dump-missing`). Largest: three_steps_ahead 4, sundering_growth 7, narset_s_reversal 6, chaos_warp 5, archangel_of_thune 4, light_of_promise 4, harbinger 3, escape_to_the_wilds 3, dig_through_time 3, ravenous_tyrannosaurus 3, show_and_tell 3. Next: write directed witnesses per cohort in managym/cards/tests/cards/<set>.rs, append rows to oracle_rulings/<set>.jsonl (archangel/light_of_promise share hashes -> one witness each, reuse), then handoff checks.

- Pass 44b: missing rulings 51 -> 47 (Archangel of Thune x2, Harbinger of the Seas x2; last commit "Witness Harbinger..."). Remaining list: run `uv run --no-project python scripts/rulings_census.py --dump-missing`. Helper pattern for blocks: loop while DeclareBlocker, pick Action::DeclareBlocker{attacker:Some(..)}. Handoff checks (bulk refresh, nextest) still deferred.

### Pass 59
- Done: review targets 1, 2 (nec Remember order), 4 (Storm via spell_keywords), 5a (CR 120.10 max lethal + rex indestructible witness). Remaining: 5b usg Show and Tell Aura witness, 3 Landwalk projection (observation.rs/encoder/text_observation/badges), 6 (8 MAR cards, fmt done, rulings, closure flips, `coverage.py report --set msh --close msh`). pytest/ruff still unavailable locally.

### Pass 60
- Target 3 done: `Permanent.landwalk` (Observation, json, bindings, pyi, encoder EffectProgram fact, text_observation, Academy types/badges, scene coverage, public_api.json recorded). observability tests pass (115). Python/TS checks deferred (no pytest/ruff locally). Remaining: 5b usg Show and Tell witness, target 6 (8 MAR cards), rulings, closure flips.

### Pass 61
- Fiery Emancipation done (DamageTransform::Triple; m21 tests pass; committed). Fresh scryfall ids for the rest were fetched via api.scryfall.com by oracle_id (first printings): fight_to_the_death arb 5552ca9b-0245-4f91-9646-a5b5443863a2; final_act m3c 3ce94036-a20f-486a-a301-64928dcc0ac7; fury_of_the_horde csp f3223ef9-787a-40ac-8ab2-79ac75664aa2; mechanized_production aer 235dd8f1-215a-4b0a-9e94-0d0d5a3c730b; primal_vigor c13 dafea0d1-6986-46b3-affc-1337ef564947; roaming_throne lci 32fd8b7c-baf3-4d3d-be6f-044a917b11a0; wolverine sld ebe83332-195e-4ac1-878f-f52eef62ce6a. Not run: record_vocabulary/ability_description tests, catalog format, refresh_card_fixture. Remaining: 7 cards, rulings, closure flips, usg Show and Tell witness.

### Pass 62
- Fight to the Death done (`CardPredicate.{blocking, blocked}`, CR 509.1g-h; layers.rs matches, ability_description, impact.rs, statics.rs helpers; arb witness passes). Finding: identical permanents fold into one block offer, so witnesses need distinctly named creatures. Remaining: Final Act (m3c), Mechanized Production (aer), Primal Vigor (c13), Wolverine (sld), Roaming Throne (lci), Fury of the Horde (csp), usg Show and Tell witness, rulings, closure flips.

### Pass 63-64
- Final Act (c80adfbf2): a separate `Effect::RemoveAllPlayerCounters` was added instead of widening `RemoveAllCounters` (departure from the line-252 plan). Engine findings: no Energy/Experience player-counter kind (only Poison); mode selection ends on its own after the chosen modes.
- Primal Vigor (`MultiplyTokens.controlled_by: Actor`, default You; any-player via ModifyCounters controlled_by AnyPlayer), Fury of the Horde (also fixes `nonmana_parts_payable`: two ExileFromHand parts need distinct hand cards), Mechanized Production (`EffectValue::MostPermanentsSharingName`), Roaming Throne (composes `TriggersAdditionalTime` + `HasChosenCreatureType`), Wolverine (`Condition::SourceDamagedCreatureThisTurn` reads `damage_pairs`). All have directed witnesses green; engine lib tests value_tests/record_vocabulary/proposed_event pass.
- All 46 + extra cards now authored. Remaining: usg Show and Tell Aura witness, Oracle rulings ledger (`rulings_census.py --dump-missing`), `MANAGYM_CARDS_FORMAT=write` catalog format, refresh_card_fixture.py, flip CLOSED_LIMITED_SETS/CLOSED_COLLATIONS/_UNCOLLATED, `coverage.py report --set msh --close msh` exit 0. pytest/ruff still deferred.

## Pass 67 result (commit 538ab0315)
Review targets #1 (observability compiles, 115 pass), #2 (one-trigger Mechanized Production; win asserted at upkeep 4), #3 (RemoveAllPlayerCounters deleted; RemoveAllCounters handles `{"Players": ...}` via resolve_affected), #5 (`additional_mana_triggers` in triggers.rs; mana_triggers repeats; lci witnesses for 1x/2x-Throne doubling) and the collation test list (#7 first bullet) are done. `collation::sets_lists_only_sets_that_open` not yet run.
Remaining: #4 (landwalk: observation_encoder.rs:1570 emits detail "<X>walk" as unregistered Variant; plan: register `StaticAbility::Landwalk` in record_vocabulary.rs:194 and encode detail as the registered subtype Text token when `<Subtype>walk` names one, else the `StaticAbility::Landwalk` variant; add `landwalk` to experience.py:684 area, experience_projection.py:257, src/experience.rs:651, protocol/experience-v1.schema.json; test_text_observation.py _TEXT_FIELDS + NATIVELY_DESCRIBED NextSpellHasStorm), #6 (fixtures refresh, 31 rulings + zero-ruling sld card, edge witnesses; roaming-throne rulings 841b633cfe33 independent targets still unwitnessed), #7 rebuild .so last.
- Pass 68: #4 landwalk done (vocab registered, encoder Text/Variant token, experience.rs/.py/projection/schema, text test). Not yet: Python probe (needs rebuilt extension), public_api.py check. Next: #6 rulings/fixtures, #7 rebuild.

### Pass 69
- Scryfall fixtures refreshed (committed). Primal Vigor: 3/4 rulings witnessed (c13.rs + c13.jsonl). Left: 9d3a994697f7 (tapped-and-attacking tokens doubled; needs Vigor + a tapped-and-attacking token source, see tdm.rs:9390 Elspeth test as template).
- Still missing (28): aer Mechanized Production x11, arb x4, csp x5, lci x2 (841b633cfe33 independent targets, d485ecd70243 3x), m21 x3, m3c x2, sld wolverine zero-ruling (`sld.none.txt`). Build is slow (~3.5 min cold for `-p managym-cards --test a_c`); run in background and wait with a bash until-loop. Existing reusable tests: csp fury_of_the_horde_* , arb fight_to_the_death_*, m21 fiery_emancipation_*, lci roaming_throne_*, m3c cr_122_1_final_act_*.
- #7 untouched (collation test, rebuild .so, Python probes).

## Pass 70
Closed 10 rulings + sld zero-ruling card (18 missing left): arb Fight to the Death (4, new test), csp Fury (4, new timing test), lci d485, aer c642. Remaining 18: c13 9d3a994697f7; aer Mechanized Production x10 (0aa8,0ec0,399e,5d02,8513,9a1f,ae15,bc2a,c725,c757); lci 841b633cfe33; m21 Fiery Emancipation x3; m3c Final Act x2 (d4b5 order, ddb5 counter kinds); csp e81aaae2df9d. Then census/judge_qa/conformance, then #7.

## Pass 71
Closed 3 (c13 9d3a via tdm test, m3c d4b5 test, m3c ddb5 as `needs: player-counters-energy-experience-rad-ticket` — CounterKind has none of those). 15 remain: aer Mechanized Production x10, lci 841b633cfe33, m21 Fiery Emancipation x3, csp e81aaae2df9d. Notes: choose_mode is 0-indexed ascending; modal tests live in `--test m`, tdm in `--test tdm`. Then census/judge_qa/conformance/rules_tests, then #7.

## Pass 72
Commit 6eafb42a4: tests for all 15 remaining rulings (aer Mechanized Production x10, lci Roaming Throne, m21 Fiery Emancipation x3, csp Fury). `rulings_census.py`: 0 missing, 0 stale. `judge_qa_census.py check` clean; `cargo fmt` applied. Added `five_color_setup_counts` in tests/support/game.rs (>4 copies). Next: oracle_rulings `rules_tests` + `conformance_tests` result (was running in background), then item #7 (format::collation test, sets_lists_only_sets_that_open, extension rebuild, BoosterCollation.of_set("msh"), landwalk probe, public_api.py check, Python semantic tests).
- Pass 72 finish: conformance_tests passes after Fiery Emancipation text_box fix (Scryfall wording); oracle_rulings rules_tests, collation lib tests (9), cargo fmt --check, extension rebuild, BoosterCollation.of_set("msh") (managym.format), public_api.py check, tests/semantic/test_text_observation.py + tests/training/test_pack_collation.py (254) all pass. Installed pytest/fastapi/httpx/jsonschema into this worktree .venv with `uv pip` (no sync, to keep the rebuilt .so). All planned items done; remaining is review/PR.

## Pass 73
Review targets 1 (stale Aura attached_to LKI: identity.rs/resolution.rs filter dead hosts; aer.rs dies test asserts no Hart after settle; "both leave together" witness now uses overloaded Cyclonic Rift because Austere Command modes are sequential) and 2 (`landwalk_description` shared by observation.rs and static_ability.rs; lib test `landwalk_names_a_bare_subtype_as_one_word`) done. `a_c mechanized_production` 12/12. Remaining: Target 3 = 5 edge witnesses (c13 non-+1/+1 counters, rex deathtouch/Fiery Emancipation excess damage, csp aa7095df1a75 tax + tapped non-attacker, sld Wolverine self-damage/regeneration, lci Roaming Throne dies/LKI), Lord of Atlantis Python/Rust witness for "Islandwalk" in Observation/Experience/text, rebuild .so, rerun observability/oracle_rulings/conformance/Python checks, drop "landwalk" from 702.14d needs.
- Pass 74: Target 3 done (rex deathtouch + Fiery Emancipation split, csp tax + tapped non-attacker, sld Wolverine regen, lci Throne dies LKI, lea Lord of Atlantis "Islandwalk" observation; c13 witness already existed). 702.14d needs drops landwalk. Extension rebuilt; observability, rules oracle_rulings, conformance, experience protocol, fmt, Python (234), public_api all pass. Deferred to CI: nextest, vitest. Remaining: review/PR.

Compress 682b5b740: Mechanized Production 12/12, printings 4/4, state_edit 26/26, pytest test_check_scryfall + test_card_coverage_audit + test_input_scales 79/79. Other handoff evidence recorded at 19fdb15c2 applies to this test-only cut.

## Card-perf — MAR bonus sheet

Local Mac (mini-heart, Apple arm64), sequential release builds with CARGO_BUILD_JOBS=2, same workspace-default Cargo selection, same rustc, default curated UR Lessons vs GW Allies. Engine head 682b5b740 and merge base 406dbbed5. Base sources came from git archive. Both uninstrumented examples ran under /usr/bin/time -l. Counters include startup. Use CI Engine Budget for paired Linux timing; there was no PR for the branch at measurement time.

| Default benchmark | Base retired instructions | Head retired instructions | Difference | Behavior |
|---|---:|---:|---:|---|
| bench_steps | 31,643,230,245 | 32,157,583,190 | +1.625% | Both 119,452 steps, 512 games, zero caps, digest 143573614047661880 |
| bench_search | 427,053,752,924 | 432,711,552,078 | +1.325% | Identical action counts, score BLAKE3s and trajectory digests on seeds 1/2/3, 6,400/6,912/6,464 simulations, zero caps |

Search trajectory digests by seed: 315857608085864485, 4742163620004439216, 17561986124750677614. Raw JSON and time output in .lf/scratch/{base,head}-bench_{steps,search}.log.

Scope engine-measure to this change: ordinary casts now call spell_keywords for Storm (including the stack, effect records and layer-board access) and walk on-player effects for grants. Block legality now iterates attacker statics looking for landwalk even on attackers without it. Separate their contributions and catalog-startup costs with matched-digest probes before attributing the total. Preserve printed, spent-mana, object and static keyword grants and separately triggered instances. No CR type collapse is proposed.

The instrumented example initially failed E0063 at bench_states/vow.rs for its Kaya fixture. Restored its existing controller-only replacement with Actor::You. The same stale MultiplyTokens constructor is visible in cards/tests/cards/sos.rs (outside the benchmark recipe). Correct that test initializer in the implementation flow before all-target validation.

### MAR stress-state measurements

All default measurement layers completed for all 11 recipes (10 plan shapes). Times below are microseconds, median of three per operation, with setup and forks outside the timer. Massacre Girl sums those medians for each successive trigger resolution. Columns correspond to N = 4, 8, 16, except Vigor uses K = 1, 2, 4. Per-operation counters and digests are in .lf/scratch/full-*.jsonl.

| Recipe | Operation | Small µs | Medium µs | Large µs |
|---|---|---:|---:|---:|
| mar-storm | retarget / step:choice | 30.4 | 33.3 | 41.3 |
| mar-throne | resolution / step:resolve | 33.9 | 32.6 | 48.5 |
| mar-vigor | resolution-trigger / step:resolve | 21.6 | 26.3 | 58.7 |
| mar-massacre | resolution-wave- / step:resolve | 111.0 | 240.6 | 743.7 |
| mar-effort | resolution / step:resolve | 40.1 | 64.5 | 125.0 |
| mar-captain | priority / step:activate | 15.4 | 20.9 | 33.0 |
| mar-void | resolution / step:resolve | 22.3 | 28.9 | 42.0 |
| mar-synth | settled / characteristics | 3.3 | 5.5 | 10.6 |
| mar-final-act | modes / step:choice | 11.0 | 11.0 | 13.0 |
| mar-spree | modes / step:choice | 16.9 | 16.9 | 18.5 |
| mar-show | opponent-hand / step:choice | 21.7 | 22.9 | 26.8 |

The uninstrumented --layers controls also matched. bench_steps rose from 690,651,013 to 702,594,498 instructions with 1,612 steps and digest 1487679319053113147. bench_search rose from 8,888,199,034 to 8,958,308,130 instructions with digest 14590825307272217729.

**Route: optimize.** Massacre Girl's 5/9/17 resolving triggers rebuilt 8/16/32 layer boards. Four times as many starting victims cost 6.7 times as much in those resolution steps. Successive -1/-1 applications necessarily affect 4+3+2+1, 8+…+1 and 16+…+1 surviving victims. Preserve the distinct triggers, priority windows and affected sets. This is a rules-driven component of the growth. Primal Vigor's token-entry source plans equal its required 2/4/16 tokens. Neither result justifies dropping outcomes.

Captain America's priority search took 1.24/2.41/6.78 ms across the three sizes. A branch-specific source of avoidable work is activation_targets_available in targeting.rs: it materializes every legal Equipment just to test if any exists. The actual announcement then enumerates them again. Profile the existence check separately from publishing all choices; short-circuit the former while keeping all choices in the latter. Compare on this exact board, controlling for the existing Equipment mana/target work. The ordinary-game increases above independently warrant engine-measure. No unrelated global optimization or CR representation change is required by these measurements.

### Engine-measure after the main sync (249a2c4af)

The earlier card-perf pair remains the historical baseline. Repeated the same default Cargo workspace selection on mini-heart, arm64, with candidate 249a2c4af and a clean archive of its merge base e6dd788aa. Both release examples were built offline with two build jobs, without benchmark features, and timed sequentially with /usr/bin/time -l. Separate default search runs supplied 10-second, 1-ms CPU samples. Instruction counts include startup. One pair measures direction, not timing variance or the cost of any one mechanic.

| Workload | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| bench_steps | 31,882,309,161 | 32,307,762,116 | +1.33% |
| bench_search | 432,355,317,367 | 437,169,886,087 | +1.11% |

All non-timing JSON fields match. Steps played 512 games and 119,452 steps with zero caps and digest 143573614047661880. All three searches match the trajectory digests above, every action count, score BLAKE3 and simulation count, with zero caps. Logs and profiles are in .lf/scratch/measure-{candidate,base}*.

**One implementation slice: avoid rebuilding the board to rule out Rebound.** In the candidate search call tree, resolve_top_of_stack → run_payment_frame → spell_keywords has 15 samples on one stack, including 14 entering layer_board and evaluate_board below it. The base lacks the Rebound check in FrameCompletion::Spell. The branch asks for every effective keyword to test one bit after resolving an ordinary instant or sorcery. This is a specific avoidable rebuild to investigate; the samples do not explain the entire instruction delta.

- Hypothesis and deletion: replace the unconditional full keyword computation at that resolution site with a bit-specific query. Reuse the resolving spell already fetched there for spent-mana keywords. Check object keywords and object effects directly. Prototype a conservative negative for static spell grants from the active catalog's typed ability definitions (including nested grants and all faces). Today's printed spell-scope keyword grants give split second and lifelink. If the catalog or a runtime grant can supply the requested bit, use the existing complete static evaluation. Use the full path for any unclassified source. Do not hard-code card names or assume Rebound is always printed. Drop the prototype if proving absence or maintaining the index costs more than the rebuilds saved.
- Focused check: run the MH1 Ephemerate resolution, exile, decline, fizzle and Voidwalker replacement-order witnesses. Exercise Rebound from mana, object effects and a functioning static grant, including changing the grant before resolution. Repeat the exact uninstrumented pair and sample; retain only if the call path shrinks and instruction counts improve at identical outputs. Keep complete choices, observation, skip_trivial and debug assertions.
- Base and candidate both spend most leaf samples in layer evaluation (294/332), per-object priority construction (255/239), priority action space (284/212) and mana source enumeration (187/172). The global work is already filed under engine-performance, Work 3b0cf6. Storm and landwalk have no independent cost attribution here.

**Large-board check.** Rebuilt and ran release bench_states with the benchmark feature, all default layers and sizes for the 11 MAR recipes. The run produced 1,230 rows in measure-states.jsonl, digest 1c26a79a806acad47585de34dc9365d33e8e035d7c7480c7bbb262dd95aef32f. Captain priority search measured 1.196/2.364/6.535 ms at 4/8/16 Equipment. Its size-16 sample did not isolate activation_unattach_options or activation_targets_available_paid, so the earlier short-circuit suggestion stays unplanned. Massacre Girl's successive resolution steps totaled 115/249/773 µs and Vigor's resolution took 21/26/58 µs, consistent with the growing affected sets and token output documented above. Neither justifies a separate implementation slice.

Engine-implement 483168dfb — reused the cold-board feature filter for spell keyword grants; six Ephemerate and two granted-Rebound tests pass. Matching non-timing outputs across all workloads; default steps/search retired 32,289,789,767 / 436,147,702,061 instructions (−0.056% / −0.234% vs 249a2c4af, still +1.28% / +0.88% vs e6dd788aa). The 10-second search samples show 22 → 0 layer_board samples directly below run_payment_frame → spell_keywords. Raw results in rebound-{steps,search}.log and rebound.sample. This completes the profiled slice; branch-wide zero regression remains unverified.
