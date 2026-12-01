# MTG-577 Plan — VOW 1: Day/Night, Werewolves, and Wolves

Batch plan for the 32 cards assigned to MTG-577 (Wave 1 of the Innistrad: Crimson Vow closure, running beside MTG-578 VOW 2). Audited directly against `managym/state/src/`, `managym/src/`, and `managym/cards/src/` using current Scryfall Oracle text (VOW has no set ledger in `.lf/wave/coverage/research/standard-2026-11/sets/` yet).

All 32 cards are buildable inside MTG-577; **0 cards** wait on an authority owned by another Task.

---

## 1. Cohort Audit (32 Cards)

### A. Composes directly from today's native types (10 cards)

| # | Card | Key | Scryfall ID | Notes |
|---|---|---|---|---|
| 1 | Lightning Wolf | `vow.lightning_wolf` | `7211e4c3-e940-41da-88e4-4630eab447a6` | `{1}{R}` sorcery-speed activation granting first strike (`sorcery_timing: true`). |
| 2 | Snarling Wolf | `vow.snarling_wolf` | `ecd271d7-a3c8-4448-b8e2-bcef5d7e9118` | `{1}{G}` pump `+2/+2` (`once_each_turn: true`). |
| 3 | Sporeback Wolf | `vow.sporeback_wolf` | `3fb04879-9348-4d4f-9a23-c82fd99d04c6` | `StaticAbility::continuous(This, Some(Condition::YourTurn), [pump(0, 2)])`. |
| 4 | Runebound Wolf | `vow.runebound_wolf` | `6f9615f0-376f-4ac0-b269-5f497f2b5223` | `{3}{R}, {T}`: `DealDamage` equal to `each_you_control(wolf_or_werewolf()).count()` to `Target(Opponent)`. |
| 5 | Ascendant Packleader | `vow.ascendant_packleader` | `142c5b67-5de9-41da-b57f-7ce771457a3e` | `ReplacementEffect::EntersWithCounters` with `ControlsAtLeast(1, min_mana_value: 4)` + `Casts` trigger (`min_mana_value: 4`). |
| 6 | Flourishing Hunter | `vow.flourishing_hunter` | `2abc54df-773d-4f46-b241-e1f42af8ab95` | ETB `GainLife` of `each_other_you_control(creature()).property(Toughness, Aggregate::Max)`. |
| 7 | Howling Moon | `vow.howling_moon` | `ca50b6a5-2e58-4de3-b0e1-0b33536f69a6` | Beginning-of-combat pump on `PermanentYouControl(wolf_or_werewolf())` + `Casts { who: Opponent, nth: Some(2), .. }` creating `token.wolf_2_2_g`. |
| 8 | Desperate Farmer // Depraved Harvester | `vow.desperate_farmer` | `467c566e-7f6a-40c9-8fd7-da6ae96df56c` | `Dies(another_you_control(creature()))` -> `Effect::TransformSource` (CR 701.27f guard already on `TransformSource`); back `color_override: [Black]`. |
| 9 | Panicked Bystander // Cackling Culprit | `vow.panicked_bystander` | `031c5cff-e579-432a-bcee-864b12eb0558` | `Dies(ThisOr(another_you_control(creature())))` -> `GainLife(1)`; end-step `intervening_if` `Compare(LifeGainedThisTurn(You) >= 3)` -> `TransformSource`; back `color_override: [Black]`, `{1}{B}` deathtouch. |
| 10 | Ulvenwald Oddity // Ulvenwald Behemoth | `vow.ulvenwald_oddity` | `5fdf5fc4-69c8-4a59-9095-c2feefb64371` | `{5}{G}{G}` -> `TransformSource`; back `color_override: [Green]`, static `+1/+1`, trample, haste to `OtherYouControl(creature())`. |

### B. Waiting on a small shared primitive owned by MTG-577 (22 cards)

| Shared primitive | Cards unlocked (count) |
|---|---|
| **Day/Night (CR 730 / 726) + Daybound/Nightbound (CR 702.145)** (`DayNight`, `Keyword::Daybound/Nightbound`, `Condition::DayNight`, `Effect::SetDayNight`, untap turn-based check, entering transformed at night, simultaneous static sync, full observability/Academy/LLM plumbing) | **13 core cards:** Fearful Villager // Fearsome Werewolf (`5eb3a08e-1d31-4ab9-854f-a86b060696ec`), Hookhand Mariner // Riphook Raider (`54a4b031-0919-44aa-a35e-68da7a27235a`), Weary Prisoner // Wrathful Jailbreaker (`e641467b-ac2e-4d29-aed7-5cc227c3b1ce`), Oakshade Stalker // Moonlit Ambusher (`8bcaa944-4e45-457c-be9c-07377b6ed08b`), Weaver of Blossoms // Blossom-Clad Werewolf (`73bf2a0a-b97d-4b90-abd6-d1755734ea15`), Lambholt Raconteur // Lambholt Ravager (`0cbee24c-9147-46cb-a5f9-8d919c021aa4`), Avabruck Caretaker // Hollowhenge Huntmaster (`c0c358b4-5af2-438f-8bd5-beb0ee6b518b`), Child of the Pack // Savage Packmate (`cb168e3c-2c78-4e70-a39b-06aa6a47998c`), Infestation Expert // Infested Werewolf (`0936761c-7cdc-49ef-8a0d-ed79219f1056`), Wolfkin Outcast // Wedding Crasher (`7a743426-6333-4ca6-9207-163b325ba435`), Volatile Arsonist // Dire-Strain Anarchist (`87a02ac1-c43a-43cc-9c2b-628cfdeb4cbf`), Wolf Strike (`02e9cd00-7ffd-44e1-aa0f-c94489ff4a0f`), Into the Night (`b5a96286-0dda-4761-a1c5-241288c36275`) — plus 3 more Daybound cards below that also use Slices 2–3 |
| **Transform trigger (`TriggerCondition::Transforms`) + hand-reveal `Effect::Reveal` / `SelectCards` origin** | **2 cards:** Howlpack Piper // Wildsong Howler (`c7ceaf83-09c0-4492-a75d-4c47bd421858`), Concealing Curtains // Revealing Eye (`612b2e6e-fe8d-49ad-b845-6fa7fa59ffd1`) |
| **Recipient damage trigger (`TriggerCondition::IsDealtDamage`) + `ObjectSelector::DamagedThisWay`** | **2 cards:** Ill-Tempered Loner // Howlpack Avenger (`f3d1e90b-0c99-46da-b4f6-4b7be27dbd5c`), Ballista Watcher // Ballista Wielder (`63d96c52-66ce-4b46-9a0b-7cd9a43f9253`) |
| **Graveyard-exile activation cost (`exile_from_graveyard`) + linked-exile play trigger (`TriggerCondition::PlaysExiledWithThis`)** | **2 cards:** Kessig Wolfrider (`180b1a4f-c071-4742-9c57-9d775be0ed4f`), Voltaic Visionary // Volt-Charged Berserker (`a8b85386-462b-46f8-9412-fd47ed1dc1da`) |
| **Turn-history discard count (`PlayerTurnHistory::cards_discarded` + `EffectValue::CardsDiscardedThisTurn`) + `Condition::ControlsAtLeast { another: true }`** | **3 cards:** Ragged Recluse // Odious Witch (`7fb728de-0d6e-4b32-b0c4-edd7382d1391`), Hungry Ridgewolf (`804e0e1d-9c9c-46e6-8533-88e18a91ceff`), Packsong Pup (`d43d9686-a5e4-413b-8a34-3430788dd1b9`) |

### C. Waiting on an authority owned by another Task (0 cards)

None.

### New Tokens (`managym/cards/src/tokens.rs`)

| Key | Scryfall ID (`tvow`) | Characteristics | Used by |
|---|---|---|---|
| `token.wolf_2_2_g` | `d5f1e139-3054-4273-8a4d-faaaa9c383a8` | 2/2 Green Wolf creature token | Child of the Pack, Howling Moon |
| `token.insect_1_1_g` | `f3ac66f8-4bb2-42bd-9a18-7da9c3839c8b` | 1/1 Green Insect creature token | Infestation Expert // Infested Werewolf |
| `token.wolf_3_2_r` | `001cc57e-f3fc-4790-a9e5-171b2e3e8739` | 3/2 Red Wolf creature token | Kessig Wolfrider |

---

## 2. Shared Primitive Designs (CR Ownership & Wire Shapes)

### P1. Day/Night (CR 730 / VOW CR 726) & Daybound/Nightbound (CR 702.145)

- **State & CR ownership:**
  - `pub enum DayNight { Day, Night }` in `managym_state::ability` (re-exported / imported cleanly; `#[serde(rename_all = "lowercase")]` on wire views, `DayNight::Day` / `DayNight::Night` in learning tokens).
  - `GameState::day_night: Option<DayNight>` (default `None`: neither day nor night, CR 730.1). Never resets at end of turn; once `Some`, only transitions between `Day` and `Night`.
  - `TurnState::previous_turn_active_spells: u32`: captured inside `TurnState::advance_step_position()` from `self.spells_cast[self.active_player.0].len() as u32` right before `self.spells_cast` clears. Counts only spells cast by the previous turn's active player (CR 730.2a–b; copies put directly on stack and land plays do not enter `spells_cast`).
  - `Keyword::Daybound => "daybound"` and `Keyword::Nightbound => "nightbound"` appended to `keywords!` in `managym/state/src/card.rs` (preserves serde variant indices and existing card digests).
  - `Condition::DayNight(DayNight)` — one orthogonal condition for both "if it's day" and "if it's night" (not resolution-only; works in `Effect::If`, `intervening_if`, `StaticAbility`, and `ActiveIf`).
  - `Effect::SetDayNight(DayNight)` — "It becomes day." / "It becomes night." (CR 730.1).
  - `GameEvent::DayNightChanged { to: DayNight }` — emitted when `day_night` actually changes (`self.state.day_night != Some(to)`). Keeps `size_of::<GameEvent>() <= 56`.
- **Rules transitions:**
  - **Untap turn-based action (CR 502.2, 730.2):** In `Game::perform_turn_based_actions(StepKind::Untap)`, immediately after `self.phase_in(active)` (CR 502.1) and before `self.untap_all_permanents(active)` (CR 502.3), call `self.check_day_night_turn_transition()`:
    - `Some(DayNight::Day)` and `previous_turn_active_spells == 0` -> `self.set_day_night(DayNight::Night)`.
    - `Some(DayNight::Night)` and `previous_turn_active_spells >= 2` -> `self.set_day_night(DayNight::Day)`.
    - `None` -> no-op (CR 730.2).
  - **Entering with Daybound (CR 702.145b, 702.145d):**
    - In `zone_move_proposal` (and rechecked after `EntersAsCopy` selects its face): when entering `ZoneType::Battlefield` with `EntryFace::Front`, if `self.state.day_night == Some(DayNight::Night)`, the front face has `Keyword::Daybound`, and `default_content_pack().transforming_faces(...)` is `Some(_)`, set `entry.face = EntryFace::Transformed` (CR 702.145d; non-DFC Clones have no transforming faces and stay front-face up per CR 712.14a).
    - In `commit_zone_move` when `to_zone == ZoneType::Battlefield`, after installing the face/permanent and **before** emitting `GameEvent::CardMoved`: if `self.state.day_night.is_none()` and the entering permanent's effective front/shown face has `Keyword::Daybound`, call `self.set_day_night(DayNight::Day)` (CR 702.145b).
  - **Static transformation & restriction (CR 702.145c, 702.145f, 702.145g):**
    - `Game::transform_permanent` refuses to transform a permanent whose effective keywords include `Keyword::Daybound` or `Keyword::Nightbound` (CR 702.145c/f: can only transform via its daybound/nightbound ability).
    - `Game::set_day_night(to)` updates `self.state.day_night = Some(to)`, emits `GameEvent::DayNightChanged { to }`, and calls `self.sync_daybound_permanents()`.
    - `Game::sync_daybound_permanents()` has an O(1) early return when `self.state.day_night.is_none()`. Otherwise it collects every phased-in battlefield permanent that is front-face-up with effective `Keyword::Daybound` (when `Night`) or back-face-up with effective `Keyword::Nightbound` (when `Day`), turns all of them over **simultaneously** via `turn_over(..., FormTransition::Transform)` (incrementing `.transforms`), and emits `GameEvent::PermanentTransformed` (wired in Slice 2) after the whole batch has turned over.
    - Also called beside `self.refresh_control()` in `stabilization.rs` and after `end_turn_effects()` in `end_turn_modifiers()` so a werewolf regaining Daybound/Nightbound after losing abilities, or a manifested werewolf turning face up at night, transforms immediately per CR 702.145g.
- **Wire, observation, LLM-text, learning-token, and Academy shapes:**
  - **State hash & loop fingerprint:** Include `day_night` and `previous_turn_active_spells` in `managym/src/state/hash.rs` (and `loop_fingerprint`).
  - **Policy input (`observation_layout.rs` + `observation_encoder.rs`):** Append `76: IS_DAY => ("is_day", ValueLayout::FLAG)` and `77: IS_NIGHT => ("is_night", ValueLayout::FLAG)` to `player` (preserves 0..=75 prefix for pinned pilots; frozen input version v11 unchanged). `Keyword::Daybound` and `Keyword::Nightbound` use `FactKind::Keyword` rows (`"daybound"`, `"nightbound"`), matching `Keyword::Changeling` — no fixed card/permanent columns added.
  - **Raw observation / Python / JSON / Experience:** Add `day_night: Option<DayNight>` to `TurnData` (`observation.rs`), omit in `TurnJson` (`observation_json.rs`) and `LegacyTurnView` (`experience.rs`) when `None` (`skip_serializing_if = "Option::is_none"`), expose `day_night: str | None` (`"day"` / `"night"` / `None`) on `Turn` in `managym/src/python/bindings.rs` and `managym/__init__.pyi`, and record the non-breaking addition via `scripts/public_api.py record`.
  - **LLM text (`manabot/semantic/text_observation.py`):** Emit `"It is day."` or `"It is night."` beside `creature_died_this_turn` when `state.turn.day_night` is set; omit when `None`.
  - **Academy (`academy/ui/src/lib/types.ts`, `academy/ui/src/lib/board/Board.svelte`):** Add optional `day_night?: 'day' | 'night'` on `turn` and render a compact `"Day"` / `"Night"` indicator in the existing turn header line beside `creature_died_this_turn` (no extra vertical height, fits 1280×800).

### P2. Transform Triggers & Hand-Reveal Composition (CR 701.27e, CR 701.16)

- `GameEvent::PermanentTransformed { permanent: PermanentId, object: ObjectId }` + `EventKind::PermanentTransformed`, emitted after `turn_over(..., FormTransition::Transform)` succeeds (after the whole simultaneous batch in `sync_daybound_permanents`, so post-transform faces and static abilities are visible).
- `TriggerCondition::Transforms { subject: TriggerSubject }` indexed on `EventKind::PermanentTransformed`, matching the transformed permanent after the flip. Because "When this creature transforms into [Back Face]" is printed only on the back face, post-flip matching triggers exclusively on front→back transforms (never back→front) and naturally generalizes to any "Whenever a permanent transforms" card.
- In `Effect::Reveal` (`resolution.rs`), when `what` is `ObjectSelector::TargetPlayersZone { zone: ZoneType::Hand, .. }` or `ObjectSelector::Zone(ZoneType::Hand)`, call `self.reveal_hand(owner)` so `known_hand` updates alongside `CardRevealed` events. In `Effect::SelectCards`, map `ObjectSelector::TargetPlayersZone { zone: ZoneType::Hand, .. }` to `SelectionOrigin::Hand`. Revealing Eye then composes directly with `TargetClause(Opponent)` -> `Reveal` -> `SelectCards(min: 0, max: 1, nonland)` -> `[Move(Selected, Graveyard), ForPlayer(TargetClause(0), [DrawCards(1)])]` using the existing viewer-privacy and sampling paths (`inspects_zone`, `selection_zone_objects`).

### P3. Recipient Damage Trigger & Resolution Damage Binding (CR 510.2, 603.2c, 120.3)

- **Recipient damage trigger:**
  - `GameEvent::PermanentDealtDamage { permanent: PermanentId, object: ObjectId, amount: i32, combat: bool }` (trigger-only batch aggregate, exact mirror of `SourceDealtDamage`) + `EventKind::PermanentDealtDamage`.
  - `TriggerCondition::IsDealtDamage { subject: TriggerSubject, kind: DamageKind }` indexed on `EventKind::PermanentDealtDamage`.
  - `check_recipient_damage_triggers` in `flow/triggers.rs` sums all `GameEvent::DamageDealt { target: DamageTarget::Permanent(id), amount, combat, .. }` in the batch per `(permanent, object)` and emits one `PermanentDealtDamage` per damaged permanent. Binds `TriggeringAmount` = summed damage and triggering object = damaged permanent. Satisfies CR 510.2 (two blockers dealing simultaneous combat damage to Ill-Tempered Loner produce one trigger for the combined total; two damaged permanents under Howlpack Avenger produce two separate triggers).
- **Resolution damage binding:**
  - `EffectFrame::damaged: Vec<ObjectId>` populated in `EventBinding::Damage` from every `ProposedDamageTarget::Object(object)` whose `EventResult::committed` is `true` (cleared at each `DealDamage` / `Fight` batch so prevented damage never populates it).
  - `ObjectSelector::DamagedThisWay` — resolves to live objects in `frame.damaged` (matching `ObjectSelector::Moved` / `CreatedThisWay`). Unlocks Ballista Wielder (`ApplyContinuous(Matching(DamagedThisWay, creature()), CantBlock, UntilEndOfTurn)`) and any future "dealt damage this way" follow-up.

### P4. Graveyard-Exile Activation Cost & Linked-Exile Play Trigger (CR 602.2, CR 607.2a)

- **Graveyard-exile activation cost:**
  - `pub struct GraveyardExileCost { pub predicate: CardPredicate, pub count: usize }` on `managym_state::card`, with `#[serde(skip_serializing_if = "Option::is_none")] pub exile_from_graveyard: Option<GraveyardExileCost>` on `ActivatedAbilityDefinition` (preserves existing digests; `mana_parts()` rejects it so graveyard-exile costs are never treated as mana abilities).
  - `CostComponent::ExileFromGraveyard { predicate: CardPredicate, remaining: usize }` in `flow/payment.rs` — reuses graveyard-card offer/folding/exile logic from `CostComponent::Forage` and `Delve` (each chosen card exiles from the activating player's graveyard and records `How::Exiled`).
- **Linked-exile play trigger (CR 607.2a):**
  - `GameEvent::ExiledCardPlayed { player: PlayerId, exiled: ObjectId }` + `EventKind::ExiledCardPlayed`, emitted when a land is played from exile (`play_land` when prior zone was `ZoneType::Exile`) or when a spell cast from exile finishes committing (`finish_cast` in `play.rs` after costs are paid, CR 601.2i, carrying the exiled `ObjectId` captured in `begin_cast` / `AnnouncedSpell`).
  - `TriggerCondition::PlaysExiledWithThis { who: Actor }` indexed on `EventKind::ExiledCardPlayed`, matching when `who.includes(source_controller, player)` and `self.state.exile_links` contains a link with `link.exiled_object == exiled && link.linked_source() == source_linked_ability`. Handles both lands and spells, ignores cancelled casts, enforces CR 400.7/607.2a exact-incarnation linkage, and triggers even if played via another effect.

### P5. Turn-History Discard Count & `ControlsAtLeast.another`

- `PlayerTurnHistory::cards_discarded: u32` (`#[serde(default, skip_serializing_if = "crate::state::is_zero")]`), incremented in `commit_zone_move` whenever `discard.is_some()` for `owner` (covers effect discard, cost discard, cleanup discard, and replaced discards per CR 701.8c).
- `EffectValue::CardsDiscardedThisTurn(PlayerSelector)` (usable in `Condition::Compare`, non-resolution-only when `PlayerSelector::You`/`EachOpponent`/etc., exact mirror of `LifeGainedThisTurn` and `LoyaltyActivationsThisTurn`).
- Append `16: CARDS_DISCARDED => ("cards_discarded", ValueLayout::COUNT)` to `turn_state` in `observation_layout.rs` / `observation_encoder.rs`.
- Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub another: bool` to `Condition::ControlsAtLeast`, excluding `source_id()` in `statics.rs` / `layers.rs` when `true` (preserves existing digests and accurately handles subtype-loss edge cases for Hungry Ridgewolf and Packsong Pup).

---

## 3. Build-Order Slices (Riskiest Primitive First)

### Slice 1 — Day/Night + Daybound/Nightbound Engine & Surfaces + 13 Core Cards
- **Primitives:** P1 (`DayNight`, `Keyword::Daybound/Nightbound`, `Condition::DayNight`, `Effect::SetDayNight`, `GameState::day_night`, `TurnState::previous_turn_active_spells`, untap turn-based check, entering transformed at night, simultaneous sync, CR 702.145c/f transform lock, full observation/Python/LLM-text/Academy plumbing) + tokens `token.wolf_2_2_g` and `token.insect_1_1_g`.
- **Cards (13):** Fearful Villager, Hookhand Mariner, Weary Prisoner, Oakshade Stalker, Weaver of Blossoms, Lambholt Raconteur, Avabruck Caretaker, Child of the Pack, Infestation Expert, Wolfkin Outcast, Volatile Arsonist, Wolf Strike, Into the Night.
- **Surfaces changed:**
  - Native: `managym/state/src/{ability.rs,card.rs}`, `managym/src/flow/{game.rs,turn.rs,tick.rs,zones.rs,resolution.rs,statics.rs,stabilization.rs,damage.rs,event.rs,interchangeable.rs}`, `managym/src/state/hash.rs`, `managym/src/agent/{observation.rs,observation_layout.rs,observation_encoder.rs,observation_json.rs,ability_description.rs,record_vocabulary.rs}`, `managym/src/experience.rs`, `managym/src/python/bindings.rs`, `managym/cards/src/{tokens.rs,vow.rs}`, `managym/cards/tests/cards/{vow.rs,observability.rs}`.
  - Python / public API: `managym/__init__.pyi`, `tests/public_api.json` (`scripts/public_api.py record`), `manabot/semantic/text_observation.py`.
  - Academy UI: `academy/ui/src/lib/types.ts`, `academy/ui/src/lib/board/Board.svelte`.
  - Learning tokens: new `Keyword::Daybound/Nightbound`, `Condition::DayNight`, `Effect::SetDayNight`, `DayNight::{Day,Night}` auto-registered via catalog serialization; `player` columns 76–77 appended (v11 frozen version unchanged).
- **Focused test filters:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::) | test(observability::every_effect_variant_reaches_the_learning_tokens) | test(observability::)'`
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 --test rules_tests -E 'test(day_night)'`
  - After maturin rebuild: `uv run --extra dev pytest tests/env/test_named_observation_layout.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/test_public_api_contract.py -q`
  - `npm --prefix academy/ui run check && npm --prefix academy/ui run test`
- **Constructed interaction tests:**
  1. Game starts neither day nor night (`day_night == None`); active player passing with 0 spells does NOT make it night.
  2. Casting Fearful Villager makes it Day on entry; active player casting 0 spells next turn flips to Night in the following Untap step (even if opponent cast 2 spells during that turn!); Fearful Villager, Weary Prisoner (loses Defender, must attack), and Hookhand Mariner (unblockable by power <= 2) all flip simultaneously.
  3. Casting Infestation Expert at Night enters directly as Infested Werewolf and triggers for 2 Insect tokens (not 1); casting Avabruck Caretaker at Night enters as Hollowhenge Huntmaster and grants other permanents hexproof + pumps all creatures at combat.
  4. Into the Night forces Night immediately (even from `None`), flips daybound werewolves immediately, discards N cards (0, 2, or empty hand) and draws N+1; Wolf Strike grants `+2/+0` before bite damage iff it's Night.
  5. Oakshade Stalker cast with `{2}` flash surcharge during opponent's turn; Wolfkin Outcast `{2}` cost reduction with a Wolf/Werewolf + Wedding Crasher death draw; Weaver of Blossoms tapping for 1 vs 2 mana of any one color; Volatile Arsonist simultaneous damage to creature + player + planeswalker (including 0-target and partial-target choices); Lambholt Raconteur 1 vs 2 damage on noncreature spell; Child of the Pack Wolf token + Savage Packmate anthem.
  6. Layer-6 ability removal (`LoseAllAbilities`) prevents a Daybound werewolf from flipping when Night falls, and once ability loss ends at cleanup it flips immediately (CR 702.145g); phased-out werewolf phases in before the Untap day/night check and flips with it (CR 502.1–502.2); external `TransformSource` cannot transform a Daybound/Nightbound permanent (CR 702.145c/f).
  7. Replay/fork determinism and observation/JSON/LLM-text assertions for `day_night` (`None` -> `"day"` -> `"night"`).
- **Obsolete symbols deleted:** None (pure addition).

### Slice 2 — Transform Triggers & Hand-Reveal Composition (2 Cards)
- **Primitives:** P2 (`GameEvent::PermanentTransformed`, `TriggerCondition::Transforms`, `Effect::Reveal` hand-reveal + `SelectionOrigin::Hand` for `TargetPlayersZone`).
- **Cards (2):** Howlpack Piper // Wildsong Howler, Concealing Curtains // Revealing Eye.
- **Surfaces changed:**
  - Native: `managym/state/src/ability.rs`, `managym/src/flow/{event.rs,zones.rs,triggers.rs,resolution.rs,interchangeable.rs}`, `managym/src/agent/ability_description.rs`, `managym/cards/src/vow.rs`, `managym/cards/tests/cards/{vow.rs,observability.rs}`.
  - Learning tokens: `TriggerCondition::Transforms` auto-registered via catalog; no observation layout or Python API changes.
- **Focused test filters:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::howlpack_piper) | test(vow::concealing_curtains) | test(observability::)'`
- **Constructed interaction tests:**
  1. Howlpack Piper cannot be countered (`CantBeCountered`); sorcery-speed `{1}{G}, {T}` puts a Wolf/Werewolf from hand onto battlefield and untaps Piper, whereas putting a non-Wolf creature leaves Piper tapped; declining puts nothing and does not untap.
  2. Howlpack Piper transforming into Wildsong Howler during the Untap step (Day -> Night) queues its trigger during Untap and puts it on the stack at the beginning of Upkeep (CR 502.4), looking at top 6, optionally revealing a creature into hand, bottoming rest randomly; entering directly at Night also triggers Wildsong Howler; flipping back Wildsong Howler -> Howlpack Piper at Day does NOT trigger.
  3. Concealing Curtains `{2}{B}` sorcery-speed transform triggers Revealing Eye; opponent's hand is revealed (`known_hand` updated, viewer privacy verified for non-active/opponent perspectives and search sampling); choosing a nonland card makes opponent discard it and draw 1; declining (or opponent holding only lands) causes no discard and no draw.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 3 — Recipient Damage Trigger & `DamagedThisWay` Binding (2 Cards)
- **Primitives:** P3 (`GameEvent::PermanentDealtDamage`, `TriggerCondition::IsDealtDamage`, `check_recipient_damage_triggers`, `EffectFrame::damaged`, `ObjectSelector::DamagedThisWay`).
- **Cards (2):** Ill-Tempered Loner // Howlpack Avenger, Ballista Watcher // Ballista Wielder.
- **Surfaces changed:**
  - Native: `managym/state/src/ability.rs`, `managym/src/flow/{event.rs,triggers.rs,decision.rs,resolution.rs,interchangeable.rs}`, `managym/src/agent/{ability_description.rs,continuation.rs,effect_execution.rs}`, `managym/cards/src/vow.rs`, `managym/cards/tests/cards/{vow.rs,observability.rs}`.
  - Learning tokens: `TriggerCondition::IsDealtDamage`, `ObjectSelector::DamagedThisWay` auto-registered; no layout or Python API changes.
- **Focused test filters:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::ill_tempered_loner) | test(vow::ballista_watcher) | test(observability::)'`
- **Constructed interaction tests:**
  1. Ill-Tempered Loner blocked by two 2/2s simultaneously triggers **once** for 4 damage (CR 510.2), NOT twice for 2; lethal damage kills Loner to SBAs while its trigger still resolves and deals damage via LKI; `{1}{R}` pump works on both faces.
  2. Howlpack Avenger on board when two of your permanents are dealt simultaneous combat damage (or a board-wide burn spell) fires one trigger per damaged permanent, each for that permanent's damage; prevented damage fires 0 triggers.
  3. Ballista Watcher `{2}{R}, {T}` pings any target; Ballista Wielder `{2}{R}` (no tap!) pings a creature and prevents it from blocking this turn (`CantBlock` until EOT); pinging a creature whose damage is prevented leaves it able to block; pinging a player deals 1 damage cleanly with no block restriction.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 4 — Graveyard-Exile Activation Cost & Linked-Exile Play Trigger (2 Cards)
- **Primitives:** P4 (`GraveyardExileCost`, `ActivatedAbilityDefinition::exile_from_graveyard`, `CostComponent::ExileFromGraveyard`, `GameEvent::ExiledCardPlayed`, `TriggerCondition::PlaysExiledWithThis`) + token `token.wolf_3_2_r`.
- **Cards (2):** Kessig Wolfrider, Voltaic Visionary // Volt-Charged Berserker.
- **Surfaces changed:**
  - Native: `managym/state/src/{ability.rs,card.rs}`, `managym/src/flow/{payment.rs,play.rs,event.rs,triggers.rs,interchangeable.rs}`, `managym/src/agent/{ability_description.rs,continuation.rs,effect_execution.rs,decision_surface.rs}`, `managym/cards/src/{tokens.rs,vow.rs}`, `managym/cards/tests/cards/{vow.rs,observability.rs}`.
  - Learning tokens: `exile_from_graveyard`, `GraveyardExileCost`, `TriggerCondition::PlaysExiledWithThis` auto-registered; `CostComponent::ExileFromGraveyard` checked in `record_vocabulary.rs` / `observability.rs`; no layout or Python API changes.
- **Focused test filters:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::kessig_wolfrider) | test(vow::voltaic_visionary) | test(observability::)'`
- **Constructed interaction tests:**
  1. Kessig Wolfrider activation is unoffered with `< 3` cards in graveyard, offered with `>= 3`, lets player choose 3 distinct graveyard cards to exile, and creates `token.wolf_3_2_r`; indistinguishable graveyard copies fold cleanly without losing distinct choices.
  2. Voltaic Visionary `{T}` (sorcery speed only) deals 2 damage to controller, exiles top card linked to Visionary, grants play this turn (both land and spell). Playing an exiled **land** transforms Visionary; casting an exiled **spell** transforms Visionary on cast (before spell resolves); if Visionary flickers to a new incarnation before the exiled card is played, the new incarnation does NOT transform (CR 400.7/607.2a); Volt-Charged Berserker cannot block.
- **Obsolete symbols deleted:** None (pure addition).

### Slice 5 — Turn-History Discard, `ControlsAtLeast.another`, Composing Cards (13 Cards), & Catalog Freeze
- **Primitives:** P5 (`PlayerTurnHistory::cards_discarded`, `EffectValue::CardsDiscardedThisTurn`, `turn_state::CARDS_DISCARDED`, `Condition::ControlsAtLeast::another`).
- **Cards (13):** Ragged Recluse // Odious Witch, Hungry Ridgewolf, Packsong Pup, Lightning Wolf, Snarling Wolf, Sporeback Wolf, Runebound Wolf, Ascendant Packleader, Flourishing Hunter, Howling Moon, Desperate Farmer // Depraved Harvester, Panicked Bystander // Cackling Culprit, Ulvenwald Oddity // Ulvenwald Behemoth.
- **Surfaces changed:**
  - Native: `managym/state/src/ability.rs`, `managym/src/flow/{turn.rs,zones.rs,statics.rs,layers.rs,resolution.rs}`, `managym/src/state/hash.rs`, `managym/src/agent/{observation_layout.rs,observation_encoder.rs,ability_description.rs}`, `managym/cards/src/vow.rs`, `managym/cards/tests/cards/{vow.rs,observability.rs}`.
  - Fixtures / Python / Academy: rebuild extension, run `uv run python scripts/refresh_academy_fixtures.py` (name-ordered definition IDs shift), run full observability, vocabulary, pinned-pilot, record-coverage, public-API, and Academy smoke checks.
- **Focused test filters:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::) | test(observability::)'`
  - `uv run --extra dev pytest tests/env/test_named_observation_layout.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py tests/test_public_api_contract.py tests/academy/test_learn_setup.py -q`
- **Constructed interaction tests:**
  1. Ragged Recluse transforms at end step after effect discard, cost discard, or Into the Night discard (and does NOT trigger without a discard); Odious Witch attacks to drain 1.
  2. Hungry Ridgewolf and Packsong Pup do NOT count themselves (`another: true` holds even if their subtype is altered or alone on board), DO activate alongside any Wolf or Werewolf (including tokens from Child of the Pack / Howling Moon / Kessig Wolfrider), and Packsong Pup death trigger gains life equal to its LKI power (including `+1/+1` counters).
  3. Ascendant Packleader enters with a `+1/+1` counter iff you already control a MV >= 4 permanent, and grows whenever you cast MV >= 4 spells (such as Ulvenwald Oddity or Avabruck Caretaker).
  4. Flourishing Hunter gains life equal to greatest toughness among *other* creatures (0 when alone, ignores its own 6 toughness); Runebound Wolf counts Wolves + Werewolves; Howling Moon pumps a Wolf/Werewolf at combat and makes a 2/2 Wolf when opponent casts their 2nd spell in a turn.
  5. Desperate Farmer transforms once when two other creatures die simultaneously (CR 701.27f); Panicked Bystander gains 1 life on each friendly death and transforms at end step if total life gained this turn >= 3 (e.g. 3 deaths or Flourishing Hunter + Bystander); Ulvenwald Oddity transforms for `{5}{G}{G}` into Ulvenwald Behemoth granting `+1/+1`, trample, haste to other creatures you control.
- **Obsolete symbols deleted:** None (pure addition).

---

## 4. Cross-Batch Synergies & Interaction Checks

Record these multi-card scenarios in `managym/cards/tests/cards/vow.rs` (placed after per-card tests per `managym/cards/tests/cards/README.md`):

1. **Full Day -> Night -> Day Werewolf Cycle:** Fearful Villager establishes Day -> pass turn with 0 spells -> Untap flips to Night -> Howlpack Piper flips into Wildsong Howler (triggers at Upkeep) + Avabruck Caretaker flips into Hollowhenge Huntmaster + Wolf Strike deals buffed bite damage -> opponent casts 2 spells on their turn -> Howling Moon makes a 2/2 Wolf on spell #2, and next Untap flips back to Day (all Nightbound permanents flip simultaneously without triggering Wildsong Howler).
2. **Into the Night + Ragged Recluse + Pack Triggers:** Cast Into the Night discarding 2 cards -> becomes Night immediately (flipping board werewolves mid-main-phase), draws 3, sets `cards_discarded == 2` -> at end step Ragged Recluse transforms into Odious Witch.
3. **Howlpack Avenger + Ballista Wielder + Volatile Arsonist Damage Chain:** Volatile Arsonist attacks and deals simultaneous damage to own creature + opponent -> Howlpack Avenger triggers on the damaged friendly permanent and redirects damage -> Ballista Wielder pings an opponent's blocker so it can't block.
4. **Howlpack Piper + Ascendant Packleader + Packsong Pup + Flourishing Hunter:** Piper puts Flourishing Hunter (MV 6, 6/6 Wolf Spirit) onto the battlefield from hand, untapping Piper because Hunter is a Wolf, while putting a non-Wolf (e.g. Desperate Farmer) leaves Piper tapped; Hunter gains life from other creatures' greatest toughness, and casting MV >= 4 spells grows Ascendant Packleader.
5. **Privacy, Replay, & Fork Invariants:** Run Concealing Curtains (opponent hand reveal + optional discard) and Voltaic Visionary (exile top + play land/spell) under closed decklists, verifying viewer-safe observations, deterministic replay from recorded Commands, and fork isolation.

---

## 5. Stress States for `card-perf`

Large-board shapes introduced by MTG-577 that could grow superlinearly in payment search, legal-action enumeration, layer evaluation, trigger indexing, or observation encoding — to be measured before/after in `card-perf` via `managym/examples/bench_states.rs`:

1. **Simultaneous Day/Night Flip + Transform Triggers (`daybound-flip`):** N copies (4, 8, 16) of Daybound/Nightbound permanents including **Howlpack Piper**, **Avabruck Caretaker**, and **Child of the Pack** transitioning Day -> Night (via **Into the Night** or Untap turn-based action) and Night -> Day. Stress-tests `sync_daybound_permanents()`, layer-cache invalidation on bulk `turn_over`, `PermanentTransformed` trigger fan-out, and `FactKind::Keyword` observation rows.
2. **Multi-Clause Optional Targeting (`volatile-arsonist`):** **Volatile Arsonist // Dire-Strain Anarchist** attacking into N creatures + N planeswalkers (4, 8, 16) to verify legal target enumeration across 3 independent `up_to(1)` clauses (Creature, Player, Planeswalker) stays linear/bounded rather than cross-product blowup.
3. **Board-Wide Recipient Damage Triggers (`howlpack-avenger`):** 1–4 copies of **Howlpack Avenger** + N friendly creatures (4, 8, 16) taking simultaneous combat or spell damage. Stress-tests `check_recipient_damage_triggers` batch aggregation, trigger ordering offers, and `AnyTarget` placement.
4. **Large-Graveyard Exile Activation (`kessig-wolfrider`):** **Kessig Wolfrider** with N distinct cards (4, 8, 16) in graveyard at priority and during `CostComponent::ExileFromGraveyard` payment choices, checking payment-search calls/states and interchangeable-card folding.
5. **Large-Hand Any-Number Discard (`into-the-night`):** Resolving **Into the Night** with N distinct cards (4, 8, 16) in hand (`SelectCards` with `min: 0, max: CardsInHand`), verifying `SelectCards` action space and continuation encoding stay linear in hand size.
6. **Multi-Color Mana Dork Payment (`blossom-clad-werewolf`):** N copies (4, 8, 16) of **Weaver of Blossoms // Blossom-Clad Werewolf** (each producing 2 mana of any one color) at priority `actions` and `step:cast` to confirm the mana payment solver folds identical 2-mana-of-any-color dorks without exponential blowup.

---

## 6. Invariants & Guardrails

- **Complete offers:** Never cap `SelectCards`, `ExileFromGraveyard`, or multi-clause `TargetClause` legal offers; rely on existing interchangeable-object folding (`flow/interchangeable.rs`).
- **Frozen input versions:** Keep v11 unchanged; only append `player` columns (`is_day`, `is_night`) and `turn_state` column (`cards_discarded`) so saved checkpoints and pinned pilots slice their existing prefixes cleanly.
- **Patch-clean public API:** Only non-breaking addition (`Turn.day_night: str | None`) in `managym/__init__.pyi`, recorded with `uv run python scripts/public_api.py record`.
- **Viewer privacy & determinism:** No hidden-zone leakage in `Reveal` + `SelectCards` (Revealing Eye), `LookAndSelect` (Wildsong Howler), or `ExiledCardPlayed` (Voltaic Visionary); `GameState::day_night`, `TurnState::previous_turn_active_spells`, and `PlayerTurnHistory::cards_discarded` all participate in `state/hash.rs`.
- **Clean tree on step exit:** Commit `scratch/plan.md` before finishing this step.
