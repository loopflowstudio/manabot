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

### Slice 1 — Day/Night + 13 core cards — built (`c492e283b` + surfaces commit)
Engine in `managym/src/flow/day_night.rs` (`TurnState::day_night`/`previous_turn_spells`, untap check, `sync_day_night` at stabilization, enter-transformed at night, transform lock); player columns 76–77 `is_day`/`is_night`; daybound/nightbound keyword facts via `KeywordData::open_keywords`; `day_night` on observation JSON, experience protocol, Python `Turn`, LLM text, Academy turn line. Choices recorded in `scratch/questions.md`. Not yet covered by tests: Volatile Arsonist targeting, Riphook block restriction, Blossom-Clad two-mana output, Oakshade flash surcharge (all composed from existing primitives). Slice 2 should emit `PermanentTransformed` from `turn_over_permanent` (the shared path of `transform_permanent` and `sync_day_night`).

### Slice 2 — Transform triggers + Howlpack Piper, Concealing Curtains — built (`87924d6b9`, tests fixed `91c3aad3c`)
NOTE: Into the Night's discard is `Move(Selected, Graveyard)` from hand, which the engine commits as a discard, so Slice 5's discard count will see it. Activation tests in five-color fixtures need `spend_colorless` after `activate`, and constructed positions show single-target choices (`target_opponent`).

### Slice 3 — Recipient damage trigger + Ill-Tempered Loner, Ballista Watcher — built (`7a32c840e`)
`GameEvent::PermanentDealtDamage { object, amount, combat }` aggregated per damaged permanent in `check_recipient_damage_triggers` (before SBAs, so a lethally damaged Loner still triggers); `TriggerCondition::IsDealtDamage { subject, kind }`; `EffectFrame::damaged` set from committed `ProposedDamageTarget::Object` members in `EventBinding::Damage`, read by `ObjectSelector::DamagedThisWay` (separate from `this_way`, which mill/discard own). Tests: `ill_tempered_loner_triggers_once_for_simultaneous_damage`, `howlpack_avenger_triggers_for_each_damaged_permanent`, `ballista_wielder_keeps_a_damaged_creature_from_blocking`. Not covered: prevented-damage zero-trigger case (follows from `committed`). New tokens need the Slice 5 catalog freeze (pinned pilot / vocabulary Python checks after the extension rebuild).

### Slice 4 — Graveyard-exile cost + linked-exile play trigger + Kessig Wolfrider, Voltaic Visionary — built (`b31998130`)
`ActivatedAbilityDefinition::exile_from_graveyard: Option<GraveyardExileCost { predicate, count: u8 }>` → `CostComponent::ExileFromGraveyard { predicate, remaining }` (offer gate in `priority_actions`, candidates exclude the source, sorted by definition so copies fold; each exile commits and requires the remaining mana payable). `GameEvent::ExiledCardPlayed { player, exiled }` (trigger-only) from `play_land` and `commit_spell_payment` when the card leaves exile; `TriggerCondition::PlaysExiledWithThis { who }` matches via `Game::exiled_with_this` (exact source object + printed ability set; acquired/granted copies of the trigger are not matched — no card needs it). `token.wolf_3_2_r` added. Tests: `kessig_wolfrider_exiles_three_graveyard_cards_for_a_wolf`, `voltaic_visionary_transforms_when_its_exiled_card_is_played`, `voltaic_visionary_after_a_flicker_is_not_linked_to_its_exiled_card`. Not covered: large-graveyard search benchmark (Slice 5 / CI budget).

### Slice 5 — Turn-history discards + 13 composing cards — built (`6a835fedf`, `except` rework `fc78687f3`)
`PlayerTurnHistory::cards_discarded` (counted in `commit_zone_move` for every discard, Into the Night's included) → `turn_state[16] cards_discarded`, `EffectValue::CardsDiscardedThisTurn`, LLM text, Python, protocol schemas, Academy types. "Another Wolf or Werewolf" composes as `Condition::compare(each_other_you_control(..).count(), Ge, 1)` (Each's `except: This`, per steer 8e1ae467), so no `ControlsAtLeast` field. `Game::card_capture` boxed to stay under the 5248-byte `Game` ceiling. 13 cards with directed tests in `cards/tests/cards/vow.rs`. Catalog freeze moved to Slice 6 (after the remaining engine changes).

### Slice 6 — Transform cause, DayNightChanged, steer tests: built (abecb1131, 40888f434)
`TransformCause` + `Game::can_transform`; `GameEvent::DayNightChanged { from, to }` with `TriggerCondition::DayNightChanges`; Academy `day_night` tell; the five steer tests in vow.rs/engine_events.rs.

### Slice 7 — Catalog freeze: done (registered `damaged` execution field, public API record, fixtures b80f7a48d)
Python checks pass (pinned pilot, record vocabulary/coverage, named layout, public API, text observation); tour written.

### Slices 8–10 — first concept review (540a6e887) fixes: built (`2c77a2d7a`..`59ca0e4e6`, `05f3ee818`, fixtures `513807bd3`)
Sync at stabilization, night entry face, wire values, Arsonist batch, reserved
graveyard exiles, linked pair by firing set, `DecisionContext.day_night`.

### Slices 11–13 — second concept review (2915ccbb4) fixes and synergies: built
Rules timing `c5861a5fe`; shared graveyard reservations and memory-row
day/night flags `5d2aa410d`, `03a539b43`; keyword catalog `c28615fd0`;
fixtures `2ef43a672`; §4 scenarios 1–4 `92955420e` (vow root 56 pass, debug).
§4 scenario 5 is covered by the review's closed-deck Curtains/Visionary controls.

### Slices 14–17 — third concept review (3075a2ebf) R1–R8 and release check: built
Transform/day-night rules `69492f6eb`; forage+delve, day/night capture
history, memory interning `f81741ce8`, `ca6d7f303`, `5085c01b1`;
graveyard-exile mana abilities `38c575e6d`; extension rebuilt, fixtures
`feaca97d8`; release-check suites passed (full suites to CI).

### Slice 18 — one payer for graveyard-exile mana (old F1–F3): built (`0b0415cb4`)
Engine lib 608 pass (debug). Slice 18b (Food feeding delve) dropped; see R2.

### Slices 19–20c — fourth review (e7b0cffd2) R1, R3–R9 and release check: built
R1/R6–R9 `21cad2c6d`; R3 payer allocation (`Obligation::Delve`, forage as
`Exile`) `4747d6a83`; R4/R5 coupled withholding and post-exile output
pricing `e9fc4f998`. Release check (20c, debug): engine lib 614, vow 61,
blb 77, tdm 21; extension rebuilt; public API and pinned pilot pass;
Academy fixture refresh changed only match ids/frame hashes (discarded).
R2 deferred (below).

## Fifth concept review of eab0f64ce (`scratch/concept-review.html`, 0f9459f78)

Passing controls: day/night designation, cast count, Piper/Caretaker
turning together, copied spells not counted, history; Arsonist/Loner/
Avenger/Wielder recipients; Ridgewolf/Pup self-exclusion; closed-deck
Curtains/Visionary; Wolfrider manual/auto mana with exact receipt and
restored Command parity; standalone two-card mana activation restore;
public designation in Play, replay, LLM text, v11 flags, archive rows;
debug engine/rules/conformance/scenarios/VOW/catalog/observability, pinned
pilot, Academy schema, public API, demo prefixes and navigation positions.

"Ogre" = test-fixture Gray Ogre with a synthetic graveyard-exiling mana
ability; no installed card has one.

- **F1 Outer reservations while producing mana.** Wolfrider + two Forests +
  Ogre (red if ≥2 graveyard cards remain after its own exile): with 4–5
  graveyard cards Wolfrider is not offered (6 offers it); pre-floating the
  Ogre's red recovers it. Same cutoff for Feed the Cycle. Targets
  `CoupledSearch::visit`/`after`, `graveyard_exile_choice_payable`,
  `payable_after_forage`.
- **F2 Copy question before the night face.** Daybound entrant with a
  (synthetic) optional `EntersAsCopy`: by day the copy prompt appears; at
  night Fearsome Werewolf enters with no prompt. `zone_move_proposal` sets
  the back face before `entry_question` reads the copy effect (CR
  616.1c before 616.1d). Fix: face decision as a `member_question`
  replacement, re-evaluated after each replacement.
- **F3 Zone readers ignore the announced position.** Think Twice flashback
  + Forest + Ogre (two blue if graveyard holds a card): with only Hill Giant
  beside it, the cast is offered and completes; the graveyard is empty
  after the exile, so it should not be. `reserved_graveyard_cards` hides the
  spell from candidates while the output still reads it.
- **F4 Bargain ignores cost permissions (pre-existing on main).** Teval +
  Howling Moon + one Plains + Hill Giant in graveyard, Archon's Glory with a
  fixture {1}{W}: bargain not offered (two Plains offers it).
  `play.rs::can_pay_cast_with_targets`' bargain branch returns through
  `can_pay_mana_and_life` before `spell_help`; main has the same branch.
- **F5 Nested mana prompt names the spell.** Bolt announced, Ogre with a
  two-card exile cost mid-payment, restore after the first pick: context
  shows Bolt's source/cost/target with the Ogre's pick under paid.
  `decision_context_from_frames` lets the announcement outrank
  `MANA_UPFRONT`.
- **F6 Consolidate graveyard reservations.** `PaymentModel::reserve_cards`,
  `help::withdraw_card`, `coupled::withhold` subtract the same ids at
  different times; `ManaActivation` stores empty candidate lists for
  ordinary sources. Also: duplicate intro comment on `arsonist_attack`,
  stale CR 712.14 citation on `battlefield_entry_face`.

**Disposition (mark for ship-review): advance; all six deferred.** Every
VOW card's promised behavior passed the review's controls and the Slice 20c
release check. F1, F3 and F5 need a graveyard-exiling mana ability, which
no installed card has; F2 needs a daybound card with its own copy-entry
replacement, which none has; F4 is main's bargain branch. F1/F3/F6 are the
reviewer's own recommendation — "Model announcement, the mana-ability
window, and ordered payment once for offers and execution" — i.e. the
cast-sequence Task already deferred as R2, and five review rounds of
spot-fixes to the payer have each surfaced the next ordering case.
Alternatives passed over: (a) another spot-fix pass for F1/F2/F4/F5 here
(F4 and F2 are small, but the payer fixes would repeat the non-converging
pattern); (b) retract graveyard-exiling mana abilities (Slices 16/18) to
shrink the system — reversible but large, and CR 605.1a makes them mana
abilities.

## Deferred findings
- **Cast sequence ownership (R2, review F1, F3, F5, F6).** New Task: the
  announcing operation owns the spell's stack appearance and origin (CR
  601.2a; keep cast-from zone and Visionary links), the mana-ability window
  precedes cost payment, and cost payment follows actual zone transitions in
  a legal order (CR 601.2g–h, 602.2b, 605.3a, 111.8, 702.66), shared by
  search and live play. Reproductions: Teval + Mountain + Thrill + Hill
  Giant (should cast); Feed the Cycle + one Swamp + nontoken Food, empty
  graveyard (should cast; token and exile-redirected sacrifice must not
  delve); Thrill + Ogre exiling the discarded card (must not); F1 four-card
  Wolfrider and Feed positions (should offer, inline and pre-floated); F3
  Think Twice flashback (should not). Fold F6's one reservation
  representation and F5's active-frame decision context (source/cost/picks
  from the active mana frame, enclosing spell kept as caller; both viewers,
  across a snapshot) into it. Keep tap-then-sacrifice (waterbend test),
  token disappearance, redirected sacrifices; exercise saved Commands,
  viewer frames, triggers and fork witnesses before changing move timing.
  Prior art: Phase composite regression T3, Forge CostExile, XMage
  DelveTest.
- **Copy before night face (F2).** Small Task: move the entering-face
  choice into `member_question` at CR 616.1d precedence after copy
  (616.1c), re-evaluate after each replacement; test choose-Ogre,
  decline-→-Fearsome-Werewolf with zero transforms, counter-granted
  daybound, native restore at the copy prompt. Forge orders copy before
  transform. Also fix the stale CR 712.14 citation on
  `battlefield_entry_face` and the duplicate `arsonist_attack` comment.
- **Bargain cost permissions (F4, pre-existing on main).** Bug Task: pass
  the proposed sacrifice with the ordinary cast's `spell_help` permissions
  and casting reservation in `can_pay_cast_with_targets`; reproduce with
  Teval + Howling Moon + Plains + Hill Giant in graveyard.
- Section 5 records the card-perf measurements and the scope for engine-measure.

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

### Card-perf result · 2026-12-02

**Route to `optimize`.** Both curated workloads exceeded the 2% instruction
threshold with identical behavior. Apple M4 Max, arm64 macOS, rustc 1.98.1.
The base was the last merged local main, `1549f0bed`. The candidate engine was
`e51fd087c`. Both used locked release builds with default features and identical
benchmark sources. One complete run per executable per revision, with
`/usr/bin/time -l` around the executable only.

| Curated benchmark | Base instructions | Candidate instructions | Change | Behavior matched on both revisions |
|---|---:|---:|---:|---|
| `bench_steps` | 36,831,988,501 | 38,108,805,073 | +3.47% | 512 games, 119,453 steps, zero caps, digest `9897414478134187774` |
| `bench_search` | 636,619,943,744 | 677,849,078,920 | +6.48% | 40 decisions per seed, zero caps, identical action counts and full score digests |

Search seeds 1, 2 and 3 ran 6,208, 7,424 and 6,976 simulations respectively.
Their integer digests were `16432375288198849020`, `12945150739141146268` and
`200128212830785895`.

The new recipes are at `ea1ac6603`. Each triple below is for N = 4, 8, 16.
Instructions cover the named operation, including any trivial decisions the
engine skips. A temporary copy of the release harness read macOS
`proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately around the operation
and took the median of the harness's three samples. Setup, checkpoint traversal,
fork preparation and digest serialization are outside those counts. Allocation
and payment counters came from the harness itself.

| Position and operation | Retired instructions at 4 / 8 / 16 | Work or choices at 4 / 8 / 16 |
|---|---|---|
| Daybound pack, resolve Into the Night | 264,203 / 397,198 / 802,064 | 8 / 24 / 96 trigger sources examined for 2 / 3 / 6 Piper triggers. The matched triggers equal the Piper count, while examinations equal N times that count. |
| Same spell over Gray Ogres | 170,383 / 184,560 / 214,979 | Zero transform trigger sources at every size. |
| Fearful Villager enters at night | 193,131 / 291,276 / 538,382 | Over Ogres the same entry used 147,779 / 164,468 / 193,599. The step includes the entry layer probe. |
| Next untap returns the pack to day | 283,012 / 474,869 / 932,544 | Over Ogres plus the Villager, 159,651 / 179,412 / 227,388. All back faces returned to front. |
| Volatile Arsonist attacks | 102,653 / 154,118 / 260,434 | Sequential creature, player and planeswalker prompts offered N+2, 3 and N+1 choices, including decline. |
| Pyroclasm hits Howlpack Avenger and N Hill Giants | 197,503 / 310,829 / 552,660 | 5 / 9 / 17 examined, matched and offered for ordering. |
| N blockers damage one Ill-Tempered Loner | 148,792 / 191,184 / 312,803 | The final damage assignment matched one trigger at every size. |
| Activate Kessig Wolfrider | 166,201 / 289,096 / 631,613 | 28 / 56 / 112 payment calls and 20 / 40 / 80 states. The three successive prompts exposed N, N−1 and N−2 cards. |
| Select Wolfrider's first exile | 176,172 / 329,634 / 758,386 | 18 / 42 / 90 calls and 12 / 28 / 60 states. Instructions rose 2.30× from 8 to 16. |
| Resolve Into the Night with N hand cards | 156,600 / 176,232 / 220,226 | 5 / 9 / 17 discard-or-finish choices. Encoding this decision used 282,215 / 332,450 / 435,884 instructions. |
| Blossom-Clad Werewolves, cold priority actions | 80,123 / 183,333 / 406,991 | 15 / 27 / 51 calls and 10 / 18 / 34 states for two priority offers. |
| Activate a Werewolf while paying for Grim Tutor | 354,183 / 730,939 / 1,788,638 | 66 / 126 / 246 calls and 43 / 83 / 163 states. At 32 Werewolves the same step took 4,951,042 instructions. |

The bounded search layer runs four simulations per root offer and at most
four playout steps. At Wolfrider's first exile it used 288 / 1,740 / 7,364
payment calls (192 / 1,188 / 5,004 states) across 16 / 32 / 64 simulations.
At Blossom-Clad's payment it used 1,780 / 8,924 / 36,788 calls
(1,168 / 5,912 / 24,448 states) across 20 / 36 / 68 simulations. Both the
number of simulations and work per simulation grew.

Two controls bound the graveyard-mana review finding. With three daytime
Weavers, Grim Tutor and N distinct graveyard cards, cold priority stayed at
14 calls, 10 states and 97 allocations. Giving the three producers fixture
costs that each exile one card (any, creature, land respectively) yielded
20 calls, 13 states and 138 / 139 / 142 allocations. The median instructions
were 71,884 / 73,866 / 77,256 ordinary and 104,949 / 111,130 / 140,339
with costs. These fixed-producer fixtures do not establish a bound as producer
count grows. On the existing `paradise-druid-taps` cold priority control,
ordinary mana abilities used 2,160 / 4,500 / 11,636 allocations on base and
2,238 / 4,792 / 12,788 on candidate. Offer counts and payment witnesses
matched. These whole-operation totals do not attribute individual allocations.

Reproduce the catalog rows from the repository root.

```sh
cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- \
  daybound-flip daybound-control volatile-arsonist howlpack-avenger loner-blocked \
  kessig-wolfrider into-the-night blossom-clad-werewolf --sizes 4,8,16 \
  --layers actions,step:resolve,step:choice,step:activate,step:cast,step:attack,observe --allocations
```

The digest was `1f8bb3bc51ebafd8f63e9120f4779d3acdc98c06e915ff702c5b5856d1532d42`
in both the allocation and instruction runs.
For `kessig-wolfrider blossom-clad-werewolf --sizes 4,8,16 --layers search`
the digest was `1aa14fd4a903d7d5bb268deba8dd2caea4c998931f7df73014bdc49c4659b919`.

**Scope for engine-measure.** Profile the branch delta in `bench_steps` and
`bench_search`, the dusk transition in `daybound-flip`, and the payment
decisions in `kessig-wolfrider` and `blossom-clad-werewolf`, including their
bounded search replies. Use the existing controls to distinguish work added
by this branch. Pre-existing global payment and layer costs belong in
engine-performance Tasks.


### Engine-measure · 2026-12-02

The paired release run used the card-perf base `1549f0bed` and candidate
`d21a31042` on the same M4 Max. Since the card-perf candidate, only the
stress harness and notes had changed. Both arms used CI's locked, default-feature
build. Each measurement below is one complete executable under
`/usr/bin/time -l`, separate from sampling and compilation.

| Workload | Base wall | Candidate wall | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|---:|---:|
| 512 curated games | 3.67 s | 3.24 s | 36,808,098,125 | 38,079,382,964 | +3.45% |
| Curated Search-64 | 68.01 s | 44.23 s | 636,546,313,068 | 677,613,069,819 | +6.45% |

Wall time varied with host load. Both arms reproduced all 119,453 steps,
the step digest, and every per-seed action count and simulation count, with
zero caps. The full score digests matched on seeds 1 through 3. The eight-state allocation
command and the two-state bounded search reproduced their respective digests
`1f8bb3bc…d1532d42` and `1aa14fd4…659b919`.

- Seed 1  `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45`
- Seed 2  `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2`
- Seed 3  `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c`

#### What the profiles isolated

- **Day/night in the curated decks.** Separate macOS `sample` runs followed
  the default executables to exit, at 1 ms for steps and 2 ms for search.
  Of the candidate's 5,359 step and 19,757 search samples under `main`,
  308 and 1,850 included `sync_day_night`. Of those, 299 and 1,809 included
  `layer_board` below it. On the base, `layer_board` already appeared in
  296/3,161 step and 5,356/26,611 search samples. A temporary release build
  returning `false` from reconciliation on these bound-free decks reproduced
  both behaviors at 38,044,252,786 and 676,224,565,658 instructions. That
  removed only 0.09% and 0.20% of candidate work. Other consumers still need
  the board. Leave the reconciliation boundaries and effective-keyword checks
  in place.
- **Dusk.** The operation is the last priority pass before Into the Night
  resolves. At 4/8/16 permanents, sourcing the transform events took
  0.96/2.50/10.71 µs and matching them took 0.75/1.46/4.42 µs. Turning
  the permanents over took 0.25/0.46/0.96 µs. There were two layer board
  builds at each size. The trigger index supplied 8/24/96 source snapshots
  for 2/3/6 self triggers. The Ogre control supplied zero. These are
  inclusive function timers from the second of three bounded harness samples
  in a temporary release build with the benchmark feature. Only
  `PermanentTransformed` events entered the two trigger timers.
- **Wolfrider.** Stepping the first exile enumerated eligible cards twice.
  At 4/8/16 graveyard cards it called `graveyard_exile_choice_payable`
  7/15/31 times, building 7/15/31 payment models. Those checks occupied
  9.9/21.1/51.6 µs of the 10.5/22.3/54.2 µs spent enumerating cards.
  The bounded search at those roots made 224/1,108/4,892 candidate checks.
  At 16 cards they took 4.75 ms of the 5.14 ms spent enumerating cards.
  The 1 ms CPU sampler caught eight search stacks, two directly under this
  check. Use the scoped measurements for the short steps.
- **Blossom-Clad Werewolf.** The 1 ms profile caught 23/33 search stacks
  in payment planning, 20 in `mana_choice_actions`. At 16 producers,
  one activation prompted one color decision and reached `cached_plan`
  seven times. The bounded search reached the color decision 166 times
  and the planner 1,148 times. The committed recipe sets night directly.
  Its queued transform events still name every producer when the payment
  opens. In a diagnostic fixture, matching those committed events before
  refreshing priority let native folding operate on the settled board.
  Search then used 8/8/8 simulations and 440/908/1,844 payment calls,
  versus 20/36/68 simulations and 1,780/8,924/36,788 calls with the events
  pending. Keep the two positions distinct when citing search growth.
- **Producer control.** On the base, a temporary Paradise Druid with its
  untapped static removed and Blossom-Clad's two-mana output paying for
  Grim Tutor took 315,262/596,238/1,480,131 instructions to activate during
  payment. Both revisions expanded 34/66/130 payment states with identical
  ordered first witnesses on that control. The 2.48× base growth from
  8 to 16 already occurs without any VOW logic. General search over
  same-color outputs belongs to `engine-performance`. The branch also adds
  a distinct cost here. Bracketing construction of empty graveyard-exile
  candidate storage with the allocation counter found 7/15/31 allocations
  per Blossom-Clad activation and 410/2,243/10,156 across the corresponding
  original search replies. The producers have no graveyard-exile cost.

- **Curated payment-source construction.** Both step runs built 324,675 source
  lists. Both search runs built 9,398,575. Sampling retired instructions
  inside the same functions on both builds put the increase in
  `payment_sources` at about 2,180 instructions per list for steps and
  2,260 for search. The diagnostic sampled about one call in 32 by invocation
  number, subtracting the empty pair of counter reads. Regions include their
  children. In a separate default-feature build, putting the activated-ability
  enumeration back beside fixed-source enumeration let both use the same tap
  eligibility and prohibition result. That
  build retired 37,452,299,552 step and 657,905,206,881 search instructions,
  down 1.65% and 2.91% from the candidate, with identical behavior. This
  accounts for about half the measured instruction regression.
- **Untap cache invalidation.** The matched call counters found 248,465
  base versus 263,781 candidate board builds during steps and 7,010,545
  versus 7,434,192 during search. A separate diagnostic consumed
  `previous_turn_spells` without invalidating derived state for that write.
  It reproduced the digests at 38,107,086,205 and 677,892,522,830
  instructions. Both totals were within 0.08% of the unmodified candidate.

#### Optimization slices

1. **Built (`b26bb0d40`).** Fixed taps and activated mana abilities share one eligibility check per permanent. Curated steps retired 1.70% fewer instructions and search 2.86% fewer.
2. **Built (`4778c6c1d`).** Only a positive exile cost stores candidates. Blossom-Clad activation saved 7/15/31 allocations at 4/8/16 producers.
3. **Built (`fe7775796`).** Each Wolfrider exile offer shares one payment model and ordered candidate list. The first pick built 2 models at all three sizes and retired 16.9% and 23.8% fewer instructions at 8 and 16 cards.
4. **Built (`1c988ac79`).** Dusk examines 2/3/6 sources for its 2/3/6 Howler triggers. Resolving Into the Night at 16 permanents retired 27.9% fewer instructions.

For each slice compare both curated digests, per-seed search scores, cap hits
and the complete affected stress rows against the pre-slice run. Retain exact
first payment witnesses and the full harness digest for identical inputs.
Run the affected debug cache/oracle tests and the `bench_states` debug example
tests. Keep native trivial skipping, all strategic choices, and the observation
capacities fixed throughout. Reprofile a remaining curated regression after
the measured changes land. General layer evaluation and color-payment search
remain follow-ups for `engine-performance`.

#### Payment-source results · 2026-12-02

One paired release run on the synced base `ea3efa796` and `b26bb0d40`.
The default-feature executables retired 38,326,787,237 → 37,675,474,849
instructions for steps and 686,616,101,954 → 666,980,879,698 for search.
Both reproduced the 512-game step digest, all three full score digests above,
the per-decision action counts and simulation counts, with zero cap hits.

With `--features benchmark`, the `kessig-wolfrider blossom-clad-werewolf
--sizes 4,8,16 --layers actions,step:resolve,step:choice,step:activate,step:cast,search
--allocations` run retired 1,065,048,616 → 1,054,413,972 instructions for
the whole process. All 45 rows matched, including work counters, first
payment witnesses, allocation counts and bytes. Both arms produced digest
`b8f1395f36f09b3f0834e2897f16af313fdd98bef889464d2777901333eefab1`.
Blossom-Clad activation still allocated 561/853/1,436 times at 4/8/16
producers. Slice 2 targets the empty exile lists within those totals.

The debug payment-cache oracle and the mixed fixed-tap, exile and sacrifice
payment test passed. All three `bench_states` debug self-tests passed after
`70f88e2e5` updated the deathtouch assertion to use the keyword query.

#### Exile candidate allocation results · 2026-12-02

One paired release run on `2be4e1a06` and `4778c6c1d`, using the same
sizes, layers and features as the payment-source comparison. The allocation
counter measured these Blossom-Clad Werewolf payment decisions.

| Producers | Activation allocations, before → after | Bounded search allocations, before → after |
|---:|---:|---:|
| 4 | 561 → 554 | 19,250 → 18,840 |
| 8 | 853 → 838 | 67,535 → 65,292 |
| 16 | 1,436 → 1,405 | 248,344 → 238,188 |

Every removed allocation accounted for 40 bytes. The combined harness
retired 1,052,924,277 → 1,050,997,726 instructions (−0.18%). Blossom-Clad
alone with `--layers step:activate,search` retired 570,496,009 → 568,048,185
(−0.43%), including fixture setup. Across all 45 combined rows the work
counters, first payment witnesses and harness digest matched the previous
slice. All 27 Wolfrider rows also matched on allocations and bytes.

Curated steps retired 37,796,776,877 → 37,878,909,361 instructions (+0.22%)
and Search-64 retired 668,052,803,667 → 668,455,129,727 (+0.06%). Both
arms matched on the 119,453 steps, every per-seed score digest, action
count and simulation count, and zero curated cap hits. The measured gain
was specific to the Blossom-Clad workload.

Debug checks passed for nested graveyard costs, zero and insufficient
exile costs, coupled payments, restricted mana funding a filter, cached
payment witnesses and all three `bench_states` self-tests.

#### Wolfrider exile offers · 2026-12-02

Compared `91841cad6` with `fe7775796`. Taking the first card checks its
legality and enumerates the next offer. The benchmark now counts model
constructions. The earlier profile counted 7/15/31 at these sizes.

| Graveyard cards | Models for first step | First-step allocations | First-step retired instructions | First-exile search retired instructions |
|---:|---:|---:|---:|---:|
| 4 | 7 → 2 | 235 → 211 | 193,380 → 174,778 | 13,590,309 → 13,037,507 |
| 8 | 15 → 2 | 493 → 414 | 324,723 → 269,829 | 35,364,813 → 31,355,508 |
| 16 | 31 → 2 | 1,030 → 824 | 674,097 → 513,991 | 116,440,397 → 92,922,634 |

The instruction columns are medians of three samples from the same temporary
`bench_states` driver linked against each release engine. It read macOS
`ri_instructions` immediately around the operation. Both runs matched the
`step:choice,search` digest
`3551706344a4165a94d39d464e382ba1149bca24ab38a119b3b5ff7d84e561a2`.
Whole-process instruction counts for those layers, including setup, rose
10.47% at size 8 and fell 14.03% at size 16.

The combined 45-row Wolfrider and Blossom-Clad allocation run retired
1,018,907,051 → 949,152,637 instructions (−6.85%). Every previous work
counter and payment-witness digest matched in every row. Both arms produced
`b8f1395f36f09b3f0834e2897f16af313fdd98bef889464d2777901333eefab1`,
covering ordered offers, states and search scores. Each size offered N, N−1
and N−2 picks. The 512-game curated run retired 37,821,596,943 →
37,801,922,307 instructions. Search-64 retired 667,787,544,716 →
667,688,873,690. Both reproduced their digests, action counts, simulation
counts and zero curated cap hits.

Debug checks passed for the first witness with each card reserved, cached
tap selections, nested graveyard payments, coupled affordability and mana
output, and Wolfrider's three-card simultaneous exile. All three
`bench_states` debug self-tests passed.

#### Dusk transform listeners · 2026-12-02

Compared the engine at `b6d7dabd5` with `1c988ac79`. The last pass targeted
Wolfrider exile payments. This pass changed the trigger index. It retains
sources with functioning triggers, looks up the transformed object's own
entry, and includes every source that can observe another transform in
object order.

| Permanents | Sources examined | Howler triggers | Dusk allocations | Dusk retired instructions |
|---:|---:|---:|---:|---:|
| 4 | 8 → 2 | 2 | 324 → 272 | 261,307 → 244,565 |
| 8 | 24 → 3 | 3 | 556 → 382 | 401,432 → 348,366 |
| 16 | 96 → 6 | 6 | 1,350 → 603 | 818,831 → 590,325 |

The Ogre boards examined zero sources and fired zero triggers at all
three sizes. Instruction counts are the median of three readings around
the final priority pass that resolves Into the Night. The release
`bench_states daybound-flip daybound-control --sizes 4,8,16 --layers
actions,step:resolve,step:cast,observe,search --allocations` run matched
the ordered behavior digest
`3e70488a0ccc9935daadb4dda8c986420b723d95e4a1ae063d25aa032431ea70`.
Across all 114 rows, trigger occurrences, outputs, payment witnesses and
all work counters except sources examined matched.

The pre-slice default-feature curated runs are the retained `fe7775796`
results above. Steps retired 37,801,922,307 → 37,335,158,733 instructions
(−1.23%). Search-64 retired 667,688,873,690 → 651,428,127,947 (−2.44%).
Both matched the 119,453-step digest, each seed's score digest, action
counts and simulation count, and zero cap hits.

A temporary driver recorded the action index at each decision from casting
Into the Night through the untap that restored day. Replaying those 147
indices across the three pack and three Ogre boards matched the complete
trace byte for byte, including offers, state digests, face names, transform
counts, ordered event ledgers and waiting trigger identities. Fourteen
decisions had a trigger placement in progress. Both traces had SHA-256
`4f03149b8f2a0d9cc540e9eadc812563de04dafe00ab28ee9a66720108cc92da`.

Debug checks passed for a Howler granted an ability that watches other
transformations, a renamed Piper, dusk and dawn within one ability, and
the full Werewolf cycle. Layer and payment cache checks, delayed untap,
mana tap, mana-trigger keyword changes and simultaneous departures passed,
as did all four `bench_states` self-tests.

#### Performance review, pass 1 · 2026-12-02

**Iterate on the cost of entering at night.** The preceding pass removed
the scan of unrelated transform listeners at dusk. All four planned changes
are built. The earlier passes had no final comparison with synced main and
stopped the daybound pack at 16 permanents.

On the same M4 Max with rustc 1.98.1, both revisions had identical curated
benchmark sources. Each had a fresh, separate `cargo build --release --locked`
with default features. Each timing is one full executable under
`/usr/bin/time -l`. CPU sampling ran separately.

| Workload | Synced main `b593967e8` | Candidate `bdd511350` | Instruction change | Wall time, base → candidate |
|---|---:|---:|---:|---:|
| 512 curated games | 36,871,187,344 | 37,333,780,341 | +1.25% | 2.83 → 2.73 s |
| Curated Search-64 | 641,765,540,279 | 651,661,187,074 | +1.54% | 41.85 → 79.69 s |

Against the **VOW branch before optimization** (`ea3efa796`, retained
readings above), the candidate used 2.59% fewer instructions for steps and
5.09% fewer for search. Host contention limits the wall-time comparison.
Both arms reproduced all 119,453 steps, digest `9897414478134187774`,
the three full score digests above, all 120 action counts, 6,208 / 7,424 /
6,976 simulations and zero cap hits.

Separate 2 ms CPU profiles reproduced the timed outputs. Layer evaluation
accounted for 19.76% of base and 19.72% of candidate Search-64 samples.
The candidate had 2,848 of 2,933 reconciliation samples in `layer_board`
during search and 101 of 111 during steps. The earlier bypass experiment
saved at most 0.20% on these decks. The samples do not isolate a cause for
the remaining curated difference. On the Paradise Druid control the
candidate added three allocations per cold priority enumeration at **each**
size (4/8/16), with matching offer counts and first payment witnesses. The
growing excess previously seen on that control is gone. Its full harness
digest differed between main and VOW. Both VOW revisions reproduced
`9ccbebc8e40c74aeaa059aaa13fd50afda4875692b074d83541573c2f023dcf7`
across the optimization.

**Night entry on the daybound pack.** Median retired instructions around
the final priority pass, three samples per cell. Both entrants cost
`{2}{R}` and resolved on the same night-side pack. Each size examined
the same trigger sources in both cases and fired zero entry triggers.

| Entrant | 4 permanents | 8 | 16 | 32 | Layer boards built per entry |
|---|---:|---:|---:|---:|---:|
| Fearful Villager | 189,108 | 299,551 | 553,503 | 1,437,027 | 2 |
| Gray Ogre | 134,494 | 198,986 | 349,312 | 824,346 | 1 |

The Villager's entry grew 2.60× from 16 to 32. `Game::entry_keywords`
installs the entrant on a cloned game and evaluates the prospective board
to read daybound. At 32 permanents the two entrants differed by 612,681
instructions. The different cards make this a diagnostic comparison. A
speedup requires a before/after measurement with Fearful Villager in both
arms.

Two controls bound the remaining work. Keeping the same Pipers and
replacing Caretakers and Children with Fearful Villagers and Oakshade
Stalkers removed the back faces' board-wide grants. At 16 → 32 permanents
dawn then took 381,295 → 642,752 instructions, against 960,011 → 2,449,618
on the original pack. Blossom-Clad payment still took 1,806,024 →
5,018,080 instructions at 16 → 32 producers. General layer evaluation and
same-color payment search remain follow-ups for `engine-performance`.

**Behavior checks.** All 246 rows of the eight-shape allocation run matched
synced pre-optimization VOW on outputs, trigger counts and first payment
witnesses. Both arms produced
`4c35ddfbd537c3c1289d060b89c4083b40798bcdb2a9b77b25d9e42c8e9d52a5`.
The candidate reproduced the 45-row payment and 114-row dusk digests above.
The retained before/after 147-decision traces were byte-identical. All
62 VOW debug tests, four benchmark self-tests, two payment-cache witnesses
and the stale-layer-board invariant passed.

#### Night entry at `0cd305f91` · 2026-12-02

Fearful Villager now needs one layer board to enter on the night-side pack.
The front card, both battlefields, the command zones, the pending entry and
the effect records determine whether the printed keyword suffices. Debug
builds check each shortcut against the full prospective board. The new
Concealing Curtains test exercises a daybound grant on the entrant itself.

Median retired instructions for the final priority pass on the same
`daybound-flip` recipe, three samples per size. The before column comes
from the preceding review's Villager run on `bdd511350`.

| Pack size | Before | After | Reduction |
|---:|---:|---:|---:|
| 4 | 189,108 | 136,389 | 27.9% |
| 8 | 299,551 | 201,014 | 32.9% |
| 16 | 553,503 | 351,354 | 36.5% |
| 32 | 1,437,027 | 830,336 | 42.2% |

Each entry built one board instead of two. Doubling the pack from 16 to
32 still cost 2.36×. The preceding review measured 2.36× for Gray Ogre
on that same pack. General layer scaling remains with engine-performance.
At 16 permanents the entry used 210 allocations (52,528 bytes), down from
327 (81,650 bytes).

All 19 night-related VOW tests passed. The 147-decision replay was
byte-identical (SHA-256 `4f03149b8f2a0d9cc540e9eadc812563de04dafe00ab28ee9a66720108cc92da`).
The 114-row pack and Ogre run reproduced its digest, outputs, trigger
counts and first payment witnesses. The pack run through 32 permanents
also matched across all 28 rows.
The stale-layer-board check, both payment-cache witnesses and all four
debug `bench_states` self-tests passed.

The default-feature release executables reproduced all 119,453 curated
steps and all three Search-64 score digests, action counts, simulation
counts and zero cap hits. Against the retained pre-edit release above,
steps retired 37,333,780,341 → 37,475,205,509 instructions (+0.38%) and
Search-64 retired 651,661,187,074 → 652,007,126,557 (+0.05%). The measured
gain is specific to night entry.

#### Performance review, pass 2 · 2026-12-02

**Advance to compress.** Pass 1 identified a second layer-board build when
Fearful Villager entered at night. The same entrant now takes 830,336
instructions at 32 permanents, down from 1,437,027. The ordinary Gray Ogre
control took 824,346 on the same pack. Both entries grow 2.36× from 16 to
32 permanents. This rules out the extra board build as a remaining cause
and leaves the superlinear cost of evaluating board-wide grants with
`engine-performance`, alongside same-color payment search.

The retained uninstrumented release measurements on the M4 Max compare
synced main `b593967e8` with final engine `0cd305f91`. The curated harness
sources match. Steps retired 36,871,187,344 → 37,475,205,509 instructions
(+1.64%) and Search-64 retired 641,765,540,279 → 652,007,126,557 (+1.60%).
Relative to VOW before optimization (`ea3efa796`), the final engine saved
2.22% and 5.04% respectively. Host contention precludes a wall-time claim.

Fresh 2 ms candidate CPU profiles reproduced the base step digest, all
three score digests, every action and simulation count, and zero cap hits.
Neither profile sampled the prospective entry probe. Layer evaluation
accounted for 19.76% of base and 20.33% of candidate search samples.
Of 2,594 candidate search samples in day/night reconciliation, 2,531
included a layer-board lookup. The earlier reconciliation bypass saved
at most 0.20%. These profiles leave the small residual difference versus
main unattributed and identify no further card-specific optimization.

All 246 stress rows reproduced the pre-optimization VOW digest, outputs,
trigger counts and first payment witnesses. The 147-decision replay matched
byte for byte. All 63 VOW debug tests, four benchmark self-tests, both
payment-cache witnesses and the stale-layer-board invariant passed.

## Publication verification · 2026-12-02

Synced `6d59deef5` onto `main` with no conflicts. All 32 requested card
definitions are registered. The final diff passed Rust formatting, 63 VOW
scenarios, 98 observability tests, three conformance tests, nine Scryfall
checks and 643 library tests.

Rebuilt and installed the CPython 3.13 release extension. The public API
check and 292 Python tests passed, including the pinned pilot, saved
decision-memory inputs, Academy experience protocol and retained navigation
positions. Academy type checking and all ten history text tests passed.

---

## 6. Invariants & Guardrails

- **Complete offers:** Never cap `SelectCards`, `ExileFromGraveyard`, or multi-clause `TargetClause` legal offers; rely on existing interchangeable-object folding (`flow/interchangeable.rs`).
- **Frozen input versions:** Keep v11 unchanged; only append `player` columns (`is_day`, `is_night`) and `turn_state` column (`cards_discarded`) so saved checkpoints and pinned pilots slice their existing prefixes cleanly.
- **Patch-clean public API:** Only non-breaking addition (`Turn.day_night: str | None`) in `managym/__init__.pyi`, recorded with `uv run python scripts/public_api.py record`.
- **Viewer privacy & determinism:** No hidden-zone leakage in `Reveal` + `SelectCards` (Revealing Eye), `LookAndSelect` (Wildsong Howler), or `ExiledCardPlayed` (Voltaic Visionary); `GameState::day_night`, `TurnState::previous_turn_active_spells`, and `PlayerTurnHistory::cards_discarded` all participate in `state/hash.rs`.
- **Clean tree on step exit:** Commit `scratch/plan.md` before finishing this step.
