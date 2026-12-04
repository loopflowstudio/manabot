# Task 4548d9 Plan — FRA Special Guests (8 Play Booster guests)

Cohort: the 8 undefined Special Guests (`spg`, released 2026-10-02) from Reality Fracture's 10-card Play Booster guest sheet (`Sublime Epiphany` in `m21.rs` and `Consider` in `mid.rs` are already defined and indexed under `spg`). Each card is defined in the set file of its first paper printing, creating `managym/cards/src/mh3.rs` (bucket `m`) and `managym/cards/src/who.rs` (bucket `s_z`) and extending existing `lea.rs` (`h_l`), `lrw.rs` (`h_l`), `roe.rs` (`n_r`), `tmp.rs` (`s_z`), and `wwk.rs` (`s_z`). Printing rows go in `managym/cards/src/reprints.tsv` (each carrying `spg` plus its other paper reprints) and `managym/cards/src/boosters.tsv` (standalone booster sets only; `managym/cards/tests/cards/scryfall.rs:191` explicitly asserts `cards_in_booster("fra").is_none()`), and Scryfall snapshots go in `managym/tests/fixtures/scryfall_cards.json`.

Ledger note: `fra.jsonl` covers the 285 main-set FRA cards only (not SPG). Two cube ledgers reference cards in this cohort — `.lf/wave/coverage/research/coverage-2026-12/cubes/crucible.jsonl:35` (`Consign to Memory`, replicate + retarget + colorless spell / triggered ability) and `.lf/wave/coverage/research/coverage-2026-12/cubes/gaelaria.jsonl:260` (`Mind Twist`, discard X distinct random cards) — both satisfied by this batch.

## Batch classification (8 / 8 buildable)

1. **Composes from today's native types + catalog data only (4 cards — Slice 4):**
   - **Root Maze** (`tmp.root_maze`, `tmp.rs`, `99a12b74-f191-4362-81ab-77590ae5e68f`, `{G}`, Enchantment): `StaticAbility::EntersTapped { under: EntersUnder::AnyPlayer, predicate: CardPredicate { card_types_any: vec![CardType::Artifact, CardType::Land], ..Default::default() } }`.
   - **Austere Command** (`lrw.austere_command`, `lrw.rs`, `8ee73fe8-d52b-43bb-ab91-5545192be676`, `{4}{W}{W}`, Sorcery): `Effect::Modal(Modes { min: 2, up_to: Some(2.into()), unchosen: false, modes })` with four `Effect::destroy(ObjectSelector::each(...))` bullets (artifacts; enchantments; creatures `max_mana_value: Some(3)`; creatures `min_mana_value: Some(4)`). `Game::mode_selection` (`managym/src/flow/modes.rs:35`) enforces strictly increasing mode indices, so `Modes::selected` resolves chosen bullets sequentially in printed order (CR 700.2d).
   - **Eye of Ugin** (`wwk.eye_of_ugin`, `wwk.rs`, `c3b21941-1b7d-4fde-8b1d-7edbd5e5b796`, Legendary Land): `StaticAbility::SpellsCostLess` matching `CardPredicate { subtype: Some("Eldrazi".into()), ..CardPredicate::colorless() }` for `2.into()` generic reduction (pure constructor `CardPredicate::colorless()` = `CardPredicate::excluding(CardPredicate { colors_any: Color::COLORS.to_vec(), ..Default::default() })`, zero serialized change), plus `{7}, {T}` activated ability with `Effect::search_library` for colorless creatures, revealing and moving `ObjectSelector::Selected` to hand before shuffling.
   - **Splinter Twin** (`roe.splinter_twin`, `roe.rs`, `2f8f22fb-7291-4517-9b15-e98501f2856b`, `{2}{R}{R}`, Enchantment — Aura): `Effect::enchant(TargetSpec::Creature)` + `StaticAbility::AttachedHas(ActivatedAbilityDefinition)` with `PaymentCost::source(How::Tapped)`, `Effect::CreateTokenCopy { count: 1.into(), of: ObjectSelector::This, exceptions: vec![CopyException::AddKeywords(Keywords::of(&[Keyword::Haste]))], tapped_and_attacking: false }`, and `Effect::CreateDelayedTrigger { remember: Some(ObjectSelector::CreatedThisWay), event: DelayedEvent::EndStep { your_turn: false }, frequency: DelayedFrequency::Once, expiry: DelayedExpiry::Never, effects: vec![Effect::exile(ObjectSelector::Remembered)] }`. `CreateTokenCopy` already resolves `ObjectSelector::This` through `copiable_values_or_lki` / `departed_copiable_values`, preserving LKI copies when the enchanted creature leaves before resolution.
2. **Waiting on a shared primitive built in this Task (4 cards — Slices 1–3):**
   - **Slice 1 (1 card — `mh3.necrodominance`, `mh3.rs`):** **Necrodominance** (`ffc0109c-f939-4424-820e-d6e60cacd794`, `{B}{B}{B}`, Legendary Enchantment) — unlocks M1 (static step skipping), M2 (timestamp-ordered max hand size + exact setter), M3 (owner-scoped card-or-token graveyard replacement), and M4 (variable optional life payment).
   - **Slice 2 (1 card — `who.flesh_duplicate`, `who.rs`):** **Flesh Duplicate** (`512e9bd2-77b9-4c1c-8d30-e6249dbd930e`, `{U}{U}`, 0/0 Creature — Shapeshifter Rebel) — unlocks M5 (Vanishing keyword, `CounterKind::Time`, `LastCounterRemoved` trigger, conditional `CopyException::GrantStaticIfAbsent`).
   - **Slice 3 (2 cards — `mh3.consign_to_memory`, `mh3.rs`; `lea.mind_twist`, `lea.rs`):** **Consign to Memory** (`bc95af55-d1dd-4fe6-adb0-3ad6db20d986`, `{U}`, Instant; reuses existing `AdditionalCost::Replicate(ManaCost::parse("{1}"))`) unlocks M6 (triggered-ability / filtered-spell stack targeting); **Mind Twist** (`eee9e106-a248-49d2-b8c8-6bbcd56ce739`, `{X}{B}`, Sorcery) unlocks M7 (multi-card targeted random discard).
3. **Waiting on an authority another Task owns (0 cards):**
   - None. All eight cards are buildable in this Task without cross-Task dependencies.

---

## Shared mechanisms

### M1. Static step skipping (`CR 614.10a–b`, `CR 504`)
- **Single engine owner:** `StaticAbility::SkipStep(TurnStep)` in `managym/state/src/card.rs` (reusing existing `TurnStep`, which already includes `Draw`); queried via `Game::skips_step(player, step)` in `managym/src/flow/effects.rs` alongside `skips_combat_phases`, and applied in `managym/src/flow/tick.rs` (`step_after_passes` and `skip_steps_if_required`, generalizing `skip_combat_phases_if_required`). Registered as battlefield-only in `managym/src/flow/functioning_abilities.rs`.
- **Shape:** When `advance_step()` reaches a step `s` where `self.skips_step(self.active_player(), s)` holds, `tick.rs` immediately advances past `s` before `on_step_start`, `perform_turn_based_actions`, `tick_priority`, or `on_step_end` run — so no draw-step turn-based draw, no "at the beginning of your draw step" triggers, and no draw-step priority round occur. If Necrodominance leaves the battlefield or loses abilities during upkeep, the draw step runs normally.
- **Wire & observation shapes:** `StaticAbility::SkipStep(TurnStep)` projects through existing static/catalog program tokens, Scene words, and LLM ability text (`"Skip your draw step."`). No new `Action`, `Decision`, or v11 columns; pinned pilots unaffected.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/turns.rs:382,4254,4264` (`StaticMode::SkipStep { step: Phase::Draw }`, checked in `should_skip_step_static`, with unit tests at `turns.rs:13265–13367`) and `crates/engine/src/game/effects/skip_next_step.rs` (one-shot step-skip counters).
  - **Forge:** `forge-game/src/main/java/forge/game/replacement/ReplaceBeginPhase.java:21–26` and `forge-gui/res/cardsfolder/n/necrodominance.txt` (`R:Event$ BeginPhase | ActiveZones$ Battlefield | ValidPlayer$ You | Phase$ Draw | Skip$ True`).
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/SkipDrawStepEffect.java:1–44` (a `ReplacementEffectImpl` intercepting `GameEvent.EventType.DRAW_STEP` for `source.getControllerId()`), used by `Mage.Sets/src/mage/cards/n/Necrodominance.java:30`.
- **Choice for managym:** Adopt Phase's `StaticAbility::SkipStep(TurnStep)` short-circuit inside `tick.rs` rather than Forge/XMage's full proposed-event replacement on every step transition. In managym, `has_functioning_static` is zero-allocation and skipped steps never create a replacement ordering choice unless a second non-skip step replacement exists (none in catalog), keeping RL step throughput and `Game` inline size untouched while matching `skips_combat_phases` in the same owner (`tick.rs`).
- **Workload & cache:** Checked once per step transition in `tick.rs` via `has_functioning_static(Some(active), ...)` (which reads the already-cached layer view; O(static-bearing permanents), zero allocation). No stress-shape blowup.
- **Directed Rust test:** `cards::mh3::necrodominance_skips_draw_step_including_triggers_and_priority` — control `Necrodominance` and a permanent with a draw-step trigger (or opponent instant in hand): pass upkeep and assert turn moves directly to `PrecombatMain` with no card drawn, no draw-step trigger, and no draw-step priority; destroy `Necrodominance` during upkeep on the next turn and assert the draw step executes normally.

### M2. Timestamp-ordered maximum hand size and exact setter (`CR 402.2`, `CR 613.11`, `CR 514.1`)
- **Single engine owner:** `StaticAbility::SetMaxHandSize(u8)` in `managym/state/src/card.rs` (battlefield-only in `functioning_abilities.rs`), unified with `StaticAbility::NoMaximumHandSize`, `Modification::NoMaximumHandSize`, and `Modification::ModifyMaxHandSize(i32)` inside `Game::maximum_hand_size(player)` in `managym/src/flow/effects.rs`.
- **Shape:** Collect `(timestamp, HandSizeOp)` into a stack-allocated `SmallVec<[(u64, HandSizeOp); 4]>` from: (a) functioning battlefield statics on permanents `player` controls (`NoMaximumHandSize` -> `Unlimited`, `SetMaxHandSize(n)` -> `Set(n)` at `permanent.timestamp`) and (b) active continuous records on `player` (`NoMaximumHandSize` -> `Unlimited`, `ModifyMaxHandSize(d)` -> `Delta(d)` at `effect.timestamp`). If empty, immediately return `Some(7)` with no sort. Otherwise stable-sort by ascending timestamp and fold from `Some(7)`: `Unlimited` sets `None`, `Set(n)` sets `Some(i32::from(n))`, and `Delta(d)` adds `d` when `Some` (leaving `None` unchanged per CR 402.2); clamp final `Some(v)` to `v.max(0) as usize`. Update `observation.rs:1695` (`no_maximum_hand_size`) to `game.has_no_maximum_hand_size_effect(player) && game.maximum_hand_size(player).is_none()` so existing recorded games are bit-identical while a later-timestamp `Necrodominance` accurately clears an earlier continuous unlimited-hand-size effect.
- **Wire & observation shapes:** `StaticAbility::SetMaxHandSize(u8)` projects through existing static/catalog tokens, Scene words, and LLM text (`"Your maximum hand size is 5."`). No new v11 columns or wire changes; pinned pilots unaffected.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/turns.rs:4110–4180` (`maximum_hand_size` / `compute_maximum_hand_size`, unit tests at `turns.rs:13992–14129`). Note Phase's bug: it short-circuits `StaticMode::NoMaximumHandSize` before `HandSizeModification::SetTo(n)` and iterates battlefield order instead of timestamp order, violating Necrodominance ruling #2 (`Spellbook` then `Necrodominance` must yield 5, not unlimited).
  - **Forge:** `forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java:530–544` (`SetMaxHandSize` with `"Unlimited"` setting `setUnlimitedHandSize(true)` and numeric setting `setUnlimitedHandSize(false); setMaxHandSize(max)`, plus `RaiseMaxHandSize`, evaluated in timestamp order in `StaticAbilityLayer.RULES`) and `forge-gui/res/cardsfolder/n/necrodominance.txt`.
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/continuous/MaximumHandSizeControllerEffect.java:100–130` (`SET`, `INCREASE`, `REDUCE`, and `UNLIMITED` applied in `Layer.PlayerEffects` in timestamp order), used by `Mage.Sets/src/mage/cards/n/Necrodominance.java:38–44`.
- **Choice for managym:** Adopt Forge/XMage's timestamp-ordered fold (fixing Phase's short-circuit bug) inside `Game::maximum_hand_size` with a zero-allocation `SmallVec` fast path. Avoids adding a per-player cached field to `GameState` (keeping search forks compact) because `maximum_hand_size` is only read at cleanup (`tick.rs:561`) and observation encoding.
- **Workload & cache:** Runs once at `StepKind::Cleanup` and when encoding player observation; zero heap allocation for ≤ 4 modifiers. Linked stress shape: [`necro-pay-life`](#stress-shapes).
- **Directed Rust test:** `cards::mh3::necrodominance_max_hand_size_five_and_timestamp_order` — (a) with 7 cards in hand at cleanup, Necrodominance forces discarding 2 cards down to 5 (and exiles them); (b) permanent with `NoMaximumHandSize` (`Thought Vessel` / `Reliquary Tower` / `Proft's Eidetic Memory` or catalog equivalent) entering *before* Necrodominance yields max hand size 5; entering *after* Necrodominance yields no maximum hand size; (c) `Inspired Idea`'s `ModifyMaxHandSize(-3)` before Necrodominance yields 5, after Necrodominance yields 2.

### M3. Owner-scoped card-or-token graveyard replacement (`CR 614.1a`, `CR 614.6`, `CR 400.3`)
- **As built (`70d1980cd`):** `GraveyardMover::OwnedBy(Actor)` — ownership only, no token flag or predicate; matched in `battlefield_graveyard_replacements`.
- **Single engine owner:** `GraveyardMover::OwnedMatching { owner: Actor, include_tokens: bool, predicate: CardPredicate }` in `managym/state/src/card.rs`, evaluated in `Game::battlefield_graveyard_replacements` (`managym/src/flow/proposed_event.rs:2451`) and classified as battlefield-functioning in `managym/src/flow/functioning_abilities.rs:270`.
- **Shape:** Extends `ReplacementEffect::GraveyardInstead { what, to }` (reusing the exact replacement pipeline already shared by `Dryad Militant`, `Progenitus`, and `Gravebane Zombie`) without altering existing `GraveyardMover::Matching(CardPredicate)` token keys. In `battlefield_graveyard_replacements`, `OwnedMatching` matches when `(include_tokens || face.is_card()) && owner.includes(controller, face.owner)` and `predicate` holds (using `printing_matches_predicate` for hand discards and `object_matches_predicate` otherwise). Because `zone_move_replacements` already runs for all battlefield deaths (including tokens), hand discards (`hand_replacements`), library mills, and stack departures, and `FrameCompletion::ResolveSpell` moves a resolving spell *after* its effects complete, every Necrodominance ruling falls out automatically:
  - Cards and tokens owned by you dying, milled, countered, or discarded are exiled instead; dies triggers do not fire; discarded cards still count as discarded (`DiscardCause` / `frame.this_way` / `TurnCount::CardsDiscarded`).
  - Opponent's cards and tokens go to their graveyard normally.
  - A permanent you own dying under an opponent's control checks `face.owner` (CR 400.3) and is exiled.
  - A spell you own that destroys your Necrodominance exiles Necrodominance during resolution, then goes to your graveyard at CR 608.2m because Necrodominance is no longer on the battlefield.
- **Wire & observation shapes:** `GraveyardMover::OwnedMatching` serializes through existing replacement catalog tokens, Scene replacement words, and LLM ability text (`"If a card or token would be put into your graveyard from anywhere, exile it instead."`). Existing `GraveyardMover::Matching` unchanged.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/replacement.rs:943` (`ReplacementEvent::Moved` to `Zone::Graveyard`) and `crates/engine/src/game/effects/discard.rs:76–88` (`deliver_discard_to_graveyard` lowers discards into `ProposedEvent::ZoneChange { from: Hand, to: Graveyard }` so Rest-in-Peace-class replacements intercept discards while preserving discard events).
  - **Forge:** `forge-game/src/main/java/forge/game/replacement/ReplaceMoved.java:27–42` and `forge-gui/res/cardsfolder/n/necrodominance.txt` (`R:Event$ Moved | ActiveZones$ Battlefield | Destination$ Graveyard | ValidCard$ Card.YouOwn | ReplaceWith$ Exile`, where Forge's `Card.YouOwn` includes tokens).
  - **XMage:** `Mage/src/main/java/mage/abilities/effects/common/replacement/GraveyardFromAnywhereExileReplacementEffect.java:20–91` (explicit `onlyYou` + `tokens` flags checking `isOwnedBy(source.getControllerId())` on both cards and tokens) and regression `Mage.Tests/src/test/java/org/mage/test/cards/single/mh3/NecrodominanceTest.java:24–50` (verifying player A's creatures + Zombie tokens are exiled with zero dies triggers while player B's creature dies and triggers Meathook Massacre).
- **Choice for managym:** Adopt XMage's explicit `owner` + `include_tokens` fields on `GraveyardMover::OwnedMatching` inside `managym`'s existing `ProposedEvent::ZoneMove` replacement pipeline (already lowering discards and deaths uniformly as Phase does). Preserves CR 616.1 affected-player choice when combined with another graveyard replacement (e.g. `Progenitus`).
- **Workload & cache:** `battlefield_graveyard_replacements` scans `functioning_replacements(None)` only on moves targeting `ZoneType::Graveyard`, returning empty immediately when no battlefield permanent has a graveyard replacement. Linked stress shapes: [`necro-pay-life`](#stress-shapes), [`mind-twist-necro`](#stress-shapes).
- **Directed Rust test:** `cards::mh3::necrodominance_exiles_owned_cards_and_tokens_from_anywhere_and_self_destruction` — mirror XMage's `NecrodominanceTest` (owned creature + token dying trigger no dies ability and go to exile; opponent creature dies normally and triggers dies; milled card and discarded card are exiled while discard count still increments; `Austere Command` owned by Necrodominance's controller destroying enchantments exiles Necrodominance and then puts `Austere Command` into the graveyard).

### M4. Variable optional life payment (`CR 119.4`, `CR 119.4b`, `CR 119.8`, `CR 119.3`, `CR 608.2d`)
- **As built (`70d1980cd`):** `Effect::ChooseValue { kind: EntryChoiceKind::LifeToPay, effects }` on the existing `Decision::ChooseEntryValue` + `NameScope`; `Game::payable_life` sizes the scope; the choice pays life as it binds `ChosenNumber`. The `OptionalLifePaymentX` / `ChooseLifePayment` design below was not built.
- **Single engine owner:** `Effect::OptionalLifePaymentX { if_paid: Vec<Effect> }` in `managym/state/src/ability.rs` (parallel to `Effect::OptionalManaPaymentX { if_paid }`), `Decision::ChooseLifePayment { player: PlayerId, scope: NameScope, if_paid: Vec<Effect> }` in `managym/src/flow/decision.rs`, and `Game::max_payable_life(player)` in `managym/src/flow/payment.rs` backed by the single life-payment authority (`can_pay_life` + `pay_life_cost`).
- **Shape:** When `Effect::OptionalLifePaymentX { if_paid }` executes:
  - Compute `max = self.max_payable_life(frame.controller)` (`0` if `!self.can_pay_life(player, 1)` — covering both `life <= 0` per CR 119.4 and `Modification::LifeTotalCantChange` per CR 119.8 — else `life as u32`).
  - If `max == 0`, skip the prompt and bind `frame.x = 0`, running `if_paid` immediately (for Necrodominance, `draw 0 cards` is a no-op; no life-loss event fires per CR 119.3/119.4b; `skip_trivial` and ordinary play both avoid a meaningless 1-option prompt).
  - Otherwise suspend on `Decision::ChooseLifePayment { player: frame.controller, scope: NameScope { start: 0, end: max as usize + 1, artifact_only: false }, if_paid }`.
  - Action generation reuses `NameScope` (`NAME_BRANCHING = 64`) over `ActionSpaceKind::Modal` / `Action::ChooseMode`:
    - When `max <= 63` (all ordinary life totals 1–63): single decision offering `0..=max` (`"Pay 0 life"`, `"Pay 1 life"`, ..., `"Pay 20 life"`).
    - When `max >= 64` (high-lifegain boards): balanced range buckets (`"Pay 0–63 life"`, ...) narrowing in `O(log_64(life))` steps, so every step has ≤ 64 actions and never overflows v11 encoder `max_actions` while preserving 100% complete legal choices up to arbitrary life totals!
  - On leaf pick `amount`: if `amount > 0`, call `self.pay_life_cost(player, amount as u32, &mut frame.spent)` (emitting `LifeLost` and incrementing `TurnCount::LifeLost` per CR 119.3); set `frame.x = amount as i32`; push `if_paid` onto the front of `frame.queue` and call `self.run_frame(frame)`. Paying exact life total (`amount == life`) reduces life to 0, draws `amount` cards during resolution, and lets the post-resolution SBA check end the game (unless prevented by `CantLoseAndOpponentsCantWin`).
- **Wire & observation shapes:** Reuses `ActionSpaceKind::Modal` + `Action::ChooseMode` (zero new `Action` variants). Adds `Decision::ChooseLifePayment` to `continuation.rs` (distinct decision-kind code beside `ChoosePaymentX`), `decision_surface.rs` (`"Pay N life"` / `"Pay A–B life"`), `decision_context.rs`, `scene/choices.rs`, `effect_execution.rs`, `interchangeable.rs`, `ability_description.rs`, and `observability.rs`. No new v11 columns; pinned pilots unaffected.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/life_costs.rs:146–200,727–729` (`can_pay_life_cost` / `pay_life_as_cost`, enforcing CR 119.4b 0-life always payable, CR 119.8 `CantLoseLife` lock, and routing through life-loss events). No dedicated variable-life-payment `WaitingFor` prompt found in `life_costs.rs`.
  - **Forge:** `forge-game/src/main/java/forge/game/cost/CostPayLife.java:64–69` (`getMaxAmountX` returns `0` when `!payer.canPayLife(1)` else `payer.getLife()`) and `forge-gui/res/cardsfolder/n/necrodominance.txt` (`AB$ Draw | Cost$ PayLife<X> | NumCards$ X`).
  - **XMage:** `Mage.Sets/src/mage/cards/n/Necrodominance.java:65–95` (`NecrodominanceEffect` calls `controller.getAmount(0, controller.getLife(), ...)` and pays via `new PayLifeCost(payAmount)` then `controller.drawCards(payAmount, ...)`).
- **Choice for managym:** Adopt Phase's CR 119.4/119.8 predicate (`can_pay_life`) and Forge/XMage's `0..=life` range, backed by `managym`'s existing `NameScope` balanced tree (`NAME_BRANCHING = 64`). Unlike a flat `0..=life` list, `NameScope` keeps branching bounded at ≤ 64 actions for arbitrarily large life totals while remaining a single flat prompt for normal life totals (≤ 63) and auto-resolving when `max == 0`.
- **Workload & cache:** Zero overhead outside resolving `OptionalLifePaymentX`; O(min(life + 1, 64)) offers per decision step. Linked stress shape: [`necro-pay-life`](#stress-shapes).
- **Directed Rust test:** `cards::mh3::necrodominance_end_step_pay_life_draws_and_respects_life_limits` — (a) at 20 life, end-step trigger offers 0..=20; paying 5 drops life to 15, increments `LifeLost` by 5, triggers a "whenever you lose life" watcher, and draws 5 cards; (b) paying 0 loses no life and draws 0 cards; (c) under `LifeTotalCantChange` (`Platinum Emperion`-style effect), no positive payment is offered and 0 cards are drawn; (d) at 100 life, `NameScope` groups offers into ≤ 64 actions per step and lets the player choose e.g. 75 life cleanly; (e) paying exact life total (20 at 20 life) draws 20 cards and then loses the game to 0-life SBA.

### M5. Vanishing keyword, `CounterKind::Time`, `LastCounterRemoved` trigger, & conditional copy exception (`CR 702.63a–b`, `CR 707.9b`, `CR 614.12`)
- **As built (Slice 2):** `StaticAbility::Vanishing(u8)`; entry time counters added from the entering face in `battlefield_entry_replacements` (no registered replacement); triggers from `StaticAbility::keyword_triggers` via `PrintedCharacteristics::add_static`; event emitted by `Game::change_counter_total`. Below is the original design.
- **Single engine owner:**
  - `CounterKind::Time` (`"time"`) in `managym/state/src/permanent.rs` (plus `state_edit.rs`, `ability_description.rs`, `record_vocabulary.rs`).
  - `GameEvent::LastCounterRemoved { permanent: PermanentId, object: ObjectId, kind: CounterKind }` in `managym/src/flow/event.rs`, emitted in `Game::commit_counter_change` (`managym/src/flow/proposed_event.rs:3196`) whenever `delta < 0`, pre-removal count > 0, and post-removal count == 0; matched by `TriggerCondition::LastCounterRemoved { subject: TriggerSubject, kind: CounterKind }` in `managym/state/src/ability.rs` / `managym/src/flow/triggers.rs`.
  - `StaticAbility::Vanishing(Option<u8>)` in `managym/state/src/card.rs` (`Some(n)` = vanishing N; `None` = bare vanishing with no entry counters), following the exact `StaticAbility::Ward` expansion architecture:
    1. Entry counters: in `Game::battlefield_entry_replacements` (`managym/src/flow/proposed_event.rs`), each `StaticAbility::Vanishing(Some(n))` with `n > 0` on the entering face supplies `ReplacementEffect::EntersWithCounters { on: EntryScope::This, kind: CounterKind::Time, count: n.into(), condition: None }` (so entry copies apply first per CR 614.12, counter doublers/modifiers apply to the time counters, and multiple vanishing instances each add counters per CR 702.63b).
    2. Triggered abilities: one shared helper `Ability::vanishing_triggers() -> [Ability; 2]` expands:
       - Upkeep trigger: `BeginningOf { step: TurnStep::Upkeep, whose: Actor::You }` with `intervening_if: Some(Compare(Counters(Some(Time)) on This >= 1))` -> `Effect::RemoveCounters { from: ObjectSelector::This, count: 1.into(), optional: false, chosen: Some(CounterKind::Time) }`.
       - Last-counter trigger: `LastCounterRemoved { subject: TriggerSubject::This, kind: CounterKind::Time }` -> `Effect::Sacrifice { who: PlayerSelector::You, what: ObjectSelector::This, optional: false, exploit: false }`.
       Expanded once at catalog build (`content_pack.rs` beside `Ward`), in `CopyException::apply` when a copy exception grants `Vanishing`, and in `layers.rs` when `Modification::GrantStatic` grants `Vanishing` in Layer 6. Because the triggers live on `abilities`, Layer 6 `LoseAllAbilities` removes them cleanly.
  - `CopyException::GrantStaticIfAbsent(Box<StaticAbility>)` in `managym/state/src/effect.rs`: in `CopyException::apply`, checks `!definition.statics.iter().any(|s| std::mem::discriminant(s) == std::mem::discriminant(ability))`; only if absent does it push `ability` to `definition.statics` and expand any static-owned triggers (`Vanishing` / `Ward`) onto `definition.abilities`. (On `Flesh Duplicate`: `CopyException::GrantStaticIfAbsent(Box::new(StaticAbility::Vanishing(Some(3))))` — copying a creature without vanishing adds vanishing 3 as a copiable value; copying a creature that already has any vanishing — including another `Flesh Duplicate` or a vanishing-2 creature — adds nothing!)
- **Wire & observation shapes:** `CounterKind::Time` joins existing `CounterKind` fact/token rows; `StaticAbility::Vanishing`, `TriggerCondition::LastCounterRemoved`, and `CopyException::GrantStaticIfAbsent` serialize through existing catalog/runtime tokens, Scene words, LLM text, and `observability.rs`. No new v11 columns or `Action` types; pinned pilots unaffected.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/triggers.rs:1816–1860` (`CounterOccurrenceScope::PerBatch` documents "When the last [type] counter is removed" firing once per batch when the live count drops to 0 after `GameEvent::CounterRemoved`). No `Keyword::Vanishing` implementation found in Phase's tree.
  - **Forge:** `forge-game/src/main/java/forge/game/keyword/Vanishing.java:1–31` (`KeywordWithAmount` with `withoutAmount` flag for bare Vanishing vs Vanishing N) and `forge-gui/res/cardsfolder/f/flesh_duplicate.txt` (`DB$ Clone | Choices$ Creature.Other | AddKeywords$ IfNew Vanishing:3`).
  - **XMage:** `Mage/src/main/java/mage/abilities/keyword/VanishingAbility.java:1–95` (combines `AddCountersSourceEffect(TIME, amount)`, `BeginningOfUpkeepTriggeredAbility` with `SourceHasCounterCondition(TIME)` intervening-if, and `VanishingTriggeredAbility` listening to `COUNTERS_REMOVED` with post-removal count `< 1`) and `Mage.Sets/src/mage/cards/f/FleshDuplicate.java:46–56` (`FleshDuplicateCopyApplier`: adds `new VanishingAbility(3)` only if `!blueprint.getAbilities().containsClass(VanishingAbility.class)`).
- **Choice for managym:** Combine Forge's optional-amount `Vanishing(Option<u8>)` with XMage's 3-part expansion and `managym`'s existing `StaticAbility::Ward` pattern, plus a dedicated `GameEvent::LastCounterRemoved` emitted atomically in `commit_counter_change` only on a genuine `before > 0 && after == 0` transition (matching CR 702.63a so entering with 0 counters never sacrifices, while removing multiple counters down to 0 fires once). `CopyException::GrantStaticIfAbsent` generalizes Forge's `IfNew` / XMage's `FleshDuplicateCopyApplier` cleanly in `CopyException::apply` without special-casing Flesh Duplicate in `proposed_event.rs`.
- **Workload & cache:** `LastCounterRemoved` emits only when a counter count hits 0 from >0 (rare); vanishing entry counters and upkeep triggers use the existing entry-replacement and upkeep-trigger indices. Linked stress shape: [`flesh-duplicate-vanishing`](#stress-shapes).
- **Directed Rust test:** `cards::who::flesh_duplicate_vanishing_lifecycle_copy_of_copy_and_decline` — (a) `Flesh Duplicate` copying `Grizzly Bears` enters with 3 time counters, removes 1 on each controller upkeep (not opponent's upkeep), and sacrifices itself when the 3rd counter is removed; (b) removing all remaining time counters via an external effect (`RemoveAllCounters`) also triggers the sacrifice; (c) a second `Flesh Duplicate` copying the first `Flesh Duplicate` enters with 3 time counters (NOT 6) and removes 1 per upkeep (NOT 2); (d) declining to copy enters as a 0/0 Shapeshifter Rebel and dies to 0-toughness SBA; (e) a creature copied while having no time counters placed (e.g., if counters are zeroed/prevented) is not sacrificed on upkeep because intervening-if fails and no counter was removed.

### M6. Triggered-ability and filtered-spell stack targeting (`CR 115.1`, `CR 113.3b–c`, `CR 105.2c`, `CR 702.56`)
- **Single engine owner:** `StackAbilityKind { Activated, Triggered, ActivatedOrTriggered }` and `TargetSpec::StackAbilityOrSpell { ability: StackAbilityKind, spell: Option<CardPredicate> }` in `managym/state/src/ability.rs`, enforced by `Game::target_is_legal` (`managym/src/flow/resolution.rs:4836–4869`), enumerated by `Game::target_candidates` (`managym/src/flow/triggers.rs:1092`), and reused unchanged by `retarget.rs` (for Replicate copy retargeting). Also mirrored in `ability_description.rs`, `heuristic/impact.rs`, `scene/`, and `observability.rs`.
- **Shape:** Leaves existing `TargetSpec::Ability`, `TargetSpec::Spell`, `TargetSpec::SpellOrAbility`, and `TargetSpec::SpellMatching` intact (zero pinned-pilot or checkpoint token churn). For `Consign to Memory`, `TargetSpec::StackAbilityOrSpell { ability: StackAbilityKind::Triggered, spell: Some(CardPredicate::colorless()) }` accepts `StackObject::TriggeredAbility(_)` and colorless `StackObject::Spell(_)` (checked via `object_matches_predicate`, which reads effective/printed colors), while rejecting `StackObject::ActivatedAbility(_)` and colored spells. Combines with existing `AdditionalCost::Replicate(ManaCost::parse("{1}"))` (already implemented for `Shattering Spree`).
- **Wire & observation shapes:** Reuses `Target::StackSpell` and `Target::StackAbility` (zero new `Target` or `Action` variants). Serializes through catalog target tokens, Scene words, and LLM text (`"triggered ability or colorless spell"`). No v11 column changes; pinned pilots unaffected.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/targeting.rs:4526–4574` (`TargetFilter::StackAbility { controller, tag, kind }` delegating to `StackEntryKind::matches_stack_ability_kind`, shared between target selection and CR 608.2b resolution recheck).
  - **Forge:** `forge-gui/res/cardsfolder/c/consign_to_memory.txt` (`K:Replicate:1`, `A:SP$ Counter | TargetType$ Spell.Colorless,Triggered | ValidTgts$ Card,Emblem`).
  - **XMage:** `Mage.Sets/src/mage/cards/c/ConsignToMemory.java:49–60` (`ConsignToMemoryPredicate` accepting `Spell` when `input.getColor(game).isColorless()` or `Ability` when `((Ability) input).isTriggeredAbility()`), paired with `ReplicateAbility("{1}")`.
- **Choice for managym:** Adopt Phase's typed `StackAbilityKind` discriminator paired with an optional `CardPredicate` spell filter in one composable `TargetSpec::StackAbilityOrSpell` variant (avoiding XMage's per-card custom predicate class and Forge's comma-string `TargetType`). Keeps `target_is_legal` as the sole authority for initial casting, replicate retargeting, and resolution recheck.
- **Workload & cache:** Scans `state.stack_objects` (typically 1–5 items, O(stack depth)) only when enumerating targets for a spell with this spec. Linked stress shape: [`consign-replicate`](#stress-shapes).
- **Directed Rust test:** `cards::mh3::consign_to_memory_replicates_and_counters_triggered_abilities_or_colorless_spells` — (a) accepts a triggered ability and a colorless artifact/Eldrazi spell, rejects an activated ability (e.g. `Eye of Ugin` or `Splinter Twin` tap ability) and a colored spell (`Lightning Bolt`); (b) replicating once (`{U}{1}`) creates 1 copy that can retarget from an Eldrazi cast trigger onto the colorless Eldrazi spell itself (countering both!), and countering the original Consign to Memory does not stop the replicate copy; (c) a second Consign to Memory can counter the first's Replicate triggered ability.

### M7. Multi-card targeted random discard (`CR 701.9a–b`, `CR 608.2c`)
- **Single engine owner:** Reshape `Effect::DiscardAtRandom` in `managym/state/src/ability.rs` from a unit variant into `Effect::DiscardAtRandom { #[serde(skip_serializing_if = "PlayerSelector::is_you")] who: PlayerSelector, #[serde(skip_serializing_if = "is_fixed_one")] count: EffectValue }` (matching `Effect::DiscardHand { who }` and `Effect::LoseLife { player, amount }`), executed in `managym/src/flow/resolution.rs:2536`. Update the single existing catalog caller (`fra.curse_marred_demon` in `managym/cards/src/fra.rs:4568`) and `ability_description.rs` / `observability.rs` / `Effect::target_spec` / `Effect::needs`.
- **Shape:** Resolve target player(s) via `self.selected_players(who, frame)` and `count = self.effect_value(count, frame).max(0) as usize`. For each selected player, sample `count.min(hand.len())` distinct cards uniformly at random via `hand.choose_multiple(self.state.rng_mut(), n).copied()` (no replacement) and submit them together in one simultaneous `self.discard_batch(EventBinding::ThisWay, DiscardCause::effect(frame), chosen)` so discard replacements (e.g. `Necrodominance`) and triggers see the whole simultaneous batch. When `count == 0` or the hand is empty, discards 0 cards cleanly.
- **Wire & observation shapes:** No pinned pilot or `token_renames.rs` entry references `DiscardAtRandom` (only `fra.curse_marred_demon`, added after the pinned pilot). `PlayerSelector::Target(TargetSpec::Player)` automatically exposes target selection via `effect_target_requirements`. LLM text updates to `"Target player discards X cards at random"` / `"Discard a card at random"`. No new `Action`, `Decision`, or v11 columns.
- **Engine precedents:**
  - **Phase:** `crates/engine/src/game/effects/discard.rs:358,636–668,1097–1114` (`RandomDiscardRequest` / `discard_at_random_recording_members`, sampling distinct hand objects into a batch routed through `deliver_discard_to_graveyard` so graveyard replacements apply).
  - **Forge:** `forge-game/src/main/java/forge/game/ability/effects/DiscardEffect.java:186–200` (`Aggregates.random(list, numCards)`) and `forge-gui/res/cardsfolder/m/mind_twist.txt` (`A:SP$ Discard | ValidTgts$ Player | NumCards$ X | Mode$ Random`).
  - **XMage:** `Mage.Sets/src/mage/cards/m/MindTwist.java:24–25` (`new DiscardTargetEffect(GetXValue.instance, true)` with `new TargetPlayer()`).
- **Choice for managym:** Reshape the single existing `Effect::DiscardAtRandom` variant rather than adding a second `DiscardXAtRandom` variant, preserving one owner for random discard across `Curse-Marred Demon` and `Mind Twist` and batching all randomly chosen cards into a single `discard_batch` (matching Phase's replacement-aware batch delivery).
- **Workload & cache:** `choose_multiple` is O(hand size) with zero allocations beyond the chosen `Vec<ObjectId>`. Linked stress shape: [`mind-twist-necro`](#stress-shapes).
- **Directed Rust test:** `cards::lea::mind_twist_discards_x_distinct_random_cards_and_clamps_to_hand_size` — (a) `X = 0` discards 0 cards; (b) `X = 2` with 4 cards in target opponent's hand discards exactly 2 distinct cards (and leaves 2); (c) `X = 5` with 2 cards in hand discards both without error; (d) deterministic replay with the same seed reproduces identical discarded cards; (e) `fra.curse_marred_demon` regression continues to discard 1 card at random.

---

## Stress shapes

Built in `managym/examples/bench_states/spg.rs` (see `--list` for the exact boards).


- **`necro-pay-life`**: `Necrodominance` at `StepKind::End` trigger resolution (`Decision::ChooseLifePayment`) with controller life total 20 / 100 / 400 and 20+ cards in library; grows with payable life range (`NameScope` keeps ≤ 64 offers/step) and cards drawn/discarded through graveyard-to-exile replacement at cleanup (links to **M2, M3, M4**).
- **`consign-replicate`**: `Consign to Memory` cast with 4 / 8 / 16 untapped mana sources against a stack holding 4 / 8 / 16 triggered abilities and colorless spells at `AnnounceX` + Replicate copy retargeting; grows with replicate count × legal stack targets (links to **M6**).
- **`flesh-duplicate-vanishing`**: 4 / 8 / 16 `Flesh Duplicate` copies on the battlefield (copying creatures with and without vanishing) at `StepKind::Upkeep` (upkeep counter-removal triggers + `LastCounterRemoved` sacrifice triggers) and `EntersAsCopy` target selection; grows with vanishing permanents × upkeep/sacrifice triggers (links to **M5**).
- **`mind-twist-necro`**: `Mind Twist` cast for X = 4 / 8 / 16 against a 16-card hand while opponent controls `Necrodominance` at `AnnounceX` + simultaneous random discard batch through graveyard-to-exile replacement; grows with X affordability checks and simultaneous discard replacement candidates (links to **M3, M7**).
- **`splinter-twin-board`**: `Splinter Twin` enchanting a creature alongside 4 / 8 / 16 haste token copies, `Root Maze`, and `Eye of Ugin` at `Priority` layer evaluation/activation offers and `StepKind::End` delayed-trigger exile resolution; grows with battlefield copies and pending delayed triggers (composing-slice witness).

## Card performance check

At `f0f27255f7`, the release build of `bench_states` with Cargo's `benchmark` feature ran all five recipes at sizes 4, 8 and 16 through every applicable layer. The 384 rows produced digest `2b7bbf033233cb75689891bf802511db1a7a49732663121afb891e1a44efb7ea`. Payment-search `calls` and `states` were zero throughout.

| Recipe and checkpoint | Work counted | 4 | 8 | 16 |
|---|---|---:|---:|---:|
| Necrodominance, life payment at 64 / 128 / 256 life | Payment ranges offered | 2 | 3 | 5 |
| Consign, replicate count and original target (each) | Search simulations | 20 | 36 | 68 |
| Consign, same two checkpoints (each) | Trigger sources examined by search | 80 | 288 | 1,088 |
| Flesh Duplicate, board with vanishing copies | Trigger sources examined in 8 simulations | 568 | 1,136 | 2,272 |
| Mind Twist, resolve X discards with Necrodominance | Trigger sources examined in one resolution | 4 | 8 | 16 |
| Splinter Twin, end step with pending exiles | Board rebuilds in 8 simulations | 212 | 264 | 370 |

Consign's two search checkpoints each offered N + 1 actions. Four simulations per action examined N prowess sources apiece, giving exactly 4N(N + 1) source checks per reply. Choosing the original target once examined only N sources.

The uninstrumented release examples used the default Cargo workspace selection, the locked dependencies and their default workloads on the same Apple M4 Max (rustc 1.98.1). Each instruction count comes from one direct binary invocation under `/usr/bin/time -l`.

| Benchmark | Base `9b7f9d32df` instructions | Candidate `f0f27255f7` instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,889,374,486 | 36,760,109,550 | −0.35% |
| `bench_search` | 655,824,272,204 | 653,610,321,189 | −0.34% |

Both builds completed the same 512 games in 117,146 steps with digest `14376018159429316568`. Search matched every action count and full score digest over 40 decisions per seed, with zero cap hits.

| Search seed | Simulations | BLAKE3 score digest on both builds |
|---:|---:|---|
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

**Route to `optimize`.** Scope `engine-measure` to the `search` layer at `consign-replicate/replicate-count` and `consign-replicate/targets`. Determine how much work is required by the growing choice and trigger counts. Pre-existing global search or trigger costs belong in separate `engine-performance` Tasks.

The repeat at `6a617ebba8` (same engine as `f0f27255f7`) reproduced the 384-row guest digest above. The default uninstrumented release binaries ran sequentially under `/usr/bin/time -l` against `9b7f9d32df` on the same M4 Max. The 512-game digest, all three full score digests, action counts and cap hits matched again.

| Workload | Base wall (s) | Candidate wall (s) | Base instructions | Candidate instructions | Instruction change |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 3.05 | 3.13 | 36,899,132,539 | 36,758,095,034 | −0.38% |
| `bench_search` | 42.53 | 50.15 | 655,763,913,359 | 653,405,808,871 | −0.36% |

Wall times include process startup on a contended host (one-minute load average 81.86 at the start of profiling). They do not establish a throughput change.

### Consign search profile

With N Swiftspears, either checkpoint offers N + 1 choices. Each of four worlds tries every choice once. Casting Consign in each simulation produces N separate prowess triggers, one per Swiftspear. At both checkpoints, all 80, 288 and 1,088 source examinations at N = 4, 8 and 16 yielded a trigger. Each rollout reached its four-step horizon.

| Checkpoint | Instructions per reply, N = 4 | N = 8 | N = 16 |
|---|---:|---:|---:|
| Replicate count | 4,921,098 | 10,078,540 | 36,457,385 |
| Original target | 5,501,024 | 7,978,906 | 23,060,660 |

These are medians of the harness's three replies. A temporary release driver read macOS `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately around `flat_mc_scores(4, 1, 23, 4)`, excluding setup and the outer fork. This command runs the stock workload.

```sh
cargo run --locked --release --features benchmark --example bench_states \
  --manifest-path managym/Cargo.toml -- consign-replicate --sizes 4,8,16 --layers search
```

One direct invocation of that release binary retired 753,186,376 instructions including setup and all four checkpoints. Its digest was `369f2a03a222b06ac2c91437302cc0fa6fcf4c1648a45e0de2e5ec117ce47a87`.

The four-world CPU profiles captured only 9 samples inside search at replicate count and 5 at original target. A second diagnostic selected each checkpoint separately and used 16 worlds × 4 rollouts, keeping seed 23, the four-step horizon, the three sizes and the ordinary choices. macOS `sample` at 1 ms captured the following inclusive counts inside `flat_mc_scores`, excluding setup.

| Stack in search | Replicate count (164 samples) | Original target (142 samples) |
|---|---:|---:|
| Recompute `legal_x_values` inside `announce_x_action` | 61 | 0 |
| Advance spell payment (`advance_payment`) | 29 | 38 |
| Match an event's triggers (`check_triggers_for_event`) | 12 | 12 |

The replicate-count scan alone accounted for 37% of samples at that checkpoint. After the chooser picks one count, the engine prices counts 1 through the first unaffordable value again to test membership. At N = 16 that means 17 affordability probes for each of 68 simulations, including simulations that chose zero. At original target, payment, turn advancement and handling the resulting triggers account for much of the work. General layer rebuild, payment and fork costs remain topics for `engine-performance`. The profile supports one slice here.

#### Single-value validation

The pass started at `9db1755fb`. With `a8a785a3a`, committing a positive Consign replicate count prices that count once. Zero keeps its existing payment rule. An unaffordable count leaves the announcement pending. Each simulated cast still matches every prowess trigger.

| Instructions per four-world reply | N = 4 | N = 8 | N = 16 |
|---|---:|---:|---:|
| Replicate count after the change | 4,504,964 | 7,674,938 | 22,431,922 |
| Change from the profile above | −8.5% | −23.8% | −38.5% |
| Original target after the change | 5,655,276 | 7,745,187 | 22,845,365 |
| Change from the profile above | +2.8% | −2.9% | −0.9% |

The scoped readings used the same macOS instruction counter around the same search call, taking the median of three replies. The stock Consign search retired 752,074,194 instructions before and 739,375,389 after, including setup and all four checkpoints. All 12 rows matched in every deterministic field, including simulations, horizon hits, trigger matches and first payment witnesses. The 384 rows across all five recipes reproduced the digest above.

The default uninstrumented release binaries ran once each on the same M4 Max. The 512-game step digest and all three search score digests matched those above. The two builds agreed at every decision on action count, with the same simulation totals and zero caps.

| Workload | Pass base instructions | Candidate instructions | Change | Base / candidate wall (s) |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,740,488,910 | 36,689,271,802 | −0.14% | 3.76 / 3.14 |
| `bench_search` | 653,359,076,825 | 652,331,561,251 | −0.16% | 43.59 / 40.26 |

#### Performance review decision

Advance to `compress`. The engine tree at review commit `76952e16e` matches the measured candidate `a8a785a3a`. The CPU profile attributed 61 of 164 replicate-count search samples to rechecking the full offer. The commit now checks one count. That saved 38.5% of instructions per reply at 16 sources. At the original-target checkpoint, the four-source case cost 2.8% more and the larger cases cost slightly less. The profile showed no full-offer scan there.

On the same M4 Max, a fresh uninstrumented release run retired 36,685,765,783 instructions in `bench_steps` and 652,303,171,460 in `bench_search`, respectively 0.58% and 0.53% below the repeat measurements of Task base `9b7f9d32df`. The 117,146-step digest and all three full search digests matched, with zero caps. The five guest recipes reproduced the 384-row digest. All four directed Consign tests passed in debug, including rejection of a stale, unaffordable count followed by a successful legal choice. The pass verifier also records a pass for the measured engine commit.

The remaining superlinear trigger count at both Consign checkpoints follows from four simulations per offered action and one prowess trigger per source per simulation. At 16 sources, all 1,088 source visits matched triggers. The profile and instruction counts identify no further guest-specific regression. Shared payment, layer rebuild and fork costs remain follow-ups for `engine-performance`. Host contention limits the speed claim to retired instructions.

---

## Build slices (riskiest primitive first)

### Slice 1 — Necrodominance (M1–M4): built in `70d1980cd`. 5 directed tests in `cards/tests/cards/mh3.rs`; observability + catalog roots, `rules_tests` (296), `card_tests.py` pass. M3 shipped as `GraveyardMover::OwnedBy(Actor)`; M4 shipped as `EntryChoiceKind::LifeToPay` on the existing `ChooseEntryValue` number choice (no new Effect/Decision; payments cap at 255). See `scratch/questions.md`. Deferred to CI/handoff: Python suites (no built extension in this checkout), full card roots, reprints/boosters/Scryfall rows (Slice 4).

### Slice 2 — Flesh Duplicate (M5): built in `b384199c6`. 4 directed tests in `cards/tests/cards/who.rs`; observability (99), catalog (22), s_z (156), `rules_tests` (296), engine lib `state_edit|counter|ward|copy` (74), `card_tests.py` pass. Vanishing is `StaticAbility::Vanishing(u8)` (0 = bare); entry counters read the entering face like loyalty/lore; `StaticAbility::keyword_triggers` is the one Ward/Vanishing trigger expansion; `GameEvent::LastCounterRemoved` comes from `Game::change_counter_total`. See `scratch/questions.md`. Deferred: Python suites (no built extension), stress recipe `flesh-duplicate-vanishing` (Slice 4), possible Engine Budget digest move from the new event.

### Slice 3 — Consign to Memory & Mind Twist (M6–M7): built in `d068e1612`. 3 directed tests in `cards/tests/cards/mh3.rs` (targets, replicate retarget, countering the replicate trigger), 3 in `lea.rs` (X clamp/zero, seed replay, Necrodominance exile batch), 1 text test in `ability_description.rs`; roots m (130), h_l (103), observability (99), catalog (22), fra `curse_marred`, engine lib `target|impact|ability_description` (71), `rules_tests` (296) pass. M6 shipped as `TargetSpec::AbilityOrSpellMatching { ability: StackAbilityKind, spell: CardPredicate }` (no `Option`, no `ActivatedOrTriggered`); `StackObject::ability_kind()` is the one kind read. M7 shipped as planned (`DiscardAtRandom { who, count }`, one `choose_multiple` batch). Replicate copies' new-target offers omit the current target (existing behavior). Deferred: Python suites, stress recipes `consign-replicate` / `mind-twist-necro` (Slice 4).

### Slice 4 — Composing guests, printings, fixtures, stress states: built in `632c852f0` (cards, reprints/boosters rows, Scryfall rows) and `6e5be7603` (`examples/bench_states/spg.rs`: `necro-pay-life`, `consign-replicate`, `flesh-duplicate-vanishing`, `mind-twist-necro`, `splinter-twin-board`). Directed tests: `tmp` 1, `lrw` 2 (printed-order bullets with Necrodominance; Banishing Light returns mid-resolution per CR 610.3c), `wwk` 2 (cost reduction incl. changeling and Consign countering, tutor), `roe` 5 (copy + end-step exile, LKI, opponent activation, Consign counters delayed trigger, Flesh Duplicate copy keeps vanishing 3). `spg_stress_shapes_reach_their_choices_at_every_size` covers 4/8/16. Deferred: Academy fixture refresh and tour (see handoff record).

### Slice 5 — Concept-review fixes F2–F4: built in `632148c83`. F2 `EntryChoice::Number(u32)`, no payment cap (`mh3.rs` pays 256 and 300 at 300 life); F3 one `Game::skipped_step` rule read by `skip_steps_if_required` and `step_after_passes` over `turn::position_after` (lib `flow::step_skip_tests`, 2); F4 enumerated `ability_index` for layer `GrantStatic` keyword triggers (`who.rs` `granted_vanishing_triggers_are_distinct_abilities_of_the_grant`), `maximum_hand_size` cites CR 613.11. No finding changes later passes.

### Slice 6 — Built in `a8a785a3a`. X offers and commits share one legality check. Committing a replicate count prices only the chosen count. Measurements are under “Consign search profile.”

## Review targets
All four post-Slice-5 targets met per the concept review at `c5b2ed4c7` (`.lf/scratch/concept-review.html`): uncapped life payment (300 life pays 256 and 300), one `Game::skipped_step` rule, distinct granted `ability_index`, Slice 1–4 checks unchanged. No open target; the remaining review finding (F1) is deferred below.

The reading order in `scratch/tour.yaml` covers the shared step-skip rule, its directed tests and the X announcement change.

## Deferred findings
- **F1 — fold the six stack-target `TargetSpec` variants** (`Spell`, `SpellMatching`, `Ability`, `AbilityOrSpellMatching`, `SpellOrAbility`, `SpellOrAbilityWithSingleTarget`; `managym/state/src/ability.rs:3290-3320`) into one `StackObject { spells, abilities, single_target }` spec. **File Task.** Separate outcome; it changes catalog program tokens for every counterspell and Stifle-style card and likely needs a declared `pinned_pilot.py` record, which a person decides. `AbilityOrSpellMatching` stays in this branch.
- **`SkipStep(Untap)` would not fire** (a new turn enters untap without `advance_step`). **Drop** — no card uses it.
- **SBA counter annihilation and 0-loyalty paths emit no `LastCounterRemoved`.** **Drop** — no card triggers on those kinds (also in `scratch/questions.md`).
- **`EntryChoiceKind` naming** now carries a payment (`LifeToPay`). **Drop** — revisit only if `EntryChoiceKind` is renamed for its own reasons.

- **`turn::position_after` ignores scheduled additional combats.** Skipping a combat phase while an extra combat is pending skips only the original phase, as before. **Drop** — no card in this batch reaches it.

## Handoff check record
- Final build slice, tested at `6e5be7603` (+ fixture refresh): card roots h_l 105, m 130, n_r 128, s_z 159, catalog 22 (incl. `scryfall::`), observability 99 (6 s); `conformance_tests` 3 (91 s); engine lib `state_edit` 23; `card_tests.py`; `verify_plan.py run --base 130ed8deb` passed in 60 s (rules_tests 296, vector_env 40); bench_states `spg_stress`, `vow_stress`, `recipes_reach_large_boards`; release extension rebuilt (124 s); pytest `test_text_observation -k "label or every_observed_field"` 14, `test_input_scales` 14, `test_effect_vocabulary`+`test_admission`+`test_pinned_pilot` 21, `test_game_state_edits` 30, `tests/academy/test_choice_navigation.py` 8. Academy fixtures refreshed; `scratch/tour.yaml` rewritten.
- Slice 5 review fixes, tested at `632148c83`: engine lib `step_skip|layers|tick|entry|state_edit` 54 (89 s build); card roots m + observability + s_z 389 (61 s); `verify_plan.py run --base 670ce72e1` passed in 245 s (conformance_tests, rules_tests, every card root, dev extension build, pytest 224); bench_states `spg_stress` (`--features benchmark`, 46 s). Academy fixtures not refreshed (no offer label or serialized shape changed); `scratch/tour.yaml` still pins `c60153bde`.

- Slice 6, tested at `a8a785a3a`. Catalog check passed in 3.8 s. Nine directed tests across MH3, GPT, TLA and BFZ passed in 0.1 s after a 47 s build. The pass verifier against `9db1755fb` passed in 245 s, covering 3 conformance, 296 rules, 2,215 card, 40 vector and 224 Python tests. The 18 layer-cache and payment checks passed in 0.9 s and all six debug benchmark self-tests passed in 37.5 s including the build. The uninstrumented release and guest recipe results are in “Consign search profile.”
