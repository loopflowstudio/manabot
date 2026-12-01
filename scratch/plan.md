# MTG-542 Plan: Close FRA Part 1 (`01_existing_composition` + `03_event_history`, 103 cards)

Base commit: `cef3a3206f699b0db14d31df1f3adf6258ea60ce`
Set ledger: `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl`
Out of scope (owned by sibling Task MTG-543): `02_resumable_results_choices`, `04_cast_payment_permissions`, `05_loyalty_tokens_emblems`, `06_preparation`, `07_characteristics_identity`, `08_replacements_rules_procedure`.

## 1. Cohort Audit (against `managym/state/` and `managym/cards/`)

| Category | Count | Details |
|---|---:|---|
| Missing in `01_existing_composition` | 68 | 67 compose from today's types (+ 3 tokens, 3 reprints); 1 (`Solitary Cell`) needs filtered discard activation cost |
| Missing in `03_event_history` | 35 | 17 compose from today's types (+ 2 tokens); 18 need small shared event-history / trigger / predicate primitives |
| **Total buildable in MTG-542** | **103** | **0 cards blocked on another Task's authority** |
| Already defined in `lea.rs`, missing ledger metadata | 6 | `Unsummon`, `Plains`, `Island`, `Swamp`, `Mountain`, `Forest` — backfill `implementation` entries in `fra.jsonl` in Slice 8 (no card code changes) |

### Reprints (first-printing set modules + `managym/cards/src/reprints.tsv`)

| Card | First printing | Key | First-printing Scryfall ID | Card / test files |
|---|---|---|---|---|
| Last Gasp | `rav` | `rav.last_gasp` | `34e035b3-bd83-43a4-8f31-d2393d29cd94` | `managym/cards/src/rav.rs`, `managym/cards/tests/cards/rav.rs` |
| Blazing Crescendo | `one` | `one.blazing_crescendo` | `d6bfc16a-2871-40a4-b279-636b80491a06` | `managym/cards/src/one.rs`, `managym/cards/tests/cards/one.rs` |
| Yargle, Glutton of Urborg | `dom` | `dom.yargle_glutton_of_urborg` | `645cfc1b-76f2-4823-9fb0-03cb009f8b32` | `managym/cards/src/dom.rs`, `managym/cards/tests/cards/dom.rs` |

Add `fra` reprint entries for all three in `managym/cards/src/reprints.tsv` so `cards_printed_in("fra")` includes them.

### New Tokens (`managym/cards/src/tokens.rs`)

Existing FRA tokens already present: `token.cadet`, `token.heartwood`, `token.beast_4_4_g_trample`, `token.dragon_5_5_r_flying`, `token.treasure`. Five tokens remain:

| Token key | Printing / Scryfall ID | Printed characteristics | Used by |
|---|---|---|---|
| `token.thopter_1_1_c_flying` | `tmbs` `8f4e230e-f604-4803-9cbd-fd08d2863db4` | 1/1 colorless Artifact Creature — Thopter, Flying | Pia, Determined Rebuilder; Saheeli, Jewel of Avishkar; Saheeli, Consul of Oversight |
| `token.mowu` | `tfra` `5868190d-18f6-43b6-af83-9e0ef585687d` | Legendary 3/3 green Creature — Dog named "Mowu" (single-faced `tfra` printing; `gs1` printing is DFC `"Mowu // Mowu"`) | Jiang Yanggu, Never Alone |
| `token.sculpture_treasure` | `tfra` `a0fec445-c6fb-4ca2-b63f-1d608c418a22` | 1/1 colorless Artifact Creature — Sculpture Treasure, `{T}, Sacrifice this token: Add one mana of any color.` (summoning sickness applies per CR 302.6 because it is a creature) | Vraska, Soul of Stone |
| `token.lotus` | `tfra` `c59b7223-00a9-4c0d-896d-1cd463860c40` | colorless Artifact named "Lotus", `{T}, Sacrifice this token: Add three mana of any one color.` (`Effect::mana_choice(["WWW", "UUU", "BBB", "RRR", "GGG"].map(Mana::parse))`) | Kwia Vigorbloom |
| `token.angel_3_3_u_flying` | `tfra` `5165055a-89e1-471b-ac96-732e593c910b` | 3/3 blue Creature — Angel, Flying | Lyra, Tolarian Archangel |

---

## 2. Mechanism-Ordered Build Slices

All slices target ~30–50 minutes each, ordered riskiest primitive first. Update `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl` in each slice for the cards built in that slice. Defer `scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until Slice 8.

### Slice 1 — Built in `835ca2337`. Simultaneous effect and cleanup discards, Tinybones, Titanbones, and Jiang Yanggu passed directed native checks. Attack-player-alone uses CR 506.6, and self-discard requires a visible or revealed source under CR 603.2f. The discard count occupies `player_turn_state` column 16 and is included in canonical state hashes. Slice 2 appends its history columns from 17. Branch-wide Academy fixture refresh and pinned-policy checks remain in Slice 8.

### Slice 2 — Built in `a6c40ee25`. Eight FRA cards read committed current-turn, prior-turn and permanent-lifetime history. All 95 targeted Rust checks passed across the FRA, observation, damage-paying mana and generated schema runs. Prior-turn history is shared by forks and permanent damage flags share one byte. v11 player-turn columns 17–22 and permanent column 62 are occupied. Python runtime, pinned-policy and Academy fixture checks remain in Slice 8.

### Slice 3 — Built in `2964e32e6`. Both Danithas, Tetsuko Umezawa, Pursuer, Roiling Canopy, and Ingris Stingerquill use the shared cast, blocker, and damage rules. All 88 focused Rust checks passed, including the overlap witness after it supplied exact mana. The signed toughness bound fits the existing game-size ceiling by boxing the supertype string. The blocker event is trigger-only. Python runtime, pinned-policy and Academy fixture checks remain in Slice 8.

### Slice 4 — Built in `03ad432a4`. Gallia and Mabel target current-turn battlefield incarnations across seats, and Solitary Cell uses linked exile and filtered payment through committed discard events. Directed Rust checks passed for all three cards, both viewer projections, forced payment, and a hand ability discarding its own source. The effect vocabulary witness passed. LKI retains the entry turn under match-state hash v37. The Python record sweep, pinned-policy, public API, and Academy fixture checks remain in Slice 8.

### Slice 5 — Built in `5c6d314bb`. Seventeen cards and five tokens close the event-history ledger at 40/40. Ten directed scenarios, token key and subtype checks, and Scryfall conformance passed. The fixture also backfills 16 cards from prior slices. Mowu and Sculpture Treasure have directed native tests here and gain their card creator references in Slice 8.

### Slice 6 — Built in `0359fc633`. Added 24 FRA cards, including Last Gasp and Blazing Crescendo in their first-printing modules. All 21 directed scenarios, eight printing checks, and Scryfall conformance passed. The witness animates Memory Trap so Flickering Hound can target it, and Predictive Preparations applies its counter to every chosen legal target. The ledger is 44/93 for existing composition and 40/40 for event history. Slice 7 adds the remaining red and the selected green and multicolor cards.

### Slice 7 — Built in `736a51dc1`. Added 22 red, green and multicolor FRA cards; all 24 directed scenarios, eight printing checks and Scryfall conformance passed. The ledger is 66/93 for existing composition and 40/40 for event history. Implicit target inference binds only the first `ObjectSelector::Target` it finds, so a spell with two targets needs explicit `TargetClause`s (Twisted Fates); Slice 8's multi-target cards should use clauses too.

### Slice 8 — Built in `ace9f44cb`. Twenty FRA cards and Yargle, Glutton of Urborg (dom.rs and a reprint row) close existing composition at 93/93; event history remains 40/40. The six lea.rs cards gained directed evidence. All 22 directed tests passed, along with the full `fra::`, `dom::` and `scryfall::` filters (180 tests) and the token creator-reference witness. Branch-wide checks passed on a dev-profile extension: `public_api.py check`, pinned pilot plus record coverage and named layout (17 passed), and the turn and lifetime history text test. The pinned game was recorded again because lifetime `damage_history` keeps copies with different damage histories from folding into one combat offer (decision 44 of the Gray Ogre/Badgermole Cub game). The Academy fixtures were refreshed and only their digests changed.

### Slice 9 — Built in `726a80e06`, `910310dcf`, `7ff07093d`. `Discards { who, per, card: TriggerSubject }` replaces `ThisDiscarded` and the trigger-only `CardDiscarded`: a discarded card everyone saw (`CardMoved.visible`, serde-skipped) is a trigger source whose hand abilities alone see the discard, and `CardsDiscarded` carries its cards for batch subjects. `discard_card: Option<Box<CardPredicate>>` replaces the two cost fields. The engine grants nothing to hand cards, so the directed test proves hand-only gating and battlefield per-card/batch subjects instead of a granted trigger (it fails with the gate removed). No `token_renames.rs` entry: neither name reached `main`. Checks: `fra::`/`tla::`/`observability::`/`scryfall::` (754) and the full engine debug suite passed; pinned pilot passed unchanged, so no break was recorded; `public_api.py check`, record vocabulary/coverage/effect vocabulary (32) passed; Academy fixtures moved digests only. Also fixed pre-existing branch breakage the debug suite exposed: lib tests did not compile (missing `PlayerData` field; test-only payment counters over the `Game` size ceiling), four protocol schemas lacked the turn-history fields, and the semantic-kernel evidence predated the FRA catalog (re-recorded; command lines identical with and without this slice). Reviewed in `c354d6dc2` (findings below).

### Slice 10 — Built in `38549b6ce` (F6). A `Discards { per: Batch }` trigger filters the batch in the per-event emit and binds `TriggerMember::Cards(matching)`: `TriggeringAmount` counts only matching cards and `Remembered` binds them (as `AttackBatch` does); the old any-match arm is gone. Directed test `fra::discard_batch_trigger_binds_only_matching_cards` (cleanup discard of Hill Giant + Plains gains 1 and returns only the Giant; two Plains do not fire) fails on the old matcher (gained 2). Checks: `fra::`+`observability::` (259) and engine `trigger` debug filters passed; `public_api.py check` passed. Tinybones, the only batch discard card, uses an any-card subject, so no game changes: pinned pilot and engine budget left to CI without an extension rebuild.

### Slice 11 — Ship-review cleanup pass: turn-history unification (F3), `Game` inline size ceiling, and prior-art audit against `phase-rs`, Forge, and XMage (next pass)
- **Trigger:** Ship-review direction (`scratch/ship-review-decisions.md`, 2026-12-01). Run one focused cleanup pass on MTG-542's own mechanisms, then let `card-review` inspect the result against `phase-rs/phase`, Forge, and XMage.
- **1. Unify player turn-history readers and write authority (F3, informed by `phase-rs`'s `crates/engine/src/game/ledger.rs`):**
  - Replace per-field `EffectValue::{LifeGained,LifeLost,LoyaltyActivations,CardsDiscarded,CardsFromLibraryToGraveyard}ThisTurn`, `CreaturesDiedThisTurn`, and the `Condition::*ThisTurn` / `*AtLeast` family (where they read `PlayerTurnHistory` counters/flags) with one `EffectValue::TurnHistory { who, count: TurnCount, turn: HistoryTurn }` (and comparison `Condition`, keeping every `LastTurn` reader policy-visible—only admit `LastTurn` for projected observation fields or assert projection coverage).
  - Route `PlayerTurnHistory` writes (`zones.rs`, `proposed_event.rs`, `damage.rs`, `resolution.rs`, `turn.rs`) through one authoritative `TrackedState` recording entry point so revision invalidation (`Revisions::history` vs `Revisions::life`) and canonical hashing have one owner.
  - Record every replaced learning token in `managym/src/cards/token_renames.rs`, update ability descriptions and `observability.rs`, and re-record `tests/fixtures/pinned_pilot/v11/game.json` if needed (`scripts/pinned_pilot.py record --reason`).
- **2. Fix `size_of::<Game>() <= 5248` on Linux x86_64 without raising the ceiling (informed by `phase-rs`'s `crates/engine/src/types/game_state_size.rs`):**
  - CI failed at `managym/src/flow/game.rs:1244` (`assert!(size_of::<Game>() <= 5248)`) on `x86_64-unknown-linux-gnu`.
  - Pack `PlayerTurnHistory`'s boolean turn flags (`scried`, `surveilled`, `searched_library`, `warped`, etc.) into a compact bitflag byte (like `PermanentDamageHistory`), narrow counts where lossless (`u16` if safe across serialization/overflow), and/or box cold sub-structs so `size_of::<Game>()` has comfortable margin below 5248 (and `GameState <= 4096`, `TrackedState <= 4136`) on both 64-bit x86_64 Linux and aarch64 macOS without raising ceilings.
- **3. Audit MTG-542's trigger indexing & discard/blocker triggers against `phase-rs` (`crates/engine/src/game/trigger_index.rs`, `triggers.rs`), Forge, and XMage:**
  - Verify exhaustive event-kind / trigger classification (no silent wildcard `_` drops), live-zone / hand-only gating (`CardMoved.visible`, `trigger_functions_in_hand`), and zero unnecessary scans on non-discard / non-blocker events. Document any adoptable finding or deliberate divergence in `scratch/questions.md`.
  - Read Phase, Forge and XMage regression and edge-case tests for
    turn-history rollover and committed outcomes, discard batching and
    source visibility, and completed block declarations. Record the
    relevant source scenarios and write directed Rust tests using managym's
    fixtures that fail when the corresponding rule regresses.
- **4. Refresh branch-wide contracts after the pass:**
  - `uv run python scripts/public_api.py check`, `tests/model/test_pinned_pilot.py`, `tests/model/test_record_coverage.py`, `tests/env/test_named_observation_layout.py`, `tests/semantic/test_text_observation.py`, `scripts/refresh_academy_fixtures.py` (if digests move), `scratch/tour.yaml`, and focused Rust tests (`fra::`, `observability::`, `trigger`, `turn`, and `cargo check --manifest-path managym/Cargo.toml --lib` to verify the non-test `size_of::<Game>()` compile-time assert!).
- **Out of scope for Slice 11 (separate Tasks):**
  - Hybrid mana (`AnnounceHybrid`, `monocolored_hybrid`) and F15 (`PaymentCost` migration) live on sibling `MTG-543` (already running Passes 10–12).
  - Engine-wide `StaticSourceIndex` (layer generator indexing from `phase-rs`) belongs in its own `engine-performance` Task.

## Status (reopening for Slice 11 after ship-review)

All 103 cards are built (existing composition 93/93, event history 40/40). One cleanup pass remains: **Slice 11** above, followed by `card-review` (with `phase-rs/phase`, Forge, and XMage prior-art check), `realign`, `card-perf`, `compress`, `pr-publish`, and `ship-review`.

## Review findings settled (concept review `c354d6dc2`)

- F1 (granted/copied self-discard), F2 (two discard cost fields): fixed in Slice 9.
- F6: fixed in Slice 10.
- F7 (`Discards { card: This }` leaves `who`/`per` free): dropped. Only the owner discards from hand, no card writes the bad combinations, and a separate variant would reopen F1.
- F8 (`CostComponent::Discard` vs `DiscardMatching` bridged by equality to the default predicate): dropped. `Discard` is a `main` learning token used by resolution payments; merging costs a token rename and pilot record for no player-visible gain.
- "Caused by an opponent" discard (cause vs discarder): not modeled; no FRA card needs it. Separate outcome when a card does.

## Deferred findings

- **F3, turn-history readers:** promoted into **Slice 11** above.
- **Engine-wide `StaticSourceIndex` (from `phase-rs` comparison):** candidate separate `engine-performance` Task (index continuous-effect generators at the top of `evaluate_layers` so layer evaluation scales with generators instead of `|battlefield|`).
- Nit kept: `min_toughness: Option<u8>` beside `max_toughness: Option<i32>` is defensible (negative toughness); revisit only if F3's comparison form lands.

---

## 3. Large-Board Stress Shapes for `card-perf`

When `card-perf` runs `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml`, exercise these existing states plus any compact new FRA recipe needed for uncovered mechanics:

1. **Mana-token flood (`duplicate-tokens`, `diverse-mana`, plus new compact recipe with `Vraska, Soul of Stone` / `Sculpture Treasure` & `Kwia Vigorbloom` / `Lotus` tokens at sizes `4,8,16`):**
   - `Sculpture Treasure` and `Lotus` each add a tap+sacrifice any-color (1 or 3) mana ability (`actions`, `step:cast`, `clone`, `observe`); check payment solver `calls` and `states` scale linearly.
2. **Life-gain / token creation burst (`mixed-life-gain`, `collector-food`, plus `Germinate Recruits` creating `N` `Cadet` tokens with `Proctor of Potential` / `Mabel, Valley Hero` / `Greenhouse Propagator` on board):**
   - Checks trigger indexing (`triggers`), resolution (`step:resolve`), and `observe` at sizes `4,8,16`.
3. **Blocker-trigger & cast-target trigger fanout (`triggers`, plus compact recipe with `N` copies of `Tetsuko Umezawa, Pursuer` vs `N` 1/1 blockers, and `N` copies of `Danitha, Spear of Agony` / `Danitha, Sword of Hope` on targeted spell cast):**
   - Checks `step:block` (`BlockersCommitted` + `max_toughness` / `any_of` matching) and `step:cast` (`TriggerCondition::AnyOf` + `SpellTargetFilter::TargetsMatching`) scale linearly without rescanning non-matching sources.
4. **Simultaneous multi-card discard (`blast-discard`, plus `Tinybones, Pocket Nuisance` + `DiscardHand` / multi-card `Decision::Discard` at sizes `4,8,16`):**
   - Verifies `Decision::Discard`'s `selected` vector and `CardsDiscarded` batch trigger avoid quadratic trigger or offer growth.
5. **Intervening-if board count on ETB (`Roiling Canopy` + `N` Forests entering) & static keyword grants (`diverse-statics`, `duplicate-creatures` with `Ruric Thar, Magecrusher`, `Samut`, `Marwyn`, `Gallia`, `Surveillance Phantasm`):**
   - Verifies `Except::Triggering` board-count evaluation and `characteristics` layer rebuilds stay linear.
6. **Graveyard & hand activation enumeration (`graveyard-routes`, `profile-hand`, plus `Solitary Cell` with mixed legendary/nonlegendary hands of size `4,8,16`):**
   - Verifies `priority_card_ability_actions` (`Grim Repriser`, `Proctor of Potential`, `Blessed Ghoul`, `Cryotheory Adept`, `Sureshot Sower`, basic landcycling) and `CostComponent::DiscardMatching` feasibility probes stay linear.

---

## 4. Author's Synergies & Key Cross-Card Interaction Checks

- **Discard synergy engine:** `Tinybones, Pocket Nuisance` + `Titanbones, Towering Heart` + `Jiang Yanggu, Alone` + `Solitary Cell` + `Stinging Vitriol` + `Garruk, Veiled Butcher` (`-3`). Checks simultaneous batching (1 trigger for Tinybones on multi-card discard), self-discard under exile replacement, turn discard counting, and filtered legendary discard cost.
- **Scry/Surveil synergy engine:** `Proctor of Potential` + `Surveillance Phantasm` + `Desperate Futurescribe` + `Denzilore Fatehold` + `Saheeli, Consul of Oversight` + `Proft, Consulting Detective` + `Cruel Calculations`. Checks instruction history vs actual library-to-graveyard card movement (including replacement redirection and empty-library surveil).
- **Noncombat damage & prior-turn engine:** `Koth, the Geomancer` + `Ingris Stingerquill` + `Master of Barbs` + `Grim Repriser` + `Command the Stage` + `Screeching Soulbreaker`. Checks damage source identity (lifelink on attacker via `DealDamageToPlayer::by`), current-turn vs prior-turn noncombat damage rollover, and prevention to 0.
- **Life-gain & token engine:** `Koth of the Homestead` + `Greenhouse Propagator` + `Kwia Vigorbloom` + `Bloombrute` + `Unflinching Hortimancer` + `Lyra, Archangel of Dawn` + `Germinate Recruits` + `Jiang Yanggu, Never Alone`. Checks gross life gained vs net life change, once-per-turn quotas, Lotus 3-of-one-color payment, and end-step untapping of noncreature tokens with stun replacement.
- **Artifact / counter / entered-this-turn aggro:** `Gallia, the Merrymaker` + `Mabel, Valley Hero` + `Vraska, Soul of Stone` + `Saheeli, Jewel of Avishkar` + `Samut, Hazoret's Champion` + `Aerid Konstrari` + `Craterclaw Colossus` + `Pia, Determined Rebuilder` + `Edgar, Moonlit Sovereign`. Checks exact-incarnation `entry_turn`, summoning sickness on creature mana tokens (`Sculpture Treasure`), and artifact counts including freshly created tokens.

## card-perf (2026-11-30)

Release `bench_steps`/`bench_search` (no `benchmark` feature), base `b97334650` vs this branch, same M-series host, `/usr/bin/time -l` retired instructions:

| benchmark | base | branch | change |
|---|---|---|---|
| bench_steps | 37,022,882,338 | 35,938,843,172 | -2.9% |
| bench_search | 634,036,834,351 | 627,970,708,838 | -1.0% |

Digests differ (steps base 9897414478134187774 vs branch 14376018159429316568; search base 12945150739141146268 / 16432375288198849020 / 200128212830785895 vs branch 10922039126271956452 / 2451713630975542384 / 8584956419611041454). Expected: the branch moves the match-state hash to v37 and adds definitions that shift name-ordered ids, so Engine Budget will need `scripts/engine_budget.py record --reason`. `bench_states` was not run (host load ~17 on 16 cores); no new-card shape was measured. Routed `clean`.

`bench_states` follow-up (load ~8 on 16 cores): the example no longer compiled after Slice 9 added `CardMoved::visible`; the harness's synthetic hand-to-battlefield move now sets `visible: true`. Ran `duplicate-tokens`, `diverse-mana`, `mixed-life-gain`, `collector-food`, `triggers`, `blast-discard`, `myojin-discard`, `diverse-statics`, `graveyard-routes`, `profile-hand` at 4,8,16, and the four with the steepest search growth against base `b97334650`. Work counters are identical to base except discard trigger scanning: `myojin-discard` `step:resolve` `trigger_sources` 0 → 9/17/33 and resolution search 0 → 68/132/260, linear in discarded cards (2N+1 per batch); `blast-discard` search `trigger_sources` +4/+8/+2. Steep search rows (`diverse-mana`, `profile-hand`, `diverse-statics`) match base and are the documented residuals. No FRA-specific recipe was added. Routed `clean`.
