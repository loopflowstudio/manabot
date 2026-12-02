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

### Slice 11a — Built in `d77fd33f3` and `7f37d6f3b`. `Game` size: boxing `TurnState::combat_attackers` (a 256-byte `Option<CardPredicate>` set only during an attacker-restricted extra combat) brought Linux x86_64 `Game` 5280 → 5024 and macOS 5256 → 5008, with no wire change. Prior-art audit (phase-rs, Forge, XMage) recorded in `scratch/questions.md`: `BlockersCommitted` now lists a blocker once (CR 509.3a, latent), and a directed test proves Tetsuko still damages the blocker's controller after the blocker leaves. Checks: hash identity test, `public_schedule` lib tests, `bumi_unleashed` and both Tetsuko card tests.

### Slice 11b — Built in `dff6e1f25` (fixtures `65519e365`). `EffectValue::TurnHistory { who, count: TurnCount }` replaces six per-field values (three main-era tokens retired); every `PlayerTurnHistory` write goes through `turn_history_mut` and every history reader declares the `history` revision. Debug checks passed: `fra::`+`observability::` (260), `tla::`+`fdn::` (690), engine `rules_tests`/`match_state_hash_tests` trigger/history/turn/hash filters, `public_api.py check`; on a dev-profile extension the pinned pilot passed unchanged (no break recorded), record vocabulary (13), effect vocabulary (15), text observation history/turn (11). Academy fixtures moved digests only. `test_record_coverage` random sweep exceeded 5 min only from host load (~160 on 16 cores; a 4-game sweep ran 4.2 s CPU in 54 s wall, every id covered); left to CI.

### Slice 12 — Built in `8e83472eb` (F9, F10). `TurnCount::{CardsDrawn, PermanentsSacrificed}` and `Condition::this_turn_at_least(who, count, n)` replace `CardsDrawnAtLeast`, `SacrificedThisTurnAtLeast`, `OpponentLostLifeThisTurnAtLeast`, `CreatureDiedThisTurn` and `EffectValue::PermanentsSacrificedThisTurn` (ten tokens retired in `token_renames.rs`); the printed wording survives through `this_turn_at_least_text` (directed test `this_turn_thresholds_keep_their_printed_wording`). `LifeTotal`/`LifeAboveStarting`/`TurnHistory` share one resolution-only arm accepting `EachPlayer`. Debug checks passed: full `fra` (164), `fdn` (202), `tla` (493), `observability` (97) roots, `mkm::`/`mid::`/`zen::`, engine lib `coupled`/`statics::`/`ability_description` filters. Deferred (no venv in this checkout; host load ~27): extension rebuild, pinned pilot (token-only change on Lyra/morbid/sacrifice cards; record a break if it drifts), record/effect vocabulary, `public_api.py check`, Academy fixture refresh if digests move.

### Slice 13 — Next (concept review `c74befa6d`, F12 + F13), one pass.
- F12: convert the four hand-built thresholds to `Condition::this_turn_at_least`: `managym/cards/src/fra.rs` Darklight Phoenix (`EachPlayer, CreaturesDied, 2`) and Kiora of Salt and Sand (`You, LoyaltyActivations, 1`), `m21.rs` Sanguine Indulgence (`You, LifeGained, 3`), `blb.rs` Lunar Convocation `you_did` (`Gt 0` → at least 1). Existing directed tests pass unchanged; grep leaves no `Condition::compare(EffectValue::TurnHistory` in card files.
- F13: replace the `(who, count, n)` table `this_turn_at_least_text` (`managym/src/agent/ability_description.rs` ~588) with one clause per `TurnCount` filled from `player_description(who)` and `n` (singular "a creature"/"a card" at n = 1), rendering integer `Gt k` as `Ge k+1`; `TargetClause` readers keep the symbolic fallback. Rewrite `this_turn_thresholds_keep_their_printed_wording` as one case per `TurnCount` plus Darklight Phoenix ("2 or more creatures died this turn"). Choice for review: digits, not words ("two or more"), matching every other generated description; Oracle words passed over for consistency. "at least N cards" becomes "N or more cards".
- Then the Python checks owed since Slice 12 (venv needed: `uv venv --python 3.13` + sync if absent): dev-profile extension rebuild, `tests/model/test_pinned_pilot.py` (record a break with `--reason` only if Slice 12's token retirements drift it), record/effect vocabulary tests, `uv run python scripts/public_api.py check`, `scripts/refresh_academy_fixtures.py` (F13 may move labels).
- Teaches: whether any recorded Academy label or pilot input reads threshold text (expected: labels only).

## Status

All 103 cards are built (existing composition 93/93, event history 40/40); Slices 1–12 are built. Remaining: Slice 13, then `compress`, `pr-publish`, `ship-review`. Engine Budget digests moved (card-perf above): adopt with `scripts/engine_budget.py record --reason` when CI runs.

## Review findings settled

Concept review `c74befa6d` (after Slice 12): F12, F13 → Slice 13. Prior art: phase-rs templates condition text from the type (adopted shape); XMage's per-condition `toString` is the table F13 removes.

Concept review `bfc53721b` (after Slice 11): F9, F10 → Slice 12. F11 (a discard replaced into a library is marked `CardMoved.visible`; CR 701.9c) dropped: no card both discards into a library and triggers on the discarded card's characteristics. Open for a later card: a turn axis on `TurnHistory` when a second card reads last turn (expose whole previous history vs only read fields).

Concept review `c354d6dc2`:

- F1 (granted/copied self-discard), F2 (two discard cost fields): fixed in Slice 9.
- F6: fixed in Slice 10.
- F7 (`Discards { card: This }` leaves `who`/`per` free): dropped. Only the owner discards from hand, no card writes the bad combinations, and a separate variant would reopen F1.
- F8 (`CostComponent::Discard` vs `DiscardMatching` bridged by equality to the default predicate): dropped. `Discard` is a `main` learning token used by resolution payments; merging costs a token rename and pilot record for no player-visible gain.
- "Caused by an opponent" discard (cause vs discarder): not modeled; no FRA card needs it. Separate outcome when a card does.

## Deferred findings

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
