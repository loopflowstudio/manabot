# MTG-544 Plan: 10 FDN Special Guests (SPG) Cards & FDN Play Booster Pool

## 1. Cohort Audit & Ledger Reconciliation

All 10 missing Foundations Special Guests (`SPG`, collector numbers `74`–`83`, released `2024-11-15`) were audited directly against Scryfall Oracle text/rulings, `managym/state/src/`, `managym/src/flow/`, and `managym/cards/src/`.

- **Ledger status**: `.lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl` intentionally excludes SPG cards (per `fdn.md`). `.lf/wave/coverage/research/standard-2026-11/sets/ecl.jsonl` tracks `Bloom Tender` (`layered-colors-and-vivid`, dependency `dynamic-mana`: *"Tap produces one of each represented permanent color, excluding colorless and respecting layered changes"*), which Slice 1 fulfills completely.
- **No cards blocked on another Task**: **0 cards** require marking pending in a ledger. All 10 cards are buildable in this Task:
  - **3 cards need small shared primitives / a targeted shared fix**: `Bloom Tender`, `Sphinx's Tutelage`, `Fiend Artisan`.
  - **7 cards compose directly from today's native rules types**: `Akroma's Memorial`, `Paradise Druid`, `Embercleave`, `Goblin Bushwhacker`, `Condemn`, `Temporal Manipulation`, `Grim Tutor`.
- **First-printing placement** (`managym/cards/src/lib.rs` files every card once under its first printed set): 8 cards append to existing set modules (`eld`, `zen`, `dis`, `war`, `iko`, `ori`, `p02`, `fut`); 2 cards add new set modules (`eve.rs` for `Bloom Tender`, `s99.rs` for `Grim Tutor`, registered in `managym/cards/src/lib.rs` and `managym/cards/tests/cards.rs`).

| # | Card | First-Printing Key & Scryfall ID | FDN SPG Printing ID (CN) | Group | Mechanism Summary |
|---|---|---|---|---|---|
| 1 | **Bloom Tender** | `eve.bloom_tender` (`d7cc2828-dfe7-410b-9735-10bb7211f0f5`, new `eve.rs`) | `ef1b78d9-8f09-4d67-ac6b-45204e525b35` (#79) | Shared primitive | Dynamic multi-color mana output over effective Layer-5 colors (`Effect::AddManaPerColor`) |
| 2 | **Sphinx's Tutelage** | `ori.sphinx_s_tutelage` (`4d90c3b0-f958-4a15-94a1-9bf1b0a9ac2a`, `ori.rs`) | `94a3673b-6003-4612-a8f6-02829aa9de7d` (#75) | Shared primitive | Conditional do-while repeat (`Effect::RepeatWhile`), shared-color check (`Condition::ObjectsShareColor`), CR 701.13c public-zone mill tracking |
| 3 | **Fiend Artisan** | `iko.fiend_artisan` (`6cd9d800-6d31-42e2-87d2-772db0ff95ed`, `iko.rs`) | `50a31dde-29b0-4c6f-b345-ae3c984cd1c7` (#83) | Shared fix + composes | Fix `activation_x_payable` to reserve sacrifice candidate (`announces_x` + `sacrifice`); Layer-7c `LayerCount::Graveyard` + hybrid `{B/G}` + `SelectCards` library-to-battlefield |
| 4 | **Akroma's Memorial** | `fut.akroma_s_memorial` (`d2cb3bdf-dff5-4285-ad67-ae7ca84c9fbc`, `fut.rs`) | `7c23360d-ff57-412c-9899-6050cb481da6` (#81) | Composes today | `StaticKeywordGrant` (5 keywords) + `StaticAbility::continuous` with `Modification::GrantStatic(Protection(Black))` and `Protection(Red)` |
| 5 | **Paradise Druid** | `war.paradise_druid` (`6ed8d9e7-cdad-450d-8329-fa653d387a63`, `war.rs`) | `fa8f7b06-48cc-4b89-a3f8-27179aec9fc0` (#80) | Composes today | `StaticKeywordGrant(This, Not(SourceTapped), Hexproof)` (already tracked by `layers.rs` `state.tapped` + `DerivedCache::invalidate`) + 5-color `Effect::mana_choice` |
| 6 | **Embercleave** | `eld.embercleave` (`aaae15dd-11b6-4421-99e9-365c7fe4a5d6`, `eld.rs`) | `32bee083-859e-407c-99ad-3fb74b1d4233` (#77) | Composes today | `Flash`, `CostsLessPerPermanent(attacking creature)`, ETB `AttachSourceTo`, `Attached` +1/+1 + DoubleStrike/Trample, `Equip {3}` |
| 7 | **Goblin Bushwhacker** | `zen.goblin_bushwhacker` (`4085a5bf-a71b-4c73-9b39-0dcc328fe11b`, `zen.rs`) | `052df800-9f13-4469-9e8c-16d327025aa0` (#78) | Composes today | `AdditionalCost::Kicker({R})`, ETB `intervening_if: Some(Condition::Kicked)` -> `until_end_of_turn` +1/+0 and `Haste` to `each_you_control(creature)` |
| 8 | **Condemn** | `dis.condemn` (`58d4f5a0-b2d0-4a60-b1e1-bb2140abfd6d`, `dis.rs`) | `ee6a541f-a72e-4aa5-bced-430e5158ca85` (#74) | Composes today | `TargetSpec::Permanent(attacking creature)` -> `Move(LibraryEnd::Bottom)` + `ForPlayer(TargetController, GainLife(TargetToughness))` (LKI verified in `resolution.rs`) |
| 9 | **Temporal Manipulation** | `p02.temporal_manipulation` (`b3964160-79d6-4cdd-8b43-7a8f5dde9da7`, `p02.rs`) | `15993df2-e33d-4c0f-9f41-fc1ec4044271` (#82) | Composes today | `Effect::TakeExtraTurn` (LIFO `extra_turns.pop()` verified in `turn.rs:622`) |
| 10 | **Grim Tutor** | `s99.grim_tutor` (`ff00e877-3588-4ba9-a1f2-86f726157017`, new `s99.rs`) | `2449eab9-b05e-40b6-adac-9132007a1af1` (#76) | Composes today | `SelectCards(Zone(Library), default(), min: 1, max: 1)` -> `Move { unrevealed: true, to: Hand }` + `ShuffleLibrary`, then `LoseLife(You, 3)` |

---

## 2. Shared Primitive Designs

All new primitives are small, orthogonal extensions to `managym-state` and `managym::flow` with direct Comprehensive Rules ownership and zero card-specific flags or derived observation columns. Frozen input versions and v11 column layouts do not change; new enum variants append to catalog learning-token vocabulary automatically via serde and are witnessed in `observability.rs`.

### 2.1 Conditional Resolution Loop (`Effect::RepeatWhile`), Shared-Color Check (`Condition::ObjectsShareColor`), & CR 701.13c Public-Zone Mill Tracking

- **CR ownership**:
  - CR 608.2c ("repeat this process" repeats an instruction sequence inside the same resolution frame without re-targeting).
  - CR 105.2 (two objects share a color iff their 5-color W/U/B/R/G masks intersect; colorless objects share no color).
  - CR 701.13c ("An effect that refers to a milled card can find that card in the zone it moved to from the library, as long as that zone is a public zone" — exile via Rest in Peace is public and findable; library via Progenitus's `OwnerLibraryShuffled` is hidden and unfindable, preventing infinite mill loops).
- **Rules types**:
  - `managym/state/src/zone.rs`:
    ```rust
    impl ZoneType {
        /// CR 400.2: public zones (battlefield, graveyard, stack, exile, command).
        pub const fn is_public(self) -> bool {
            !matches!(self, Self::Library | Self::Hand)
        }
    }
    ```
  - `managym/state/src/ability.rs`:
    ```rust
    /// Perform `effects`, then repeat them while `condition` holds after each
    /// iteration (CR 608.2c: "repeat this process"). Executes at least once
    /// inside the same resolution frame without re-targeting.
    RepeatWhile {
        effects: Vec<Effect>,
        condition: Condition,
    }
    ```
    and on `Condition`:
    ```rust
    /// Resolution only: at least two distinct objects named by `of` share a
    /// color (CR 105.2: colorless is not a color).
    ObjectsShareColor {
        of: Box<ObjectSelector>,
    }
    ```
  - `Sphinx's Tutelage` composes cleanly without any card-specific variant:
    ```rust
    Effect::RepeatWhile {
        effects: vec![Effect::MillCards {
            count: EffectValue::Fixed(2),
            target: Some(TargetSpec::Opponent),
            player: None,
        }],
        condition: Condition::ObjectsShareColor {
            of: Box::new(ObjectSelector::Matching {
                of: Box::new(ObjectSelector::CardsThisWay),
                predicate: CardPredicate::nonland(),
            }),
        },
    }
    ```
- **Resolution, targeting & privacy wiring**:
  - `Effect::RepeatWhile` lowers onto the existing `frame.queue` in `managym/src/flow/resolution.rs`: push `Effect::If { condition, then: vec![Effect::RepeatWhile { effects, condition }], otherwise: vec![] }` behind `effects` on the front of `frame.queue`. Any suspending replacement decision inside `effects` (e.g. `OrderReplacement`) suspends and resumes with zero new `Decision` or `FrameCompletion` variants, preserving replay and fork exactness.
  - `managym/state/src/ability.rs`: `effect_target_requirements`, `Effect::target_spec`, `Effect::reads`, `Condition::is_resolution_only` (`true`), `Condition::reads`, `Condition::reads_source` recurse cleanly into `RepeatWhile` and `ObjectsShareColor`.
  - `managym/src/flow/statics.rs`: evaluate `Condition::ObjectsShareColor { of }` over `self.select(of, frame)` (deduplicated by `ObjectId`) using two 5-bit masks `seen` and `shared` (`bits = color_bits & 0b0001_1111`; `shared |= seen & bits; seen |= bits; shared != 0`). O(N), zero allocation.
  - Scope the public-zone arrival filter to mill (CR 701.13c / 400.7h). `EventBinding::ThisWay` also tracks whole-hand discards in `managym/src/flow/resolution.rs` and discard costs in `managym/src/flow/payment.rs`; keep those paths intact. `RevealLibraryTop` writes `frame.this_way` directly. A new binding needs runtime vocabulary coverage in `managym/src/agent/record_vocabulary.rs`.
- **Wire / observation / text / heuristic surfaces**:
  - No new v11 columns or `Decision` variants; `RepeatWhile` and `ObjectsShareColor` serialize into printed learning tokens and are witnessed in `observability.rs`.
  - LLM text (`ability_description.rs`): describe `RepeatWhile` as `"<effects>. If <condition>, repeat this process"` and `ObjectsShareColor` as `"two or more <selector> share a color"`.
  - Heuristic (`knowledge.rs`): visit `RepeatWhile::effects` with `(weight, repeat)`.

### 2.2 X-Cost Activation Sacrifice Reservation (`activation_x_payable`)

- **CR ownership**: CR 602.2b / 601.2b, 601.2f–h (announcing `X` for an activated ability with a sacrifice cost must leave a valid sacrifice candidate that is not already consumed by sacrificing itself for mana).
- **Engine fix** (`managym/src/flow/mana.rs` `activation_x_payable`):
  - Currently `activation_x_payable` checks `announced_obligations` (mana/life/help) without reserving `ability.sacrifice`, unlike `action.rs:826–845` (`can_pay_announced_activation`).
  - Update `activation_x_payable` so when `ability.sacrifice` is `Some(cost)`, it checks whether at least one candidate from `self.payment_candidates(player, &operation, cost)` leaves `obligations` payable with `model.reserve(SourceReservation::owed(id, false, true))` (or `cost.or_mana` is payable when present).
  - Preserves tapping a mana dork for mana and then sacrificing that same creature (since `SourceReservation::owed(id, false, true)` reserves sacrifice, not tap), while preventing a self-sacrificing mana creature (e.g. Blood Pet / Skirk Prospector / Treasure-animated creature) from being double-counted for both `{X}` mana and the sacrifice cost.
- **Wire / observation / text / heuristic surfaces**: None (pure payment-feasibility correctness fix; keeps legal `ActivationX` offers complete and dead-end-free).

---

## 3. Build Slices (Mechanism-Ordered, Riskiest First)

Slice 1 completed in `669c7a7da`. Bloom Tender uses effective colors through `Effect::AddManaPerColor`. All 23 focused Rust checks passed across the initial run and payment fixture rerun, covering layered output, mana triggers, coupled payment, exact forks and learning tokens.

### Slice 2: `Effect::RepeatWhile` + `Condition::ObjectsShareColor` + CR 701.13c Public-Zone Mill + `Sphinx's Tutelage` (`ori.rs`)
- **Scope**:
  - Add `ZoneType::is_public()` (`managym/state/src/zone.rs`), `Effect::RepeatWhile` and `Condition::ObjectsShareColor` (`managym/state/src/ability.rs`).
  - Wire resolution lowering (`managym/src/flow/resolution.rs`), condition evaluation (`managym/src/flow/statics.rs`), mill-only public-zone arrival handling (`managym/src/flow/decision.rs`), LLM text (`ability_description.rs`), heuristic (`knowledge.rs`), and exhaustive observability witnesses (`observability.rs`).
  - Add `ori.sphinx_s_tutelage` (`4d90c3b0-f958-4a15-94a1-9bf1b0a9ac2a`) to `managym/cards/src/ori.rs` and directed tests to `managym/cards/tests/cards/ori.rs`.
- **Focused `cargo test` filter**:
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test cards -E 'test(ori::sphinx_s_tutelage) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym --lib -E 'test(resolution_tests::)'`
- **Constructed interactions**:
  - Draw step / spell draw triggers Tutelage -> opponent mills 2 matching-color nonland cards -> repeats -> mills 2 multicolored cards sharing one color (e.g. W/U + U/B) -> repeats -> stops on land + colored nonland, two different-color nonlands, two colorless nonland artifacts (CR 105.2), or 1-card / empty library.
  - Replacement interaction 1 (public zone): with `GraveyardInstead { to: Redirect::Exile }` (e.g. Rest in Peace / Leyline), exiled matching-color nonlands still repeat (CR 701.13c).
  - Replacement interaction 2 (hidden zone): with `Progenitus` (`Redirect::OwnerLibraryShuffled`), Progenitus shuffles back into the library and is NOT found by `CardsThisWay`, so the loop terminates cleanly instead of looping infinitely (CR 701.13c).
  - Activated ability `{5}{U}: Draw a card, then discard a card` triggers Tutelage itself; Tutelage trigger waits until the activated ability finishes discarding before going on the stack.
  - Replay/fork snapshot mid-trigger and viewer-privacy check (only milled cards become public).
- **Surfaces changed**: Native `managym-state`, `managym` flow/agent, `managym-cards` catalog + `observability.rs`; LLM text & learning tokens (new `Effect::RepeatWhile`, `Condition::ObjectsShareColor` variants). No Python API or v11 layout change.
- **Obsolete symbols deleted**: None (pure addition).

### Slice 3: `activation_x_payable` Sacrifice Reservation + `Fiend Artisan` (`iko.rs`)
- **Scope**:
  - Update `activation_x_payable` in `managym/src/flow/mana.rs` to reserve a `sacrifice` candidate (or pay `or_mana`) so `announces_x()` + `sacrifice` never offers unpayable `X` values when a creature sacrifices itself for mana.
  - Add `iko.fiend_artisan` (`6cd9d800-6d31-42e2-87d2-772db0ff95ed`) to `managym/cards/src/iko.rs` and tests to `managym/cards/tests/cards/iko.rs` (plus a unit test in `managym/src/flow/mana/` if helpful for self-sacrificing mana creatures).
- **Focused `cargo test` filter**:
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test cards -E 'test(iko::fiend_artisan)'`
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym --lib -E 'test(mana::)'`
- **Constructed interactions**:
  - Hybrid `{B/G}{B/G}` casting paid with `{B}{B}`, `{G}{G}`, or `{B}{G}`.
  - Layer-7c P/T scaling: 1/1 with 0 creatures in GY, 4/4 with 3 creatures in GY (noncreature cards and opponent's GY ignored); nonlethal marked damage becomes lethal if a creature card is exiled from controller's GY the same turn (2020-04-17 ruling).
  - Activated ability `{X}{B/G}, {T}, Sacrifice another creature`: sorcery-only, requires another creature (cannot sacrifice itself), summoning sickness blocks `{T}`, searches library for creature with `MV <= X` (including a creature with `{X}` in mana cost treated as `0`, CR 202.3e), puts onto battlefield, shuffles; fail-to-find (`min: 0`) still shuffles and triggers `KeywordAction::Search`.
  - Mana + sacrifice coupling: tapping `Llanowar Elves` for `{G}` and sacrificing it to pay `X = 0` IS legal; with only a self-sacrificing mana creature (e.g. `Skirk Prospector` / animated Treasure) + 1 Swamp, `X = 1` is NOT offered (proving the `activation_x_payable` fix).
  - Cross-card SPG synergy: `Fiend Artisan` putting `Goblin Bushwhacker` onto the battlefield without casting it does NOT trigger Bushwhacker's kicked ETB.
  - Viewer privacy: opponent cannot see unchosen library cards during `SelectCards` search; replay/fork holds across X selection, sacrifice, and search.
- **Surfaces changed**: Native `managym` payment feasibility (`flow/mana.rs`), `managym-cards` catalog. No new rules enum variants, no LLM-text/token schema changes, no Python API or v11 layout change.
- **Obsolete symbols deleted**: None (pure addition + payment-feasibility fix).

### Slice 4: Remaining 7 Composing SPG Cards (`fut`, `war`, `eld`, `zen`, `dis`, `p02`, `s99`)
- **Scope**:
  - `fut.akroma_s_memorial` (`d2cb3bdf-dff5-4285-ad67-ae7ca84c9fbc`) in `managym/cards/src/fut.rs` + `tests/cards/fut.rs`.
  - `war.paradise_druid` (`6ed8d9e7-cdad-450d-8329-fa653d387a63`) in `managym/cards/src/war.rs` + `tests/cards/war.rs`.
  - `eld.embercleave` (`aaae15dd-11b6-4421-99e9-365c7fe4a5d6`) in `managym/cards/src/eld.rs` + `tests/cards/eld.rs`.
  - `zen.goblin_bushwhacker` (`4085a5bf-a71b-4c73-9b39-0dcc328fe11b`) in `managym/cards/src/zen.rs` + `tests/cards/zen.rs`.
  - `dis.condemn` (`58d4f5a0-b2d0-4a60-b1e1-bb2140abfd6d`) in `managym/cards/src/dis.rs` + `tests/cards/dis.rs`.
  - `p02.temporal_manipulation` (`b3964160-79d6-4cdd-8b43-7a8f5dde9da7`) in `managym/cards/src/p02.rs` + `tests/cards/p02.rs`.
  - New set module `managym/cards/src/s99.rs` (registered in `lib.rs`) for `s99.grim_tutor` (`ff00e877-3588-4ba9-a1f2-86f726157017`) + new `tests/cards/s99.rs` (registered in `tests/cards.rs`).
- **Focused `cargo test` filter**:
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test cards -E 'test(fut::akroma_s_memorial) | test(war::paradise_druid) | test(eld::embercleave) | test(zen::goblin_bushwhacker) | test(dis::condemn) | test(p02::temporal_manipulation) | test(s99::)'`
- **Constructed interactions**:
  - **Akroma's Memorial**: grants all 5 keywords + protection from black and from red to creatures you control (not opponents' creatures, not noncreature artifacts); exercises all 4 DEBT axes — prevents black/red combat & spell damage, detaches existing black/red Auras & Equipment via SBA (including detaching **Embercleave** — red Equipment — when Memorial enters!), forbids blocking by black/red creatures, forbids targeting by black/red spells/abilities; white/blue/green/colorless unaffected; removing Memorial removes all grants; `protection_from` observation reports `["black", "red"]`.
  - **Paradise Druid**: untapped has hexproof (opponent removal rejected), tapping for any of 5 colors or attacking removes hexproof immediately (opponent removal now legal; debug layer recomputation oracle passes), untapping next turn restores hexproof.
  - **Embercleave**: cost reduced by `{1}` per attacking creature you control, floored at `{R}{R}` with >=4 attackers (MV remains 6); flash-cast after blockers are declared attaches via ETB trigger and deals first-strike + regular trample damage; `Equip {3}` at sorcery speed; legendary rule applies with a second copy; **Embercleave + Condemn** (Condemn removes attacking equipped creature -> creature goes to bottom of owner's library, controller gains life equal to pumped toughness including Embercleave's +1/+1, Embercleave stays unattached on battlefield).
  - **Goblin Bushwhacker**: unkicked enters as plain 1/1 without trigger; kicked (`{R}{R}` total) triggers ETB giving all creatures currently controlled (including Bushwhacker) +1/+0 and haste until EOT so Bushwhacker can attack immediately; creatures entering after resolution do not gain +1/+0/haste (CR 611.2c); removing Bushwhacker with trigger on stack still buffs remaining creatures; **Goblin Bushwhacker + Embercleave** (kicked Bushwhacker attacks alongside hasty creatures to discount Embercleave).
  - **Condemn**: targets only attacking creatures (non-attacking rejected); puts target on bottom of *owner's* library and *controller* gains life equal to last-known effective toughness (tested with stolen creature under opponent's control + pump/+1/+1 counters); fizzles with no life gain if target becomes illegal.
  - **Temporal Manipulation**: grants extra turn immediately after current turn; resolving two extra-turn spells in one turn executes in LIFO order (CR 500.7).
  - **Grim Tutor**: mandatory selection (`min: 1`) when library is non-empty (no `Decline` offered, CR 701.23b); `unrevealed: true` keeps tutored card private from opponent's observation/viewer-safe state; shuffles library; loses 3 life even if library is empty; triggers `KeywordAction::Search`.
- **Surfaces changed**: `managym-cards` catalog only (plus `s99.rs` module registration). Zero engine, token-schema, LLM-text, Python API, or v11 layout changes.
- **Obsolete symbols deleted**: None (pure addition).

### Slice 5: FDN Play Booster Pool (`SPG` Bonus Sheet), Printing Tables, Tests & MTG-540 Corpus Verification
- **Scope**:
  - Add `managym/cards/tests/fixtures/fdn-spg-bonus-sheet.jsonl` listing the 10 Foundations `SPG` printings (collector numbers `74`–`83`, fields `collector_number`, `card_name`, `spg_printing_id`, matching `tle-bonus-sheet.jsonl`).
  - Update `bonus_sheet_hosts()` in `scripts/cards/refresh_printings.py` to read `fdn-spg-bonus-sheet.jsonl` and map `("spg", printing)` -> `"fdn"` (rejecting duplicates, matching the `tle-bonus-sheet.jsonl` -> `"tla"` pattern).
  - Rebuild the native Python extension (`uv run --extra play maturin develop --manifest-path managym/Cargo.toml --features python`), fetch/use fresh Scryfall Default Cards `.jsonl.gz`, and run `uv run python scripts/cards/refresh_printings.py <bulk.jsonl.gz>` to refresh `managym/cards/src/boosters.tsv` and `managym/cards/src/reprints.tsv`.
  - Confirm `cards_in_booster("fdn")` has **286** cards (276 main-set FDN booster cards + 10 SPG bonus-sheet cards) and `cards_in_booster("spg")` is `None` (while `cards_printed_in("spg")` is `Some`).
  - Add Rust tests in `managym/cards/tests/cards/scryfall.rs`:
    - `fdn_booster_pool_combines_its_set_with_exactly_the_special_guests_sheet` (verifies 276 main-set FDN booster cards + 10 `spg` bonus-sheet cards = 286, excludes Starter Collection / Beginner Box cards).
    - Add `"spg"` to `non_limited_products_and_unflagged_sets_have_no_booster_index`.
  - Add Python tests in `tests/training/test_format_legality.py` verifying `Limited.of_boosters(["fdn"])` contains all 276 main-set FDN booster cards + all 10 SPG cards (286 total), rejects Starter Collection/Beginner Box cards, and keeps `Constructed.of_sets(["fdn"])` free of SPG-only cards (`spg` is a separate set code, not `fdn` Standard-legal).
  - Update docs mentioning `Limited.of_boosters` bonus sheets (`managym/README.md`, `docs/deck-building.md`, `docs/engine.md`) to mention FDN + SPG alongside TLA + TLE Source Material.
  - Run full admission & vocabulary checks after rebuilding the extension:
    - `uv run --extra dev pytest tests/training/test_format_legality.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_record_coverage.py tests/model/test_pinned_pilot.py -q`
  - Verify against the 16,554 FDN PremierDraft trophy pools from MTG-540 (read-only; do NOT modify MTG-540's frozen corpus or split assignments) that all 16,554 pools admit cleanly under `managym.content_pool("world")` and `Limited.of_boosters(["fdn"])` with 0 SPG exclusions (record exact counts and source commit/path if available on this host, or report if the MTG-540 corpus file is not present locally).
- **Focused `cargo test` filter**:
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -p managym-cards --test cards -E 'test(scryfall::)'`
- **Surfaces changed**: `managym/cards/tests/fixtures/fdn-spg-bonus-sheet.jsonl`, `scripts/cards/refresh_printings.py`, `managym/cards/src/boosters.tsv`, `managym/cards/src/reprints.tsv`, `managym/cards/tests/cards/scryfall.rs`, `tests/training/test_format_legality.py`, docs. No `managym.format` Python public API signature change (`public_api.py check` stays green).
- **Obsolete symbols deleted**: None (pure addition).

---

## 4. Large-Board Stress Shapes for `card-perf`

Per `docs/development.md#stress-states`, random play rarely builds the wide boards that stress these mechanisms. `card-perf` should benchmark these constructed shapes (`managym/examples/bench_states.rs`) before and after:

1. **`bloom-tender-coupled` (Bloom Tender + 5-color board + sacrifice mana)**: `8..16` copies of `Bloom Tender` alongside 5-color permanents (`Progenitus` / multicolored permanents) and a sacrifice-for-mana permanent at priority with a high-cost spell in hand. Exercises `Effect::AddManaPerColor` finalization, `BoardArithmeticProfile.stateful_abilities`, and equivalence-class deduplication across identical dynamic mana sources.
2. **`memorial-wide-combat` (Akroma's Memorial + wide creature board)**: `Akroma's Memorial` + `16..32` creatures on each side (including black/red blockers and burn spells in hand) at declare-attackers / declare-blockers priority. Exercises Layer-6 `GrantStatic(Protection)` across many permanents, `StaticSources` size, `combat_actions` blocker legality, and `observation.rs` `protection_from` encoding.
3. **`fiend-artisan-search` (Fiend Artisan + large GY + wide board + 40-card creature library)**: `Fiend Artisan` + `16..32` creature cards in graveyard + `8..16` other creatures on battlefield (including mana dorks and a self-sacrificing mana creature) + 30+ creatures of varied mana values in library. Exercises `activation_x_payable` sacrifice reservation across all payable `X` values, Layer-7c `LayerCount::Graveyard`, and `SelectCards` candidate filtering.
4. **`paradise-druid-taps` (many Paradise Druids + tap/untap churn)**: `8..16` `Paradise Druid` permanents alongside ordinary lands/creatures during mana payment and combat. Exercises `DerivedCache` `state_changed.tapped` invalidation cost when `board.reads.tapped == true`.
5. **`embercleave-wide-attack` (Embercleave + wide attacking board)**: `16..32` attacking creatures with `Embercleave` in hand during declare-attackers/blockers priority. Exercises `CostsLessPerPermanent(attacking)` evaluation during priority action enumeration.
6. **`tutelage-mill-chain` (multiple Sphinx's Tutelage + mono-color library)**: `2..4` copies of `Sphinx's Tutelage` triggering off a draw against a 40-card mono-color nonland library. Exercises repeated `RepeatWhile` queue lowering and graveyard-trigger fanout across chained 2-card mill batches.

---

## 5. Author Synergies & Cross-Card Interaction Checklist

- **Akroma's Memorial + Embercleave**: `Embercleave` is red; when `Akroma's Memorial` enters, any `Embercleave` already attached to a creature you control falls off via SBA (CR 704.5n / protection from red), and `Embercleave` can no longer target/equip creatures you control while Memorial is out.
- **Embercleave + Condemn**: Flash-casting `Embercleave` onto an attacking creature and then receiving `Condemn` puts the creature on the bottom of its owner's library while its controller gains life equal to the pumped toughness (`base + 1`, LKI), leaving `Embercleave` unattached on the battlefield.
- **Fiend Artisan + Goblin Bushwhacker**: Tutoring `Goblin Bushwhacker` onto the battlefield with `Fiend Artisan` does not cast it, so it is never kicked and its ETB does not trigger.
- **Goblin Bushwhacker + Embercleave**: Kicking `Goblin Bushwhacker` gives hasty attackers that immediately count toward `Embercleave`'s attacking-creature cost reduction.
- **Bloom Tender + Fiend Artisan / Paradise Druid**: `Fiend Artisan` is both black and green (`{B/G}{B/G}`), so `Bloom Tender` + `Fiend Artisan` alone produces `{B}{G}` (2 mana), enabling `Fiend Artisan`'s `{X}{B/G}` activation; `Bloom Tender` + `Progenitus` produces `{W}{U}{B}{R}{G}` (5 mana).
- **Sphinx's Tutelage + Progenitus (FDN)**: Milling `Progenitus` + a colored nonland card shuffles `Progenitus` into its owner's library (hidden zone -> excluded by CR 701.13c), stopping the Tutelage repeat cleanly with no infinite loop.
- **Paradise Druid + Condemn**: Untapped `Paradise Druid` has hexproof; once declared as an attacker (which taps it), it loses hexproof and becomes a legal target for `Condemn` during declare-attackers/blockers priority.
