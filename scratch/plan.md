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
| 2 | **Sphinx's Tutelage** | `ori.sphinx_s_tutelage` (`4d90c3b0-f958-4a15-94a1-9bf1b0a9ac2a`, `ori.rs`) | `94a3673b-6003-4612-a8f6-02829aa9de7d` (#75) | Shared primitive | Conditional do-while repeat (`Effect::RepeatWhile`), shared-color check (`Condition::ObjectsShareColor`), CR 701.17c public-zone mill tracking |
| 3 | **Fiend Artisan** | `iko.fiend_artisan` (`6cd9d800-6d31-42e2-87d2-772db0ff95ed`, `iko.rs`) | `50a31dde-29b0-4c6f-b345-ae3c984cd1c7` (#83) | Shared fix + composes | Fix `activation_x_payable` to reserve sacrifice candidate (`announces_x` + `sacrifice`); Layer-7c `LayerCount::Graveyard` + hybrid `{B/G}` + `SelectCards` library-to-battlefield |
| 4 | **Akroma's Memorial** | `fut.akroma_s_memorial` (`d2cb3bdf-dff5-4285-ad67-ae7ca84c9fbc`, `fut.rs`) | `7c23360d-ff57-412c-9899-6050cb481da6` (#81) | Composes today | `StaticKeywordGrant` (5 keywords) + `StaticAbility::continuous` with `Modification::GrantStatic(Protection(Black))` and `Protection(Red)` |
| 5 | **Paradise Druid** | `war.paradise_druid` (`6ed8d9e7-cdad-450d-8329-fa653d387a63`, `war.rs`) | `fa8f7b06-48cc-4b89-a3f8-27179aec9fc0` (#80) | Composes today | `StaticKeywordGrant(This, Not(SourceTapped), Hexproof)` (already tracked by `layers.rs` `state.tapped` + `DerivedCache::invalidate`) + 5-color `Effect::mana_choice` |
| 6 | **Embercleave** | `eld.embercleave` (`aaae15dd-11b6-4421-99e9-365c7fe4a5d6`, `eld.rs`) | `32bee083-859e-407c-99ad-3fb74b1d4233` (#77) | Composes today | `Flash`, `CostsLessPerPermanent(attacking creature)`, ETB `AttachSourceTo`, `Attached` +1/+1 + DoubleStrike/Trample, `Equip {3}` |
| 7 | **Goblin Bushwhacker** | `zen.goblin_bushwhacker` (`4085a5bf-a71b-4c73-9b39-0dcc328fe11b`, `zen.rs`) | `052df800-9f13-4469-9e8c-16d327025aa0` (#78) | Composes today | `AdditionalCost::Kicker({R})`, ETB `intervening_if: Some(Condition::Kicked)` -> `until_end_of_turn` +1/+0 and `Haste` to `each_you_control(creature)` |
| 8 | **Condemn** | `dis.condemn` (`58d4f5a0-b2d0-4a60-b1e1-bb2140abfd6d`, `dis.rs`) | `ee6a541f-a72e-4aa5-bced-430e5158ca85` (#74) | Composes today | `TargetSpec::Permanent(attacking creature)` -> `Move(LibraryEnd::Bottom)` + `ForPlayer(TargetController, GainLife(TargetToughness))` (LKI verified in `resolution.rs`) |
| 9 | **Temporal Manipulation** | `p02.temporal_manipulation` (`b3964160-79d6-4cdd-8b43-7a8f5dde9da7`, `p02.rs`) | `15993df2-e33d-4c0f-9f41-fc1ec4044271` (#82) | Composes today | `Effect::TakeExtraTurn` (LIFO `extra_turns.pop()` verified in `turn.rs:622`) |
| 10 | **Grim Tutor** | `s99.grim_tutor` (`ff00e877-3588-4ba9-a1f2-86f726157017`, new `s99.rs`) | `2449eab9-b05e-40b6-adac-9132007a1af1` (#76) | Composes today | `SelectCards(Zone(Library), default(), min: 1, max: 1)` -> `Move { unrevealed: true, to: Hand }` + `ShuffleLibrary`, then `LoseLife(You, 3)` |

---

## 2. Build Slices (Mechanism-Ordered, Riskiest First)

Slice 1 completed in `669c7a7da`. Bloom Tender uses effective colors through `Effect::AddManaPerColor`. All 23 focused Rust checks passed across the initial run and payment fixture rerun, covering layered output, mana triggers, coupled payment, exact forks and learning tokens.

Slice 2 completed in `80b2d064c`. Sphinx's Tutelage repeats on public mill arrivals under CR 701.17c. All 114 focused Rust checks passed across the initial run and the two fixture reruns, including both Dryad Militant replacement choices, a semantic Command fork, Progenitus, short libraries and runtime tokens.

Slice 3 completed in `9fd2bfa2e`. Fiend Artisan reserves a sacrifice while pricing X and carries that X into its private library search. All 116 focused Rust checks passed across the initial run and the Llanowar Elves fixture rerun, including Scryfall conformance with the missing Sphinx's Tutelage row restored.

Slice 4 completed in `1355688f1`. The seven remaining Special Guests use existing rules primitives. All 13 directed Rust tests and both conformance checks passed across the focused run and fixture reruns, including Fiend Artisan finding an unkicked Goblin Bushwhacker and Condemn using an equipped stolen creature's last-known toughness.

Slice 5 completed in `f6e2f17b5`. The refreshed FDN Play Booster pool has the existing 276 booster cards and exactly the 10 Foundations Special Guests. The printing generator reproduced both tables from the rebuilt extension, and Academy replayed all four demo openings and five navigation positions.

All 9 Rust printing checks, 67 Python format and model checks (including the pinned pilot), and 4 Academy demo checks passed. The public API snapshot matched.

MTG-540's `experiments/data/mtg540/pools-v1/corpus.json` matches the manifest at `c61dad81c9fa15325c723c47b5f66a44c02bb2a2`. Its SHA-256 is `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`. World admission and `Limited.of_boosters(["fdn"])` accepted all 16,554 original draft pools and their recorded main decks with pool remainders as sideboards. That includes all 14,899 train and 1,655 held-out pools, with 525 and 71 Special Guest pools respectively. Zero pools were excluded. The audit read the frozen corpus and verified its split assignments.

Concept review (`8db57759a`, `scratch/concept-review.html`) found one in-scope mismatch, so one pass remains.

### Slice 6 (next pass): one owner for activation payability

Finding 1, recommended "Fix here": Slice 3 left two owners deciding whether a sacrifice-bearing activation is payable. `priority_actions` (`managym/src/flow/action.rs` ~820-852) keeps a sacrifice block for non-X activations, filtered off by `!ability.announces_x()`, built on `Obligation::mana_and_life` via `can_pay_announced_activation(.., Some(id))`; `Game::activation_x_payable` (`managym/src/flow/mana.rs` ~4701) reserves the candidate with `announced_obligations` (help/waterbend permissions) and the `or_mana` fallback. A sacrifice cost plus convoke-style help would get different legality depending on whether the cost has an X.

- Rename `activation_x_payable` to `activation_payable` and price every permanent activation through it (X, waterbend and plain); delete the `priority_actions` sacrifice block and its `!announces_x()` filter.
- Drop the `sacrifice: Option<PermanentId>` parameter from `can_pay_announced_activation` once no caller passes `Some` (the card-zone caller at `action.rs` ~940 already passes `None`). `activation_x_bounds` (`play.rs:1803`, `ability.sacrifice.is_some()`) stays the one place asking whether X needs the sacrifice-aware price.
- Add the reproduction as a directed test: a non-X activation with `SacrificeCost` and a help or waterbend permission, priced the same way as the X form; template `activation_x_can_pay_the_mana_alternative_to_sacrifice`.
- Validate in debug: `manual_payment` tests, `iko::` (Fiend Artisan), cards with `or_mana` sacrifice costs, and the Engine Budget benches if pricing moved into the hot priority path (CI owns the budget run).
- Rejected alternative: keep both paths plus a parity test; it keeps a second owner.

### Review findings dropped (by substance)

2. `AddManaPerColor { predicate }` scopes "permanents you control" rather than an `ObjectSelector`: every printed "for each color among" card uses this scope, and mana outputs finalize without a frame. Revisit before checkpoints depend on the token if a card names another scope.
3. "Share" has three shapes (`shares_creature_type`, `GreatestSharedCreatureType`, `ObjectsShareColor`): different questions; generalize to `ObjectsShare { of, quality }` when a second resolution-time share card arrives.
4. `RepeatWhile` has no CR 104.4b mandatory-loop draw: Tutelage always terminates; add a bound when a card can reach a fixed point.
5. `return_to_battlefield` names Fiend Artisan's library-to-battlefield put: shared naming nit, separate cleanup.

## Deferred findings

- `put_onto_battlefield` constructor rename across callers (finding 5): a small engine-wide cleanup Task.
- CR 701.17c and face-down exile: `ZoneType::is_public` treats all exile as public; no current card mills into face-down exile. Decide when one does.
- Prior art (Phase, XMage, Forge) for the new primitives was not checked; no local checkout.

---

## 3. Large-Board Stress Shapes for `card-perf`

Per `docs/development.md#stress-states`, random play rarely builds the wide boards that stress these mechanisms. `card-perf` should benchmark these constructed shapes (`managym/examples/bench_states.rs`) before and after:

1. **`bloom-tender-coupled` (Bloom Tender + 5-color board + sacrifice mana)**: `8..16` copies of `Bloom Tender` alongside 5-color permanents (`Progenitus` / multicolored permanents) and a sacrifice-for-mana permanent at priority with a high-cost spell in hand. Exercises `Effect::AddManaPerColor` finalization, `BoardArithmeticProfile.stateful_abilities`, and equivalence-class deduplication across identical dynamic mana sources.
2. **`memorial-wide-combat` (Akroma's Memorial + wide creature board)**: `Akroma's Memorial` + `16..32` creatures on each side (including black/red blockers and burn spells in hand) at declare-attackers / declare-blockers priority. Exercises Layer-6 `GrantStatic(Protection)` across many permanents, `StaticSources` size, `combat_actions` blocker legality, and `observation.rs` `protection_from` encoding.
3. **`fiend-artisan-search` (Fiend Artisan + large GY + wide board + 40-card creature library)**: `Fiend Artisan` + `16..32` creature cards in graveyard + `8..16` other creatures on battlefield (including mana dorks and a self-sacrificing mana creature) + 30+ creatures of varied mana values in library. Exercises `activation_x_payable` sacrifice reservation across all payable `X` values, Layer-7c `LayerCount::Graveyard`, and `SelectCards` candidate filtering.
4. **`paradise-druid-taps` (many Paradise Druids + tap/untap churn)**: `8..16` `Paradise Druid` permanents alongside ordinary lands/creatures during mana payment and combat. Exercises `DerivedCache` `state_changed.tapped` invalidation cost when `board.reads.tapped == true`.
5. **`embercleave-wide-attack` (Embercleave + wide attacking board)**: `16..32` attacking creatures with `Embercleave` in hand during declare-attackers/blockers priority. Exercises `CostsLessPerPermanent(attacking)` evaluation during priority action enumeration.
6. **`tutelage-mill-chain` (multiple Sphinx's Tutelage + mono-color library)**: `2..4` copies of `Sphinx's Tutelage` triggering off a draw against a 40-card mono-color nonland library. Exercises repeated `RepeatWhile` queue lowering and graveyard-trigger fanout across chained 2-card mill batches.

---

## 4. Author Synergies & Cross-Card Interaction Checklist

- **Akroma's Memorial + Embercleave**: `Embercleave` is red; when `Akroma's Memorial` enters, any `Embercleave` already attached to a creature you control falls off via SBA (CR 704.5n / protection from red), and `Embercleave` can no longer target/equip creatures you control while Memorial is out.
- **Embercleave + Condemn**: Flash-casting `Embercleave` onto an attacking creature and then receiving `Condemn` puts the creature on the bottom of its owner's library while its controller gains life equal to the pumped toughness (`base + 1`, LKI), leaving `Embercleave` unattached on the battlefield.
- **Fiend Artisan + Goblin Bushwhacker**: Tutoring `Goblin Bushwhacker` onto the battlefield with `Fiend Artisan` does not cast it, so it is never kicked and its ETB does not trigger.
- **Goblin Bushwhacker + Embercleave**: Kicking `Goblin Bushwhacker` gives hasty attackers that immediately count toward `Embercleave`'s attacking-creature cost reduction.
- **Bloom Tender + Fiend Artisan / Paradise Druid**: `Fiend Artisan` is both black and green (`{B/G}{B/G}`), so `Bloom Tender` + `Fiend Artisan` alone produces `{B}{G}` (2 mana), enabling `Fiend Artisan`'s `{X}{B/G}` activation; `Bloom Tender` + `Progenitus` produces `{W}{U}{B}{R}{G}` (5 mana).
- **Sphinx's Tutelage + Progenitus (FDN)**: Milling `Progenitus` + a colored nonland card shuffles `Progenitus` into its owner's library (hidden zone -> excluded by CR 701.17c), stopping the Tutelage repeat cleanly with no infinite loop.
- **Paradise Druid + Condemn**: Untapped `Paradise Druid` has hexproof; once declared as an attacker (which taps it), it loses hexproof and becomes a legal target for `Condemn` during declare-attackers/blockers priority.
