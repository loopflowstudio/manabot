# MTG-543 Plan: Close FRA Part 2 (77 Cards)

**Scope:** All 77 remaining Reality Fracture (`fra`) cards across the six mechanism-heavy batches of `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl` (`04_cast_payment_permissions`: 26, `02_resumable_results_choices`: 22, `08_replacements_rules_procedure`: 12, `07_characteristics_identity`: 11, `06_preparation`: 5, `05_loyalty_tokens_emblems`: 1). Out-of-scope sibling Task `MTG-542` owns `01_existing_composition` (78 missing) and `03_event_history` (35 missing).

**Base commit audited:** `cef3a3206` (`main`).

---

## 1. Ground-Truth Classification Against Native Rules Types

Every card was checked against `managym/state/src/`, `managym/src/flow/`, and `managym/cards/src/`, not the November 2026 ledger tags. Much of what `fra.md` originally flagged as missing has since landed on `main` (planeswalkers, `LoyaltyCost::MinusX`, `Convoke`, `AddOneColorManaValue`, `CastFrom`, `GrantPlay` flashback, `exile_source`/`discard_source`, `TapCost`, `SacrificeCost`, `SpellsCostLess`, `CostsLessByGreatestPower`, `SpellEntry.x` carryover, `ReplacementEffect::{ModifyCounters, ModifyDamage, AsEntersChoose}`, `LayerValue::GraveyardCardTypes`, `StaticAbility::TriggeredGrant`, `Effect::WinGame`, `Decision::OrderReplacement`, `Surveil` top reordering, and `token.{cadet, heartwood, jace, dragon_5_5_r_flying}`).

| Bucket | Count | Cards |
|---|---:|---|
| **Composes from today's types** (plus 1 new token `token.forest_tentacle` and optional clean `PaymentCost::RemoveSourceCounters`) | **28** | Slice 12 (11): `Theoretical Necromancer`, `Ajani's Anguish`, `Stingcaster Mage`, `Sphinx's Approach`, `Tenured Tethermage`, `The Echoverse Fulcrum`, `Geist of Saint Thalia`, `Traxos, Academy Guardian`, `Marwyn, the Clearcutter`, `Winter, Team Player`, `Ghalta the Unstoppable`. Slice 13 (17): `Guiding Hydra`, `Tether Technician`, `Hungering Puppetbeast`, `Something Worth Saving`, `Primal Witchstalker`, `Eye of Jace`, `Room of Refuge`, `Yuriko, Hope from the Shadows`, `Pia, Aether Ascetic`, `Yoshimaru, Beloved Companion`, `Tomik, Izzet Sparkmage`, `Fblthp, Impossibly Lost`, `Hunter's Axe`, `Puppet Crafting`, `Tarmogoyf`, `Verdant Kraken`, `Medic's Kitesail`. |
| **Waiting on a small shared primitive built in this Task** | **49** | Slices 1–11 below (all orthogonal, CR-owned primitives). |
| **Waiting on an authority owned by another Task** | **0** | None blocked; `fra.jsonl` requires no pending-authority deferrals. |

### Coordination with Active Sibling Tasks

- **`MTG-491` (CR 616.1 replacement-effect ordering cleanup, Shipping):** `Decision::OrderReplacement` using `affected_player` is already live on `main` (`managym/src/flow/proposed_event.rs:946-967`). `MTG-491` only cleans up APNAP ordering for simultaneous non-entry replacement choices, `ManifestDread`, and `ReplacementSourceOrder` unification. All replacement cards here (`Draconic Visitor`, `Yoshimaru, Beloved Companion`, `Tomik, Izzet Sparkmage`, five slow lands) build directly on `ProposedEvent` + `Decision::OrderReplacement` with no one-off ordering shortcuts, so they compose cleanly when `MTG-491` merges.
- **`MTG-541` (card-printed deck copy-limit exceptions in `managym.format`, Shipping):** `Sphinx's Approach`'s gameplay ("Draw two cards. Then you may exile this spell and four cards named Sphinx's Approach from your graveyard...") composes today, just like `fdn.hare_apparent`. Deck-construction copy-limit admission (`A deck can have any number of cards named Sphinx's Approach.`) belongs to `managym.format` under `MTG-541`; if `MTG-541` lands before or during `card-implement`, register `Sphinx's Approach` via its card-level exception mechanism.

### First-Printing Set Modules, Tokens & Emblems

- **FRA-first printings (70 cards):** `managym/cards/src/fra.rs` (tests in `managym/cards/tests/cards/fra.rs`).
- **Reprints (7 cards — first-printing module + `managym/cards/src/reprints.tsv` entry adding `fra`):**
  - `managym/cards/src/mid.rs` (5): `Deserted Beach` (`38367ee5-154b-44cb-8974-422038d039df`), `Haunted Ridge` (`b200e822-be36-4e59-bd0e-9d0188a68df8`), `Overgrown Farmland` (`84a76e0f-49fc-4087-8859-98f4a4deacdf`), `Rockfall Vale` (`eaff0a1e-b65a-422f-8f9f-65fac037047d`), `Shipwreck Marsh` (`7579824a-6e46-442b-95ff-03fea4adbba6`).
  - `managym/cards/src/fut.rs` (1): `Tarmogoyf` (`b6876d9e-0908-43ac-8542-09c7aa02b5ba`).
  - `managym/cards/src/dom.rs` (1): `Tetsuko Umezawa, Fugitive` (`16185c50-f7b8-4cea-a129-dfad8e9df781`).
- **New token (`managym/cards/src/tokens.rs`):** `token.forest_tentacle` — 3/3 green Land Creature — Forest Tentacle with intrinsic `{T}: Add {G}` (summoning-sick like any creature). (`token.cadet`, `token.heartwood`, `token.jace`, `token.dragon_5_5_r_flying` already exist.)
- **New emblem (`managym/cards/src/emblems.rs`):** `emblem.chandra_chill_of_compliance` — `"Whenever you cast a spell, draw a card."` (`cast_trigger`, `Actor::You`, `CardPredicate::default()`, `Effect::draw_cards(1)`).

---

## 2. Shared Primitive Architecture & Wire/Observation Invariants

Every new primitive is designed as a small orthogonal rules piece with direct Comprehensive Rules ownership and zero card-specific handlers or frozen-schema drift:

1. **Frozen v11 schema & pinned pilots:** Never insert/reorder player or row columns, never bump `policy_input_version`, never renumber existing `decision_code` values (`managym/src/agent/continuation.rs:1252-1302`, currently `MAX_DECISION_CODE = 39`; append `40+` strictly for new `Decision` variants). Keep `serde(default, skip_serializing_if = ...)` on every additive field so existing card digests and `tests/fixtures/pinned_pilot/v11/` replay bit-identically.
2. **Restricted mana projection:** `managym/src/agent/observation.rs:1506-1536` already emits any `ManaRestriction` outside the four legacy `representable()` player-column classes as a `PooledManaClassData` fact row with its `program` tokens. New `SpendPredicate::CastSpell(Box<CardPredicate>)` restrictions therefore need zero new player columns and zero Python observation edits.
3. **Exhaustive observability & program vocabulary:** Every new `Effect`, `Modification`, `StaticAbility`, `ReplacementEffect`, `Condition`, `EffectValue`, `LayerValue`, `LayerCount`, `SpendPredicate`, or runtime-only token must be added to `managym/cards/tests/cards/observability.rs` (`effect_witnesses` + exhaustive variant map) and `managym/src/agent/record_vocabulary.rs` where runtime-only, verified by `observability::every_effect_variant_reaches_the_learning_tokens` and `pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py`.
4. **Viewer privacy, replay & fork determinism:**
   - `Behold` hand reveals expose ONLY the single revealed card publicly to both viewers (`public_reveal` / reveal event), never unchosen cards in hand.
   - `Extrapolate the Impossible` reveals ONLY the two chosen sideboard cards publicly when handing choice to the opponent; unchosen sideboard cards stay private and remain outside the game.
   - `Curse-Marred Demon` draws its random discard strictly from `self.state.rng` so replays and search forks reproduce identically.
   - Incremental subset decisions (`Proliferate`, `SelectOutsideGame`, `Uldaros` targeting) offer $O(N)$ sequential choices per step, never $2^N$ or $\binom{N}{2}$ action blowups.

---

## 3. Mechanism-Ordered Implementation Slices (Riskiest First)

### Slice 1 — Monocolored Hybrid Mana (`{2/C}`) & Distinct-Color Value (1 card)

**Review and realign before implementation.** The batch plan below puts the
hybrid choice in the mana solver and manual `ManaSpend`. CR 601.2b requires
the caster to announce the nonhybrid equivalent before targets (601.2c),
cost reductions and cost lock (601.2f), and mana production and spending
(601.2g–h). `Game::effective_spell_cost` in `managym/src/flow/play.rs` already
applies reductions, then `Game::begin_payment` in
`managym/src/flow/payment.rs` installs the locked cost. A solver or spend-time
decision downstream of that boundary cannot represent the announcement.
[Comprehensive Rules, 601.2b–h](https://media.wizards.com/2026/downloads/MagicCompRules%2020260619.pdf)

Counterexample: for a hypothetical `{2/W}` spell with a `{1}` generic discount,
the total is `{W}` on the colored branch and `{1}` on the generic branch. A
caster with only one colorless mana can cast it via the generic branch. With
one white and one colorless floating, both branches are payable and the generic
branch can leave the white mana available. A fixed-cost reduction on the
unannounced symbol drops the discount, while choosing the branch from the
mana already spent omits a casting choice. For Karn, test the same case with
`{W}{U}{B}{R}` and a colorless mana, choosing `{2}` for `{2/G}` and using an
artifact- or creature-applicable reducer. Geist of Saint Thalia applies to
noncreature spells, so use it as a negative control once it is available.

Review the cast announcement state, the affordability search and the locked
payment together. Search may look through candidate announcements to determine
payability. A selected equivalent must reach cost calculation and payment, and
the shared decision surface must preserve the payable choices. Karn's ETB
excludes the source object only. A different Karn can contribute all five colors
if both remain on the battlefield. The ordinary legend rule can remove one
before the trigger resolves, so construct that witness with a legend-rule
exemption or use a different multicolored artifact for the main test.

The batch pass produced the plan at `cef3a3206`. No implementation or test
results exist for Slice 1. Keep the card pending and defer its directed tests,
pilot compatibility and performance checks until the revised slice is built.

- **Cards (1):** `Karn, Gilded Guardian` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Monocolored hybrid pips (CR 107.4e, 202.3d, 118.7, 601.2f):** Add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub two_brid: Vec<Color>` to `ManaCost` (`managym/state/src/mana.rs:724`). Parse `{2/W}`..`{2/G}` in `ManaCost::parse`; each symbol contributes `2` to `mana_value` (CR 202.3d). In cost reduction (`ManaCost::less`), solver planning (`managym/src/flow/mana.rs`), and manual `ManaSpend` (`managym/state/src/mana.rs:1246`), each `{2/C}` may be paid as either 1 mana of color `C` or `{2}` generic mana (so generic reductions apply to the `{2}` branch per CR 601.2f, and paying 1 non-`C` mana toward `{2/C}` leaves `{1}` generic). Use branch enumeration with dominance pruning in the solver (never naive Cartesian blowup when sources are uniform).
  - **Distinct colors value:** Add `EffectValue::DistinctColors { of: Box<ObjectSelector> }` (`managym/state/src/ability.rs`, evaluated in `managym/src/flow/resolution.rs`, counting all 5 WUBRG colors across matched objects — excluding Karn via `ObjectSelector::EachOtherYouControl(CardPredicate::card_type(CardType::Artifact))`).
- **Surfaces touched:** Native `managym_state::mana`, `managym/src/flow/mana.rs`, `managym/src/flow/play.rs`, `managym/src/agent/ability_description.rs` (cost string formatting `{2/W}`), `observability.rs`. No Python/frozen schema change.
- **Obsolete symbols deleted:** None (pure addition; existing `hybrid: Vec<[Color; 2]>` untouched to preserve digests).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::karn_gilded_guardian)'` + `cargo nextest run --test rules_tests -E 'test(mana)'`.
- **Constructed interactions:**
  - Cast `Karn, Gilded Guardian` paying all colored `{W}{U}{B}{R}{G}`, all generic `{10}`, and mixed (`{W}{U}{2}{2}{G}`).
  - `Geist of Saint Thalia` / generic cost reducer applies `{1}` less to a `{2/C}` branch paid generically (CR 601.2f).
  - Multicolor artifacts (e.g., Heartwood R/G + white artifact + another Karn copy excluded via `other`) count each distinct color once; colorless artifacts count 0.
- **Stress state (`card-perf`):** `karn-twobrid` — `Karn, Gilded Guardian` in hand with 4, 8, 16 diverse/restricted mana sources (+ optional generic reducer) at `priority` and `step:cast`.

### Slice 2 — Extended Mana Restrictions, Temporary Triggered Mana & Distinct-Power Variable Mana (3 cards)

- **Cards (3):** `Gideon's Memorial`, `Pyre Rhymer // Molten Tide`, `Loot, the Nexus` (`fra.rs`).
- **Primitives & CR ownership:**
  - **General spell-predicate mana restriction (CR 106.6):** Add `SpendPredicate::CastSpell(Box<CardPredicate>)` (`managym/state/src/mana.rs:178`), matching `SpendingContext::Cast { spell, .. }` via `predicate.matches_printed_spell(&spell.0, ObjectKind::Card)`. Covers `Gideon's Memorial` (planeswalker spell), `Chandra, Chill of Compliance` (noncreature spell), and future Standard spell restrictions with one orthogonal variant. Flows automatically through `PurposeProjection` in `flow/mana.rs` and `PooledManaClassData` fact rows in `observation.rs:1506`.
  - **Player-scoped temporary triggered mana ability (CR 605.4a):** Add `Modification::TriggeredMana(TriggeredManaAbility)` (`managym/state/src/effect.rs`) on `Affected::Player` with `EffectDuration::EndOfTurn`. Read it in `Game::mana_triggers` (`managym/src/flow/mana.rs:5463`) alongside permanent-sourced triggered mana abilities so `Molten Tide` does not use the stack, works mid-cast-payment, and is visible to the mana planner/autotapper.
  - **Distinct signed powers value (CR 107.1b):** Add `EffectValue::DistinctPowers { of: Box<ObjectSelector> }` (`managym/state/src/ability.rs`, `flow/resolution.rs`, `ReadSet::POWER` in `flow/layers.rs`), collecting distinct signed `i32` powers among matching creatures (so `-2` and `+2` are two distinct powers!). Plugs directly into existing `Effect::AddOneColorManaValue` and `Game::current_mana_output` (`flow/mana.rs:3241`).
- **Surfaces touched:** Native `mana.rs`, `effect.rs`, `ability.rs`, `flow/mana.rs`, `flow/layers.rs`, `flow/resolution.rs`, `agent/ability_description.rs`, `agent/observation.rs` (`MODIFICATION_NAMES`), `record_vocabulary.rs`, `observability.rs`. No Python/frozen schema change.
- **Obsolete symbols deleted:** None (pure addition).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::gideons_memorial) | test(fra::pyre_rhymer) | test(fra::loot_the_nexus)'`.
- **Constructed interactions:**
  - `Gideon's Memorial` mana casts `Chandra, Chill of Compliance` (planeswalker) but cannot cast a creature or pay an activated ability; its discard ability hits attacking/blocking creatures only; token buff/vigilance applies to tokens only.
  - `Pyre Rhymer // Molten Tide`: cast `Molten Tide` copy from prepared Rhymer (unpreparing Rhymer, triggering Rhymer's prowess); tapping a Mountain for mana produces `{R}{R}` immediately during spell payment without using the stack; tapping a Mountain for a non-mana cost (e.g. `TapCost` / non-mana ability) adds nothing; expires at cleanup.
  - `Loot, the Nexus` with `Loot, the Anomaly` (`-2/4`), a `2/2`, and another `2/2` chooses one color and produces 2 mana (signed `-2 != +2`; duplicates collapse), and solver plans it without using the stack.
- **Stress states (`card-perf`):**
  - `loot-variable-mana`: `Loot, the Nexus` + 4, 8, 16 creatures of varying powers + spells in hand (`actions`, `characteristics`, `search`).
  - `molten-mountains`: resolved `Molten Tide` + 4, 8, 16 Mountains + spells in hand (`actions`, `step:cast`).

### Slice 3 — Behold (`Decision::Behold`, Cast Additional Cost & As-Enters Replacement) (2 cards)

- **Cards (2):** `Countersculpt`, `Theorist's Sanctum` (`fra.rs`).
- **Primitives & CR ownership (CR 701.64 — shared with TDM/ECL):**
  - **Shared choice & visibility contract:** Add `Decision::Behold { player, predicate: CardPredicate, optional: bool, allow_mana_fallback: bool, .. }` (append new `decision_code = 40`, bump `MAX_DECISION_CODE`) with `How::Revealed` / `How::Chosen` + `Toward::Behold` in `managym/state/src/payment.rs`. Legal offers: each matching permanent `player` controls (public choice, no reveal), each matching card in `player`'s hand (reveals ONLY that chosen card publicly to both viewers while staying in hand), and (when `optional`) `DeclineChoice`.
  - **Cast additional cost:** Add `AdditionalCost::BeholdOrPay { predicate: CardPredicate, mana: ManaCost }` (`managym/state/src/card.rs`) and `CostComponent::Behold` (`managym/src/flow/payment.rs`). Castability checks `can_behold || can_pay_mana`; choosing to behold waives `{1}`, declining/paying `{1}` routes through normal mana payment.
  - **As-enters optional behold:** Add `ReplacementEffect::EntersTappedUnlessBehold { predicate: CardPredicate }` (`card.rs`), routed through `flow/proposed_event.rs` entry choices using the same `Decision::Behold`! Declining or having no eligible Jace enters tapped.
- **Surfaces touched:** Native `card.rs`, `payment.rs`, `flow/payment.rs`, `flow/proposed_event.rs`, `flow/decision.rs`, `flow/action.rs`, `agent/continuation.rs` (`decision_code = 40`), `agent/observation.rs` (viewer-safe revealed-card projection), `agent/text.rs`, `experience.rs`, `record_vocabulary.rs`, `observability.rs`. Academy/Python read `DecisionFrame` generically via existing `ChooseTarget`/`SelectCard`/`DeclineChoice` actions (check `tests/academy/test_choice_navigation.py` & `tests/model/test_record_coverage.py`).
- **Obsolete symbols deleted:** None (pure addition).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::countersculpt) | test(fra::theorists_sanctum)'`.
- **Constructed interactions:**
  - `Countersculpt` cast via (a) controlling a Jace permanent/token (no reveal, `{U}{U}`), (b) revealing a Jace card from hand (`{U}{U}`, opponent sees ONLY the revealed Jace, other hand cards stay hidden), (c) paying `{1}{U}{U}` with no Jace; counters spell then empowers Jace 1 (creating a Jace token if none exists).
  - `Theorist's Sanctum` enters untapped by beholding a Jace permanent or revealing Jace from hand, enters tapped when declining or without Jace; taps for `{U}` (intrinsic Island) or `{2}{U}, {T}` to Empower Jace 2.
  - Viewer-privacy witness: opponent observation before/during/after hand-behold confirms unrevealed hand cards remain hidden and replay/fork determinism holds.
- **Stress state (`card-perf`):** `behold-hand-board` — `Countersculpt` / `Theorist's Sanctum` with 4, 8, 16 matching permanents and hand cards (`actions`, `step:choice`, `observe`).

### Slice 4 — Layer 1 Temporary Copy Effects, Player Legend Exemption & Combat/Characteristic Authority (6 cards)

- **Cards (6):** `Hall of Echoes`, `Ghalta the Immovable`, `Loot, the Anomaly`, `Tetsuko Umezawa, Fugitive` (`dom.rs` + `reprints.tsv`), `Dark Matter Manipulator`, `Fblthp, Knows the Way` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Layer 1 temporary copy effect (CR 613.1a, 707.2):** Add `Modification::BecomeCopy(Box<CopyEffect>)` (`effect.rs`) and `Effect::BecomeCopy { what, of, exceptions, duration }` (`ability.rs`). Add `Layer::Copy` before `Layer::Control` in `managym/src/flow/layers.rs` with a fast-path check (`!effects_has_copy`) so boards without temporary copies pay zero extra work. Captures target's copiable values (`CopyEffect` root + exceptions) at resolution and expires cleanly at `EndOfTurn` cleanup without mutating `ObjectForm::copy`.
  - **Player-scoped Legend Rule exemption (CR 704.5j):** Add `Modification::LegendRuleDoesntApply` (`effect.rs`) on `Affected::Player` with `EffectDuration::EndOfTurn`, checked in `Game::legend_groups` (`managym/src/flow/sba.rs:38-44`) so existing AND subsequently entering legendary permanents controlled by that player are exempt until cleanup while remaining Legendary.
  - **Combat authority (CR 508.1d, 510.1a):**
    - Add `StaticAbility::CombatRule { scope: StaticScope, rule: CombatRule }` with orthogonal `CombatRule::{AttacksDespiteDefender, AssignToughnessIfGreater, AssignAbsolutePower}` (propagated to `Characteristics` in `flow/layers.rs`). Keep existing `StaticAbility::AttacksDespiteDefender(Condition)` intact (or fold if trivial without breaking digests — keeping it avoids touching pinned digests).
    - Single helper `Game::combat_damage_amount(characteristics) -> i32` in `managym/src/flow/combat_actions.rs` used by both attackers and blockers: if `AssignToughnessIfGreater && toughness > power`, use `toughness.max(0)`; else if `AssignAbsolutePower && power < 0`, use `power.abs()`; else `power.max(0)`. Never mutates `characteristics.power`.
  - **Signed `max_toughness` predicate:** Add `#[serde(skip_serializing_if = "Option::is_none")] pub max_toughness: Option<i32>` to `CardPredicate` (`managym/state/src/predicate.rs`), wired into `matches_printing_with_choice`, `ReadSet::predicate` (`layers.rs`), and `CharacteristicView::matches` (`layers.rs`).
  - **Floor-div & Domain value algebra:**
    - Add `LayerValue::ScaledDiv { inner: Box<LayerValue>, multiply: i32, divide: i32 }` (`card.rs`, `layers.rs`, `statics.rs`) and `EffectValue::FloorDiv { value: Box<EffectValue>, divisor: i32 }` (`ability.rs`, `resolution.rs`).
    - Add `LayerCount::BasicLandTypes` (`card.rs`, `layers.rs` reading `CARD_TYPES | SUBTYPES`, `statics.rs` `off_battlefield_layer_value` for all-zone Domain CDA).
  - **Dynamic `SearchDistinctNames` count:** Change `Effect::SearchDistinctNames.count` (`ability.rs:1879`) from `usize` to `EffectValue` (all existing callers pass `EffectValue::Fixed(n)`).
- **Surfaces touched:** Native `effect.rs`, `predicate.rs`, `card.rs`, `ability.rs`, `flow/layers.rs`, `flow/statics.rs`, `flow/sba.rs`, `flow/combat_actions.rs`, `flow/resolution.rs`, `agent/observation.rs` (`MODIFICATION_NAMES`), `agent/ability_description.rs`, `record_vocabulary.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (replaces `SearchDistinctNames.count: usize` field type in place; existing `AttacksDespiteDefender` preserved for pinned-pilot digests).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::hall_of_echoes) | test(fra::ghalta_the_immovable) | test(fra::loot_the_anomaly) | test(dom::tetsuko_umezawa) | test(fra::dark_matter_manipulator) | test(fra::fblthp_knows_the_way)'`.
- **Constructed interactions:**
  - `Hall of Echoes` copies a legendary creature you control until EOT; both stay alive (still Legendary for `"target legendary creature"`), another copy entering later that turn also survives, then at cleanup Hall reverts to a land and SBA enforces the legend rule on any remaining duplicate legends!
  - `Loot, the Anomaly` (`-2/4`) with `Tetsuko Umezawa, Fugitive` (`power <= 1` matches `-2`!) attacks unblockably and assigns 2 combat damage (or 4 after threshold sacrifice to `-4/4`); with `Ghalta the Immovable` on board, Loot's toughness (`4 > -2`) takes precedence over `AssignAbsolutePower` and assigns 4!
  - `Ghalta the Immovable` lets Defenders attack and uses greatest toughness for cost reduction; creature with `power >= toughness` still assigns power.
  - `Dark Matter Manipulator` with 0, 6, 7, 14 cards in GY gets `+0/+0`, `+0/+0`, `+2/+0`, `+4/+0`.
  - `Fblthp, Knows the Way` checks Domain in hand/graveyard/library/battlefield and searches up to `X` differently named basic lands (with fail-to-find).
- **Stress states (`card-perf`):**
  - `hall-of-echoes`: 4, 8, 16 legendary creatures + `Hall of Echoes` active copy + static effects (`characteristics`, `layers`, `actions`).
  - Existing `diverse-statics` & `duplicate-creatures` re-measured to confirm zero regression from `Layer::Copy` fast path.

### Slice 5 — Proliferate (`Decision::Proliferate` & Distinct Planeswalker Types) (1 card)

- **Cards (1):** `Tam, the Possibility` (`fra.rs`).
- **Primitives & CR ownership (CR 701.27 — shared across Standard):**
  - **Resumable incremental Proliferate:** Add `Effect::Proliferate { times: EffectValue }` (`ability.rs`) and `Decision::Proliferate { player, candidates: Vec<ProliferateTarget>, chosen: Vec<ProliferateTarget>, remaining_times: usize }` (`flow/decision.rs`, `decision_code = 41`, bump `MAX_DECISION_CODE`) where `ProliferateTarget` is `Permanent(ObjectId) | Player(PlayerId)`.
  - At each step, offer every unchosen candidate with `!counters.is_empty()` via `Action::ChooseTarget` plus `Action::DeclineChoice` ("Finish this proliferation") — strictly $O(N)$ offers per step, never $2^N$ subsets!
  - On completion of one proliferation: add `+1` of EVERY `CounterKind` currently on each chosen permanent through `ProposedEvent::CounterChange` (so `Yoshimaru` / `Doubling Season` replacements apply!), and `+1` of every `CounterKind` on each chosen player (updating `Player.counters` cleanly). Then if `remaining_times > 1`, decrement and open a fresh `Decision::Proliferate` (recomputing eligible candidates!).
  - **Distinct planeswalker types value:** Add `EffectValue::DistinctPlaneswalkerTypes { of: Box<ObjectSelector> }` (`ability.rs`, `flow/resolution.rs`) counting distinct planeswalker subtypes (Jace, Chandra, Ajani, etc.) among matching permanents — evaluated once when Tam's ability resolves.
- **Surfaces touched:** Native `ability.rs`, `flow/decision.rs`, `flow/resolution.rs`, `flow/action.rs`, `agent/continuation.rs` (`decision_code = 41`), `agent/observation.rs`, `agent/text.rs`, `experience.rs`, `record_vocabulary.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure addition).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::tam_the_possibility)'`.
- **Constructed interactions:**
  - `Tam, the Possibility` reduces planeswalker spell cost by `{1}`, activates `{W}{U}{B}{R}{G}, {T}` with 2 distinct planeswalker types (e.g., Jace + Chandra, with duplicate Jace counted once -> X=2): performs TWO independent proliferations, choosing different subsets on pass 1 vs pass 2, incrementing `+1/+1`, loyalty, stun, and player counters (e.g., poison/energy) simultaneously per chosen object.
  - Proliferate + `Yoshimaru, Beloved Companion` adds `1 + 1 = 2` `+1/+1` counters per proliferation on a creature you control.
  - Replay & fork determinism across multi-pass proliferation choices.
- **Stress state (`card-perf`):** `tam-proliferate` — `Tam, the Possibility` + 4, 8, 16 permanents carrying multiple counter kinds at `step:choice` (Proliferate), `observe`, and `vector`.

### Slice 6 — Exiled Copy Casting with MV Budget, Cast-Event Expiry & Nonmana `PaymentCost` (2 cards)

- **Cards (2):** `Emrakul, the Exigent Doom`, `Uldaros Theorix` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Cast-event duration (CR 611.2b, FRA release notes):** Add `EffectDuration::UntilSourceCastFromExile` (`effect.rs`). Populates `ContinuousEffect.source_object` with the exiled `ObjectId`. Does NOT expire when the card leaves exile for another zone (e.g. put into graveyard/hand/library); expires ONLY when `cast_spell_action` casts that exact `source_object` from `ZoneType::Exile`, remaining active during that cast's mana payment (so the granted land's `{T}: Add {C}{C}` can pay for Emrakul!) and expiring once cast completes.
  - **Nonmana resolving `PaymentCost`s (CR 118.3, 702.21a):** Add `PaymentCost::Sacrifice { predicate: CardPredicate, count: usize }` and `PaymentCost::RemoveSourceCounters { kind: CounterKind, count: u16 }` (`ability.rs:1140`), wired into `CostComponent::resolving` and `PaymentProgress` (`managym/src/flow/payment.rs`). Unlocks `Emrakul`'s `Ward—Sacrifice three permanents` AND cleanly gives `Guiding Hydra` (Slice 13) native `OptionalPayment` counter removal!
  - **Per-card-type targeting (CR 115.1):** Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub distinct_card_types: bool` to `TargetRequirement` (`ability.rs:2335`). Uses exact bipartite matching over the ≤7 nonland card types when validating candidate additions so multi-type cards (e.g. Artifact Creature) can cover either type, allowing up to one target per card type with zero combinatorial action blowup.
  - **Exiled card-copy casting with total MV budget (CR 707.10f, 704.5e):** Add `Effect::ExileCopyAndCastBudget { what: ObjectSelector, max_total_mv: u8, free: bool }` and `ResolutionCastOffer::CopyBudget { copies: Vec<ObjectId>, remaining_mv: u8 }` (`flow/decision.rs:477`). Exiles targets, creates `ObjectKind::SpellCopy` copies in Exile (protected from SBA while the offer is active), offers sequential free casts of remaining copies with `mana_value <= remaining_mv` (permanent spell copies enter as tokens per CR 707.10f), deducts cast MV from `remaining_mv`, and removes uncast copies once the player declines or no affordable copy remains.
- **Surfaces touched:** Native `effect.rs`, `ability.rs`, `flow/effects.rs`, `flow/play.rs`, `flow/payment.rs`, `flow/decision.rs`, `flow/resolution.rs`, `flow/sba.rs`, `agent/observation.rs`, `agent/text.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure addition).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::emrakul_the_exigent_doom) | test(fra::uldaros_theorix)'`.
- **Constructed interactions:**
  - `Emrakul, the Exigent Doom`: activate `{3}, Exile from hand` -> target land gains `{T}: Add {C}{C}`; tap that land to help cast Emrakul from exile -> grant expires after Emrakul is cast; verify grant persists if Emrakul is moved out of exile without being cast from exile; cast trigger untaps all lands; opponent targeting Emrakul must sacrifice 3 permanents or spell is countered.
  - `Uldaros Theorix`: cast from hand (not reanimated — `WasCast`!) -> targets Artifact + Creature + Artifact Creature (2 of 2 types valid, 2 mono-creatures rejected!) -> exiles & copies -> casts a 4-MV creature (enters as token!) and a 2-MV instant for free, leaving a 3-MV copy uncastable (`remaining_mv = 0`) and cleaned up; interacts with `Samut` split-second / `Yuriko` combat lock (cannot cast copies when priority-locked!).
- **Stress state (`card-perf`):** `uldaros-graveyard` — `Uldaros Theorix` ETB targeting over 4, 8, 16 nonland graveyard cards spanning multiple card types (`step:choice`, `actions`).

### Slice 7 — Instruction-Result Bindings, Surveil Recovery, Reflexive X, Target LKI & Trigger Recipient (8 cards)

- **Cards (8):** `Chandra, Chill of Compliance` (`fra.rs` + `emblem.chandra_chill_of_compliance` in `emblems.rs`), `Enlightened Confidant`, `Seasoned Cryomancer`, `Rise of the Deathbringer`, `Prophesied End`, `Budding Insurgent`, `Clash of Elements`, `Hexhaven Invigorator` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Surveil `this_way` propagation (CR 701.42):** Fix `finish_surveil_selection` (`flow/decision.rs:4218`) to move graveyard cards with `EventBinding::ThisWay` AND fix `FrameCompletion::Event` (`flow/decision.rs:1537-1547`) to propagate child `this_way`/`moved` back into `*parent`.
  - **All-zone `EffectValue::Property`:** Fix `EffectValue::Property` (`flow/resolution.rs:357-361`) to use `self.select(of, frame)` instead of battlefield-only `selected_permanents` so `CardsThisWay` (for `Enlightened Confidant` MV ≤ `LifeGainedThisTurn`) and `ZoneMatching(Graveyard)` (for `Hapatra` in Slice 8) evaluate `ManaValue` accurately across all zones.
  - **Dynamic reflexive trigger `x` (CR 603.12):** Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub x: Option<EffectValue>` to `Effect::WhenYouDo` (`ability.rs:1898`). Evaluates `x` in the resolving frame (e.g., count of nonland cards in `frame.this_way`) and populates `PendingTrigger.x` for `Seasoned Cryomancer`'s `"up to that many target creatures"`.
  - **Actual cards drawn tracking (`EffectFrame::cards_drawn`):** Return `usize` (actual cards drawn after replacements/empty library) from `Game::draw` (`flow/zones.rs:334`), record on `EffectFrame`, and add `EffectValue::CardsDrawnThisWay` (`ability.rs`, `resolution.rs`) for `Rise of the Deathbringer`.
  - **Target LKI fallback (CR 608.2h):** Update `Condition::TargetMatches` (`flow/statics.rs:1806-1811`) to fall back to `self.object_lki(object)` -> `matches_departure(lki, predicate)` (checking `lki.attacking` too!), matching `SourceMatches` (`statics.rs:1822-1828`). Fixes `Prophesied End` and `Budding Insurgent` in exact Oracle instruction order (even when target is destroyed OR indestructible!).
  - **Owner top-or-bottom with conditional follow-up & `PlayerSelector::TargetOwner`:** Add `PlayerSelector::TargetOwner` (`ability.rs`, `resolution.rs` via `last_known_owner`) and `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub if_top: Vec<Effect>` on `Effect::OwnerPutsIntoLibrary`. Executes `if_top` ONLY when the card actually moves to the top of its owner's library (not if replaced to exile!).
  - **Trigger recipient `This`:** Add `DamageRecipientFilter::This` (`ability.rs`, `flow/triggers.rs:2567`) matching `recipient == DamageRecipient::Permanent(source_object)` for `Hexhaven Invigorator`.
- **Surfaces touched:** Native `ability.rs`, `flow/decision.rs`, `flow/resolution.rs`, `flow/statics.rs`, `flow/triggers.rs`, `flow/zones.rs`, `cards/src/emblems.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure extensions + LKI bug fix in `Condition::TargetMatches`).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::chandra_chill_of_compliance) | test(fra::enlightened_confidant) | test(fra::seasoned_cryomancer) | test(fra::rise_of_the_deathbringer) | test(fra::prophesied_end) | test(fra::budding_insurgent) | test(fra::clash_of_elements) | test(fra::hexhaven_invigorator)'`.
- **Constructed interactions:**
  - `Chandra, Chill of Compliance`: `+1` surveil 1 recovers a noncreature nonland milled card (not creature/land, not kept card, not replacement-exiled card); `+1` `{U}` stays on stack (respondable!) and spends only on noncreature spells; `-X` taps artifact/creature and places X stun counters (capped at available loyalty); `-6` creates persistent command-zone emblem drawing on every cast even after Chandra leaves.
  - `Enlightened Confidant`: intervening-if requires life gain; recovers surveilled card iff MV ≤ total life gained this turn.
  - `Seasoned Cryomancer`: discarding 1 land + 1 nonland creates reflexive trigger with `max = 1` target (chosen AFTER discard); discarding 2 lands creates no reflexive trigger.
  - `Prophesied End` destroys attacking creature (no draw) vs non-attacking creature (its controller draws); `Budding Insurgent` draws on legendary enchantment whether destroyed OR indestructible!
  - `Clash of Elements`: owner puts on top -> takes 2 damage; owner puts on bottom -> 0 damage; under exile replacement -> 0 damage.
  - `Hexhaven Invigorator`: dealt lethal damage still triggers and searches up to actual damage lands tapped.

### Slice 8 — Resumable Resolution & Zone Choices (6 cards)

- **Cards (6):** `Extrapolate the Impossible`, `Kindred Judgment`, `Curse-Marred Demon`, `Return to the Light Realms`, `Variable Chaser // Arc of Fortune`, `Hapatra, the Desert Fang` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Outside-game distinct-name reveal & opponent pick (CR 400.11):** Add `Effect::RevealOutsideGameOpponentPicks { count: usize, distinct_names: bool, optional: bool }` and `Decision::SelectOutsideGame { player, selected, required, distinct_names, optional }` (`decision_code = 42`) -> `Decision::OpponentPicksRevealed { chooser, owner, revealed }` (`decision_code = 43`, bump `MAX_DECISION_CODE`). Picks sequentially ($O(N)$ actions per step, forbidding duplicate names), reveals the 2 chosen sideboard cards publicly to both viewers, opponent chooses 1 -> moves to `owner.hand`, other stays in `owner.sideboard`. If sideboard has `< 2` distinct names, only decline/no-op is offered.
  - **Resolution-time creature-type choice:** Add `chosen_subtype: Option<String>` on `EffectFrame`, `Effect::ChooseCreatureType`, `Decision::ChooseResolutionValue { player, kind: EntryChoiceKind }` (`decision_code = 44`), and `CardPredicate.not_chosen_subtype: bool` (reading `frame.chosen_subtype`). Reuses `subtype::creature_type_names()`.
  - **Seeded deterministic random discard (CR 701.8):** Add `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub random: bool` to `Effect::Discard`, sampling from `self.state.rng` so search forks and canonical replays stay deterministic.
  - **Non-spell Aura entry attachment (CR 303.4f–g):** In `flow/proposed_event.rs`, when any Aura enters the battlefield with `attached_to: None`, enumerate legal permanents already on the battlefield matching its enchant `TargetSpec` (excluding simultaneous batch entrants per CR 303.4f); prompt controller via `Decision::ChooseAuraAttachment` (`decision_code = 45`) to attach it, or keep the Aura in its prior zone if no legal target exists (CR 303.4g).
  - **CR 101.4 APNAP simultaneous optional choice:** Add `Effect::EachPlayerMay { effects: Vec<Effect> }` and `Decision::ApnapMay { remaining_players, accepted, effects }` (`decision_code = 46`). AP chooses yes/no, then NAP chooses yes/no BEFORE AP executes, then `effects` execute for each accepted player in APNAP order.
- **Surfaces touched:** Native `ability.rs`, `predicate.rs`, `flow/decision.rs`, `flow/proposed_event.rs`, `flow/resolution.rs`, `agent/continuation.rs` (`decision_code` 42–46), `agent/observation.rs` (sideboard reveal visibility), `agent/text.rs`, `experience.rs`, `record_vocabulary.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure additions).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::extrapolate_the_impossible) | test(fra::kindred_judgment) | test(fra::curse_marred_demon) | test(fra::return_to_the_light_realms) | test(fra::variable_chaser) | test(fra::hapatra_the_desert_fang)'`.
- **Constructed interactions:**
  - `Extrapolate the Impossible`: sideboard with 3 cards (2 same name + 1 other) allows only 1 pair; opponent sees ONLY the 2 revealed cards, picks 1 to caster's hand, other remains in sideboard; decline leaves sideboard hidden.
  - `Kindred Judgment`: chooses creature type from full vocabulary; Changeling / layered creature-type grant survives, others die simultaneously.
  - `Curse-Marred Demon`: tutor -> shuffle -> random discard reproduces identically across `clone`/fork and canonical replay.
  - `Return to the Light Realms`: returns creatures + planeswalkers (with intrinsic loyalty!) + Auras (choosing legal already-on-battlefield attachments, never a simultaneously entering permanent; unattachable Aura stays in graveyard!).
  - `Variable Chaser // Arc of Fortune`: AP chooses to wheel, NAP decides BEFORE seeing AP's 7 new cards!
  - `Hapatra, the Desert Fang`: empty graveyard puts 0 counters; non-empty puts greatest-MV `-1/-1` counters on up to 1 opponent creature (annihilating `+1/+1` counters via SBA!).
- **Stress states (`card-perf`):**
  - `extrapolate-sideboard`: `Extrapolate the Impossible` with 4, 8, 16 distinct sideboard cards (`step:choice`, `observe`).
  - `return-auras`: `Return to the Light Realms` with 4, 8, 16 Auras in graveyard and creatures on board (`step:choice`, `step:resolve`).

### Slice 9 — Token-Creation Replacement, Counted Slow Lands, ETB Suppression & Nonmana Priority Locks (9 cards)

- **Cards (9):** `Draconic Visitor` (`fra.rs`), 5 slow lands (`Deserted Beach`, `Haunted Ridge`, `Overgrown Farmland`, `Rockfall Vale`, `Shipwreck Marsh` in `mid.rs` + `reprints.tsv`), `Karn, Argent Defender`, `Samut, Tyrant of Naktamun`, `Yuriko, Blade of the Mighty` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Token-creation replacement (CR 614.1a, 616.1):** Add `ReplacementEffect::ReplaceTokenCreation { predicate: CardPredicate, replacement: String }` (`card.rs`). In `flow/proposed_event.rs`, match both `TokenSource::Registered` and `TokenSource::Copy` (`values` + `exceptions`) against `predicate` before `allocate_tokens`, replacing the token definition while preserving count and participating in `Decision::OrderReplacement` alongside `MultiplyTokens`.
  - **Counted slow-land entry check:** Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub min_count: Option<usize>` (defaulting to `1`) to `ReplacementEffect::EntersTappedUnlessControls` (`card.rs:636`, `flow/proposed_event.rs:2004`). Counts pre-entry battlefield permanents only (simultaneous batch entrants excluded automatically!).
  - **ETB trigger suppression (CR 603.2, 603.6a):** Add `StaticAbility::SuppressEntersTriggers(CardPredicate)` (`card.rs`), scanned globally across all functioning permanents in `flow/triggers.rs` when collecting `TriggerCondition::EntersTheBattlefield` occurrences. Preserves all replacement effects and as-enters choices; evaluates simultaneous-entry sources under CR 603.6a.
  - **Split second & combat-phase nonmana lock (CR 702.61, 101.2):** Add `Keyword::SplitSecond` (`card.rs`) and `StaticAbility::CantCastOrActivateNonmana { during: PhaseKind }` (`card.rs`). Single shared gate `Game::nonmana_priority_locked() -> bool` checked in `play.rs`, `action.rs`, and nested `CastDuringResolution`, leaving mana abilities (CR 605) and triggered abilities (CR 603) unaffected.
  - **Attacks-a-player-alone (CR 506.5):** Add `AttackSize::AloneAtDefender` (`ability.rs`, `flow/triggers.rs:1378, 2363`), checking count of declared attackers targeting that specific defender (e.g. opponent player, excluding attackers aimed at planeswalkers) == 1.
- **Surfaces touched:** Native `card.rs`, `ability.rs`, `flow/proposed_event.rs`, `flow/triggers.rs`, `flow/play.rs`, `flow/action.rs`, `flow/decision.rs`, `cards/src/mid.rs`, `cards/src/reprints.tsv`, `record_vocabulary.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure additions).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::draconic_visitor) | test(mid::deserted_beach) | test(mid::haunted_ridge) | test(mid::overgrown_farmland) | test(mid::rockfall_vale) | test(mid::shipwreck_marsh) | test(fra::karn_argent_defender) | test(fra::samut_tyrant_of_naktamun) | test(fra::yuriko_blade_of_the_mighty)'`.
- **Constructed interactions:**
  - `Draconic Visitor` replaces `Heartwood` / `Treasure` artifact tokens with equal number of 5/5 red flying Dragons; with `Doubling Season`, `OrderReplacement` lets affected player order Visitor vs Doubling Season (doubling then replacing = 2 Dragons; replacing non-artifact Dragons skips artifact-only replacements cleanly).
  - Slow lands enter tapped with 0–1 other lands (including when 2 lands enter simultaneously from `Hexhaven Invigorator`), untapped with 2+ pre-existing lands.
  - `Karn, Argent Defender` suppresses artifact/creature ETB triggers globally (including simultaneous entry of Karn + another creature), while `Theorist's Sanctum` / `Guiding Hydra` X-counters / `Room of Refuge` as-enters replacements still run!
  - `Samut, Tyrant of Naktamun` locks opponent spells/nonmana abilities while controlled instant/sorcery is on stack (mana abilities and triggers still work; nested casts during resolution blocked).
  - `Yuriko, Blade of the Mighty` locks spells & nonmana activations during combat (mana abilities + triggers work); creature attacking opponent while another creature attacks opponent's planeswalker STILL triggers `"attacks a player alone"` for double strike!
- **Stress states (`card-perf`):** Existing `triggers`, `duplicate-tokens`, `mixed` (plus `karn-batch-entry`: `Karn, Argent Defender` + N creatures/artifacts entering).

### Slice 10 — Cast Permissions, Cost Modifiers & Activation Costs (7 cards)

- **Cards (7):** `Omnipresence`, `Null Summoner`, `Twinned Vision`, `Thalia, the Survivor`, `Proft, Sinister Mastermind`, `Warrior's Blades`, `Gallia, Tragic Host` (`fra.rs`).
- **Primitives & CR ownership:**
  - **Bounded free-cast from hand (CR 118.9, 107.3b):** Add `StaticAbility::CastFromHandWithoutManaCostUpTo { max_mv: EffectValue }` (`card.rs`, `flow/statics.rs`, `flow/play.rs`), gating optional free hand cast on `spell.mana_value <= max_mv` (with X=0 per CR 107.3b; additional costs like `Countersculpt`'s behold still apply!).
  - **Any-mana flag on `Effect::GrantPlay`:** Expose `#[serde(default, skip_serializing_if = "std::ops::Not::not")] pub any_mana: bool` on `Effect::GrantPlay` (`ability.rs:1788`), wired directly to existing `PlayGrant.any_mana` (`flow/resolution.rs:1950`). Pair with `Effect::Reveal` on opponent's hand before `SelectCards` for `Null Summoner`.
  - **Compound Flashback cost (CR 702.34a):** Add `StaticAbility::FlashbackCost { mana: ManaCost, extra: Vec<AdditionalCost> }` (`card.rs`), applying `extra` ONLY on the flashback cast route in `flow/play.rs` & `flow/payment.rs` (`Twinned Vision` discards a card on flashback, not from hand!).
  - **Global/opponent spell cost increase (CR 601.2f):** Add `StaticAbility::SpellsCostMore { who: Actor, predicate: CardPredicate, generic: EffectValue }` (`card.rs`) and scan both seats' functioning statics in `Game::effective_spell_cost` (`flow/play.rs:607`) before applying cost reductions (`Thalia, the Survivor`).
  - **Casting condition restriction:** Add `StaticAbility::CantCastUnless(Condition)` (`card.rs`), enforced in `permits_spell` (`flow/play.rs:340`) and `castable_mana_value` (`flow/action.rs:1010`), independent of hand activations (`Proft, Sinister Mastermind`).
  - **Target-dependent activated ability cost reduction (CR 602.2b, 601.2f):** Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub target_cost_reduction: Option<EffectValue>` on `ActivatedAbilityDefinition` (`card.rs`). Filter candidate targets by post-reduction affordability in `priority_activate_ability_actions` / `activated_ability_targets`, and re-price in `cost_components` once target is locked (`Warrior's Blades`).
  - **Graveyard-exile activation cost:** Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub exile_graveyard: Option<ExileGraveyardCost>` (`{ predicate: CardPredicate, count: usize, exclude_source: bool }`) on `ActivatedAbilityDefinition` (`card.rs`), checked in `priority_card_ability_actions` & `priority_activate_ability_actions` and paid in `cost_components` (`Gallia, Tragic Host`).
- **Surfaces touched:** Native `card.rs`, `ability.rs`, `flow/play.rs`, `flow/payment.rs`, `flow/action.rs`, `flow/statics.rs`, `flow/resolution.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (existing `CastFromHandWithoutManaCost` and `Flashback(ManaCost)` preserved for pinned-pilot digests).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::omnipresence) | test(fra::null_summoner) | test(fra::twinned_vision) | test(fra::thalia_the_survivor) | test(fra::proft_sinister_mastermind) | test(fra::warriors_blades) | test(fra::gallia_tragic_host)'`.
- **Constructed interactions:**
  - `Omnipresence` with 3 creatures casts MV≤3 free from hand (still pays `Thalia` tax & `Countersculpt` behold; X=0 for `{X}` spells), cannot free-cast MV 4 or from graveyard.
  - `Null Summoner` (cast from hand): exiles opponent's off-color nonland card; uncastable at 6 cards in GY, castable with any mana at 7+ cards in GY.
  - `Twinned Vision`: from hand draws 1 (no discard); from flashback pays `{1}{U/R}{U/R}` + discard and draws 2; cast from exile via `Null Summoner` also draws 2!
  - `Thalia, the Survivor` + `Geist of Saint Thalia`: tax applies once per opponent noncreature spell, before reductions.
  - `Proft, Sinister Mastermind`: cannot cast at 6 GY cards, CAN discard from hand for `-3/-1`; castable at 7+.
  - `Warrior's Blades`: Equip `{3}` costs `{1}` targeting a creature with two `+1/+1` counters and `{0}` with 3+ counters (cannot offer unaffordable targets with 0 counters when player only has `{1}`).
  - `Gallia, Tragic Host`: exiles another GY creature card (not self) as cost; returns tapped with `+1/+1` counter; fails to return if moved out of GY before resolution.
- **Stress states (`card-perf`):**
  - `warrior-equip-counters`: `Warrior's Blades` + 4, 8, 16 creatures with varying `+1/+1` counters (`actions`, `priority`).
  - `thalia-omnipresence`: `Thalia, the Survivor` + `Omnipresence` + N creatures & spells in hand (`actions`, `priority`).

### Slice 11 — Turn-History Predicates, Prepare Tail & Floor-Div Value (4 cards)

- **Cards (4):** `Bloodline Recollector // Ancestral Craving`, `Whiplash Wordsmith // Vicious Verse`, `Hexhaven Dueling Arena`, `Recursive Recruitment` (`fra.rs`).
- **Primitives & CR ownership:**
  - `Condition::CreaturesDiedThisTurnAtLeast(u32)` (`ability.rs`, `flow/statics.rs`) summing `PlayerTurnHistory.creatures_died` across both seats (`Bloodline Recollector`).
  - `#[serde(default, skip_serializing_if = "crate::state::is_zero")] pub noncombat_damage_received: u32` on `PlayerTurnHistory` (`flow/turn.rs`, incremented in `flow/damage.rs` on `!combat && amount > 0` to a player) + `Condition::OpponentDealtNoncombatDamageThisTurn` (`ability.rs`, `flow/statics.rs`, turn-history dependency in `ReadSet`) (`Whiplash Wordsmith // Vicious Verse`).
  - `#[serde(skip_serializing_if = "std::ops::Not::not")] pub attacked_this_turn: bool` on `CardPredicate` (`predicate.rs`), reading existing `TurnState.attacks_this_turn` (`flow/turn.rs:355`, exact battlefield `ObjectId`) (`Hexhaven Dueling Arena`).
  - `Recursive Recruitment` composes from Slice 4's `EffectValue::FloorDiv`, `ObjectSelector::CreatedThisWay`, `Condition::CastFrom { zone: Some(Graveyard), owner: None }`, and `token.cadet`.
- **Surfaces touched:** Native `predicate.rs`, `ability.rs`, `flow/turn.rs`, `flow/damage.rs`, `flow/statics.rs`, `flow/layers.rs`, `observability.rs`.
- **Obsolete symbols deleted:** None (pure additions).
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::bloodline_recollector) | test(fra::whiplash_wordsmith) | test(fra::hexhaven_dueling_arena) | test(fra::recursive_recruitment)'`.
- **Constructed interactions:**
  - `Bloodline Recollector`: stays unprepared when 2 creatures die; prepares at opponent's OR own end step when 3 total creatures died across both seats; casts `Ancestral Craving` targeting self or opponent.
  - `Whiplash Wordsmith`: enters prepared; casts `Vicious Verse` dealing 1 noncombat damage to opponent -> immediately gains flying & haste on the same turn (combat damage alone does NOT grant it!).
  - `Hexhaven Dueling Arena`: `{2}, {T}` targets only creatures that attacked this turn (sorcery speed); `{4}, {T}` targets any creature (instant speed); targeting a non-prepare creature resolves legally and does nothing.
  - `Recursive Recruitment`: from hand creates two 2/2 Cadets; via Flashback with 6 cards in GY (excluding resolving spell on stack!) puts `floor(6/3) = 2` `+1/+1` counters on each Cadet.

### Slice 12 — Existing-Composition Cast & Payment Cards (11 cards)

- **Cards (11, all in `fra.rs`):** `Theoretical Necromancer`, `Ajani's Anguish`, `Stingcaster Mage`, `Sphinx's Approach`, `Tenured Tethermage`, `The Echoverse Fulcrum`, `Geist of Saint Thalia`, `Traxos, Academy Guardian`, `Marwyn, the Clearcutter`, `Winter, Team Player`, `Ghalta the Unstoppable`.
- **Primitives:** Zero new engine primitives (100% existing composition).
- **Surfaces touched:** `managym/cards/src/fra.rs`, `managym/cards/tests/cards/fra.rs`.
- **Obsolete symbols deleted:** None.
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::theoretical_necromancer) | test(fra::ajanis_anguish) | test(fra::stingcaster_mage) | test(fra::sphinxs_approach) | test(fra::tenured_tethermage) | test(fra::the_echoverse_fulcrum) | test(fra::geist_of_saint_thalia) | test(fra::traxos_academy_guardian) | test(fra::marwyn_the_clearcutter) | test(fra::winter_team_player) | test(fra::ghalta_the_unstoppable)'`.
- **Constructed interactions:**
  - `Theoretical Necromancer` exiles self from GY as cost while returning *another* GY creature card (cannot target self).
  - `Ajani's Anguish` preserves cast `X` through enchantment ETB damage and grants team trample.
  - `Stingcaster Mage` grants temporary flashback at mana cost (including X / additional costs) until EOT.
  - `Sphinx's Approach` draws 2, optionally exiles stack spell + 4 named GY copies atomically before searching for a Sphinx creature (e.g. `Uldaros Theorix` — note: NOT cast, so Uldaros's `WasCast` ETB does not fire!).
  - `Tenured Tethermage` taps summoning-sick artifact creatures / Heartwoods; `Marwyn` sacrifices artifact-land once; `Winter` convokes with creature colors and buffs on noncreature cast; `Traxos` reads prior noncreature cast this turn; `Ghalta the Unstoppable` uses greatest power reduction and grants trample to *other* creatures.

### Slice 13 — Existing-Composition Choices, Replacements & Characteristics Cards (17 cards)

- **Cards (17):**
  - `fra.rs` (16): `Guiding Hydra`, `Tether Technician`, `Hungering Puppetbeast`, `Something Worth Saving`, `Primal Witchstalker`, `Eye of Jace`, `Room of Refuge`, `Yuriko, Hope from the Shadows`, `Pia, Aether Ascetic`, `Yoshimaru, Beloved Companion`, `Tomik, Izzet Sparkmage`, `Fblthp, Impossibly Lost`, `Hunter's Axe`, `Puppet Crafting`, `Verdant Kraken`, `Medic's Kitesail`.
  - `fut.rs` + `reprints.tsv` (1): `Tarmogoyf`.
  - `tokens.rs` (+1 token): `token.forest_tentacle` (3/3 green Forest Tentacle land creature with `{T}: Add {G}`).
- **Primitives:** Zero new engine primitives (`Guiding Hydra` rides cleanly on Slice 6's `PaymentCost::RemoveSourceCounters`; everything else composes from existing `main` types).
- **Surfaces touched:** `managym/cards/src/fra.rs`, `managym/cards/src/fut.rs`, `managym/cards/src/tokens.rs`, `managym/cards/src/reprints.tsv`, `managym/cards/tests/cards/fra.rs`, `managym/cards/tests/cards/fut.rs`.
- **Obsolete symbols deleted:** None.
- **Focused test filter:** `cargo nextest run -p managym-cards --test cards -E 'test(fra::guiding_hydra) | test(fra::tether_technician) | test(fra::hungering_puppetbeast) | test(fra::something_worth_saving) | test(fra::primal_witchstalker) | test(fra::eye_of_jace) | test(fra::room_of_refuge) | test(fra::yuriko_hope_from_the_shadows) | test(fra::pia_aether_ascetic) | test(fra::yoshimaru_beloved_companion) | test(fra::tomik_izzet_sparkmage) | test(fra::fblthp_impossibly_lost) | test(fra::hunters_axe) | test(fra::puppet_crafting) | test(fut::tarmogoyf) | test(fra::verdant_kraken) | test(fra::medics_kitesail)'`.
- **Constructed interactions:**
  - `Fblthp, Impossibly Lost`: combat damage to opponent during your turn with 0–2 cards in library -> draws 2 (setting `drew_when_empty`), immediately wins via `Effect::WinGame` BEFORE deferred empty-draw SBA loss; with 3+ cards in library, shuffles Fblthp into owner's library.
  - `Yoshimaru, Beloved Companion` adds `+1` to `+1/+1` counters on creatures you control including `Guiding Hydra`'s X entry counters and `Tam`'s Proliferate; interacts with `Doubling Season` via `OrderReplacement`.
  - `Tomik, Izzet Sparkmage` adds `+1` to noncombat damage (e.g., `Ajani's Anguish`, `Vicious Verse`, `Tether Technician`, `Warrior's Blades`) to opponent/opponent's permanent, NOT combat damage or damage to own permanents.
  - `Tarmogoyf` all-zone CDA counts every supported card type (Artifact, Battle, Creature, Enchantment, Instant, Kindred, Land, Planeswalker, Sorcery) across both graveyards in hand/GY/library/battlefield.
  - `Verdant Kraken` creates 3/3 green Forest Tentacle land creature on each player's upkeep (taps for `{G}` once not summoning-sick).
  - `Hunter's Axe` and `Medic's Kitesail` grant triggered attack abilities through layers (removed cleanly when unequipped or when creature loses all abilities).
  - `Puppet Crafting` animates artifact or non-Aura enchantment into 5/5 Construct creature retaining types, falls off via SBA if enchanted permanent becomes illegal, returns from GY for `{4}{G}`.
  - `Yuriko, Hope from the Shadows` surveil-2 reorders kept cards on top; `Something Worth Saving` recovers only actually milled permanents (not replacement-exiled cards); `Primal Witchstalker` targets already-present or newly milled GY land via reflexive trigger.

---

## 4. Cross-Batch Synergies & Adversarial Verification Matrix

Run after all 13 slices land (in addition to per-slice directed tests, `observability::every_effect_variant_reaches_the_learning_tokens`, `scripts/public_api.py check`, `tests/model/test_pinned_pilot.py`, `tests/model/test_effect_vocabulary.py`, `tests/model/test_admission.py`, `tests/model/test_record_coverage.py`, and `.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl` update):

1. **Signed-power combat + unblockability + variable mana:** `Loot, the Anomaly` (`-2/4`) + `Tetsuko Umezawa, Fugitive` (`power <= 1`) + `Ghalta the Immovable` (toughness precedence over absolute power) + `Loot, the Nexus` (distinct signed powers `-2` vs `+2`).
2. **Replacement ordering + token/counter chains:** `Draconic Visitor` + `Doubling Season` on `Tenured Tethermage` Heartwoods; `Yoshimaru` + `Doubling Season` on `Guiding Hydra` entry counters & `Tam` Proliferate; `Tomik` + `Doubling Season`/damage doubler via `Decision::OrderReplacement`.
3. **Priority locks vs nested/free casts:** `Samut, Tyrant of Naktamun` (split second) and `Yuriko, Blade of the Mighty` (combat lock) blocking `Uldaros Theorix` copy casts, `Omnipresence` free casts, and `Stingcaster Mage` flashback while allowing mana abilities (`Pyre Rhymer // Molten Tide`, `Loot, the Nexus`, `Room of Refuge`) and triggers (`Chandra` emblem, `Prowess`).
4. **ETB suppression vs replacements:** `Karn, Argent Defender` entering simultaneously with `Return to the Light Realms` suppresses creature/artifact ETB triggers (`Seasoned Cryomancer`, `Tenured Tethermage`) while allowing `Guiding Hydra` counters, `Room of Refuge` color choice, and Aura CR 303.4f attachments.
5. **Privacy, replay & fork determinism:** `Countersculpt` / `Theorist's Sanctum` hand-behold, `Extrapolate the Impossible` sideboard reveal, `Curse-Marred Demon` random discard, `Arc of Fortune` APNAP hidden choice, and `Tam` multi-pass Proliferate all preserve viewer privacy and identical canonical replay / search fork outcomes.
6. **Stress-state perf sweep (`card-perf`):** Add/run `karn-twobrid`, `loot-variable-mana`, `molten-mountains`, `behold-hand-board`, `hall-of-echoes`, `tam-proliferate`, `uldaros-graveyard`, `extrapolate-sideboard`, `return-auras`, `warrior-equip-counters`, `thalia-omnipresence`, `karn-batch-entry`, plus existing `diverse-mana`, `diverse-statics`, `duplicate-creatures`, `duplicate-tokens`, `triggers`, `mixed`.
