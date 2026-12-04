# MTG-726: Unify play-from-another-zone permissions into one permission value

## User-visible outcome

Card definitions, rules evaluation, and effect grants express every
play-from-another-zone permission through one `PlayPermission` value instead of
nine one-off `StaticAbility` variants, `LinkedGrant`, `PlayWindow`,
`CounterExilePlay`, seven `PlayerPlayRules` lists, twelve `PlayRoute` variants,
and twenty ad-hoc `PlayGrant` fields. HOB 4 (Adventures, resolution-time and
persistent free casting, life-as-mana-value alternative costs) and FIN 6
(top-of-library land+spell and conditional plays, graveyard artifact plays with
additional life costs, free/any-mana grants) plug directly into `PlayPermission`
without adding new static or grant variants.

External behavior stays identical: legal offers, offer ordering, human-readable
offer labels, Academy UI and fixtures, Python bindings (`tests/public_api.json`),
wire schemas (`protocol/*.schema.json`), `actions.play_route` codes (`1..12`),
v11 `PlayGrantTerms` / Scene runtime facts, and curated benchmark digests do not
change. Catalog/runtime learning-token renames and retirements are classified in
`managym/src/cards/token_renames.rs` and folded into one declared pinned-pilot
break.

Included small unifications in the same Task:

- **Max hand size:** unify `StaticAbility::SetMaxHandSize(u8)` and
  `Modification::ModifyMaxHandSize(i32)` into one `Modification::MaxHandSize`
  value evaluated in timestamp order across statics (`ControllerHas`) and player
  effects.
- **Exiled-with-source card types:** read both
  `SourceRelation::SharesCardTypeWithExiledWithSource` and
  `EffectValue::SharedCardTypesWithExiledWithSource` from one shared linked-exile
  card-type query in `managym/src/flow/statics.rs`.

## Done when

- Every existing play-from-another-zone static ability, effect grant, linked-exile
  grant, and card-self graveyard cast is evaluated through one `PlayTerms`
  evaluator: non-keyword statics as `StaticAbility::PlayPermission(StaticPlay)`,
  grants as `PlayTerms` + `PlayDuration`, and the `Flashback` / `Disturb`
  keywords through their `play_permission()` expansion. Every replaced variant
  and helper is deleted.
- `StaticAbility::SetMaxHandSize`, `StaticAbility::NoMaximumHandSize`,
  `Modification::ModifyMaxHandSize` and `Modification::NoMaximumHandSize` are
  replaced by `Modification::MaxHandSize(Set | Adjust | Unlimited)`, with
  timestamp-ordered evaluation preserving Necrodominance + Inspired Idea +
  Proft's Eidetic Memory interactions.
- `SharesCardTypeWithExiledWithSource` and `SharedCardTypesWithExiledWithSource`
  share one query helper over linked-exiled cards.
- Curated release benchmarks (`bench_steps`, `bench_search`) keep exact baseline
  digests and stay within the 10% CI performance budget.
- Paired release games (curated matchup + permission-heavy decks covering every
  migrated route) match base commit `b394e5e27` on every action count, offer
  label, choice, and winner.
- `uv run python scripts/public_api.py check` passes with zero public API breaks;
  Academy fixtures refresh with matching offer labels; `token_renames.rs` passes
  all vocabulary checks; and the pinned pilot is updated once with a declared
  reason.

## Acceptance check (the demo)

Run from the repository root after building the release extension:

```bash
# 1. Debug Rust rules, card, observability, definition-audit and vocabulary suites
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci \
  --ignore-default-filter --test-threads 2 \
  -p managym -E 'test(play_route|cast_permission|flashback|disturb|foretell|adventure|prepared|exile_linked|maximum_hand_size|shared_card_types|token_renames)'

# 2. Curated release bench digests match managym/perf/baseline.json (0% shift)
cargo run --release --example bench_steps --manifest-path managym/Cargo.toml
cargo run --release --example bench_search --manifest-path managym/Cargo.toml

# 3. Public API, Academy offer-label replay, pinned pilot and semantic/Scene tests
uv run python scripts/public_api.py check
uv run --extra dev python scripts/refresh_academy_fixtures.py
uv run python -m pytest \
  tests/test_public_api_contract.py \
  tests/model/test_pinned_pilot.py \
  tests/semantic/test_casting_profiles.py \
  tests/semantic/test_text_observation.py \
  tests/env/test_game_snapshot.py \
  tests/model/test_scene_prepared.py \
  tests/model/test_scene_board.py \
  tests/model/test_scene_resolution_casts.py -q
```

Expected result: all debug Rust tests pass (zero `debug_assert!` failures), both
curated release benchmarks reproduce `managym/perf/baseline.json` digests bit
for bit, `public_api.py check` reports no breaking change, Academy fixture
replay matches every recorded offer label, and all Python tests pass. A paired
seeded-game parity script comparing base `b394e5e27` against HEAD across 500
curated seeds plus a permission-heavy suite reports 0 diffs.

## Source of truth

### 1. One description of terms, two bindings (`managym/state/src/permission.rs`)

Revised after concept review (2026-12-04, `.lf/scratch/concept-review.html`):
the shared part is the terms; a static and an effect grant each own their own
binding, so neither carries a "not applicable" sentinel.

```rust
/// What may be played and how (CR 601.2a, 305.1). Read by the one evaluator.
pub struct PlayTerms {
    pub predicate: CardPredicate,             // default: any spell
    pub max_mana_value: Option<EffectValue>,  // Omnipresence
    pub play_lands: bool,                     // "play" vs "cast"
    pub face: PlayFace,                       // Any | FrontOnly | TransformedBack
    pub own_turn_only: bool,
    pub flash: bool,
    pub condition: Option<Condition>,
    pub cost: PlayCost,                       // Normal | WithoutPayingManaCost | Mana(_) | WaterbendManaValue | Foretell
    pub additional_costs: Vec<PaymentCost>,
    pub spending: Option<ManaSpending>,
    pub leave_stack: LeaveStack,              // Normal | Exile | ExileInsteadOfGraveyard | AdventureExile
}

/// A static ability's permission: where the cards are, who benefits, how often.
pub struct StaticPlay {
    pub from: PlayScope,  // required; no `Exact`
    pub who: Actor,       // default You
    pub limit: PlayLimit, // Unlimited | OnceEachTurn | OncePerPermanentTypeEachTurn
    pub terms: PlayTerms,
}

pub enum PlayScope {           // no Default
    ThisCard(ZoneType),        // Quilled Greatwurm; keyword expansions
    Zone { zone: ZoneType, owner: Actor },
    LibraryTop { owner: Actor },
    ExiledWithSource,          // CR 607.2a: Hauken's Insight
    ExiledWithCounter { counter: CounterKind, owner: Actor },
}

pub enum PlayDuration {        // grants only; no `WhileActive`
    ThisTurn, ThroughYourNextTurn, WhileInZone,
    WhileControllingSource, WhileSourceOnBattlefield, WhileSourceFunctions,
}

/// The named keyword behind a self-card route or a grant: read by the
/// `play_route` code table, offer labels and `CastPermissionData` booleans.
pub enum PlayKeyword { Flashback, Disturb, Foretold, Adventure, Prepared }
```

`PlayFace`, `PlayLimit`, `PlayCost` and `LeaveStack` keep the variants and
doc comments of the kickoff plan (commit `0ea7f24d8`). Serde skips default
fields as before.

Card-level containers:

- `StaticAbility::PlayPermission(Box<StaticPlay>)` — Omniscience, Omnipresence,
  Vizier, Cemetery Illuminator, Hauken's Insight, Tinybones/Grolnok, Muldrotha,
  Iroh (two), Quilled Greatwurm (`ThisCard(Graveyard)`).
- **Keywords stay authored by name** (finding 2, question 1 → 1a):
  `StaticAbility::Flashback { mana, extra }`, `StaticAbility::Disturb(cost)` and
  `StaticAbility::Foretell(cost)` stay in definitions. One accessor,
  `StaticAbility::play_permission() -> Option<(Cow<StaticPlay>, Option<PlayKeyword>)>`,
  returns the expansion (flashback = `ThisCard(Graveyard)`, `FrontOnly`,
  `Mana(mana)`, `extra`, `LeaveStack::Exile`; disturb = `ThisCard(Graveyard)`,
  `TransformedBack`, `Mana(cost)`), and it is the only thing the evaluator
  reads. `card.flashback()`, `card.disturb()`, `card.graveyard_counter_cast()`
  and their `play.rs` call sites still go.
- `Effect::GrantPlay { what, until: PlayDuration, terms: Box<PlayTerms> }`
- `Effect::ExileLinked { chooser, zone, predicate, up_to, until: PlayDuration, terms: Box<PlayTerms>, target }`
- `CastWindow.leave_stack: LeaveStack` (replacing `exile_instead_of_graveyard: bool`);
  `CastWindow.free: bool` stays (question 2 → 2b).
- `PaymentCost::RemoveCounters.kind: Option<CounterKind>` (`None` = any kind,
  skipped when `None`; zero token churn on existing `Some(kind)` cards).

### 2. One runtime representation (`managym/src/flow/cast_permission.rs`, `statics.rs`, `play.rs`)

- **`PlayGrant`** (exact-object runtime entry in `CastPermissions.grants`):
  `key`, `origin: Option<CardDefId>`, `object`, `player`, `until: PlayDuration`,
  `terms: PlayTerms`, `source: Option<ObjectId>`, `granted_turn: Option<u32>`,
  `fixed_cost: Option<ManaCost>` (Hama, CR 608.2h), `keyword: Option<PlayKeyword>`
  (`Foretold | Adventure | Prepared`; replaces `GrantKind`).
- **`PlayerPlayRules.play_permissions`** replaces the seven ad-hoc lists on
  `LayerBoard`. Each entry names its source object, the ability's slot on that
  source, and the `StaticPlay`. The emission rule needs review before
  migration. [Combined unlimited permissions](#review-before-pass-1--preserve-combined-unlimited-permissions)
  can share one offer even when their `StaticPlay` values differ.
- **`PlayRoute`** has 4 variants:
  - `Hand`
  - `Grant(usize)`
  - `Static { source: ObjectId, permanent_id: PublicId, slot: u8, kind: Option<CardType> }`
    — exact source object plus the ability's position on it, both stable while
    the source stays (finding 3). `permanent_id` (serde-skipped) keeps the
    existing join for a source removed while paying. Never an index into the
    derived `play_permissions` list. `interchangeable.rs` canonicalises source
    objects as it already does for `GraveyardType`.
  - `SelfCard(u8)` — slot of the card's own static (keyword or `ThisCard`).
- **One evaluator over `&PlayTerms`**: `Game::resolve_play_permission` resolves
  any non-`Hand` route to `&PlayTerms` plus scope, keyword, source, fixed cost
  and per-type kind. Face admission, base cost, additional costs, spending,
  flash timing, waterbend help, stack departure, `play_route_code` and offer
  labels read it.
- **`play_route_code` is a stated total function** (finding 5), tested over the
  whole catalog so a new card cannot land on a code by accident:

  | Route | Scope / keyword | Code |
  |---|---|---|
  | `Hand` | — | 1 |
  | `Static` | `Zone{Hand}` | 2 |
  | `Static` | `LibraryTop`, `Unlimited` / `OnceEachTurn` | 3 / 11 |
  | `SelfCard` | `Flashback` / `Disturb` / other (`ThisCard`) | 4 / 10 / 9 |
  | `Static` | `Zone{Graveyard}`, `leave_stack == Exile` (Iroh) | 5 |
  | `Static` | `Zone{Graveyard}`, any other (Muldrotha; FIN 6 fallback) | 7 |
  | `Grant` | any | 6 |
  | `Static` | `ExiledWithCounter` / `ExiledWithSource` | 8 / 12 |
  | `Static` | `Zone{Exile}` (fallback, no current card) | 12 |

  *Choice for review:* fallbacks put a new graveyard static at 7 and a new
  exile static at 12. Alternative: append codes 13+ per new shape; passed over
  because the column is observed and new codes would need a policy-input change.
- **`StackSpell` and `CastChoices`**: `leave_stack: LeaveStack` replaces
  `flashback` + `exile_instead_of_graveyard`. Adventure resolution keeps its
  own replacement slot (`first_rule`) in `proposed_event.rs`; `Exile` and
  `ExileInsteadOfGraveyard` use `first_rule + 1`, so an Adventure cast through a
  `CastWindow` with `ExileInsteadOfGraveyard` keeps both replacements (CR 616.1).
- **Offer ordering parity**: `play_routes` emits routes in the existing order
  (Hand → Static hand; Exile grants → ExiledWithSource → ExiledWithCounter;
  Graveyard grants → SelfCard → Static flashback [skipped when it equals a
  `SelfCard` flashback, now read from `PlayKeyword::Flashback`] → Static
  per-type; LibraryTop unlimited → LibraryTop once). `exile_playable_objects`
  keeps grants → counter-marked → linked.

### 3. Max hand size (`managym/state/src/effect.rs`, `managym/src/flow/effects.rs`)

```rust
pub enum MaxHandSize { Set(u8), Adjust(i32), Unlimited }
```

One spelling (finding 4): `Modification::MaxHandSize(MaxHandSize)`, authored on
permanents through `StaticAbility::ControllerHas`. Deleted:
`StaticAbility::SetMaxHandSize`, `StaticAbility::NoMaximumHandSize`,
`Modification::ModifyMaxHandSize`, `Modification::NoMaximumHandSize`.

- Cards: `mh3.necrodominance` → `ControllerHas(MaxHandSize(Set(5)))`;
  `vow.inspired_idea` → `MaxHandSize(Adjust(-3))`; the four no-maximum cards
  (`mkm`, `fdn`, `war`, `tla`) → `MaxHandSize(Unlimited)`.
- `Game::maximum_hand_size` collects timestamped `MaxHandSize` entries from
  functioning statics and player effects, stable-sorts by timestamp, and folds
  from `Some(7)` (`Set(n) => Some(n)`, `Adjust(d) => m.map(|m| (m + d).max(0))`,
  `Unlimited => None`).
- The pinned `player::NO_MAXIMUM_HAND_SIZE` column reads
  `player.no_maximum_hand_size` (`observation_encoder.rs:731`), a game query, so
  it stays; `observability.rs` witnesses move from the deleted variants to
  `MaxHandSize(Unlimited)`.
- `ContinuousEffectData::of_modification` records `"MaxHandSize"`, `data.amount`
  (size or delta) and `data.program` so policies tell `Set(5)` from `Adjust(5)`.

### 4. Shared linked-exile card-type query (`managym/src/flow/statics.rs`, `predicate.rs`)

- Done in `8d193b85d`. The predicate and cost evaluator both read
  `Game::linked_exiled_card_types`; they check for a matching type and count
  distinct matching types, respectively.
- Static `PlayPermission` evaluation passes `Asker::Linked(self.linked_to_printed(source))`
  (verified in `statics.rs:1584` to behave identically to `Asker::Source` when
  `!predicate.reads_source()` and to supply linked exile when needed, such as
  Cemetery Illuminator).

### Choices made for review

- **Keywords stay authored by name and expand to a permission** (concept-review
  finding 2, question 1 → 1a, taken headless). `Flashback`, `Disturb` and
  `Foretell` stay in definitions; `play_permission()` is the only thing the
  evaluator reads, and `PlayKeyword` feeds codes, labels and wire booleans
  instead of re-deriving names from field shapes. Twenty definitions and their
  tokens stay unchanged. *Passed over:* deleting the keyword variants so authors
  write the permission (the kickoff plan); and a keyword field on the terms,
  which would let an author write a flashback that does not exile. Reads the
  Task's "runs through PlayPermission" as about evaluation.
- **`StaticPlay` / `PlayTerms` split** (finding 1). *Passed over:* one struct
  with a debug guard rejecting `Exact` on statics and `WhileActive` on grants —
  a precondition where a type removes it.
- **`PlayRoute::Static` names source object + slot** (finding 3), not an index
  into the derived list. *Passed over:* keeping `index` and stripping it when
  comparing spent records, which leaves the pending-cast case open.
- **`MaxHandSize::Unlimited` absorbs both no-maximum variants** (finding 4); the
  kickoff plan's reason for keeping them (the pinned column) reads a game query.
- **`CastWindow.free: bool` stays** (question 2 → 2b): no existing or in-scope
  resolution-time cast needs a cost other than free or normal; HOB 4 cards are
  excluded here. Fold to `cost: PlayCost` when the first such card lands.
- **`Foretell` stays a hand special action** (`Action::Foretell`); hidden-slot
  determinization asks `card.foretell()` (`selection_sampling.rs:237`,
  `possible_worlds.rs:447`, `known_decklist.rs:347`). The foretold exile grant is
  `PlayCost::Foretell` with `PlayKeyword::Foretold`.
- **`Effect::MayCast(CastWindow)` stays the resolution-time cast verb**, sharing
  `LeaveStack`; it carries resolution-only mechanics (cascade, budgets,
  `if_none_cast`).
- **`Effect::ExileLinked` keeps its exile-choice verb** (`Decision::ExileLinked`,
  `obligation::EXILE_LINKED`), swapping `LinkedGrant` for `until` + `PlayTerms`.
- **Iroh is two static permissions** (Lesson `{1}`; other instants/sorceries at
  normal cost; both `own_turn_only`, `FrontOnly`, `LeaveStack::Exile`), matching
  the base's `granted_flashback_cost`.
- **Wire and public surfaces unchanged** (`CastPermissionData`,
  `protocol/*.schema.json`, `managym.CastPermission`, Academy UI,
  `play_route` codes `1..12`), projected from terms + route + keyword.
- **Bench digests** fold action counts, choices and results, not serialized
  state, so exact `bench_steps`/`bench_search` digests are reachable; snapshot
  and conformance state digests move and get fresh receipts.

## Affected surfaces and consumers

- **`managym-state` (`managym/state/src/`):** new `permission.rs`; updated
  `lib.rs`, `card.rs`, `ability.rs`, `effect.rs`, `stack_object.rs`, `predicate.rs`.
- **`managym-engine` (`managym/src/`):**
  - Core flow: `flow/cast_permission.rs`, `flow/play.rs`, `flow/statics.rs`,
    `flow/action.rs`, `flow/payment.rs`, `flow/zones.rs`, `flow/proposed_event.rs`,
    `flow/resolution.rs`, `flow/decision.rs`, `flow/game.rs`, `flow/retarget.rs`,
    `flow/effects.rs`, `flow/functioning_abilities.rs`, `flow/interchangeable.rs`,
    `flow/mana/profile.rs`, `flow/state_edit.rs`, `flow/triggers.rs`.
  - Agent / projection / tokens: `agent/play_grant.rs`, `agent/observation.rs`,
    `agent/observation_encoder.rs`, `agent/ability_description.rs`,
    `agent/effect_execution.rs`, `agent/record_vocabulary.rs`,
    `agent/continuation.rs`, `cards/token_renames.rs`, `scene/mod.rs`,
    `scene/choices.rs`.
  - Unchanged wire/public surfaces verified to keep identical output:
    `agent/observation_json.rs`, `agent/observation_layout.rs`,
    `python/bindings.rs`, `experience.rs`, `protocol/*.schema.json`,
    `academy/ui/`, `manabot/`.
- **`managym-cards` (`managym/cards/src/`):** every card using old permission
  variants (`akh.rs`, `dgm.rs`, `dom.rs`, `fdn.rs`, `fin.rs`, `fra.rs`, `hob.rs`,
  `lci.rs`, `m12.rs`, `m13.rs`, `mh3.rs`, `mid.rs`, `ody.rs`, `tla.rs`, `tsp.rs`,
  `vow.rs`) plus `managym/cards/tests/cards/observability.rs`, `definitions.rs`,
  and card tests matching `PlayRoute` variants directly (`fdn.rs`, `tla.rs`,
  `vow.rs`, `mh3.rs`, `cr_712_modal_faces.rs`).
- **Fixtures & receipts:** Academy fixtures (`scripts/refresh_academy_fixtures.py`),
  new conformance receipts under `conformance/`, and one declared pinned-pilot
  break (`tests/fixtures/pinned_pilot/v11/game.json` via
  `scripts/pinned_pilot.py record --reason`).

## Absent and error states

- **No active permissions (`play_permissions.is_empty()` and `grants.is_empty()`):**
  zero extra scans on Hand/Exile/LibraryTop; ordinary hand play still emits
  `PlayRoute::Hand` (omitted from single-route `Action`s).
- **Expired or invalid source (`WhileControllingSource`, `WhileSourceOnBattlefield`, `WhileSourceFunctions`):**
  returns `None` from `grant_player`, hiding the grant from both legality and
  viewer projections (`play_grants_on`).
- **Disallowed faces or conflicting alternative costs:** `PlayFace::FrontOnly`
  rejects Adventure/Omen/BackFace/Cleaved; `PlayFace::TransformedBack` accepts
  only transforming `BackFace`; any alternative `PlayCost` (`!= Normal`) rejects
  `SpellProfile::Cleaved` per CR 118.9a; a card with no mana cost under
  `PlayCost::Normal` returns `None` from `casting_mana_cost` and is uncastable.
- **Hand-only restriction (`casts_only_from_hand`):** overrides every non-Hand
  spell permission (including Graveyard, Exile, LibraryTop, and `CastWindow`
  outside Hand), while never blocking land plays (CR 305.1).
- **Stale/forged route on `Action`:** `selected_priority_cast` rejects any route
  not currently offered in `permitted_priority_casts` with `AgentError` and zero
  state mutation.
- **No linked-exiled cards:** `linked_exiled_card_types` returns an empty
  `CardTypes`; `SharesCardTypeWithExiledWithSource` is false and
  `SharedCardTypesWithExiledWithSource` is `0`.
- **Max hand size clamped at zero:** negative net adjustments clamp to `Some(0)`;
  an adjustment after `NoMaximumHandSize` leaves `None`.

## Operational boundary

- **Compile-time `size_of` ceilings (`managym/src/flow/game.rs:1361`):**
  `Object <= 40`, `Permanent <= 168`, `GameState <= 4096`, `TrackedState <= 4136`,
  `Game <= 5248`, `DerivedCache <= 112`. Boxing `PlayPermission` on
  `StaticAbility` and `Effect`, keeping `CastPermissions` boxed, and keeping
  `PlayRoute` `Copy` and compact preserves every ceiling.
- **Release engine budget (`managym/perf/baseline.json`):** `bench_steps` and
  `bench_search` must stay within CI's 10% threshold (target: neutral or faster,
  since empty `play_permissions` short-circuits in one branch) with 4/4 exact
  digests. Local release benchmark peak RSS stays under 1 GiB (well below the
  host safety margin on this 128 GiB machine).

## Security and privacy

- Face-down exile privacy stays strictly on `FaceDownExile` (`hides_face_down_exile`);
  `PlayPermission` never controls visibility.
- Hidden foretold-slot determinization (`possible_worlds.rs`,
  `selection_sampling.rs`, `known_decklist.rs`) continues to read
  `GrantKind::Foretold` and `card.foretell()` without exposing hidden identities.
- No auth, credentials, telemetry, or deployment paths change; `lf security-review`
  is not required.

## Exclusions

- Adding new HOB 4 or FIN 6 cards or mechanics (e.g. `PlayCost::LifeEqualManaValue`,
  Noctis finality-on-cast riders, Bilbo's Gambit) — those land in HOB 4 / FIN 6
  directly on top of this refactor.
- Merging `Effect::MayCast(CastWindow)` or `StaticAbility::Foretell` into
  `PlayPermission`.
- Changing `CastWindow.free` to a `PlayCost`.
- Wire/schema changes to `CastPermissionData`, `protocol/*.schema.json`,
  `managym` public Python API, or Academy UI.

## What goes

Deleted types, variants, fields, and helpers (every caller migrated before
deletion):

- `StaticAbility::CastFromLibraryTop`
- `StaticAbility::PlayExiledWithSource`
- `StaticAbility::PlayExiledWithCounter` and `struct CounterExilePlay`
- `StaticAbility::PlayGraveyardByPermanentType`
- `StaticAbility::GraveyardSpellsHaveFlashback` and `Game::granted_flashback_cost`
- `StaticAbility::CastFromHandWithoutManaCost`
- `StaticAbility::CastFromGraveyardRemovingCounters`, `PrintedCharacteristics::graveyard_counter_cast`, and `payment::creature_counters_cost`
- `PrintedCharacteristics::flashback` / `disturb` accessors and their `play.rs` call sites (the keyword variants stay)
- `StaticAbility::SetMaxHandSize`, `StaticAbility::NoMaximumHandSize`, `Modification::ModifyMaxHandSize`, `Modification::NoMaximumHandSize`
- `enum PlayWindow` (replaced by `PlayDuration`), `enum GrantKind` (replaced by `PlayKeyword`)
- `enum LinkedGrant` (replaced by `until` + `PlayTerms` on `Effect::ExileLinked`)
- `PlayRoute::{FreeFromHand, LibraryTop, PrintedFlashback, GrantedFlashback, GraveyardType, ExileCounter, PrintedGraveyard, Disturb, LibraryTopOnce, ExiledWithSource}`
- `PlayerPlayRules::{free_from_hand, graveyard_flashback, library_spells, library_once, exiled_plays, graveyard_type_sources, exile_counter_plays}`
- Ad-hoc `PlayGrant` rule fields (`play_lands`, `cost`, `this_turn`, `through_next_turn`, `own_turn_only`, `waterbend`, `flash`, `spending`, `spells`, `after_turn`, `foretold`, `on_adventure`, `follows_source_controller`, `flashback`, `prepared`, `condition`)
- `StackSpell` / `CastChoices` / `CastOffer` / `CastWindow` `flashback` and `exile_instead_of_graveyard` booleans (replaced by `leave_stack: LeaveStack`)
- Duplicate exiled-type scan between `Game::any_linked_exile` and `Game::card_types_shared_with_exiled`

Must survive intact:

- `CastPermissionData`, `PlayGrantTerms`, `actions.play_route` codes `1..12`,
  `FaceDownExile`, `StaticAbility::{Foretell, Flashback, Disturb}`, `Effect::MayCast(CastWindow)`,
  `Decision::ExileLinked`, `StackSpell.from_prepared`, and every existing
  conformance receipt (frozen evidence).

## Review targets

The next concept review passes when, on the built code:

1. No static ability can be written without a scope and no grant without a
   duration: `PlayScope` and `PlayDuration` have no default and no
   `Exact` / `WhileActive`; statics hold `StaticPlay`, grants hold `PlayTerms` +
   `until`.
2. `StaticAbility::Flashback` / `Disturb` / `Foretell` remain in definitions;
   `play_permission()` is the evaluator's only reader; route codes 4/5/9/10,
   the four keyword offer labels, `CastPermissionData.{flashback, foretold,
   on_adventure, prepared}` and the granted-vs-printed flashback dedupe read
   `PlayKeyword`, never field shapes.
3. A once-each-turn spent record and a pending cast survive another
   permission's source leaving: a test with Muldrotha and Vizier of the
   Menagerie (Vizier earlier), Muldrotha cast-from-graveyard used, Vizier dies,
   offers no second creature from the graveyard that turn; and a payment that
   sacrifices an earlier source still resolves to the chosen permission's cost
   and stack departure.
4. One max-hand-size spelling: `Modification::MaxHandSize(Set | Adjust | Unlimited)`;
   `mkm`, `fdn`, `war`, `tla`, `mh3`, `vow` cards migrated; the
   `NO_MAXIMUM_HAND_SIZE` column unchanged.
5. `play_route_code` matches the table in §2, with a catalog-wide test that every
   registered permission maps to a code by that table.

## Deferred findings

Concept review 1 (2026-12-04) findings 1–5 are scheduled in Pass 1/2.
The unlimited-route finding below needs review before Pass 1.

## Docs written

- `docs/engine.md` (`### Play permissions` under `## Cards as programs`)
- `docs/observation-and-model.md` (`play_route` / `play_route_code` `1..12` table)
- `managym/cards/AGENTS.md` (play-permission and max-hand-size authoring contract)

### Open design question exposed by docs

- **Granted flashback (`Effect::GrantPlay` + `CastPermissionData.flashback` vs. `PlayKeyword`).**
  `ody.recoup`, `fdn.sphinx_of_forgotten_lore` and `fra.stingcaster_mage` grant
  flashback via `Effect::GrantPlay` and must project `CastPermissionData.flashback = true`
  (and v11 `PlayGrantTerms.flashback = true`), while Iroh's static graveyard flashback
  uses `StaticAbility::PlayPermission` with `LeaveStack::Exile` for route code `5` and
  the `"with granted flashback"` label. Under §1/§2 as written, `Effect::GrantPlay` has
  no `keyword` field and `PlayGrant.keyword` only names `Foretold | Adventure | Prepared`,
  which conflicts with Review target 2 requiring `CastPermissionData.flashback` to read
  `PlayKeyword` rather than field shapes. Settle before Pass 1:
  - **Option A (semantic `LeaveStack::Exile`):** treat `LeaveStack::Exile` as flashback's
    CR 702.34a stack-departure rule, so `CastPermissionData.flashback`, route code `5`,
    and `"with granted flashback"` read `terms.leave_stack == LeaveStack::Exile` (and
    Review target 2 scopes the `PlayKeyword` rule on `CastPermissionData` to
    `{foretold, on_adventure, prepared}`).
  - **Option B (explicit `PlayKeyword::Flashback` on grants):** carry `keyword: Option<PlayKeyword>`
    (or a dedicated `Effect::GrantFlashback` / constructor enforcing `FrontOnly` +
    `LeaveStack::Exile`) so `Effect::GrantPlay` sets `PlayGrant.keyword = Some(PlayKeyword::Flashback)`
    and `CastPermissionData.flashback` reads `PlayKeyword::Flashback` directly.

## Passes

### Review before Pass 1 — Preserve combined unlimited permissions

The preceding docs pass (`e264c2805`) described deduplication by `StaticPlay`
equality. The engine currently combines the free-hand permissions by testing
whether **any** source admits the spell, then emits one `FreeFromHand` route.
With one creature, Omnipresence and Omniscience both admit Lightning Bolt,
despite their different mana-value caps. Equality deduplication would emit two
free casts alongside the paid cast. The FRA regression
`omnipresence_and_omniscience_share_one_free_cast_offer` pins the ordered prices
`[1, 0]`. Unlimited library-top permissions have the same union behavior. For
example, Vizier of the Menagerie and Hakoda, Selfless Commander both admit a
creature Ally, despite their different predicates.

Review §2's route representation and emission rule before migrating statics.
Evaluate eligibility per face using each permission's source, and preserve one
offer when the legacy route unions the matching permissions. Exact grant keys,
linked sources, and per-source limits remain distinct. Decide how to represent
the combined unlimited route and retain its cast terms across payment.

Verification from `37c0893d0`: the five directed FRA and VOW tests passed
under the CI debug profile (76 s build, 0.061 s tests). The resolution
binding test passed (39.14 s build, 0.039 s test). The diff verifier stopped
at its prerequisite check because `.venv` lacks Maturin and pytest. The
broader verifier and release checks are deferred.

### Pass 1 — Terms, bindings and full card migration

Add `managym/state/src/permission.rs` (`PlayTerms`, `StaticPlay`, `PlayScope`,
`PlayDuration`, `PlayKeyword`, `PlayFace`, `PlayLimit`, `PlayCost`,
`LeaveStack`) per §1; widen `PaymentCost::RemoveCounters.kind`; add
`StaticAbility::play_permission()` expanding `Flashback`/`Disturb`; replace the
eight non-keyword statics, `PlayWindow`, `LinkedGrant`, `GrantKind`, `PlayGrant`
fields, `PlayerPlayRules` lists and `PlayRoute` (4 variants, `Static` by source
+ slot) across state, engine and cards; implement the §2 code table; delete the
old variants in the same pass. Update `definitions.rs` and `observability.rs`.
Add the review-target tests: Muldrotha + Vizier spent record and sacrificed
source during payment (target 3), catalog-wide route-code table (target 5).

**Teaches:** whether one evaluator over `PlayTerms` reproduces every offer —
compiles under all `size_of` ceilings; passes `cr_601_casting`,
`cr_702_keywords`, `cr_712_modal_faces`, `structured_offers`, affected set card
tests (`fdn vow tla fra hob dom m12 m13 akh dgm mid ody lci khm tsp fin sos`),
`observability`, `definitions` in debug; `bench_steps` / `bench_search`
digests exact on first run.

### Pass 2 — Max hand size

`Modification::MaxHandSize(Set | Adjust | Unlimited)` per §3 with
timestamp-sorted folding; migrate `mh3`, `vow`, `mkm`, `fdn`, `war`, `tla`;
update `observation.rs`, `ability_description.rs`, `observability.rs`,
`mh3.rs`/`fdn.rs` tests.

### Pass 3 — Token renames, Python extension, Academy fixtures, conformance and pinned pilot

Classify every removed/renamed token (smaller now: keyword statics keep their
tokens) and record in
`managym/src/cards/token_renames.rs` (updating existing chains like
`PlayUnownedExiledWithCounter` and `exile_instants_and_sorceries`), update
`record_vocabulary.rs` and `scene/`, verify `token_renames` tests in debug,
build and install the release CPython 3.13 `.so`, check `scripts/public_api.py
check`, refresh Academy fixtures (`scripts/refresh_academy_fixtures.py`),
record fresh conformance receipts under `conformance/`, and declare the single
pinned-pilot break (`scripts/pinned_pilot.py record --reason`). Run the targeted
Python test suite (public API, pinned pilot, casting profiles, text observation,
snapshots, Scene).

### Pass 4 — Seeded-game parity and release engine budget verification

Run release `bench_steps` and `bench_search` against `managym/perf/baseline.json`
and run a paired release seeded-game parity check comparing base `b394e5e27`
against HEAD over 500 curated seeds plus a permission-heavy deck exercising
every migrated permission route (Flashback, Iroh, Disturb, Quilled Greatwurm,
Foretell, Adventure, Prepared, Airbend, Impulse/Chandra/Flameshape,
Hama/Azula/Null Summoner, Vizier/Cemetery Illuminator, Hauken's Insight,
Tinybones/Grolnok, Muldrotha, Omniscience/Omnipresence). Confirm 0 behavioral
diffs and clean CI-profile Rust + Python checks.
