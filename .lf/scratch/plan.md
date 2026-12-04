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
  migrated route) match the synced base `cae2b0cf2` on every action count, offer
  label, choice, and winner, and the original base `b394e5e27` on everything but
  the `SelectCard` → `Select <card name>` labels that `cae2b0cf2` brought from
  `main` (concept review 3, evidence call 1). Met in Passes 4 and 5.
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
  -p managym -p managym-engine -p managym-cards \
  -E 'test(/play_route|cast_permission|flashback|disturb|foretell|adventure|prepared|exile_linked|maximum_hand_size|shared_card_types|token_renames/)'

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
replay matches every recorded offer label, and all Python tests pass. The
paired seeded-game parity script compares `cae2b0cf2` with HEAD across 500
curated seeds and 100 permission-heavy games and reports 0 diffs.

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
    pub cost: PlayCost,                       // Normal | OwnManaCost | WithoutPayingManaCost | Mana(_) | WaterbendManaValue | Foretell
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

/// The named keyword behind a keyword static or an engine-made grant. Keyword
/// statics feed codes 4/9/10 and the printed labels; engine-made grants feed
/// `CastPermissionData.{foretold, on_adventure, prepared}`.
pub enum PlayKeyword { Flashback, Disturb, Foretold, Adventure, Prepared }
```

**"Flashback" outside a keyword static means its consequence** (concept review 2,
finding 2): `CastPermissionData.flashback`, v11 `PlayGrantTerms.flashback` and
`StackObjectData.flashback` all read `terms.leave_stack == LeaveStack::Exile`.
`PlayTerms::flashback(cost: PlayCost)` returns `FrontOnly` + `LeaveStack::Exile`
+ the cost; the keyword expansion, Recoup, Sphinx of Forgotten Lore, Stingcaster
Mage and Iroh's two statics all use it, so nobody spells the two fields by hand.
Authored grants carry no keyword.

`PlayFace`, `PlayLimit`, `PlayCost` and `LeaveStack` keep the variants and
doc comments of the kickoff plan (commit `0ea7f24d8`). Serde skips default
fields as before.

Card-level containers:

- `StaticAbility::PlayPermission(Arc<StaticPlay>)` — Omniscience, Omnipresence,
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
  source, and the shared `Arc<StaticPlay>`. It is a plain list in board order
  with no dedupe at collection.
- **One offer per distinct cast** (concept review 2, finding 1). For one face,
  `permitted_priority_casts` computes each admitted route's resolved
  `RouteCast` using the mana and additional costs, spending rules, stack
  departure, waterbend, timing, available alternatives and flash surcharge.
  A route with `PlayLimit::Unlimited` (or a `SelfCard` route) is dropped when
  an earlier admitted unlimited/SelfCard route has the same `RouteCast`.
  Limited routes and grants keep their offers. The surviving route names the first admitting
  source. This replaces the base's free-from-hand union, library-top union and
  the granted-vs-printed flashback skip (`play.rs:372`) with one rule; no fifth
  route variant. Iroh's second static is authored "non-Lesson instant or
  sorcery", as printed ("other").
- **A cast's terms are fixed at announcement** (CR 601.2f; note 4). The pending
  cast must still find its terms when the payment removes the route's own source
  (Omniscience sacrificed as an additional cost of the spell it makes free).
  Copy on the pending cast or last-known read: the build's call.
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
  labels read it. `play_routes` reads only `StaticAbility::play_scope()` for
  candidate discovery, then `permitted_priority_casts` resolves each route once.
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
  Graveyard grants → SelfCard → Static flashback [dropped by the one-offer
  rule when its cast equals the SelfCard's] → Static per-type; LibraryTop unlimited → LibraryTop once). `exile_playable_objects`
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
  from `Some(7)` (`Set(n) => Some(n)`, `Adjust(d) => m.map(|m| m + d)`,
  `Unlimited => None`). Clamp the final finite limit to preserve additive
  adjustments across zero.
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
  an adjustment after `Unlimited` leaves `None`.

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
  `PlayKeyword::Foretold` and `card.foretell()` without exposing hidden identities.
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

Targets 1–6 of concept review 2 were met on the built code (concept review 3,
`.lf/scratch/concept-review.page.html`, at `261b321b5`). The next review passes
when, on the built code:

1. **Alternative cost is a cost fact** (review 3 finding 1). `PlayCost` has
   `OwnManaCost` ("an alternative cost equal to its mana cost") and
   `is_alternative()` (`!= Normal`). Recoup, Sphinx of Forgotten Lore,
   Stingcaster Mage and Iroh's second static author
   `PlayTerms::flashback(PlayCost::OwnManaCost)`. No legality read in
   `play.rs` (cleave admission, ~464; alternative-cost availability, ~1357)
   consults `leave_stack`; both ask `terms.cost.is_alternative()`. A directed
   test shows a `Normal`-cost permission that exiles on departure still allows
   the card's own alternatives, and the Iroh cleave refusal and target-6 offer
   counts (Iroh + flashback sorcery: one offer at equal cost, two at unequal)
   still hold. `OwnManaCost` is classified in `token_renames.rs` inside the
   already-declared pilot break; no offer, label, route code or wire field moves.
2. **One resolution per route per offer** (review 3 finding 2).
   `permitted_priority_casts` resolves each admitted route's permission once
   and passes `&PlayPermission` (or equivalent borrowed view) to `cast_choices`,
   `permits_spell`, the `RouteCast` signature, `casting_mana_cost` and
   `alternative_cost_available`; static entries hold `Arc<StaticPlay>` (or are
   borrowed) so resolution never clones a `StaticPlay`; `play_routes` tests a
   card's keyword scope through a scope-only accessor without building terms.
   A `bench_states` board with Omniscience, Vizier, Muldrotha and a full
   graveyard exists and its instruction count drops or holds versus `38e7f5b3a`'s
   shape. Behavior unchanged: Pass 4's parity driver against `cae2b0cf2` stays
   byte-identical and `bench_steps`/`bench_search` digests stay exact.
3. **`RouteCast` says how to extend it**: a comment on the struct that any
   non-mana `PlayCost` variant must enter the signature (review 3 note 1).

## Deferred findings

- **`keyword: Option<PlayKeyword>` on `Effect::GrantPlay` (Option B)** — Drop
  for now: adds a field an author can contradict for one label. File a Task
  when a card asks "does this card have flashback" or jump-start lands.
- **Codes and labels classify shapes twice** (`PlayPermission::code`,
  `action.rs:155-205`) — Drop: both outputs frozen and total; share an enum
  when a third reader appears (review 3 note 2).
- **Longer authoring for plain cases** (Hakoda 6→9 lines, Iroh 1→26) — Drop:
  no constructor helpers until HOB 4 / FIN 6 show which shapes repeat
  (review 3 note 4).
- **Stale `CastPermissions` names** (`spent_types` records every limited route;
  `grants` serialized as `exile_grants`) — Fix in Pass 5 only if the files are
  already open for target 1; otherwise Drop (review 3 note 3).
## Docs written

- `docs/engine.md` (`### Play permissions` under `## Cards as programs`)
- `docs/observation-and-model.md` (`play_route` / `play_route_code` `1..12` table)
- `managym/cards/AGENTS.md` (play-permission and max-hand-size authoring contract)

Docs fix (realign 2): `docs/engine.md` "Static scopes and limits" now
states the one-offer-per-distinct-cast rule instead of equal-static collapse.

## Passes

### Done

- Shared linked-exile card-type query — `8d193b85d`.
- Combined free-cast offer pinned (`omnipresence_and_omniscience_share_one_free_cast_offer`) — `864c17b7c`.
- Concept review 2 answered the combined-offer and granted-flashback questions — `bb63d74b9`; folded into §1/§2 and targets 2, 3, 6.

- Pass 1 unified terms, grants, routes and card definitions in `38e7f5b3a`, including distinct-cast offers, retained payment terms and catalog route-code witnesses.

Pass 1 started at `64ca72ff1`. The card compilation check passed in 3.43 s,
and the focused CI-profile run passed 57 tests (53.95 s build, 0.597 s test
execution). Four additional checks covered Recoup, the free Omen grant, stack
identity and interchangeability (39.47 s and 38.47 s builds, 0.049 s and 0.024 s
test execution). Formatting and diff whitespace checks passed. The diff
verifier stopped because the checkout's `.venv` lacks Maturin and pytest. Pass 3 owns token classification, Python and Academy
checks. Pass 4 owns release benchmarks and the seeded-game comparison.

- Pass 2 unified maximum hand size across six cards, rules and projections in `278623aee`.

Pass 2 started at `6d39ce2d1`. Card compilation passed in 3.74 s, the 14 focused
card and observation tests in 76.96 s, and three rules and interchangeability
tests in 42.37 s. After installing the locked test dependencies, the scoped diff
verifier passed in 110.433 s with 2,730 Rust tests, the dev CPython 3.13 build and
287 Python tests. Format and whitespace checks passed. The Python static-token
witnesses cover the new statics for Necrodominance, Proft and Iroh. The native
observability test checks the resolved adjustment program.

- Pass 3 classified removed vocabulary and versioned canonical state in `12707d355`, then refreshed Academy, three conformance receipts and the pinned pilot in `e94485b21`.

Pass 3 started at `3bd51c778`. The vocabulary comparison against `cae2b0cf2`
accounted for all 30 removed program tokens and two record names. All five
native rename tests passed (0.22 s). The release CPython 3.13 wheel built in
98.67 s, the public API check passed, and the 241 focused Python tests passed
in 43.01 s. The pilot replayed before and after the declared vocabulary
update. Its recording changed only the reason and revision.

Academy kept 402 recorded Command labels and every ordered offer label at the
five retained navigation positions (10.98 s to refresh). The authored match
kept 174 Commands, selected offers, offer counts and the winner. Live, headless
and replay parity passed 1,050 viewer checks (17.64 s), and all 31 Academy and
pilot tests passed (42.02 s). Hash version 42 moved the state digests. The 14
semantic cases kept their outcomes and 2,810 Commands. The scoped verifier
passed 2,724 Rust tests, including 20 semantic conformance tests, and 307
Python tests in 337.798 s including builds. Format and whitespace checks
passed. Pass 4 owns release benchmarks and paired-game parity against
`b394e5e27`.

### Pass 4 — Seeded-game parity and release engine budget evidence

The pass started and measured the candidate at `9f412cd1d`. The
[paired driver and reproduction commands](mtg-726-parity/README.md) compare
500 curated games and 100 games with a permission-heavy deck. All 600 pairs
finished without reaching the step cap. Across 128,479 decisions, the original
base `b394e5e27` matched every chooser, action count, selected index and
winner. Offer labels differed in 393 curated games and 31 permission games.
Every differing label replaced `SelectCard` with `Select <card name>`
(5,121 curated labels and 225 permission labels). Seed 0, decision 73,
illustrates the change with `Select It'll Quench Ya!`.

The two traces against the synced base `cae2b0cf2` are byte-identical.
That commit migrated the private library-prefix choice from `LookAndSelect`
to `SelectCards`, which names the cards in its offers. The plan's exact
original-base label criterion therefore fails on an incoming change. The
synced control isolates the permission change without masking labels. The
permission games offered all 12 observed route codes on all three builds.
The exact-grant code aggregates individual grant sources. The directed card
and observability tests from Pass 3 supply source-specific witnesses.

The uninstrumented release builds matched all four committed digests and
each full BLAKE3 search score digest. They completed 117,146 steps across
512 games with zero caps. The candidate and budget reference `7b6a7834c`
built in 92.59 s and 76.38 s. The original and synced parity controls built in
121.12 s and 104.05 s. The two-order local budget sample took 207.51 s
on the Apple M4 Max. The dedicated Engine Budget runner owns the gate.

| Local wall-clock check | Reference | Candidate | Change |
|---|---:|---:|---:|
| Step throughput | 50,845.4/s | 43,340.7/s | −14.8% |
| Worst search reply | 1.032 s | 1.241 s | +20.3% |
| Total search time | 47.224 s | 50.341 s | +6.6% |

The wall-clock comparison exceeded the 10% tolerance on throughput and
worst reply. One-minute host load ranged from 115 to 182, and the step sample
at 38,812/s had 985 involuntary context switches versus 79 at 49,066/s.
One subsequent uninstrumented invocation per workload and build under
`/usr/bin/time -l` reproduced the full digests, action counts, simulations
and zero caps. Peak RSS was under 36 MiB.

| Retired instructions | Budget reference | Synced base | Candidate | Candidate vs. synced |
|---|---:|---:|---:|---:|
| Steps | 35,983,653,272 | 36,864,871,369 | 37,062,752,638 | +0.54% |
| Search | 647,525,801,141 | 652,951,880,266 | 666,973,469,401 | +2.15% |

Both workloads retired 3.00% more instructions against the budget reference.
The parity traces and benchmark outputs are in `.cache/mtg-726/`. Review
owns the original-base label criterion and the Engine Budget result from CI.

The Pass 3 verifier covers the measured engine and Python code with 2,724
Rust and 307 Python tests. The Pass 4 verifier selected no local checks
in 0.20 s for the scratch-only diff. Driver formatting and diff whitespace
checks passed.

### Pass 5 — Alternative cost as a cost, one resolution per offer

`45bf611d40` and `18e11c05b3` implement the concept review choices and
replay the active catalog receipts. The pass started at `ca586aa4d`.
`OwnManaCost` supplies the alternative cost for all four flashback sources.
The new tests cast cleaved Inspired Idea and pay {B} for Blasphemous Edict
under ordinary-cost permissions that exile each spell on departure. Iroh
still refuses cleave and offers one route at equal cost and two at unequal
cost. The offer scan resolves each route once and the board shares static
allocations with the definitions.

The [paired driver](mtg-726-parity/README.md) matched `cae2b0cf2` byte for
byte on 128,479 decisions across 600 games, with all 12 route codes offered
and zero caps. `b394e5e27` reproduced exactly the Pass 4 label differences
from adopting `SelectCards`. All three full search score digests and the
512-game steps digest match. The curated workloads retired 37,200,222,976
and 670,960,828,848 instructions, respectively, up 3.38% and 3.62% against
the same budget reference, and 0.37% and 0.60% from Pass 4. Aggregate
instructions for these workloads rose after the permission lookup change.
CI's same-runner Engine Budget remains the performance gate.

The `play-permissions` board retained 10, 15 and 24 priority actions at
graveyard sizes 4, 8 and 16 against `38e7f5b3a` with the same recipe.
The process retired 209,610,293 instructions versus 222,815,773 (−5.93%).
One action scan on the 16-card board made 75 allocations (12,392 bytes)
versus 322 (31,320 bytes). The process instruction count includes setup.
Raw board, parity and curated benchmark outputs are in `.cache/mtg-726/pass5/`.

Card compilation passed in 1.82 s. Ten directed card tests passed after
the 82 s build, and eight vocabulary and permission unit tests passed in
0.68 s. The scoped verifier passed 2,653 Rust tests, the dev CPython 3.13
extension build and 236 Python tests in 362.481 s. The public API check
passed in 0.84 s. Academy replay preserved the 402 labels and all ordered
navigation offers. The authored comparison preserved 174 Commands and
passed 1,050 viewer checks in 19.97 s. The 14 semantic cases kept their
2,810 Commands, outcomes and Phase rows, and passed checked replay in
1.67 s. The 48 targeted Academy and pinned-pilot tests passed in 149.43 s.
The release CPython 3.13 extension rebuilt and installed atomically in
110.61 s, and the pinned pilot passed on that build in 4.49 s.
