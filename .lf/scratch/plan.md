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
  grant, and card-self graveyard cast (`Flashback`, `Disturb`,
  `CastFromGraveyardRemovingCounters`) runs through `PlayPermission`, and every
  replaced variant and helper is deleted.
- `StaticAbility::SetMaxHandSize` and `Modification::ModifyMaxHandSize` are
  replaced by `Modification::MaxHandSize(MaxHandSize)`, with timestamp-ordered
  evaluation preserving Necrodominance + Inspired Idea + Proft's Eidetic Memory
  interactions.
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

### 1. One declarative permission value (`managym/state/src/permission.rs`)

```rust
/// One permission to play or cast cards from a zone (CR 601.2a, 305.1).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PlayPermission {
    /// Who may act under this permission (default: `Actor::You`).
    #[serde(skip_serializing_if = "Actor::is_you")]
    pub who: Actor,
    /// Which zone, owner, and linkage supply eligible objects.
    pub scope: PlayScope,
    /// Which spells match (default: any spell). Land faces are governed by
    /// `play_lands`, so `play_lands: true` + `predicate: Bird` permits both
    /// lands and Bird spells (FIN 6 Traveling Chocobo).
    #[serde(skip_serializing_if = "CardPredicate::is_default")]
    pub predicate: CardPredicate,
    /// Optional dynamic upper bound on spell mana value (Omnipresence).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_mana_value: Option<EffectValue>,
    /// "You may play" (lands and spells) vs "you may cast" (spells only).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub play_lands: bool,
    /// Which face(s) of the card this permission admits.
    #[serde(skip_serializing_if = "PlayFace::is_any")]
    pub face: PlayFace,
    /// Lifetime of a resolved grant (`WhileActive` for static abilities).
    #[serde(skip_serializing_if = "PlayDuration::is_default")]
    pub duration: PlayDuration,
    /// Per-turn usage quota per exact source permanent.
    #[serde(skip_serializing_if = "PlayLimit::is_unlimited")]
    pub limit: PlayLimit,
    /// Usable only during the permitted player's turn.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub own_turn_only: bool,
    /// Castable as though it had flash.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flash: bool,
    /// Extra condition that must hold to use the permission.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
    /// Alternative cost replacing the card's mana cost (default: `Normal`).
    #[serde(skip_serializing_if = "PlayCost::is_normal")]
    pub cost: PlayCost,
    /// Additional costs paid alongside this permission's cost (flashback
    /// extras, Quilled Greatwurm's counters, FIN 6 Noctis's life).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_costs: Vec<PaymentCost>,
    /// How freely mana may be spent to cast the spell (CR 609.4b).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<ManaSpending>,
    /// What replaces leaving the stack for a spell cast this way.
    #[serde(skip_serializing_if = "LeaveStack::is_normal")]
    pub leave_stack: LeaveStack,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum PlayScope {
    /// Exact object(s) bound at resolution (`GrantPlay`, `ExileLinked`,
    /// Airbend, Foretell, Adventure, Prepared).
    #[default]
    Exact,
    /// The card carrying this static ability, in `zone` (flashback, disturb,
    /// Quilled Greatwurm).
    ThisCard(ZoneType),
    /// Cards in `owner`'s `zone` (`Hand`, `Graveyard`, `Exile`).
    Zone {
        zone: ZoneType,
        #[serde(skip_serializing_if = "Actor::is_you")]
        owner: Actor,
    },
    /// The top card of `owner`'s library.
    LibraryTop {
        #[serde(skip_serializing_if = "Actor::is_you")]
        owner: Actor,
    },
    /// Cards linked-exiled with this permanent (CR 607.2a: Hauken's Insight).
    ExiledWithSource,
    /// Exiled cards owned by `owner` carrying a `counter` counter
    /// (Tinybones, Grolnok).
    ExiledWithCounter {
        counter: CounterKind,
        #[serde(skip_serializing_if = "Actor::is_you")]
        owner: Actor,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum PlayFace {
    #[default]
    Any,
    /// Front face only (flashback, foretell, adventure permanent from exile,
    /// Quilled Greatwurm).
    FrontOnly,
    /// Transforming back face (disturb, CR 702.146a / 712.11).
    TransformedBack,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum PlayDuration {
    /// Active while the granting static ability functions.
    #[default]
    WhileActive,
    /// Ends in this turn's cleanup step (CR 514.2).
    ThisTurn,
    /// Ends in the cleanup step of the permitted player's next turn.
    ThroughYourNextTurn,
    /// Lasts as long as the exact appearance stays in its zone.
    WhileInZone,
    /// Lasts while the grantee controls the exact battlefield source
    /// (Hama, Azula).
    WhileControllingSource,
    /// Lasts while the exact battlefield source stays on the battlefield;
    /// caster follows its current controller (Prepared).
    WhileSourceOnBattlefield,
    /// Lasts while the exact battlefield source stays on the battlefield,
    /// phased in, with abilities not lost; caster follows its current
    /// controller (Null Summoner).
    WhileSourceFunctions,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum PlayLimit {
    #[default]
    Unlimited,
    /// Once each turn per exact source permanent (Cemetery Illuminator,
    /// Hauken's Insight).
    OnceEachTurn,
    /// Once per permanent card type each turn per exact source permanent
    /// (Muldrotha).
    OncePerPermanentTypeEachTurn,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum PlayCost {
    #[default]
    Normal,
    /// Without paying its mana cost (CR 118.9: Omniscience, Omnipresence,
    /// Hauken's Insight, HOB 4 Thranduil's Decree, FIN 6 Triple Triad).
    WithoutPayingManaCost,
    /// A fixed alternative mana cost (flashback, disturb, Airbend {2},
    /// Iroh's Lesson {1}).
    Mana(ManaCost),
    /// Generic mana equal to the card's mana value, payable by waterbending
    /// (Hama).
    WaterbendManaValue,
    /// The card's own printed foretell cost, read from whichever card occupies
    /// the face-down exile slot so determinization in `selection_sampling.rs`
    /// keeps the slot's true cost when swapping printings.
    Foretell,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum LeaveStack {
    #[default]
    Normal,
    /// Flashback (CR 702.34a): exile instead of moving anywhere else.
    Exile,
    /// Resolution cast replacement: if an instant or sorcery cast this way
    /// would go to its owner's graveyard, exile it instead.
    ExileInsteadOfGraveyard,
    /// Adventure (CR 715.3d): on resolution instead of graveyard, exile on an
    /// adventure granting a `FrontOnly` `WhileInZone` permission.
    AdventureExile,
}
```

Card-level containers box `PlayPermission` so `StaticAbility` and `Effect` stay
compact (serde serializes `Box<T>` transparently):

- `StaticAbility::PlayPermission(Box<PlayPermission>)`
- `Effect::GrantPlay { what: ObjectSelector, permission: Box<PlayPermission> }`
- `Effect::ExileLinked { chooser, zone, predicate, up_to, permission: Box<PlayPermission>, target }`
- `CastWindow.leave_stack: LeaveStack` (replacing `exile_instead_of_graveyard: bool`)
- `PaymentCost::RemoveCounters.kind: Option<CounterKind>` (`None` = any counter
  kind, `#[serde(skip_serializing_if = "Option::is_none")]`, zero token churn on
  existing `Some(kind)` cards because `tokens.rs::serialize_some` is transparent)

### 2. One runtime representation (`managym/src/flow/cast_permission.rs`, `statics.rs`, `play.rs`)

- **`PlayGrant`** (exact-object runtime entry in `CastPermissions.grants`):
  holds `key`, `origin: Option<CardDefId>`, `object: ObjectId`,
  `player: PlayerId`, `permission: PlayPermission`, `source: Option<ObjectId>`,
  `granted_turn: Option<u32>`, `fixed_cost: Option<ManaCost>` (frozen mana-value
  cost for Hama per CR 608.2h), and `kind: GrantKind`
  (`Ordinary | Foretold | OnAdventure | Prepared`).
- **`PlayerPlayRules.play_permissions: Vec<StaticPlayPermission>`**: replaces all
  seven ad-hoc play-permission fields on `LayerBoard` (`free_from_hand`,
  `graveyard_flashback`, `library_spells`, `library_once`, `exiled_plays`,
  `graveyard_type_sources`, `exile_counter_plays`). Unlimited, unlinked statics
  (`!permission.tracks_source()`, i.e. `limit == Unlimited && scope != ExiledWithSource`)
  deduplicate by `PlayPermission` equality so two Omnisciences, two Viziers, two
  Irohs, or two Tinybones never emit duplicate offers.
- **`PlayRoute`** collapses from 12 variants to 4:
  - `Hand`
  - `Grant(usize)`
  - `Static { source: Option<ObjectId>, permanent_id: Option<PublicId>, index: usize, kind: Option<CardType> }`
    (`source` is `Some` iff `permission.tracks_source()`, keeping interchangeable
    copies of unlimited statics like Omniscience interchangeable in
    `interchangeable.rs`!)
  - `SelfCard(usize)`
- **One evaluator over `&PlayPermission`**: `Game::resolve_play_permission`
  resolves any `PlayRoute` (other than `Hand`) to its `&PlayPermission` plus
  optional source/fixed cost/kind. Face admission (`permits_face`), base mana
  cost (`permission_base_cost`), additional costs (`spell_cost_branches`),
  mana spending (`effective_spell_cost`), flash timing (`has_instant_timing`),
  waterbend help (`cast_waterbend_generic`), stack-leave replacement
  (`leave_stack`), `play_route_code` (`1..12`), and offer labels (`action.rs`)
  all read that single `&PlayPermission`.
- **`StackSpell` and `CastChoices`**: replace `flashback: bool` +
  `exile_instead_of_graveyard: bool` with `leave_stack: LeaveStack`. Adventure
  resolution (`entry.resolving_adventure`) stays on its separate replacement
  candidate slot (`first_rule`) in `proposed_event.rs`, while `LeaveStack::Exile`
  and `LeaveStack::ExileInsteadOfGraveyard` use `first_rule + 1`, so an Adventure
  cast via a `CastWindow` with `ExileInsteadOfGraveyard` (HOB 4 Bilbo, Thief in
  the Night) keeps both competing replacements under CR 616.1.
- **Offer ordering parity**: `play_routes` emits routes in the exact existing
  order (Hand -> Static hand; Exile grants -> ExiledWithSource ->
  ExiledWithCounter; Graveyard grants -> SelfCard -> Static flashback [skipping
  when identical to an existing `SelfCard` flashback with empty additional costs]
  -> Static permanent-type; LibraryTop unlimited -> LibraryTop once-each-turn).
  `exile_playable_objects` preserves grants -> counter-marked -> linked order.

### 3. Max hand size (`managym/state/src/effect.rs`, `managym/src/flow/effects.rs`)

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum MaxHandSize {
    Set(u8),
    Adjust(i32),
}
```

- Replace `Modification::ModifyMaxHandSize(i32)` with
  `Modification::MaxHandSize(MaxHandSize)` and delete
  `StaticAbility::SetMaxHandSize(u8)`.
- `mh3.necrodominance` uses
  `StaticAbility::ControllerHas(Box::new(Modification::MaxHandSize(MaxHandSize::Set(5))))`.
- `vow.inspired_idea` uses
  `Modification::MaxHandSize(MaxHandSize::Adjust(-3))`.
- `Game::maximum_hand_size` collects all timestamped `(PublicId, HandSizeEntry)`
  rules from `for_each_functioning_static` (`StaticAbility::NoMaximumHandSize`
  and `StaticAbility::ControllerHas(Modification::MaxHandSize(_) | Modification::NoMaximumHandSize)`)
  and `self.player_effects(player)`, sorts by timestamp (preserving order on
  ties), and folds from `Some(7)` (`Set(n) => Some(n)`,
  `Adjust(d) => maximum.map(|m| m + d)`, `NoMaximum => None`, clamping at 0).
- `ContinuousEffectData::of_modification` records `"MaxHandSize"` in
  `MODIFICATION_NAMES`, populates `data.amount` (set size or delta), and sets
  `data.program = rules_tokens(change, default_content_pack())` so policies
  distinguish `Set(5)` from `Adjust(5)`.

### 4. Shared linked-exile card-type query (`managym/src/flow/statics.rs`, `predicate.rs`)

- Add one query on `Game` (`linked_exiled_card_types(&self, linked: LinkedAbilitySource) -> CardTypes`
  and `shared_card_types_with_exiled(&self, linked: LinkedAbilitySource, has_type: impl Fn(CardType) -> bool) -> usize`).
- `EffectValue::SharedCardTypesWithExiledWithSource` (`resolution.rs:691`) calls
  `shared_card_types_with_exiled(self.linked_to_printed(source), |t| spell.types.types.contains(&t)) as i32`.
- `PredicateSource` / `SourceRelation::SharesCardTypeWithExiledWithSource`
  (`predicate.rs:65`, `statics.rs:1635`) calls the same query (`> 0`).
- Static `PlayPermission` evaluation passes `Asker::Linked(self.linked_to_printed(source))`
  (verified in `statics.rs:1584` to behave identically to `Asker::Source` when
  `!predicate.reads_source()` and to supply linked exile when needed, such as
  Cemetery Illuminator).

### Choices made for review (headless; bold & simplest unified choices taken)

- **Keep `StaticAbility::Foretell(ManaCost)` as the hand special-action keyword.**
  *Verified finding (`selection_sampling.rs:237`, `possible_worlds.rs:447`, `known_decklist.rs:347`):*
  Foretell from hand is a special action (`Action::Foretell`, pay `{2}`, exile
  face down), not a play-from-another-zone permission, and hidden-slot
  determinization queries `card.foretell()` directly. The exile permission
  created when a card is foretold *is* a unified `PlayPermission` with
  `PlayCost::Foretell` (reading the slot's current card's foretell cost after
  determinization). *Passed over:* folding the `{2}` hand special action into
  `PlayPermission`.
- **Keep `Effect::MayCast(CastWindow)` as the resolution-time cast verb, sharing `LeaveStack`.**
  *Verified finding (`ability.rs:2355`, `resolution.rs:4184`):* `MayCast` already
  unified 9 resolution-cast verbs into one `CastWindow` and carries resolution-only
  mechanics (`Cascade`, `UntilNonland`, `Leftover`, `if_none_cast`, `TotalAtMost`
  budget, `any_number`). Sharing `LeaveStack` avoids duplicating stack-departure
  semantics without forcing resolution-only fields onto `PlayPermission`.
  *Passed over:* merging `CastWindow` into `PlayPermission`.
- **Keep `Effect::ExileLinked` as the exile-choice verb, replacing `LinkedGrant` with `Box<PlayPermission>`.**
  *Verified finding (`decision.rs:1077`, `continuation.rs:1366`, `scene/choices.rs:1426`):*
  `ExileLinked` owns target-opponent choice (`Decision::ExileLinked`,
  `obligation::EXILE_LINKED`, `AskTerm::ExileLinked`). Swapping `LinkedGrant`
  for `Box<PlayPermission>` unifies the permission without churning the choice
  obligation or Scene protocol. *Passed over:* rewriting Azula/Hama/Null Summoner
  as multi-step `ForPlayer` + `SelectCards` + `GrantPlay`.
- **Model Iroh, Grand Lotus as two `StaticAbility::PlayPermission`s** (Lesson
  instant/sorcery for `{1}` + non-Lesson instant/sorcery for normal cost, both
  with `own_turn_only`, `face: FrontOnly`, `leave_stack: LeaveStack::Exile`).
  Eliminates the one-off `granted_flashback_cost` method from `play.rs` and
  `StaticAbility::GraveyardSpellsHaveFlashback`. *Passed over:* a conditional
  `PlayCost::ByPredicate` variant only Iroh uses.
- **Keep `StaticAbility::NoMaximumHandSize` and `Modification::NoMaximumHandSize` separate from `Modification::MaxHandSize`.**
  The brief names `StaticAbility::SetMaxHandSize` and
  `Modification::ModifyMaxHandSize`, and `Modification::NoMaximumHandSize` feeds
  the pinned `player::NO_MAXIMUM_HAND_SIZE` column (`observability.rs:449`).
  `Game::maximum_hand_size` handles both in one timestamp-sorted pass.
  *Passed over:* also collapsing `NoMaximumHandSize` into `MaxHandSize::Unlimited`.
- **Keep `CastPermissionData`, `protocol/*.schema.json`, `managym.CastPermission`, Academy UI, and `actions.play_route` codes `1..12` unchanged.**
  Projects cleanly from `PlayPermission` + `PlayRoute` + `GrantKind`, keeping
  `main` patch-clean (`scripts/public_api.py check`) and preserving Academy and
  v11 policy column compatibility.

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
- Merging `StaticAbility::NoMaximumHandSize` / `Modification::NoMaximumHandSize`
  into `Modification::MaxHandSize`.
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
- `StaticAbility::Flashback` and `PrintedCharacteristics::flashback`
- `StaticAbility::Disturb` and `PrintedCharacteristics::disturb`
- `StaticAbility::SetMaxHandSize` and `Modification::ModifyMaxHandSize`
- `enum PlayWindow` (replaced by `PlayDuration`)
- `enum LinkedGrant` (replaced by `PlayPermission` on `Effect::ExileLinked`)
- `PlayRoute::{FreeFromHand, LibraryTop, PrintedFlashback, GrantedFlashback, GraveyardType, ExileCounter, PrintedGraveyard, Disturb, LibraryTopOnce, ExiledWithSource}`
- `PlayerPlayRules::{free_from_hand, graveyard_flashback, library_spells, library_once, exiled_plays, graveyard_type_sources, exile_counter_plays}`
- Ad-hoc `PlayGrant` rule fields (`play_lands`, `cost`, `this_turn`, `through_next_turn`, `own_turn_only`, `waterbend`, `flash`, `spending`, `spells`, `after_turn`, `foretold`, `on_adventure`, `follows_source_controller`, `flashback`, `prepared`, `condition`)
- `StackSpell` / `CastChoices` / `CastOffer` / `CastWindow` `flashback` and `exile_instead_of_graveyard` booleans (replaced by `leave_stack: LeaveStack`)
- Duplicate exiled-type scan between `Game::any_linked_exile` and `Game::card_types_shared_with_exiled`

Must survive intact:

- `CastPermissionData`, `PlayGrantTerms`, `actions.play_route` codes `1..12`,
  `FaceDownExile`, `StaticAbility::Foretell`, `Effect::MayCast(CastWindow)`,
  `Decision::ExileLinked`, `StackSpell.from_prepared`, and every existing
  conformance receipt (frozen evidence).

## Passes

### Pass 1 — Core `PlayPermission` unification and full card migration (risk-first)

Introduce `managym/state/src/permission.rs` (`PlayPermission`, `PlayScope`,
`PlayFace`, `PlayDuration`, `PlayLimit`, `PlayCost`, `LeaveStack`), widen
`PaymentCost::RemoveCounters.kind` to `Option<CounterKind>`, replace all nine
`StaticAbility` variants + `PlayWindow` + `LinkedGrant` + `PlayGrant` +
`PlayerPlayRules` + `PlayRoute` + `LeaveStack` across `managym-state`,
`managym-engine`, and `managym-cards`, and delete the old variants in the same
pass. Update `definitions.rs` (new `"PlayPermission"` / `"permission"` slots)
and `observability.rs`.

**Proves or kills the plan:** compiles the entire Rust workspace cleanly under
all `size_of` ceilings, passes all directed rules tests (`cr_601_casting`,
`cr_702_keywords`, `cr_712_modal_faces`, `structured_offers`), all affected set
card tests (`fdn`, `vow`, `tla`, `fra`, `hob`, `dom`, `m12`, `m13`, `akh`,
`dgm`, `mid`, `ody`, `lci`, `khm`, `tsp`, `fin`, `sos`), `observability`, and
`definitions` in debug, and matches `bench_steps` / `bench_search` digests on
first run.

### Pass 2 — Max hand size and shared linked-exile card-type unifications

Replace `StaticAbility::SetMaxHandSize` and `Modification::ModifyMaxHandSize`
with `Modification::MaxHandSize(MaxHandSize)` and timestamp-sorted folding in
`Game::maximum_hand_size`; migrate `mh3.necrodominance` and `vow.inspired_idea`
and update `observation.rs`, `ability_description.rs`, `observability.rs`, and
`mh3.rs` tests. Route `SourceRelation::SharesCardTypeWithExiledWithSource` and
`EffectValue::SharedCardTypesWithExiledWithSource` through one shared
`Game::linked_exiled_card_types` / `shared_card_types_with_exiled` query in
`statics.rs` and verify the `vow` Cemetery cycle tests and `resolution_tests`.

### Pass 3 — Token renames, Python extension, Academy fixtures, conformance and pinned pilot

Classify every removed/renamed token and record in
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
