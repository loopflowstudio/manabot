// play.rs
// Spell casting, land plays, and activated abilities.
//
// Casting is a staged pipeline driven by `PendingChoice`:
//   X (if any) -> optional and hybrid costs -> spell mode (if any) -> targets
//   per clause -> payment.
// Activations announce X (if any) and choose targets, then pay. Both
// pipelines end in `PendingChoice::Pay`; every cost, crew and waterbend
// included, is a component of that payment (`flow/payment.rs`).
// Activations name an `ActivationSource`: a permanent, or a card whose
// ability functions from its owner's hand or graveyard (cycling, "return
// this card from your graveyard").

use std::{
    borrow::{Borrow, Cow},
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

use crate::{
    agent::action::{Action, AgentError},
    flow::{
        cast_permission::PlayRoute,
        decision::{CastOffer, Decision, EffectFrame, FrameCompletion},
        event::GameEvent,
        game::{
            ActivatedTargeting, ActivationSource, CastChoices, CastOrigin, DivisionParent, Game,
            HybridAnnouncement, PendingChoice, SpellTargeting,
        },
        knowledge::Announcement,
        payment::{
            bargain_cost, food, AnnouncedSpell, CostComponent, CostPermissionContext, Help,
            Operation, Payment, FORAGE_CARDS,
        },
        proposed_event::{EntryFace, EventBinding, ZoneEntry},
        statics::{Asker, CastProhibition},
        turn::{PhaseKind, StepKind},
    },
    state::{
        ability::{Effect, EffectValue, TargetRequirement},
        card::{
            ActivatedAbilityDefinition, ActivationZone, AdditionalCost, Keyword,
            PrintedCharacteristics, ProhibitedAction, SpellProfile, StaticAbility,
            TargetCostReduction,
        },
        effect::{CopyException, Modification},
        game_object::{AbilitySource, CardId, Object, ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, ManaCost, SpellSnapshot, SpendingContext, SpendingObject},
        payment::{How, PaymentReceipt},
        permanent::CounterKind,
        predicate::{CardPredicate, GraveyardArrival},
        stack_object::ActivatedAbilityOnStack,
        subtype::CreatureTypes,
        zone::ZoneType,
    },
};

/// X values from `least` through the largest one `can_pay` accepts. Payability
/// is monotone in X, so the scan stops at the first unpayable value.
fn payable_x_values(least: u8, can_pay: impl Fn(u8) -> bool) -> Vec<u8> {
    (least..=u8::MAX).take_while(|&x| can_pay(x)).collect()
}

/// Equal prefixes price alike even when different pip choices produced them.
fn find_payable_hybrid(
    cost: &ManaCost,
    prefix: HybridAnnouncement,
    visited: &mut HashSet<HybridAnnouncement>,
    payable: &impl Fn(ManaCost) -> Option<ManaCost>,
) -> Option<ManaCost> {
    if !visited.insert(prefix) {
        return None;
    }
    if let Some(options) = cost.hybrid_options(prefix.count()) {
        return options
            .into_iter()
            .find_map(|side| find_payable_hybrid(cost, prefix.choose(side), visited, payable));
    }
    payable(
        cost.clone()
            .with_announced_hybrid(prefix.count(), prefix.mana),
    )
}

/// CR 707.9b acquires the ability as written. Its new source supplies the
/// grant identity and spending context when the copy is activated.
fn copiable_activation(ability: &ActivatedAbilityDefinition) -> Arc<CopyException> {
    let mut retained = ability.clone();
    retained.granted_by = None;
    retained.acquired = None;
    retained.mana_cost.purpose = SpendingContext::Resolving;
    Arc::new(CopyException::GrantActivated(Box::new(retained)))
}

impl CastChoices {
    /// The printed spell being cast. Once announced, the card on the stack
    /// already shows that face (CR 601.2a, 712.11b).
    pub(crate) fn spell(self, object: &Object) -> &Arc<PrintedCharacteristics> {
        let profile = if self.origin.is_some() {
            SpellProfile::Front
        } else {
            self.profile
        };
        crate::cards::content_pack::spell_face(object, profile).expect("offered spell profile")
    }

    pub(super) fn matches_spell(
        self,
        game: &Game,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        if self.profile.is_front() {
            return game.object_matches_predicate(object, predicate, asker);
        }
        let card = &game.state[object];
        let spell = self.spell(card);
        game.with_predicate_source(asker, predicate, |source| {
            predicate.matches_printed_spell(spell, card.kind(), source)
        })
    }

    fn prohibited_by(
        self,
        game: &Game,
        object: ObjectId,
        prohibitions: &[CastProhibition],
    ) -> bool {
        let card = &game.state[object];
        let face = self.spell(card);
        let mana_value = if self.profile.is_front() {
            card.mana_value_with_x(self.x)
        } else {
            face.mana_cost
                .as_ref()
                .map_or(0, |cost| cost.mana_value_at(self.x))
        };
        prohibitions.iter().any(|prohibition| {
            game.with_predicate_source(
                Asker::Source(prohibition.source),
                &prohibition.spells,
                |source| {
                    prohibition.spells.matches_printing_with_source(
                        face,
                        card.kind(),
                        mana_value,
                        face.power.unwrap_or(0),
                        GraveyardArrival::default(),
                        source,
                    )
                },
            )
        })
    }

    pub(super) fn grant(
        self,
        game: &Game,
        object: ObjectId,
    ) -> Option<&crate::flow::cast_permission::PlayGrant> {
        match (self.route, self.origin) {
            (Some(PlayRoute::Grant(key)), Some(origin)) => game.issued_grant(origin.object, key),
            (Some(PlayRoute::Grant(key)), None) => game.grant_by_key(object, key),
            _ => None,
        }
    }
}

/// What permits a cast: a priority play over one route (CR 601.2a), or the
/// resolving instruction that offers it (CR 608.2g).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CastAuthority<'a> {
    Priority(PlayRoute),
    Resolution(&'a CastOffer),
}

impl Decision {
    /// The authority a `CastDuringResolution` decision grants its casts;
    /// None for every other decision.
    pub(crate) fn cast_authority(&self) -> Option<CastAuthority<'_>> {
        match self {
            Decision::CastDuringResolution { offer, .. } => Some(CastAuthority::Resolution(offer)),
            _ => None,
        }
    }
}

impl Game {
    /// The one construction of a cast's choices for every way of casting.
    /// None when `profile` has no definition for `object`.
    pub(crate) fn cast_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        authority: CastAuthority<'_>,
    ) -> Option<CastChoices> {
        let spell = crate::cards::content_pack::spell_face(&self.state[object], profile)?;
        let route = match authority {
            CastAuthority::Resolution(offer) => {
                // The instruction supplies timing and zone permission for
                // every resolution cast, paid or free, so no permission
                // surcharge (flash) is ever bought here.
                return Some(CastChoices {
                    profile,
                    free: offer.free,
                    resolving: true,
                    exile_instead_of_graveyard: offer.exile_instead_of_graveyard
                        && spell.types.is_instant_or_sorcery(),
                    ..Default::default()
                });
            }
            CastAuthority::Priority(route) => route,
        };
        let grant = match route {
            PlayRoute::Grant(key) => self.grant_by_key(object, key),
            _ => None,
        };
        let mut cast = CastChoices {
            profile,
            free: route == PlayRoute::FreeFromHand,
            route: (route != PlayRoute::Hand).then_some(route),
            flashback: matches!(
                route,
                PlayRoute::PrintedFlashback | PlayRoute::GrantedFlashback
            ) || grant.is_some_and(|grant| grant.flashback),
            from_prepared: grant.is_some_and(|grant| grant.prepared),
            ..Default::default()
        };
        // A surcharge is mandatory only when this is the permission that
        // makes casting timely. Other flash grants still allow normal payment.
        if spell.flash_surcharge().is_some()
            && !self.can_cast_sorceries(player)
            && !self.has_instant_timing(player, object, cast)
        {
            cast.flash_surcharge = true;
        }
        Some(cast)
    }

    pub fn can_cast_sorceries(&self, player: PlayerId) -> bool {
        // CR 117.1a, 307.1 — Sorcery-speed actions are available only to the active player
        // during a main phase with an empty stack.
        self.is_active_player(player)
            && self.stack_is_empty()
            && self.state.turn.can_cast_sorceries()
    }

    pub fn can_cast_instants(&self, _player: PlayerId) -> bool {
        // CR 117.1a — Any player with priority may cast an instant.
        true
    }

    pub fn can_play_land(&self, player: PlayerId) -> bool {
        // CR 305.1, 305.2 — Land plays use sorcery timing and are limited to
        // one per turn, plus each additional land play granted.
        self.can_cast_sorceries(player)
            && self.state.turn.lands_played < 1 + self.additional_land_plays(player)
    }

    fn additional_land_plays(&self, player: PlayerId) -> u32 {
        let granted = self
            .player_effects(player)
            .filter(|effect| {
                effect.modification == crate::state::effect::Modification::AdditionalLandPlay
            })
            .count() as u32;
        self.with_layer_board(|board| board.play_rules[player.0].extra_land_plays) + granted
    }

    pub fn can_pay_mana_cost(&self, player: PlayerId, cost: &ManaCost) -> bool {
        self.can_pay_automatic_mana(player, cost)
    }

    /// Iroh grants Lessons {1} and other instants and sorceries their mana cost.
    fn granted_flashback_cost(&self, object: ObjectId) -> Option<ManaCost> {
        let card = &self.state[object];
        if card.has_subtype("Lesson") {
            Some(ManaCost::parse("{1}"))
        } else if card.types.is_instant_or_sorcery() {
            card.mana_cost.clone()
        } else {
            None
        }
    }

    /// Whether `player` may cast spells only from their hand: an "until your
    /// next turn" restriction, or an opponent's permanent that says so.
    pub(crate) fn casts_only_from_hand(&self, player: PlayerId) -> bool {
        self.hand_only_until(player).is_some()
            || self.with_layer_board(|board| board.play_rules[player.0].cast_only_from_hand)
    }

    /// The routes `object`'s zone opens to `player`, before any face is
    /// selected. Which face a route permits, and the cast-only-from-hand
    /// prohibition, belong to `permits_spell` alone; timing and payment
    /// eliminate routes later.
    pub(super) fn play_routes(
        &self,
        player: PlayerId,
        object: ObjectId,
    ) -> Cow<'static, [PlayRoute]> {
        let card = &self.state[object];
        let own = card.owner == player;
        let active = self.active_player() == player;
        match self.state.zones.zone_of(object) {
            Some(ZoneType::Hand) if own => {
                if self
                    .with_layer_board(|board| !board.play_rules[player.0].free_from_hand.is_empty())
                {
                    Cow::Borrowed(&[PlayRoute::Hand, PlayRoute::FreeFromHand])
                } else {
                    Cow::Borrowed(&[PlayRoute::Hand])
                }
            }
            Some(zone @ (ZoneType::Exile | ZoneType::Graveyard)) => {
                // Evaluate PlayGrant conditions before borrowing the cached layer
                // board; arbitrary grant conditions may populate derived caches.
                let mut routes: Vec<_> = self
                    .live_grants(player, object)
                    .map(|grant| PlayRoute::Grant(grant.key))
                    .collect();
                self.with_layer_board(|board| {
                    let permissions = &board.play_rules[player.0];
                    if zone == ZoneType::Exile && active && !own {
                        if let Some(counters) = self.state.object_counters.get(&object) {
                            routes.extend(
                                permissions
                                    .exile_counter_plays
                                    .iter()
                                    .filter(|kind| counters.get(**kind) > 0)
                                    .map(|kind| PlayRoute::ExileCounter(*kind)),
                            );
                        }
                    }
                    if zone != ZoneType::Graveyard || !own {
                        return routes.into();
                    }
                    let printed = card.flashback();
                    if printed.is_some() {
                        routes.push(PlayRoute::PrintedFlashback);
                    }
                    if active
                        && permissions.graveyard_flashback
                        && self
                            .granted_flashback_cost(object)
                            .as_ref()
                            .is_some_and(|cost| {
                                printed
                                    .is_none_or(|(mana, extra)| cost != mana || !extra.is_empty())
                            })
                    {
                        routes.push(PlayRoute::GrantedFlashback);
                    }
                    if card.graveyard_counter_cast().is_some() {
                        routes.push(PlayRoute::PrintedGraveyard);
                    }
                    let sources = &permissions.graveyard_type_sources;
                    if !active
                        || sources.is_empty()
                        || (!card.types.is_permanent() && !card.modal_back)
                    {
                        return routes.into();
                    }
                    // CR 305.9: a land face (even an artifact land) uses only the
                    // Land permission; other permanent types come from spell faces.
                    let back = crate::cards::content_pack::default_content_pack()
                        .spell_definition(card, SpellProfile::BackFace);
                    let mut kinds = Vec::new();
                    for types in std::iter::once(&card.types).chain(back.map(|spell| &spell.types))
                    {
                        use crate::state::card::CardType::*;
                        let face: Vec<_> = if types.is_land() {
                            vec![Land]
                        } else {
                            types.types.iter().copied().collect()
                        };
                        for kind in face {
                            if !matches!(kind, Instant | Sorcery | Kindred)
                                && !kinds.contains(&kind)
                            {
                                kinds.push(kind);
                            }
                        }
                    }
                    for &(source, permanent_id) in sources {
                        for &kind in &kinds {
                            let route = PlayRoute::GraveyardType {
                                source,
                                kind,
                                permanent_id,
                            };
                            if !self
                                .state
                                .cast_permissions
                                .spent_types
                                .contains(&(player, route))
                            {
                                routes.push(route);
                            }
                        }
                    }
                    routes.into()
                })
            }
            Some(ZoneType::Library)
                if self.state.zones.top(ZoneType::Library, player) == Some(object) =>
            {
                Cow::Borrowed(&[PlayRoute::LibraryTop])
            }
            _ => Cow::Borrowed(&[]),
        }
    }

    /// Split second on the stack, or a static "can't cast spells or activate
    /// nonmana abilities" applying to `player`. It is the same for every
    /// object, so an offer scan answers it once.
    pub(super) fn nonmana_priority_locked(&self, player: PlayerId) -> bool {
        if self.state.stack_objects.iter().any(|item| {
            matches!(item, crate::state::stack_object::StackObject::Spell(spell)
                if self.spell_keywords(spell.object, spell.controller).has(Keyword::SplitSecond))
        }) {
            return true;
        }
        if !self.layer_board().static_kinds.nonmana_lock {
            return false;
        }
        self.try_for_each_functioning_static(None, |source, rule| {
            if matches!(rule, StaticAbility::Prohibit {
                who, what: ProhibitedAction::CastOrActivateNonmana, condition,
            } if who.includes(source.controller, player) && self.check_static_condition(condition, source.controller)) {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }).is_break()
    }

    /// The object's own "can't be cast". The player-wide
    /// `nonmana_priority_locked` is checked separately, once per offer scan.
    pub(super) fn cast_source_prohibited(&self, player: PlayerId, object: ObjectId) -> bool {
        self.functioning_object_statics(object).any(|ability| {
            matches!(ability, StaticAbility::Prohibit {
                who, what: ProhibitedAction::CastSource, condition,
            } if who.includes(player, player) && self.check_static_condition(condition, player))
        })
    }

    /// Whether the cast's route permits its selected face: a library or
    /// graveyard permission tests the characteristics of that face.
    pub(super) fn permits_spell(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        let Some(face) = crate::cards::content_pack::spell_face(&self.state[object], cast.profile)
        else {
            return false;
        };
        let route = cast.route.unwrap_or(PlayRoute::Hand);
        let land = face.types.is_land();
        if !matches!(route, PlayRoute::Hand | PlayRoute::FreeFromHand)
            && self.casts_only_from_hand(player)
            && !land
        {
            return false;
        }
        // The one land-play rule: a land face is played only through a
        // permission to play lands ("you may play"), never one to cast
        // spells (CR 305.9: a land can't be cast).
        match route {
            // Every printed face of the card: its Adventure, Omen or back face too.
            PlayRoute::Hand | PlayRoute::ExileCounter(_) => true,
            // "Cast spells without paying" and "cast from the top of your library".
            PlayRoute::FreeFromHand => {
                !land
                    && self.layer_board().play_rules[player.0]
                        .free_from_hand
                        .iter()
                        .any(|limit| {
                            limit.as_ref().is_none_or(|limit| {
                                i32::from(face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value))
                                    <= self.controller_value(limit, player)
                            })
                        })
            }
            PlayRoute::LibraryTop => {
                !land
                    && !self.with_layer_board(|board| {
                        board.play_rules[player.0].library_spells.is_empty()
                    })
                    && self.layer_board().play_rules[player.0]
                        .library_spells
                        .iter()
                        .any(|(source, predicate)| {
                            cast.matches_spell(self, object, predicate, Asker::Source(*source))
                        })
            }
            PlayRoute::GraveyardType { kind, .. } => {
                (kind == crate::state::card::CardType::Land) == land
                    && face.types.types.contains(&kind)
            }
            PlayRoute::Grant(key) => self.grant_by_key(object, key).is_some_and(|grant| {
                (!land || grant.play_lands)
                    && (cast.profile.is_front()
                        || (!grant.on_adventure && !grant.foretold && !grant.flashback))
            }),
            PlayRoute::PrintedFlashback => {
                !land && cast.profile.is_front() && face.flashback().is_some()
            }
            PlayRoute::GrantedFlashback => {
                !land && cast.profile.is_front() && self.granted_flashback_cost(object).is_some()
            }
            PlayRoute::PrintedGraveyard => {
                !land && cast.profile.is_front() && face.graveyard_counter_cast().is_some()
            }
        }
    }

    /// The routes that permit `profile` of `object`, before timing and
    /// payment. A face with one route leaves its Command unnamed even when
    /// another face of the card overlaps.
    pub(super) fn permitted_priority_casts(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
    ) -> impl Iterator<Item = CastChoices> + '_ {
        let routes = self.play_routes(player, object);
        (0..routes.len())
            .filter_map(move |index| {
                self.cast_choices(
                    player,
                    object,
                    profile,
                    CastAuthority::Priority(routes[index]),
                )
            })
            .filter(move |&cast| self.permits_spell(player, object, cast))
    }

    pub(crate) fn selected_play_route(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        selected: Option<PlayRoute>,
    ) -> Result<PlayRoute, AgentError> {
        self.selected_priority_cast(player, object, profile, selected)
            .map(|cast| cast.route.unwrap_or(PlayRoute::Hand))
    }

    fn selected_priority_cast(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        selected: Option<PlayRoute>,
    ) -> Result<CastChoices, AgentError> {
        let mut casts = self.permitted_priority_casts(player, object, profile);
        match selected {
            Some(route) => casts.find(|cast| cast.route.unwrap_or(PlayRoute::Hand) == route),
            None => casts.next().filter(|_| casts.next().is_none()),
        }
        .ok_or_else(|| AgentError("missing or ambiguous play permission".into()))
    }

    /// The route a priority play uses, including the lone permission a
    /// single-route Command leaves unnamed. None for an ordinary hand play
    /// and for every other action.
    pub(crate) fn resolved_play_route(&self, action: &Action) -> Option<PlayRoute> {
        let (Action::CastSpell {
            player,
            object,
            route,
            profile,
        }
        | Action::PlayLand {
            player,
            object,
            route,
            profile,
        }) = action
        else {
            return None;
        };
        // A resolution cast (CR 608.2g) is authorized by the resolving
        // instruction, never by a priority route the object also holds or
        // an action names.
        if self.state.suspended_decision.is_some() {
            return None;
        }
        if route.is_some() {
            return *route;
        }
        // A lone hand route is the ordinary play; overlap always names a route.
        if self.state.zones.zone_of(*object) == Some(ZoneType::Hand)
            && self.state[*object].owner == *player
        {
            return None;
        }
        self.selected_play_route(*player, *object, *profile, None)
            .ok()
            .filter(|route| *route != PlayRoute::Hand)
    }

    pub(super) fn spend_play_route(&mut self, player: PlayerId, route: Option<PlayRoute>) {
        if let Some(route @ PlayRoute::GraveyardType { .. }) = route {
            self.state
                .cast_permissions
                .spent_types
                .push((player, route));
        }
    }

    /// The selected mana or alternative cost, before announcing X or applying
    /// additional costs and reductions. Announcement and payment share this
    /// choice so a fixed alternative cost cannot grant a free value of X.
    pub(crate) fn casting_mana_cost(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        let spell = cast.spell(&self.state[object]);
        if cast.free || self.uses_exile_alternative(object, cast) {
            Some(ManaCost::default())
        } else if let (true, Some((cost, _))) = (cast.kicked, spell.alternative_mana()) {
            Some(cost.clone())
        } else if cast.resolving || self.cast_origin_zone(object, cast) == Some(ZoneType::Hand) {
            spell.mana_cost.clone()
        } else {
            match cast.route? {
                PlayRoute::PrintedFlashback => spell.flashback().map(|(mana, _)| mana.clone()),
                PlayRoute::GrantedFlashback => self.granted_flashback_cost(object),
                PlayRoute::Grant(_) => self.grant_base_cost(cast.grant(self, object)?, spell),
                _ => spell.mana_cost.clone(),
            }
        }
    }

    /// The zone a cast reads its permissions and alternative costs from:
    /// the recorded origin once announced (CR 601.2a), before that where
    /// the card is.
    pub(crate) fn cast_origin_zone(&self, object: ObjectId, cast: CastChoices) -> Option<ZoneType> {
        cast.origin
            .map(|origin| origin.zone)
            .or_else(|| self.state.zones.zone_of(object))
    }

    /// The zone `object` is cast from: where it is before it is announced,
    /// or the zone the spell on the stack left (CR 601.2a).
    fn casting_zone(&self, object: ObjectId) -> ZoneType {
        match self.state.zones.zone_of(object) {
            Some(ZoneType::Stack) | None => self
                .spell_on_stack(object)
                .map_or(ZoneType::Stack, |spell| spell.cast_from),
            Some(zone) => zone,
        }
    }

    /// Alternatives are fixed before targeting (CR 601.2b). The printed
    /// flashback extras apply only to that printed route.
    pub(crate) fn spell_cost_branches(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<Vec<CostComponent>> {
        let spell = cast.spell(&self.state[object]);
        let extra = if cast.route == Some(PlayRoute::PrintedFlashback) {
            spell.flashback().map_or(&[][..], |(_, extra)| extra)
        } else {
            &[]
        };
        let mut costs = spell.payment_costs().chain(extra).peekable();
        if costs.peek().is_none() {
            return Vec::new();
        }
        CostComponent::alternatives(costs.flat_map(CostComponent::resolving).collect())
    }

    pub(crate) fn spell_extra_costs(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<CostComponent> {
        self.spell_cost_branches(object, cast)
            .into_iter()
            .nth(cast.additional_cost.unwrap_or(0))
            .unwrap_or_default()
    }

    /// The obligations whose hybrid symbols the caster announces at CR 601.2b.
    pub(crate) fn unpriced_spell_cost(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        self.unpriced_spell_cost_with(object, cast, &self.spell_extra_costs(object, cast))
    }

    /// [`Game::unpriced_spell_cost`] with `extra`, the selected branch of
    /// [`Game::spell_cost_branches`], already computed by the caller.
    fn unpriced_spell_cost_with(
        &self,
        object: ObjectId,
        cast: CastChoices,
        extra: &[CostComponent],
    ) -> Option<ManaCost> {
        let card_ref = cast.spell(&self.state[object]);
        let mut cost = self.casting_mana_cost(object, cast)?.with_x(cast.x);
        cost.purpose = SpendingContext::Cast {
            spell: SpellSnapshot(Arc::clone(card_ref)),
            from: self.casting_zone(object),
        };
        if cast.flash_surcharge {
            cost = cost.plus(card_ref.flash_surcharge()?);
        }
        for component in extra {
            if let CostComponent::Mana { cost: extra, .. } = component {
                cost = cost.plus(&extra.with_x(cast.x));
            }
        }
        if let Some(replicate) = card_ref.replicate() {
            for _ in 0..cast.x {
                cost = cost.plus(replicate);
            }
        }
        if cast.kicked {
            if let Some(kicker) = card_ref.optional_cost() {
                cost = cost.plus(kicker);
            }
        }
        Some(cost)
    }

    /// CR 601.2f: price the announced obligations. Before targets are chosen,
    /// a target-dependent reduction applies if a candidate would earn it.
    pub(crate) fn effective_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        let cost = self.unpriced_spell_cost(object, cast)?;
        let hybrid = cast.hybrid.unwrap_or_default();
        if cost.hybrid_options(hybrid.count()).is_some() {
            return None;
        }
        let cost = if hybrid.count() > 0 {
            cost.with_announced_hybrid(hybrid.count(), hybrid.mana)
        } else {
            cost
        };
        Some(self.price_spell_cost(player, object, cast, targets, cost))
    }

    pub(super) fn price_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
        mut cost: ManaCost,
    ) -> ManaCost {
        let card_ref = cast.spell(&self.state[object]);
        if self.layer_board().static_kinds.spell_cost_increase {
            self.for_each_functioning_static(None, |source, ability| {
                if let StaticAbility::SpellsCostMore {
                    who,
                    predicate,
                    mana,
                } = ability
                {
                    if who.includes(source.controller, player)
                        && cast.matches_spell(self, object, predicate, Asker::Source(source.object))
                    {
                        cost = cost.plus(mana);
                    }
                }
            });
        }
        for ability in self.functioning_object_statics(object) {
            let count = match ability {
                StaticAbility::CostsLessPerPermanent(predicate) => {
                    self.count_battlefield_matching(player, predicate, Asker::Source(object))
                }
                StaticAbility::CostsLessPerPermanentOnBattlefield(predicate) => {
                    [PlayerId(0), PlayerId(1)]
                        .into_iter()
                        .map(|controller| {
                            self.count_battlefield_matching(
                                controller,
                                predicate,
                                Asker::Source(object),
                            )
                        })
                        .sum()
                }
                StaticAbility::CostsLessPerGraveyardCard(predicate) => {
                    self.count_graveyard_matching(player, predicate, Asker::Source(object))
                }
                StaticAbility::CostsLess { amount, condition } => {
                    if condition
                        .as_ref()
                        .is_some_and(|condition| !self.check_condition(condition, player, None))
                    {
                        continue;
                    }
                    self.controller_value(amount, player).max(0) as usize
                }
                StaticAbility::CostsLessByGreatestPower(predicate) => {
                    self.controller_value(
                        &EffectValue::GreatestPowerYouControl {
                            predicate: predicate.clone(),
                        },
                        player,
                    )
                    .max(0) as usize
                }
                _ => continue,
            };
            cost = cost.reduced_generic(u8::try_from(count).unwrap_or(u8::MAX));
        }
        if let Some(reduction) = card_ref.cost_reduction_if_targets() {
            let amount = match targets {
                Some(targets) => {
                    self.target_reduction(reduction, Asker::Source(object), targets.iter().copied())
                }
                None => self.target_reduction(
                    reduction,
                    Asker::Source(object),
                    card_ref
                        .target_requirements()
                        .iter()
                        .flat_map(|requirement| {
                            self.legal_spell_targets(player, object, card_ref, requirement)
                        }),
                ),
            };
            cost = cost.reduced_generic(amount);
        }
        // CR 601.2h: any-type spending applies to the total cost, once
        // additional costs and reductions are settled (CR 601.2f): Tinybones's
        // stash, an exact grant's permission, or a static ability.
        let mut any_mana = matches!(cast.route, Some(PlayRoute::ExileCounter(_)))
            || cast.grant(self, object).is_some_and(|grant| grant.any_mana);
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::SpendAnyManaToCast(predicate) = ability {
                any_mana |=
                    cast.matches_spell(self, object, predicate, Asker::Source(source.object));
                return;
            }
            if let StaticAbility::SpellsFromOutsideHandCostLess(amount) = ability {
                if self.casting_zone(object) != ZoneType::Hand {
                    cost = cost.reduced_generic(*amount);
                }
                return;
            }
            if let StaticAbility::SpellsCostLessMana(reduction) = ability {
                cost = cost.reduced_by(reduction);
                return;
            }
            let StaticAbility::SpellsCostLess(reduction) = ability else {
                return;
            };
            if reduction.first_on_own_turn
                && (self.active_player() != player
                    || self.state.turn.casts.this_turn[player.0]
                        .iter()
                        .any(|cast| {
                            self.recorded_cast_matches_predicate(
                                *cast,
                                &reduction.predicate,
                                Asker::Source(source.object),
                            )
                        }))
            {
                return;
            }
            if cast.matches_spell(
                self,
                object,
                &reduction.predicate,
                Asker::Source(source.object),
            ) && self.check_static_condition(&reduction.condition, player)
            {
                let generic = source.permanent.map_or_else(
                    || self.controller_value(&reduction.generic, player),
                    |permanent| self.static_value(&reduction.generic, permanent, player),
                );
                cost = cost.reduced_generic(u8::try_from(generic.max(0)).unwrap_or(u8::MAX));
            }
        });
        if any_mana {
            cost.pay_with_any_mana()
        } else {
            cost
        }
    }

    /// The choices of a land play (`land`) or a cast of `profile` through
    /// `selected`, before timing: the player holds priority with no choice
    /// pending, the face is a land exactly when `land` (CR 305.9) and its
    /// route permits it.
    fn priority_play(
        &self,
        player: PlayerId,
        object: ObjectId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
        land: bool,
    ) -> Result<CastChoices, AgentError> {
        if self.pending_choice.is_some() {
            return Err(AgentError("a choice is already pending".to_string()));
        }
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let cast = self.selected_priority_cast(player, object, profile, selected)?;
        if cast.spell(&self.state[object]).types.is_land() != land {
            return Err(AgentError(if land {
                "only land faces can be played".into()
            } else {
                "land faces cannot be cast".into()
            }));
        }
        Ok(cast)
    }

    pub(crate) fn play_land(
        &mut self,
        player: PlayerId,
        card: CardId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
    ) -> Result<(), AgentError> {
        let object = self.state.object_of(card);
        let cast = self.priority_play(player, object, selected, profile, true)?;
        if !self.can_play_land(player) {
            return Err(AgentError("cannot play land now".to_string()));
        }

        self.announce(Announcement::Land, |game| {
            // CR 305.2 — Track one normal land play per turn.
            let controller = (game.state[object].owner != player).then_some(player);
            game.start_public_land_play(player, object);
            game.spend_play_route(player, cast.route);
            game.state.turn.lands_played += 1;
            if let Some(sink) = game.presentation.as_deref_mut() {
                sink.land_play = Some(object);
            }
            if game.state.zones.zone_of(object) == Some(ZoneType::Exile) {
                game.emit_trigger_event(GameEvent::ExiledCardPlayed {
                    player,
                    exiled: object,
                });
            }
            let mut frame = EffectFrame::new(player, Vec::new());
            frame.batch = Some(game.event_batch(
                EventBinding::None,
                [game.zone_move_proposal(
                    object,
                    ZoneType::Battlefield,
                    ZoneEntry {
                        controller,
                        face: EntryFace::played_as(profile),
                        library_top_departure: game.is_library_top(object),
                        ..Default::default()
                    },
                )],
            ));
            frame.completion = FrameCompletion::PlayLand;
            game.run_frame(frame);
            Ok(())
        })
    }

    pub(crate) fn cast_spell_action(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
    ) -> Result<(), AgentError> {
        self.state
            .object(object)
            .map_err(|_| AgentError("spell must name a current object".into()))?;
        let cast = self.priority_play(player, object, selected, profile, false)?;
        if self.has_instant_timing(player, object, cast) {
            if !self.can_cast_instants(player) {
                return Err(AgentError("cannot cast instant now".to_string()));
            }
        } else if !self.can_cast_sorceries(player) {
            return Err(AgentError(
                "cannot cast sorcery-speed spell now".to_string(),
            ));
        }

        self.begin_cast(player, object, cast)
    }

    /// CR 601.2b — announce X (or a replicate count), then any optional additional cost, before
    /// modes and targets. Replacing a printed X cost with a free cast or a
    /// fixed alternative fixes X to zero (CR 107.3b).
    pub(super) fn begin_cast(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        if self.nonmana_priority_locked(player) || self.cast_source_prohibited(player, object) {
            return Err(AgentError("casting this spell is prohibited".into()));
        }
        if self.with_layer_board(|board| !board.play_rules[player.0].cast_prohibitions.is_empty()) {
            let board = self.layer_board();
            self.check_cast_prohibitions(
                player,
                object,
                cast,
                &board.play_rules[player.0].cast_prohibitions,
            )?;
        }
        self.announce(Announcement::Spell, |game| {
            // CR 601.2a: the card moves to the stack and becomes the spell
            // as it is announced; every later choice is written onto it.
            let cast = CastChoices {
                origin: Some(CastOrigin {
                    object,
                    zone: game.casting_zone(object),
                }),
                ..cast
            };
            let object = game.push_spell_to_stack(object, player, Vec::new(), Vec::new(), cast);
            if game.cast_needs_x_announcement(object, cast) {
                game.pending_choice = Some(PendingChoice::AnnounceX {
                    player,
                    object,
                    cast,
                });
                return Ok(());
            }
            game.begin_kicker_choice(player, object, cast)
        })
    }

    /// Announcement and read-only explanation use the selected casting cost,
    /// including a fixed zone permission that can replace a printed X.
    pub(crate) fn cast_needs_x_announcement(&self, object: ObjectId, cast: CastChoices) -> bool {
        let card = cast.spell(&self.state[object]);
        let printed_x = card.mana_cost.as_ref().is_some_and(|cost| cost.x > 0);
        let selected_x = self
            .casting_mana_cost(object, cast)
            .is_some_and(|cost| cost.x > 0);
        // CR 107.3a/b: additional X applies to a free cast when the printed
        // cost has no X; a replaced printed X is zero. Replicate announces
        // its count at the same boundary (CR 702.56a).
        let additional_x = card.required_waterbend().is_some_and(|cost| cost.x > 0);
        selected_x || (!printed_x && additional_x) || card.replicate().is_some()
    }

    /// Whether `player` can pay the total cost of `card` with `cast`'s
    /// choices, waterbending any part that allows it.
    pub(crate) fn can_pay_cast(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        self.can_pay_cast_with_targets(player, object, cast, None)
    }

    /// [`Game::can_pay_cast`] once `targets` are chosen (`None` before).
    fn can_pay_cast_with_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> bool {
        self.payable_spell_cost(player, object, cast, targets)
            .is_some()
    }

    pub(super) fn payable_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        // CR 601.2f: the total cost is determined with the spell already on
        // the stack (CR 601.2a). Before it is announced, a reduction that
        // reads the game (a graveyard count, say) is read on a fork where it
        // has moved; the spell no longer counts toward its own reduction.
        if cast.origin.is_none()
            && self.state.zones.zone_of(object) != Some(ZoneType::Stack)
            && self.spell_cost_reads_the_game(object)
        {
            let mut announced = self.clone();
            let cast = CastChoices {
                origin: Some(CastOrigin {
                    object,
                    zone: self.casting_zone(object),
                }),
                ..cast
            };
            let spell = announced.push_spell_to_stack(object, player, Vec::new(), Vec::new(), cast);
            return announced.payable_spell_cost(player, spell, cast, targets);
        }
        // The alternatives are compiled once per query; each branch is
        // tried in printed order and passed through affordability and
        // pricing without being recomputed.
        let branches = self.spell_cost_branches(object, cast);
        if cast.additional_cost.is_none() && branches.len() > 1 {
            return branches.iter().enumerate().find_map(|(index, extra)| {
                self.payable_spell_branch(
                    player,
                    object,
                    CastChoices {
                        additional_cost: Some(index),
                        ..cast
                    },
                    targets,
                    extra,
                )
            });
        }
        let extra = branches
            .into_iter()
            .nth(cast.additional_cost.unwrap_or(0))
            .unwrap_or_default();
        self.payable_spell_branch(player, object, cast, targets, &extra)
    }

    /// Whether a reduction of `object`'s cost reads the game, so its amount
    /// can change when the spell moves to the stack (CR 601.2a, f).
    fn spell_cost_reads_the_game(&self, object: ObjectId) -> bool {
        self.layer_board()
            .static_kinds
            .board_read_spell_cost_reduction
            || self
                .functioning_object_statics(object)
                .any(|ability| match ability {
                    StaticAbility::CostsLessPerGraveyardCard(_) => true,
                    StaticAbility::CostsLess { amount, condition } => {
                        condition.is_some() || !matches!(amount, EffectValue::Fixed(_))
                    }
                    _ => false,
                })
    }

    /// [`Game::payable_spell_cost`] for `cast` with its selected additional
    /// cost branch `extra`.
    fn payable_spell_branch(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
        extra: &[CostComponent],
    ) -> Option<ManaCost> {
        if !self.nonmana_parts_payable(player, object, extra, Some(object)) {
            return None;
        }
        if self.uses_exile_alternative(object, cast)
            && self
                .exile_alternative_objects(player, object, cast)
                .is_empty()
        {
            return None;
        }
        let card = cast.spell(&self.state[object]);
        let life = extra
            .iter()
            .map(|part| match part {
                CostComponent::Life(life) => *life,
                _ => 0,
            })
            .sum();
        if cast.route == Some(PlayRoute::PrintedGraveyard)
            && card
                .graveyard_counter_cast()
                .is_some_and(|count| self.removable_counters(player) < u32::from(count))
        {
            return None;
        }
        let cost = self.unpriced_spell_cost_with(object, cast, extra)?;
        let payable = |announced| {
            let priced = self.price_spell_cost(player, object, cast, targets, announced);
            self.can_pay_priced_spell(player, object, cast, &priced, life, extra)
                .then_some(priced)
        };
        let hybrid = cast.hybrid.unwrap_or_default();
        if cost.hybrid_options(0).is_none() {
            payable(cost)
        } else {
            find_payable_hybrid(&cost, hybrid, &mut HashSet::new(), &payable)
        }
    }

    fn can_pay_priced_spell(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        cost: &ManaCost,
        life: u32,
        extra: &[CostComponent],
    ) -> bool {
        let help = self.spell_help(player, object, cast, cost);
        let pool = self.pooled_mana(player);
        // CR 601.2g-h: mana abilities are activated before any cost is paid,
        // so they read the graveyard as it is. The costs are then paid in any
        // order, so each card a discard or sacrifice puts into the graveyard
        // is one more card delve may exile (CR 702.66a): it pays {1} of the
        // generic part and nothing else.
        let payable = |game: &Game, arrivals: usize, sacrifice: Option<(&[PermanentId], usize)>| {
            let cost = match help.delve {
                Some(_) => cost.reduced_generic(arrivals.min(usize::from(u8::MAX)) as u8),
                None => cost.clone(),
            };
            game.payable_with_help_and_life(
                player,
                &pool,
                &cost,
                CostPermissionContext::from_help(help),
                life,
                sacrifice,
            )
        };
        let discards = extra
            .iter()
            .filter(|part| {
                matches!(
                    part,
                    CostComponent::Discard | CostComponent::DiscardMatching(_)
                )
            })
            .count();
        let discarded = match help.delve {
            Some(_) if discards > 0 => self
                .discard_candidates(player, Some(object))
                .filter(|card| self.joins_graveyard_unreplaced(player, *card, ZoneType::Hand))
                .take(discards)
                .count(),
            _ => 0,
        };
        let bargain = (cast.kicked && cast.spell(&self.state[object]).bargain()).then(bargain_cost);
        let sacrifice = extra
            .iter()
            .find_map(|part| match part {
                CostComponent::Sacrifice(cost, _) => Some(cost),
                _ => None,
            })
            .or(bargain.as_ref());
        let forage = sacrifice.is_none()
            && extra
                .iter()
                .any(|part| matches!(part, CostComponent::Forage { .. }));
        // Forage (CR 701.61a) may exile three graveyard cards instead of
        // sacrificing a Food, cards a discard put there first included.
        if forage
            && self.forage_by_exile_payable(
                player,
                object,
                discarded,
                help.delve.is_some(),
                &payable,
            )
        {
            return true;
        }
        // A sacrificed card delve can exile pays one more {1}.
        let (candidates, count) = match (sacrifice, forage) {
            (Some(cost), _) => (
                self.sacrifice_candidates(player, &cost.predicate, Asker::Source(object))
                    .collect::<Vec<_>>(),
                cost.count,
            ),
            (None, true) => (
                self.sacrifice_candidates(player, &food(), Asker::Rules)
                    .collect(),
                1,
            ),
            (None, false) => return payable(self, discarded, None),
        };
        payable(self, discarded, Some((&candidates, count)))
    }

    /// Whether `player` can forage for `spell` by exiling three graveyard
    /// cards and still pay the rest. `discarded` cards a discard cost puts
    /// into the graveyard can be among the three. With delve the cards forage
    /// exiles are not there to delve: the rest is asked on a fork without
    /// them.
    fn forage_by_exile_payable(
        &self,
        player: PlayerId,
        spell: ObjectId,
        discarded: usize,
        delve: bool,
        payable: &dyn Fn(&Game, usize, Option<(&[PermanentId], usize)>) -> bool,
    ) -> bool {
        let graveyard = self.graveyard_payers(player, spell);
        let needed = usize::from(FORAGE_CARDS);
        if graveyard.len() + discarded < needed {
            return false;
        }
        let from_graveyard = needed.saturating_sub(discarded);
        if from_graveyard == 0 || !delve {
            return payable(self, discarded.saturating_sub(needed), None);
        }
        let mut fork = self.clone();
        for card in &graveyard[..from_graveyard] {
            fork.move_object(*card, ZoneType::Exile);
        }
        payable(&fork, 0, None)
    }

    /// CR 601.3a allows proposing an X spell if any legal announcement is permitted.
    pub(super) fn check_cast_prohibitions(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        prohibitions: &[CastProhibition],
    ) -> Result<(), AgentError> {
        if self.cast_needs_x_announcement(object, cast) {
            if self.legal_x_values(player, object, cast).is_empty() {
                return Err(AgentError("no legal value of X".into()));
            }
        } else if cast.prohibited_by(self, object, prohibitions) {
            return Err(AgentError("the spell can't be cast".into()));
        }
        Ok(())
    }

    /// The values of X `player` may announce: zero through the largest
    /// payable value (payability is monotone in X).
    pub(crate) fn legal_x_values(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<u8> {
        let mut values = vec![0];
        values.extend(payable_x_values(1, |x| {
            self.can_pay_cast(player, object, CastChoices { x, ..cast })
        }));
        // "X targets" (CR 601.2c): X can't exceed the legal candidates.
        let spell = cast.spell(&self.state[object]);
        for requirement in spell.target_requirements() {
            if requirement.exact_x() {
                let legal = self
                    .legal_spell_targets(player, object, spell, &requirement)
                    .count();
                values.retain(|x| usize::from(*x) <= legal);
            }
        }
        // An owned board handle lets each prohibition read its source's
        // layered characteristics while matching.
        let board = self.layer_board();
        let prohibitions = &board.play_rules[player.0].cast_prohibitions;
        if !prohibitions.is_empty() {
            values
                .retain(|&x| !CastChoices { x, ..cast }.prohibited_by(self, object, prohibitions));
        }
        values
    }

    /// Announce X for the pending cast, then continue the pipeline.
    pub(crate) fn announce_x_action(
        &mut self,
        player: PlayerId,
        x: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AnnounceX {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no X announcement is pending".into()));
        };
        let x = u8::try_from(x).map_err(|_| AgentError("X is too large".into()))?;
        if chooser != player || !self.legal_x_values(player, object, cast).contains(&x) {
            return Err(AgentError("illegal value of X".into()));
        }
        self.pending_choice = None;
        self.begin_kicker_choice(player, object, CastChoices { x, ..cast })
    }

    /// CR 601.2b — offer the optional additional cost when the total cost
    /// including it is payable.
    fn begin_kicker_choice(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        match self.fixed_cast_cost_choices(player, object, cast) {
            Some(fixed) => self.begin_mode_selection(player, object, fixed),
            None => {
                self.pending_choice = Some(PendingChoice::KickerChoice {
                    player,
                    object,
                    cast,
                });
                Ok(())
            }
        }
    }

    /// The announcement and preview share forced cost choices. None means
    /// both the base and optional/alternative payment are still possible.
    pub(crate) fn fixed_cast_cost_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<CastChoices> {
        if cast.spell(&self.state[object]).flash_surcharge().is_some() {
            let paid = CastChoices {
                flash_surcharge: true,
                ..cast
            };
            return (cast.flash_surcharge
                || cast.resolving
                || !self.can_pay_cast(player, object, paid))
            .then_some(cast);
        }
        let kicked = CastChoices {
            kicked: true,
            ..cast
        };
        // CR 118.9a: a free cast cannot also take an alternative cost.
        let card = cast.spell(&self.state[object]);
        let alternative = self.alternative_cost_available(player, object, cast);
        let optional = card.optional_cost().is_some() || card.bargain();
        if (alternative || optional) && self.can_pay_cast(player, object, kicked) {
            if self.can_pay_cast(player, object, cast)
                && self
                    .cast_with_available_targets(player, object, cast)
                    .is_some_and(|available| !available.kicked)
            {
                None
            } else {
                Some(kicked)
            }
        } else {
            Some(cast)
        }
    }

    /// Whether `object` has an alternative cost `player` may choose now: an
    /// exile alternative, or alternative mana whose condition holds.
    pub(crate) fn alternative_cost_available(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        if cast.free
            || cast.flashback
            || cast
                .grant(self, object)
                .is_some_and(|g| g.cost.is_some() || g.foretold)
        {
            return false;
        }
        let card = cast.spell(&self.state[object]);
        card.exile_alternative().is_some()
            || card
                .alternative_mana()
                .is_some_and(|(_, condition)| self.check_static_condition(condition, player))
    }

    /// Each mandatory clause needs its minimum number of distinct targets
    /// (CR 601.2c). A kicker may replace that minimum with “any number”.
    pub(crate) fn cast_with_available_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        mut cast: CastChoices,
    ) -> Option<CastChoices> {
        let spell = cast.spell(&self.state[object]);
        let requirements = spell.target_requirements();
        for index in 0..requirements.len() {
            if !self.clause_has_targets(player, object, cast, &requirements, index) {
                requirements[index].up_to_if_kicked?;
                cast.kicked = true;
            }
        }
        Some(cast)
    }

    /// Whether clause `index` of `requirements` can get its minimum number
    /// of targets (CR 601.2c) while every later clause relating to it keeps
    /// a partner. A clause with its own relation is checked from the clause
    /// it names, whose candidates must leave it a partner.
    fn clause_has_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        requirements: &[TargetRequirement],
        index: usize,
    ) -> bool {
        let requirement = &requirements[index];
        let minimum = requirement.min_for(i32::from(cast.x), cast.kicked);
        if minimum == 0 {
            return true;
        }
        let spell = cast.spell(&self.state[object]);
        let candidates = |requirement: &TargetRequirement| {
            self.legal_spell_targets(player, object, spell, requirement)
                .collect::<Vec<_>>()
        };
        candidates(requirement)
            .into_iter()
            .filter(|&target| {
                requirement.relation.is_some()
                    || self.relations_admit(requirements, index, target, &[], candidates)
            })
            .nth(minimum - 1)
            .is_some()
    }

    /// Resolve the pending kicker choice, then continue the pipeline.
    pub(crate) fn kicker_choice_action(
        &mut self,
        player: PlayerId,
        pay: bool,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::KickerChoice {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no kicker choice is pending".to_string()));
        };
        if chooser != player {
            return Err(AgentError("wrong player for kicker choice".to_string()));
        }
        self.pending_choice = None;
        let cast = if cast.spell(&self.state[object]).flash_surcharge().is_some() {
            CastChoices {
                flash_surcharge: pay,
                ..cast
            }
        } else {
            CastChoices {
                kicked: pay,
                ..cast
            }
        };
        self.begin_mode_selection(player, object, cast)
    }

    /// The generic part of `card`'s total cost that `cast` lets `player`
    /// pay by waterbending: a required waterbend additional cost, an
    /// optional one once chosen, or all of a cost granted as
    /// "waterbending {X}" (Hama).
    pub(crate) fn cast_waterbend_generic(&self, object: ObjectId, cast: CastChoices) -> u8 {
        let card_ref = cast.spell(&self.state[object]);
        let optional = card_ref
            .additional_costs
            .iter()
            .filter_map(|cost| match cost {
                AdditionalCost::Waterbend(waterbend) if cast.kicked => Some(waterbend.generic()),
                _ => None,
            });
        let required = card_ref
            .required_waterbend()
            .map(|cost| cost.with_x(cast.x).generic());
        let waterbend = optional.chain(required).fold(0u8, u8::saturating_add);
        let granted = !cast.free
            && cast
                .grant(self, object)
                .is_some_and(|grant| grant.waterbend);
        if granted {
            u8::MAX
        } else {
            waterbend
        }
    }

    /// How `player` may pay part of `cost`, the mana of the spell `object`,
    /// without mana: its own and granted convoke, improvise and delve, and
    /// the waterbend generic it announced.
    pub(crate) fn spell_help(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        cost: &ManaCost,
    ) -> Help {
        let mut help = Help {
            waterbend: self
                .cast_waterbend_generic(object, cast)
                .min(cost.generic()),
            ..Default::default()
        };
        let mut grant = |cost: &AdditionalCost| match cost {
            AdditionalCost::Convoke => help.convoke = true,
            AdditionalCost::Improvise => help.improvise = true,
            AdditionalCost::Delve => help.delve = Some(object),
            _ => {}
        };
        cast.spell(&self.state[object])
            .additional_costs
            .iter()
            .for_each(&mut grant);
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::SpellsHave { predicate, cost } = ability {
                if cast.matches_spell(self, object, predicate, Asker::Source(source.object)) {
                    grant(cost);
                }
            }
        });
        help
    }

    pub(crate) fn legal_spell_modes(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<usize> {
        let spell = cast.spell(&self.state[object]);
        spell.spell_modes().map_or_else(Vec::new, |modes| {
            (0..modes.len())
                .filter(|mode| {
                    let requirements = spell.target_requirements_for_mode(Some(*mode));
                    (0..requirements.len()).all(|index| {
                        self.clause_has_targets(player, object, cast, &requirements, index)
                    })
                })
                .collect()
        })
    }

    fn begin_mode_selection(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        mut cast: CastChoices,
    ) -> Result<(), AgentError> {
        if cast.additional_cost.is_none() && self.spell_cost_branches(object, cast).len() > 1 {
            match self.spell_cost_options(player, object, cast).as_slice() {
                [] => return Err(AgentError("no payable additional cost".into())),
                [index] => {
                    return self.begin_mode_selection(
                        player,
                        object,
                        CastChoices {
                            additional_cost: Some(*index),
                            ..cast
                        },
                    )
                }
                _ => {
                    self.pending_choice = Some(PendingChoice::AdditionalCost {
                        player,
                        object,
                        cast,
                    });
                    return Ok(());
                }
            }
        }
        while self.hybrid_options(object, cast).is_some() {
            match self.payable_hybrid_options(player, object, cast) {
                [false, false] => return Err(AgentError("no payable hybrid cost".into())),
                [true, true] => {
                    self.pending_choice = Some(PendingChoice::AnnounceHybrid {
                        player,
                        object,
                        cast,
                    });
                    return Ok(());
                }
                [_, second] => {
                    cast = self
                        .cast_with_hybrid_side(object, cast, usize::from(second))
                        .unwrap();
                }
            }
        }
        if cast.spell(&self.state[object]).spell_modes().is_some() {
            if self.legal_spell_modes(player, object, cast).is_empty() {
                return Err(AgentError("no legal spell mode".into()));
            }
            self.pending_choice = Some(PendingChoice::SpellMode {
                player,
                object,
                cast,
            });
            return Ok(());
        }
        self.advance_target_selection(SpellTargeting::new(player, object, cast, None))
    }

    pub(crate) fn hybrid_options(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<[(Color, u8); 2]> {
        self.unpriced_spell_cost(object, cast)?
            .hybrid_options(cast.hybrid.unwrap_or_default().count())
    }

    pub(super) fn cast_with_hybrid_side(
        &self,
        object: ObjectId,
        cast: CastChoices,
        mode: usize,
    ) -> Option<CastChoices> {
        let side = *self.hybrid_options(object, cast)?.get(mode)?;
        Some(CastChoices {
            hybrid: Some(cast.hybrid.unwrap_or_default().choose(side)),
            ..cast
        })
    }

    pub(super) fn payable_hybrid_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> [bool; 2] {
        [0, 1].map(|mode| {
            self.cast_with_hybrid_side(object, cast, mode)
                .is_some_and(|next| self.can_pay_cast(player, object, next))
        })
    }

    pub(super) fn announce_hybrid_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AnnounceHybrid {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no hybrid announcement is pending".into()));
        };
        let Some(next) = self
            .cast_with_hybrid_side(object, cast, mode)
            .filter(|&next| chooser == player && self.can_pay_cast(player, object, next))
        else {
            return Err(AgentError("illegal hybrid announcement".into()));
        };
        self.pending_choice = None;
        self.begin_mode_selection(player, object, next)
    }

    pub(crate) fn spell_cost_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<usize> {
        (0..self.spell_cost_branches(object, cast).len())
            .filter(|&index| {
                self.can_pay_cast(
                    player,
                    object,
                    CastChoices {
                        additional_cost: Some(index),
                        ..cast
                    },
                )
            })
            .collect()
    }

    pub(crate) fn choose_spell_cost(
        &mut self,
        player: PlayerId,
        index: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AdditionalCost {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no additional cost choice is pending".into()));
        };
        if chooser != player
            || !self
                .spell_cost_options(player, object, cast)
                .contains(&index)
        {
            return Err(AgentError("illegal additional cost".into()));
        }
        self.pending_choice = None;
        self.begin_mode_selection(
            player,
            object,
            CastChoices {
                additional_cost: Some(index),
                ..cast
            },
        )
    }

    pub(crate) fn spell_mode_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::SpellMode {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no spell mode is pending".into()));
        };
        if chooser != player || !self.legal_spell_modes(player, object, cast).contains(&mode) {
            return Err(AgentError("illegal spell mode".into()));
        }
        self.advance_target_selection(SpellTargeting::new(player, object, cast, Some(mode)))
    }

    /// Evaluate a clause's division total at announcement time (CR 601.2d, 602.2b).
    pub(crate) fn announcement_division_total(
        &self,
        value: &EffectValue,
        player: PlayerId,
        source: Option<ObjectId>,
        x: i32,
    ) -> i32 {
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.x = x;
        if let Some(source) = source {
            frame.bind_source(Some(source), Some(source));
        }
        self.effect_value(value, &frame)
    }

    /// Maximum targets selectable for `clause`, capped by any announced division
    /// total (CR 601.2d: each target must receive at least 1).
    pub(crate) fn effective_clause_max(
        &self,
        clause: &TargetRequirement,
        player: PlayerId,
        source: Option<ObjectId>,
        x: i32,
        kicked: bool,
    ) -> usize {
        let base = clause.max_for(x, kicked);
        match &clause.division {
            Some(value) => {
                let total = self
                    .announcement_division_total(value, player, source, x)
                    .max(0) as usize;
                base.min(total)
            }
            None => base,
        }
    }

    /// Finish target selection for one spell clause, entering sequential division
    /// when `requirement.division` is set and multiple targets need shares.
    fn finish_spell_clause(&mut self, mut targeting: SpellTargeting) -> Result<(), AgentError> {
        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_mode(targeting.mode);
        let division = requirements
            .get(targeting.requirement_index)
            .and_then(|req| req.division.as_ref())
            .cloned();
        if let Some(value) = division {
            let total = self
                .announcement_division_total(
                    &value,
                    targeting.player,
                    Some(targeting.object),
                    i32::from(targeting.cast.x),
                )
                .max(0);
            let slots: Vec<usize> = targeting
                .clause_slots(targeting.requirement_index)
                .collect();
            return self.begin_division(slots, total, DivisionParent::Spell(targeting));
        }
        targeting.requirement_index += 1;
        self.advance_target_selection(targeting)
    }

    /// Begin sequential amount assignment for `slots` summing to `total`,
    /// auto-assigning when no real choice exists (0 targets, 1 target, or
    /// every target forced to 1).
    fn begin_division(
        &mut self,
        slots: Vec<usize>,
        total: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        if slots.is_empty() {
            return self.finish_division_parent(parent);
        }
        let chosen_len = parent.chosen().len();
        let divisions = parent.divisions_mut();
        if divisions.len() < chosen_len {
            divisions.resize(chosen_len, 0);
        }
        self.advance_division(slots, 0, total, parent)
    }

    /// Auto-assign remaining slots when no choice remains, otherwise suspend on
    /// `PendingChoice::DivideAmount`.
    fn advance_division(
        &mut self,
        slots: Vec<usize>,
        next: usize,
        remaining: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        let rem_targets = (slots.len() - next) as i32;
        if rem_targets == 1 {
            parent.divisions_mut()[slots[next]] = remaining;
            return self.finish_division_parent(parent);
        }
        if remaining <= rem_targets {
            let divisions = parent.divisions_mut();
            for &slot in &slots[next..] {
                divisions[slot] = 1;
            }
            return self.finish_division_parent(parent);
        }
        self.pending_choice = Some(PendingChoice::DivideAmount {
            player: parent.player(),
            slots,
            next,
            remaining,
            parent: Box::new(parent),
        });
        Ok(())
    }

    /// Assign `mode` as the divided amount for the current target slot.
    pub(crate) fn choose_division_amount(
        &mut self,
        actor: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::DivideAmount {
            player,
            slots,
            next,
            remaining,
            mut parent,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no division choice is pending".into()));
        };
        let rem_targets = (slots.len() - next) as i32;
        let max_amt = remaining - (rem_targets - 1);
        let amount = i32::try_from(mode).unwrap_or(0);
        if actor != player || amount < 1 || amount > max_amt {
            self.pending_choice = Some(PendingChoice::DivideAmount {
                player,
                slots,
                next,
                remaining,
                parent,
            });
            return Err(AgentError("illegal division amount".into()));
        }
        parent.divisions_mut()[slots[next]] = amount;
        self.advance_division(slots, next + 1, remaining - amount, *parent)
    }

    fn finish_division_parent(&mut self, parent: DivisionParent) -> Result<(), AgentError> {
        match parent {
            DivisionParent::Spell(mut targeting) => {
                targeting.requirement_index += 1;
                self.advance_target_selection(targeting)
            }
            DivisionParent::Activation(targeting) => self.next_activation_clause(targeting),
        }
    }

    /// Move the casting pipeline to `targeting.requirement_index`, skipping
    /// requirements with no legal targets when they're optional, and
    /// finishing the cast once all requirements are satisfied.
    fn advance_target_selection(
        &mut self,
        mut targeting: SpellTargeting,
    ) -> Result<(), AgentError> {
        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_mode(targeting.mode);
        loop {
            let Some(requirement) = requirements.get(targeting.requirement_index) else {
                return self.finish_casting(targeting);
            };
            let max = self.effective_clause_max(
                requirement,
                targeting.player,
                Some(targeting.object),
                i32::from(targeting.cast.x),
                targeting.cast.kicked,
            );
            let legal = self
                .remaining_legal_targets(&targeting, &requirements)
                .into_iter()
                .filter(|target| {
                    self.target_leaves_cost_payable(
                        targeting.player,
                        targeting.object,
                        targeting.cast,
                        &targeting.chosen,
                        *target,
                    )
                })
                .collect::<Vec<_>>();
            if legal.is_empty() || max == 0 {
                if requirement.min_for(i32::from(targeting.cast.x), targeting.cast.kicked) == 0 {
                    targeting.requirement_index += 1;
                    continue;
                }
                return Err(AgentError("no legal targets".to_string()));
            }
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets: legal,
            });
            return Ok(());
        }
    }

    pub(crate) fn target_reduction(
        &self,
        reduction: &TargetCostReduction,
        asker: Asker<'_>,
        targets: impl Iterator<Item = Target>,
    ) -> u8 {
        targets
            .filter_map(|target| match target {
                Target::Permanent(id)
                    if self.permanent_matches_predicate(id, &reduction.predicate, asker) =>
                {
                    let count = reduction
                        .per_counter
                        .map_or(1, |kind| self.live_permanent(id).counters.get(kind));
                    Some(
                        reduction
                            .generic
                            .saturating_mul(u8::try_from(count).unwrap_or(u8::MAX)),
                    )
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// With a target-dependent reduction, a choice that would leave the
    /// spell's total cost unpayable is not offered (CR 601.2f-h).
    pub(crate) fn target_leaves_cost_payable(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen: &[Target],
        target: Target,
    ) -> bool {
        if cast
            .spell(&self.state[object])
            .cost_reduction_if_targets()
            .is_none()
            && cast.additional_cost.is_none()
        {
            return true;
        }
        let targets: Vec<Target> = chosen.iter().copied().chain([target]).collect();
        self.can_pay_cast_with_targets(player, object, cast, Some(&targets))
    }

    /// Candidates for clause `clause` of a spell being cast, given every
    /// target chosen so far and the clause each went to.
    #[allow(clippy::too_many_arguments)]
    fn remaining_legal_targets(
        &self,
        targeting: &SpellTargeting,
        requirements: &[TargetRequirement],
    ) -> Vec<Target> {
        let clause = targeting.requirement_index;
        let requirement = &requirements[clause];
        let x = i32::from(targeting.cast.x);
        let spell = targeting.cast.spell(&self.state[targeting.object]);
        let pairs: Vec<(usize, Target)> = targeting
            .chosen_req_indices
            .iter()
            .copied()
            .zip(targeting.chosen.iter().copied())
            .collect();
        self.legal_spell_targets(targeting.player, targeting.object, spell, requirement)
            .filter(|target| {
                self.can_add_clause_target(
                    requirement,
                    x,
                    targeting.clause_targets(clause),
                    *target,
                ) && self.relations_admit(requirements, clause, *target, &pairs, |later| {
                    self.legal_spell_targets(targeting.player, targeting.object, spell, later)
                        .collect()
                })
            })
            .collect()
    }

    /// Handle a ChooseTarget action for the pending cast.
    pub(crate) fn choose_target_action(
        &mut self,
        player: PlayerId,
        target: Target,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ChooseTargets {
            mut targeting,
            legal_targets,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no target choice is pending".to_string()));
        };

        if targeting.player != player {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("wrong player for target choice".to_string()));
        }
        if !legal_targets.contains(&target) {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("target is not legal".to_string()));
        }

        targeting.choose(target);

        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_mode(targeting.mode);
        let requirement = &requirements[targeting.requirement_index];
        let effective_max = self.effective_clause_max(
            requirement,
            targeting.player,
            Some(targeting.object),
            i32::from(targeting.cast.x),
            targeting.cast.kicked,
        );

        if targeting.clause_slots(targeting.requirement_index).count() >= effective_max {
            return self.finish_spell_clause(targeting);
        }

        let legal = self.remaining_legal_targets(&targeting, &requirements);
        if legal.is_empty() {
            return self.finish_spell_clause(targeting);
        }
        self.pending_choice = Some(PendingChoice::ChooseTargets {
            targeting,
            legal_targets: legal,
        });
        Ok(())
    }

    /// Stop choosing targets for an "up to N" requirement (its minimum has
    /// been met) and advance to the next requirement.
    pub(crate) fn finish_targets_action(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let Some(PendingChoice::ChooseTargets {
            targeting,
            legal_targets,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no target choice is pending".to_string()));
        };
        if targeting.player != player {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("wrong player for target choice".to_string()));
        }

        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_mode(targeting.mode);
        let requirement = &requirements[targeting.requirement_index];
        let chosen_in_req = targeting.clause_slots(targeting.requirement_index).count();
        if chosen_in_req < requirement.min_for(i32::from(targeting.cast.x), targeting.cast.kicked) {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError(
                "minimum number of targets not chosen".to_string(),
            ));
        }
        self.finish_spell_clause(targeting)
    }

    fn finish_casting(&mut self, targeting: SpellTargeting) -> Result<(), AgentError> {
        let division = targeting.cast.spell(&self.state[targeting.object]).division;
        let player = targeting.player;
        let spell = AnnouncedSpell {
            object: targeting.object,
            cast: targeting.cast,
            mode: targeting.mode,
            targets: targeting.chosen,
            target_req_indices: targeting.chosen_req_indices,
            target_divisions: targeting.target_divisions,
            target_shares: Vec::new(),
        };
        if division > 0 && !spell.targets.is_empty() {
            self.pending_choice = Some(PendingChoice::DivideAmongTargets {
                player,
                spell: Box::new(spell),
            });
            Ok(())
        } else {
            self.begin_payment(player, Operation::Spell(spell))
        }
    }

    pub(crate) fn divide_target_action(
        &mut self,
        player: PlayerId,
        amount: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::DivideAmongTargets {
            player: chooser,
            spell,
        }) = self.pending_choice.as_mut()
        else {
            return Err(AgentError("no target division pending".into()));
        };
        if *chooser != player
            || !spell
                .shares(spell.cast.spell(&self.state[spell.object]).division)
                .contains(&amount)
        {
            return Err(AgentError("illegal target share".into()));
        }
        spell.target_shares.push(amount as u8);
        if spell.target_shares.len() == spell.targets.len() {
            let Some(PendingChoice::DivideAmongTargets { spell, .. }) = self.pending_choice.take()
            else {
                unreachable!()
            };
            self.begin_payment(player, Operation::Spell(*spell))?;
        }
        Ok(())
    }

    /// Whether `cast` takes `card`'s exile-from-hand alternative cost: such a
    /// card's kicked flag means the alternative, which costs no mana.
    pub(super) fn uses_exile_alternative(&self, object: ObjectId, cast: CastChoices) -> bool {
        cast.kicked
            && cast
                .spell(&self.state[object])
                .exile_alternative()
                .is_some()
    }

    /// The cards `player` may exile for `card`'s exile-from-hand alternative
    /// cost: other matching cards in hand while `card` is cast from hand,
    /// paying its costs, and, if the cost says so, outside `player`'s turn.
    pub(crate) fn exile_alternative_objects(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<ObjectId> {
        let Some((predicate, not_your_turn)) = cast.spell(&self.state[object]).exile_alternative()
        else {
            return Vec::new();
        };
        if (not_your_turn && self.active_player() == player)
            || self.cast_origin_zone(object, cast) != Some(ZoneType::Hand)
            || self.state[object].owner != player
        {
            return Vec::new();
        }
        self.state
            .zone_cards(ZoneType::Hand, player)
            .map(|card| self.state.object_of(card))
            .filter(|&other| {
                other != object
                    && self.object_matches_predicate(other, predicate, Asker::Source(object))
            })
            .collect()
    }

    /// The announcement in progress, as far as it has been made.
    fn pending_spell_announcement(&self) -> Option<AnnouncedSpell> {
        let bare = |object: ObjectId, cast: CastChoices| AnnouncedSpell {
            object,
            cast,
            mode: None,
            targets: Vec::new(),
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            target_shares: Vec::new(),
        };
        let targeting = |targeting: &SpellTargeting| AnnouncedSpell {
            object: targeting.object,
            cast: targeting.cast,
            mode: targeting.mode,
            targets: targeting.chosen.clone(),
            target_req_indices: targeting.chosen_req_indices.clone(),
            target_divisions: targeting.target_divisions.clone(),
            target_shares: Vec::new(),
        };
        match self.pending_choice.as_ref()? {
            PendingChoice::AnnounceX { object, cast, .. }
            | PendingChoice::KickerChoice { object, cast, .. }
            | PendingChoice::AdditionalCost { object, cast, .. }
            | PendingChoice::AnnounceHybrid { object, cast, .. }
            | PendingChoice::SpellMode { object, cast, .. } => Some(bare(*object, *cast)),
            PendingChoice::ChooseTargets { targeting: t, .. } => Some(targeting(t)),
            PendingChoice::DivideAmount { parent, .. } => match parent.as_ref() {
                DivisionParent::Spell(t) => Some(targeting(t)),
                DivisionParent::Activation(_) => None,
            },
            PendingChoice::DivideAmongTargets { spell, .. } => Some(spell.as_ref().clone()),
            PendingChoice::Pay { payment, .. } => match &payment.operation {
                Operation::Spell(spell) => Some(spell.clone()),
                _ => None,
            },
            PendingChoice::ActivatedTarget(_) | PendingChoice::ActivationX { .. } => None,
        }
    }

    /// CR 601.2a–d: the spell has been on the stack since it was
    /// announced, and each choice is part of it as soon as it is made, so
    /// every viewer reads the announced X, kicker, mode and targets there.
    pub(super) fn write_announced_choices(&mut self) {
        let Some(announced) = self.pending_spell_announcement() else {
            return;
        };
        let Some(spell) = self.spell_on_stack_mut(announced.object) else {
            return;
        };
        spell.x = announced.cast.x;
        spell.kicked = announced.cast.kicked;
        spell.mode = announced.mode;
        spell.targets = announced.targets;
        spell.target_req_indices = announced.target_req_indices;
        spell.target_divisions = announced.target_divisions;
        spell.target_shares = announced.target_shares;
    }

    pub(super) fn commit_spell_payment(&mut self, player: PlayerId, payment: Payment) {
        let Operation::Spell(AnnouncedSpell {
            object,
            cast,
            mode,
            targets,
            target_req_indices,
            target_divisions,
            target_shares,
        }) = payment.operation
        else {
            unreachable!("activation prepared before costs")
        };
        self.state.turn.casts_mut().this_turn[player.0].push(crate::flow::turn::RecordedCast {
            object,
            profile: cast.profile,
        });
        if cast.spell(&self.state[object]).types.is_creature() {
            self.end_next_creature_cast_flash(player);
        }
        let exiled = cast
            .origin
            .filter(|origin| origin.zone == ZoneType::Exile)
            .map(|origin| origin.object);
        if let Some(exiled) = exiled {
            self.end_until_source_cast_from_exile(exiled);
        }
        if self.state.effects.awaits_spell(player) {
            self.state.effects.bind_next_spell(player, object);
        }
        // CR 601.2i — the spell, on the stack since 601.2a, becomes cast.
        let spell = self.spell_on_stack_mut(object).expect("announced spell");
        let paid = u32::from(payment.receipt.total());
        spell.x = cast.x;
        spell.kicked = cast.kicked;
        spell.targets = targets.clone();
        spell.target_req_indices = target_req_indices;
        spell.target_shares = target_shares;
        spell.mode = mode;
        spell.spent = payment.receipt;
        spell.target_divisions = target_divisions;
        let total = &mut self.state.turn_history_mut(player).mana_spent_casting;
        let spend_before = *total;
        *total = total.saturating_add(paid);
        let spend_after = *total;
        self.emit(GameEvent::SpellCast {
            caster: player,
            spend_before,
            spend_after,
            object_id: object,
            targets: targets.clone(),
        });
        if let Some(exiled) = exiled {
            self.emit_trigger_event(GameEvent::ExiledCardPlayed { player, exiled });
        }
        self.emit_permanents_targeted(&targets, Target::StackSpell(object), player);
        self.complete_announcement(Announcement::Spell);
    }

    /// Ward (CR 702.21) — each targeted permanent sees, once, the spell or
    /// ability that targeted it as that object is put on the stack.
    pub(crate) fn emit_permanents_targeted(
        &mut self,
        targets: &[Target],
        by: Target,
        by_controller: PlayerId,
    ) {
        let mut notified = std::collections::HashSet::new();
        for target in targets {
            if !notified.insert(*target) {
                continue;
            }
            if let Target::Permanent(permanent) = *target {
                self.emit(GameEvent::PermanentTargeted {
                    permanent,
                    by,
                    by_controller,
                });
            }
        }
    }

    pub(crate) fn activate_ability_action(
        &mut self,
        player: PlayerId,
        permanent_id: PermanentId,
        ability_index: usize,
    ) -> Result<(), AgentError> {
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return Err(AgentError("source permanent does not exist".to_string()));
        };
        if permanent.controller != player {
            return Err(AgentError(
                "source permanent is not controlled by player".to_string(),
            ));
        }
        if self.state.zones.zone_of(permanent.object) != Some(ZoneType::Battlefield) {
            return Err(AgentError(
                "source permanent must be on battlefield".to_string(),
            ));
        }

        let view = self.characteristics(permanent_id);
        let Some(ability) = view.activated_abilities.get(ability_index) else {
            return Err(AgentError("invalid ability index".to_string()));
        };

        if ability.zone != ActivationZone::Battlefield {
            return Err(AgentError(
                "ability does not function on the battlefield".into(),
            ));
        }
        if self.activations_prohibited(permanent_id)
            || (!ability.is_mana_ability()
                && self.nonmana_activation_prohibited(player, permanent.object))
        {
            return Err(AgentError(
                "its activated abilities can't be activated".into(),
            ));
        }
        if ability.mana_choices().is_some() {
            return self.activate_mana_ability(player, permanent_id, ability_index);
        }
        self.check_permanent_activation_terms(player, permanent_id, ability)?;
        if !self.activation_costs_payable(player, permanent.object, ability) {
            return Err(AgentError("cannot pay activation costs".into()));
        }
        if !self.can_pay_ability_counters(player, permanent_id, ability) {
            return Err(AgentError("cannot pay counter cost".into()));
        }
        if permanent.activation_used(
            ability_index,
            ability,
            ability.restrictions.exhaust && self.exhaust_reuse_available(player),
        ) {
            return Err(AgentError("ability was already activated".into()));
        }
        if ability.taps_source() && !self.permanent_can_tap(permanent_id) {
            return Err(AgentError("source cannot tap".into()));
        }
        if !self.can_tap_grantor(ability) {
            return Err(AgentError("grantor cannot tap".into()));
        }
        let copiable_ability = ability
            .effects
            .iter()
            .any(Effect::retains_copy_ability)
            .then(|| {
                // Payment can change the board. Bind the unpriced layer view
                // alongside the finalized ability at announcement.
                let raw = self.layer_view(permanent_id);
                copiable_activation(&raw.activated_abilities[ability_index])
            });
        self.announce(Announcement::Ability, |game| {
            if ability.announces_x() {
                if !game.has_legal_activation_x(player, permanent_id, ability_index, ability) {
                    return Err(AgentError("no payable value of X".into()));
                }
                game.record_activation_start(player, ability);
                game.pending_choice = Some(PendingChoice::ActivationX {
                    player,
                    permanent: permanent_id,
                    ability_index,
                    ability: Box::new(ability.clone()),
                    copiable_ability,
                });
                return Ok(());
            }
            if ability.tap_power().is_some_and(|(power, _)| {
                game.crew_power_available(player, permanent_id) < i64::from(power)
            }) {
                return Err(AgentError("not enough power to crew or saddle".into()));
            }
            let source = ActivationSource::Permanent(permanent_id);
            if ability.restrictions.exhaust
                && (!game.activation_payable(player, source, ability_index, ability, 0)
                    || !game.activation_targets_available(
                        player,
                        source,
                        ability_index,
                        ability,
                        0,
                    ))
            {
                return Err(AgentError("exhaust activation cannot be completed".into()));
            }
            game.record_activation_start(player, ability);
            game.begin_activation_targets(
                player,
                source,
                ability_index,
                Box::new(ability.clone()),
                copiable_ability,
                0,
            )
        })
    }

    /// CR 702.177b checks the start of the announcement, before paying any costs.
    pub(super) fn record_activation_start(
        &mut self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) {
        if ability.restrictions.exhaust {
            self.state
                .turn_history_mut(player)
                .exhaust_abilities_activated += 1;
        }
    }

    /// CR 606.5 combines the printed symbol, additional loyalty costs and
    /// continuous modifiers into one signed cost. This is its offset at any X.
    pub(super) fn loyalty_cost_adjustment(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability: &ActivatedAbilityDefinition,
    ) -> i32 {
        let source_counters = |cost: Option<(CounterKind, u16)>| {
            cost.filter(|(kind, _)| *kind == CounterKind::Loyalty)
                .map_or(0, |(_, count)| i32::from(count))
        };
        let additional =
            source_counters(ability.add_counters()) - source_counters(ability.remove_counters());
        let ActivationSource::Permanent(source) = source else {
            return additional;
        };
        additional
            + self.with_layer_board(|board| {
                let adjustment = board.play_rules[player.0].loyalty_adjustment;
                if adjustment != 0
                    && board.get(source).is_some_and(|view| {
                        view.types
                            .types
                            .contains(&crate::state::card::CardType::Planeswalker)
                    })
                {
                    adjustment
                } else {
                    0
                }
            })
    }

    pub(super) fn can_pay_ability_counters(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        let adjustment = if ability.loyalty_cost().is_some() {
            self.loyalty_cost_adjustment(player, ActivationSource::Permanent(permanent), ability)
        } else {
            0
        };
        self.live_permanent(permanent)
            .can_pay_counters(ability, adjustment)
    }

    fn activation_x_bounds(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> std::ops::RangeInclusive<i32> {
        let least = i32::from(ability.x_min);
        let mut most = if ability.loyalty_cost() == Some(crate::state::card::LoyaltyCost::MinusX) {
            self.state.permanents[permanent]
                .as_ref()
                .expect("activation source")
                .counter_count(CounterKind::Loyalty)
                + self.loyalty_cost_adjustment(
                    player,
                    ActivationSource::Permanent(permanent),
                    ability,
                )
        } else {
            i32::from(u8::MAX)
        };
        if ability.mana_cost.x > 0 {
            most = most.min(i32::from(u8::MAX));
        } else if (ability.mana_cost.mana_value > 0
            || ability.waterbend
            || ability.life_cost() > 0
            || ability.sacrifice().is_some()
            || ability.chosen_tap().is_some())
            && !self.activation_payable(
                player,
                ActivationSource::Permanent(permanent),
                ability_index,
                ability,
                0,
            )
        {
            return 1..=0;
        }
        least..=most
    }

    fn legal_activation_x_iter<'a>(
        &'a self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &'a ActivatedAbilityDefinition,
    ) -> impl Iterator<Item = i32> + 'a {
        let bounds = self.activation_x_bounds(player, permanent, ability_index, ability);
        let has_mana_x = ability.mana_cost.x > 0;
        let has_targets = !ability.target_requirements().is_empty();
        let source = ActivationSource::Permanent(permanent);
        bounds
            .take_while(move |&x| {
                !has_mana_x
                    || self.activation_payable(player, source, ability_index, ability, x as u8)
            })
            .filter(move |&x| {
                !has_targets
                    || self.activation_targets_available(player, source, ability_index, ability, x)
            })
    }

    /// Whether at least one value of X is payable and has legal targets for `ability`.
    pub(crate) fn has_legal_activation_x(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        self.legal_activation_x_iter(player, permanent, ability_index, ability)
            .next()
            .is_some()
    }

    /// Legal X values for the announced ability: payable with the
    /// remaining loyalty and mana resources, and with legal targets available
    /// for every required clause at that X (CR 602.2b, 601.2b-c).
    pub(crate) fn legal_activation_x_values(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> Vec<i32> {
        self.legal_activation_x_iter(player, permanent, ability_index, ability)
            .collect()
    }

    pub(crate) fn choose_activation_x_action(
        &mut self,
        player: PlayerId,
        x: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ActivationX {
            player: chooser,
            permanent,
            ability_index,
            ability,
            ..
        }) = &self.pending_choice
        else {
            return Err(AgentError("no value of X is pending".into()));
        };
        let x = i32::try_from(x).map_err(|_| AgentError("illegal value of X".into()))?;
        let source = ActivationSource::Permanent(*permanent);
        let legal = *chooser == player
            && self
                .activation_x_bounds(player, *permanent, *ability_index, ability)
                .contains(&x)
            && (ability.mana_cost.x == 0
                || self.activation_payable(player, source, *ability_index, ability, x as u8))
            && (ability.target_requirements().is_empty()
                || self.activation_targets_available(player, source, *ability_index, ability, x));
        if !legal {
            return Err(AgentError("illegal value of X".into()));
        }
        let Some(PendingChoice::ActivationX {
            ability_index,
            ability,
            copiable_ability,
            ..
        }) = self.pending_choice.take()
        else {
            unreachable!("validated activation X")
        };
        self.begin_activation_targets(player, source, ability_index, ability, copiable_ability, x)
    }

    /// Activate an ability of a card in `player`'s hand or graveyard. Only
    /// abilities printed for that zone function there (CR 113.6).
    pub(crate) fn activate_card_ability_action(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        ability_index: usize,
    ) -> Result<(), AgentError> {
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let card = self
            .state
            .card_of(object)
            .ok_or_else(|| AgentError("activation source is not a card".into()))?;
        let ability = self
            .card_ability_in_zone(player, card, ability_index)
            .ok_or_else(|| AgentError("no ability of this card functions here".into()))?;
        self.check_activation_terms(player, ability)?;
        if !self.activation_costs_payable(player, object, ability) {
            return Err(AgentError("cannot pay activation costs".into()));
        }
        let copiable_ability = ability
            .effects
            .iter()
            .any(Effect::retains_copy_ability)
            .then(|| copiable_activation(ability));
        let mana_cost = self.card_activation_cost(player, card, ability);
        let mut ability = Box::new(ability.clone());
        ability.mana_cost = mana_cost;
        self.announce(Announcement::Ability, |game| {
            game.record_activation_start(player, &ability);
            game.begin_activation_targets(
                player,
                ActivationSource::Card(card),
                ability_index,
                ability,
                copiable_ability,
                0,
            )
        })
    }

    pub(crate) fn check_permanent_activation_terms(
        &self,
        player: PlayerId,
        source: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> Result<(), AgentError> {
        if ability.loyalty_cost().is_some() && !self.can_cast_sorceries(player) {
            let instant_timing =
                self.player_effects(player)
                    .any(|record| match &record.modification {
                        Modification::LoyaltyAtInstantSpeed(predicate) => self
                            .permanent_matches_predicate(source, predicate, Asker::SourceNotKept),
                        _ => false,
                    });
            if !instant_timing {
                return Err(AgentError(
                    "loyalty activation requires sorcery timing".into(),
                ));
            }
        }
        self.check_activation_terms(player, ability)
    }

    /// The turn and condition terms every activation shares, whatever
    /// its source, mana abilities included: the one authority for "activate
    /// only ..." restrictions (CR 602.5).
    pub(crate) fn check_activation_terms(
        &self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) -> Result<(), AgentError> {
        if ability.restrictions.own_turn_only && self.active_player() != player {
            return Err(AgentError("activation requires your turn".into()));
        }
        if ability.restrictions.sorcery_timing && !self.can_cast_sorceries(player) {
            return Err(AgentError("activation requires sorcery timing".into()));
        }
        if ability.restrictions.before_attackers && !self.before_attackers_declared() {
            return Err(AgentError(
                "activation requires a time before attackers".into(),
            ));
        }
        if let Some(condition) = &ability.restrictions.condition {
            if !self.check_static_condition(condition, player) {
                return Err(AgentError("activation condition does not hold".into()));
            }
        }
        Ok(())
    }

    /// Whether this turn's attackers are not yet declared: the beginning
    /// phase, the first main phase or the beginning of combat.
    fn before_attackers_declared(&self) -> bool {
        match self.state.turn.current_phase_kind() {
            PhaseKind::Beginning | PhaseKind::PrecombatMain => true,
            PhaseKind::Combat => self.state.turn.current_step_kind() == StepKind::BeginningOfCombat,
            _ => false,
        }
    }

    /// The ability at `ability_index` of `card` when the card is in the
    /// zone of `player`'s that the ability functions from.
    pub(crate) fn card_ability_in_zone(
        &self,
        player: PlayerId,
        card: CardId,
        ability_index: usize,
    ) -> Option<&ActivatedAbilityDefinition> {
        let definition = &self.state[self.state.object_of(card)];
        let ability = definition.activated_abilities.get(ability_index)?;
        if ability.zone == ActivationZone::Battlefield
            || !self
                .state
                .zones
                .contains(self.state.object_of(card), ability.zone.zone(), player)
            || (!ability.is_mana_ability()
                && self.nonmana_activation_prohibited(player, self.state.object_of(card)))
        {
            return None;
        }
        Some(ability)
    }

    pub(crate) fn card_activation_cost(
        &self,
        player: PlayerId,
        card: CardId,
        ability: &ActivatedAbilityDefinition,
    ) -> ManaCost {
        let definition = &self.state[self.state.object_of(card)];
        let mut cost = ability.mana_cost.clone();
        cost.purpose = SpendingContext::Activate {
            zone: ability.zone.zone(),
            source: SpendingObject::new(
                definition.subtypes.iter().map(String::as_str),
                definition.has_all_creature_types(),
                definition.types.is_creature(),
            ),
        };
        self.price_activation(
            player,
            &mut cost,
            ability.cost_reduction_per.as_ref(),
            self.state.object_of(card),
        );
        cost
    }

    fn begin_activation_targets(
        &mut self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: Box<ActivatedAbilityDefinition>,
        copiable_ability: Option<Arc<CopyException>>,
        x: i32,
    ) -> Result<(), AgentError> {
        let targeting = ActivatedTargeting {
            player,
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            chosen: Vec::new(),
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            requirement: 0,
        };
        if let Some(first) = targeting.target_requirement() {
            if !self.activation_targets_available(
                player,
                source,
                ability_index,
                &targeting.ability,
                x,
            ) {
                return Err(AgentError("no legal ability targets".into()));
            }
            let source_object = self.activation_ability_source(source).map(|s| s.object());
            let first_max = self.effective_clause_max(&first, player, source_object, x, false);
            if first.min_for(x, false) == 0
                && (first_max == 0 || self.activated_ability_targets(&targeting).is_empty())
            {
                return self.next_activation_clause(targeting);
            }
            self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
            Ok(())
        } else {
            self.pay_activation(targeting)
        }
    }

    /// Whether every required targeting clause has a legal candidate.
    pub(crate) fn activation_targets_available(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
        x: i32,
    ) -> bool {
        let source_object = self.activation_ability_source(source).map(|s| s.object());
        ability
            .target_requirements()
            .iter()
            .enumerate()
            .all(|(index, requirement)| {
                let min = requirement.min_for(x, false);
                min == 0
                    || (self.effective_clause_max(requirement, player, source_object, x, false)
                        >= min
                        && self
                            .activated_ability_targets(&ActivatedTargeting {
                                player,
                                source,
                                ability_index,
                                ability,
                                copiable_ability: None,
                                requirement: index,
                                x,
                                chosen: Vec::new(),
                                target_req_indices: Vec::new(),
                                target_divisions: Vec::new(),
                            })
                            .len()
                            >= min)
            })
    }

    /// The exact object an activation of `source` comes from, as its stacked
    /// ability will record it; `None` once a permanent source has left.
    fn activation_ability_source(&self, source: ActivationSource) -> Option<AbilitySource> {
        let object = match source {
            ActivationSource::Permanent(permanent) => self.permanent_object(permanent)?,
            ActivationSource::Card(card) => self.state.object_of(card),
        };
        Some(AbilitySource::new(object, Some(object)))
    }

    /// Targets clause `requirement` of `player`'s activation can choose
    /// next, given those already `chosen` (all clauses). Legality is from
    /// `player`'s side whoever chooses. Under "that share a creature type",
    /// a target is offered only with the chosen ones and, while the minimum
    /// is unmet, a remaining partner.
    pub(crate) fn activated_ability_targets(
        &self,
        targeting: &ActivatedTargeting<impl Borrow<ActivatedAbilityDefinition>>,
    ) -> Vec<Target> {
        let ActivatedTargeting {
            player,
            source,
            requirement,
            x,
            ..
        } = *targeting;
        let requirements = targeting.ability.borrow().target_requirements();
        let Some(clause) = requirements.get(requirement) else {
            return Vec::new();
        };
        let Some(ability_source) = self.activation_ability_source(source) else {
            return Vec::new();
        };
        let pairs: Vec<(usize, Target)> = targeting
            .target_req_indices
            .iter()
            .copied()
            .zip(targeting.chosen.iter().copied())
            .collect();
        let chosen: Vec<Target> = targeting.clause_targets(requirement).collect();
        let ability = targeting.ability.borrow();
        let mana = ability.mana_cost.with_x(u8::try_from(x).unwrap_or(u8::MAX));
        let mut payable = BTreeMap::new();
        let candidates: Vec<Target> = self
            .legal_clause_targets(clause, player, ability_source)
            .filter(|target| {
                self.can_add_clause_target(clause, x, chosen.iter().copied(), *target)
                    && self.relations_admit(&requirements, requirement, *target, &pairs, |later| {
                        self.legal_clause_targets(later, player, ability_source)
                            .collect()
                    })
                    && ability
                        .target_cost_reduction
                        .as_ref()
                        .is_none_or(|reduction| {
                            let amount = self.target_reduction(
                                reduction,
                                Asker::Source(ability_source.object()),
                                targeting.chosen.iter().copied().chain([*target]),
                            );
                            let amount = amount.min(mana.generic());
                            *payable.entry(amount).or_insert_with(|| {
                                let operation = Operation::activation(
                                    source,
                                    targeting.ability_index,
                                    ability,
                                    x,
                                );
                                let cost = mana.reduced_generic(amount);
                                self.can_pay_announced_activation(player, &cost, &operation)
                            })
                        })
            })
            .collect();
        if !clause.shares_creature_type {
            return candidates;
        }
        let needs_partner = chosen.len() + 1 < clause.min;
        candidates
            .iter()
            .copied()
            .filter(|target| {
                !needs_partner
                    || candidates.iter().any(|partner| {
                        self.can_add_clause_target(
                            clause,
                            x,
                            chosen.iter().chain([target]).copied(),
                            *partner,
                        )
                    })
            })
            .collect()
    }

    /// Whether the permanents among `targets` have a creature type in common
    /// ("that share a creature type").
    pub(super) fn targets_share_creature_type(
        &self,
        targets: impl Iterator<Item = Target>,
    ) -> bool {
        let mut common: Option<CreatureTypes> = None;
        for target in targets {
            let Target::Permanent(id) = target else {
                return false;
            };
            let types = self.characteristics(id).creature_types.clone();
            common = Some(match common {
                None => types,
                Some(common) => common.intersection(&types),
            });
        }
        common.is_some_and(|common| !common.is_empty())
    }

    /// The pending activation targeting.
    fn pending_activated_target(&self) -> Result<&ActivatedTargeting, AgentError> {
        match &self.pending_choice {
            Some(PendingChoice::ActivatedTarget(targeting)) => Ok(targeting),
            _ => Err(AgentError("no activated target pending".into())),
        }
    }

    fn take_activated_target(&mut self) -> ActivatedTargeting {
        let Some(PendingChoice::ActivatedTarget(targeting)) = self.pending_choice.take() else {
            unreachable!("validated activated target")
        };
        targeting
    }

    /// Finish choosing the current clause's targets once its minimum is met.
    pub(crate) fn decline_activated_target(&mut self, actor: PlayerId) -> Result<(), AgentError> {
        let targeting = self.pending_activated_target()?;
        let clause = targeting
            .target_requirement()
            .ok_or_else(|| AgentError("missing activation target clause".into()))?;
        let count = targeting.clause_slots(targeting.requirement).count();
        if targeting.chooser(&clause) != actor || count < clause.min_for(targeting.x, false) {
            return Err(AgentError("target required".into()));
        }
        let targeting = self.take_activated_target();
        self.finish_activation_clause(targeting)
    }

    pub(crate) fn choose_activated_target(
        &mut self,
        actor: PlayerId,
        target: Target,
    ) -> Result<(), AgentError> {
        let targeting = self.pending_activated_target()?;
        let clause = targeting
            .target_requirement()
            .ok_or_else(|| AgentError("missing activation target clause".into()))?;
        if actor != targeting.chooser(&clause)
            || !self.activated_ability_targets(targeting).contains(&target)
        {
            return Err(AgentError("illegal activated target".into()));
        }
        let mut targeting = self.take_activated_target();
        targeting.choose(target, targeting.requirement);
        let count = targeting.clause_slots(targeting.requirement).count();
        let source_object = self
            .activation_ability_source(targeting.source)
            .map(|s| s.object());
        let effective_max =
            self.effective_clause_max(&clause, targeting.player, source_object, targeting.x, false);
        if count >= effective_max || self.activated_ability_targets(&targeting).is_empty() {
            return self.finish_activation_clause(targeting);
        }
        self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
        Ok(())
    }

    /// Finish selecting targets for the current activation clause, entering
    /// sequential division if the clause divides an amount across its targets.
    fn finish_activation_clause(
        &mut self,
        targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let clause = targeting.target_requirement();
        if let Some(value) = clause.and_then(|c| c.division) {
            let source_object = self
                .activation_ability_source(targeting.source)
                .map(|s| s.object());
            let total = self
                .announcement_division_total(&value, targeting.player, source_object, targeting.x)
                .max(0);
            let slots: Vec<usize> = targeting.clause_slots(targeting.requirement).collect();
            return self.begin_division(slots, total, DivisionParent::Activation(targeting));
        }
        self.next_activation_clause(targeting)
    }

    /// Skip later optional clauses with no candidate, then pay the announced costs.
    fn next_activation_clause(
        &mut self,
        mut targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let source_object = self
            .activation_ability_source(targeting.source)
            .map(|s| s.object());
        targeting.requirement += 1;
        while let Some(clause) = targeting.target_requirement() {
            let max = self.effective_clause_max(
                &clause,
                targeting.player,
                source_object,
                targeting.x,
                false,
            );
            if clause.min_for(targeting.x, false) > 0
                || (max > 0 && !self.activated_ability_targets(&targeting).is_empty())
            {
                self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
                return Ok(());
            }
            targeting.requirement += 1;
        }
        self.pay_activation(targeting)
    }

    fn pay_activation(&mut self, targeting: ActivatedTargeting) -> Result<(), AgentError> {
        self.begin_payment(
            targeting.player,
            Operation::Activation {
                source: targeting.source,
                ability_index: targeting.ability_index,
                ability: targeting.ability,
                copiable_ability: targeting.copiable_ability,
                targets: targeting.chosen,
                target_req_indices: targeting.target_req_indices,
                target_divisions: targeting.target_divisions,
                x: targeting.x,
            },
        )
    }

    /// Put the announced ability into stack form before the source pays its
    /// own costs. Frame completion puts it on the stack.
    pub(super) fn prepare_activated_ability(
        &mut self,
        player: PlayerId,
        permanent_id: PermanentId,
        ability_index: usize,
        ability: ActivatedAbilityDefinition,
        x: i32,
        tap: bool,
    ) -> Result<ActivatedAbilityOnStack, AgentError> {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return Err(AgentError("source permanent does not exist".to_string()));
        };
        let source_object = self
            .permanent_object(permanent_id)
            .ok_or_else(|| AgentError("missing activation source identity".into()))?;
        let source_transforms = permanent.transforms;
        let source_definition_id = self.state[source_object].definition_id;
        let inherited_from = self.inherited_definition_id(permanent_id);
        let program = !self.activation_catalog_program(
            source_object,
            source_definition_id,
            inherited_from,
            ability_index,
            ability.granted_by,
            &ability.effects,
        );
        if tap {
            if !self.permanent_can_tap(permanent_id) {
                return Err(AgentError("source cannot pay tap cost".into()));
            }
            self.tap_permanent(permanent_id, false);
        }
        self.state
            .record_activation(permanent_id, ability_index, &ability);

        debug_assert!(
            ability.granted_by.is_none() || ability.acquired.is_some(),
            "attached ability grant must carry an Acquired grant key"
        );
        let id = self.state.id_gen_mut().next_id();
        Ok(ActivatedAbilityOnStack {
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            copiable_ability: None,
            effects: ability.effects,
            program,
            source_transforms,
            inherited_from,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            targets: Vec::new(),
            attached: self.state.permanents[permanent_id]
                .as_ref()
                .and_then(|p| p.attached_to),
            x,
            loyalty_change: None,
            granted_by: ability.granted_by,
            acquired: ability.acquired,
            paid: PaymentReceipt::default(),
        })
    }

    /// Prepare the announced off-battlefield ability. Frame completion binds the
    /// post-cost source identity (CR 602.2b, 113.7a) before putting the
    /// ability on the stack.
    pub(super) fn prepare_card_activated_ability(
        &mut self,
        player: PlayerId,
        card: CardId,
        ability_index: usize,
        ability: ActivatedAbilityDefinition,
        receipt: &PaymentReceipt,
    ) -> Result<ActivatedAbilityOnStack, AgentError> {
        if !self
            .state
            .zones
            .contains(self.state.object_of(card), ability.zone.zone(), player)
            && !receipt
                .paid_as(How::Discarded)
                .any(|object| object == self.state.object_of(card))
        {
            return Err(AgentError("activation source left its zone".into()));
        }
        // The completion replaces this identity after a discard cost commits.
        let source_object = self
            .state
            .live(self.state.object_of(card))
            .ok_or_else(|| AgentError("missing activation source identity".into()))?;
        let source_definition_id = self.state[self.state.object_of(card)].definition_id;
        let id = self.state.id_gen_mut().next_id();
        Ok(ActivatedAbilityOnStack {
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            copiable_ability: None,
            effects: ability.effects,
            program: false,
            source_transforms: 0,
            inherited_from: None,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            targets: Vec::new(),
            attached: None,
            x: 0,
            loyalty_change: None,
            granted_by: None,
            acquired: None,
            paid: PaymentReceipt::default(),
        })
    }

    /// Legal targets for one targeting requirement of `object` with already
    /// resolved `face`, excluding `object` itself from stack-spell targets.
    pub(crate) fn legal_spell_targets<'a>(
        &'a self,
        player: PlayerId,
        object: ObjectId,
        face: &PrintedCharacteristics,
        requirement: &'a TargetRequirement,
    ) -> impl Iterator<Item = Target> + 'a {
        self.targets_for_characteristics(
            requirement,
            AbilitySource::new(object, None),
            super::resolution::TargetingSource::printed(player, face),
        )
        .filter(move |target| *target != Target::StackSpell(object))
    }
}
